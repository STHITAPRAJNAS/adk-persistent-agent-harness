from __future__ import annotations

import copy
import json
import os
import re
from collections.abc import AsyncGenerator
from typing import Any

import httpx
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.utils._schema_utils import lowercase_schema_types
from google.genai import types
from pydantic import Field

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S | re.I)


def strip_ollama_prefix(model_name: str) -> str:
    if model_name.startswith("ollama/"):
        return model_name[len("ollama/") :]
    if model_name.startswith("ollama:"):
        return model_name[len("ollama:") :]
    return model_name


def resolve_adk_model(model: Any) -> Any:
    """
    Resolves string model specifiers into native Google ADK models:
      - `ollama/<tag>` or `ollama:<tag>` -> `OllamaAdkLlm` (local GPU Ollama `/api/chat`)
      - Any `BaseLlm` instance -> returned as-is
      - Standard Gemini / ADK model strings (`gemini-2.5-flash`, etc.) -> returned as-is
    """
    if isinstance(model, BaseLlm):
        return model
    if isinstance(model, str) and model.startswith(("ollama/", "ollama:")):
        return OllamaAdkLlm(model=model)
    return model


def _extract_system_text(llm_request: LlmRequest) -> str:
    if not llm_request.config or not llm_request.config.system_instruction:
        return ""
    si = llm_request.config.system_instruction
    if isinstance(si, str):
        return si
    if isinstance(si, types.Content) and si.parts:
        return "\n".join(p.text for p in si.parts if p.text)
    if isinstance(si, list):
        chunks: list[str] = []
        for item in si:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, types.Part) and item.text:
                chunks.append(item.text)
        return "\n".join(chunks)
    return str(si)


def _fdecl_to_ollama_tool(fdecl: types.FunctionDeclaration) -> dict[str, Any]:
    if fdecl.parameters_json_schema:
        schema = copy.deepcopy(fdecl.parameters_json_schema)
        lowercase_schema_types(schema)
    else:
        props: dict[str, Any] = {}
        req: list[str] = []
        if fdecl.parameters:
            if fdecl.parameters.properties:
                for k, v in fdecl.parameters.properties.items():
                    props[k] = v.model_dump(by_alias=True, exclude_none=True, mode="json")
            if fdecl.parameters.required:
                req = list(fdecl.parameters.required)
        schema = {"type": "object", "properties": props}
        if req:
            schema["required"] = req
        lowercase_schema_types(schema)
    return {
        "type": "function",
        "function": {
            "name": fdecl.name,
            "description": fdecl.description or "",
            "parameters": schema,
        },
    }


def _extract_ollama_tools(llm_request: LlmRequest) -> tuple[list[dict[str, Any]], set[str]]:
    tools: list[dict[str, Any]] = []
    names: set[str] = set()
    if not llm_request.config or not llm_request.config.tools:
        return tools, names
    for tool_entry in llm_request.config.tools:
        fdecls = getattr(tool_entry, "function_declarations", None) or []
        for fd in fdecls:
            if fd.name and fd.name not in names:
                names.add(fd.name)
                tools.append(_fdecl_to_ollama_tool(fd))
    return tools, names


def _contents_to_ollama_messages(
    system_text: str, contents: list[types.Content] | None
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    for content in contents or []:
        parts = content.parts or []
        role = "assistant" if content.role == "model" else (content.role or "user")
        fresps = [p.function_response for p in parts if p.function_response is not None]
        if fresps:
            for fr in fresps:
                payload = fr.response if fr.response is not None else {}
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": fr.name or "",
                        "content": json.dumps(payload, ensure_ascii=False, default=str),
                    }
                )
            continue

        text_chunks = [p.text for p in parts if p.text and not getattr(p, "thought", False)]
        fcalls = [p.function_call for p in parts if p.function_call is not None]
        if fcalls:
            ollama_calls = [
                {
                    "type": "function",
                    "function": {"name": fc.name, "arguments": dict(fc.args or {})},
                }
                for fc in fcalls
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": "\n".join(text_chunks),
                    "tool_calls": ollama_calls,
                }
            )
        elif text_chunks:
            messages.append({"role": role, "content": "\n".join(text_chunks)})
    return messages


def _parse_inline_tool_calls(
    content_text: str, declared_tools: set[str]
) -> list[tuple[str, dict[str, Any]]]:
    if not content_text or not declared_tools:
        return []
    stripped = content_text.strip()
    candidates: list[str] = []
    candidates.extend(_TOOL_CALL_TAG_RE.findall(stripped))
    if not candidates:
        candidates.extend(_FENCED_JSON_RE.findall(stripped))
    if not candidates and stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)

    objs: list[Any] = []
    for raw in candidates:
        try:
            objs.append(json.loads(raw))
        except json.JSONDecodeError:
            continue

    parsed_calls: list[tuple[str, dict[str, Any]]] = []
    for obj in objs:
        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            if not isinstance(item, dict):
                continue
            fn_block = item.get("function") if isinstance(item.get("function"), dict) else item
            name = fn_block.get("name")
            raw_args = (
                fn_block.get("arguments")
                if "arguments" in fn_block
                else fn_block.get("parameters")
            )
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    raw_args = None
            if isinstance(name, str) and name in declared_tools and isinstance(raw_args, dict):
                parsed_calls.append((name, raw_args))
    return parsed_calls


class OllamaAdkLlm(BaseLlm):
    """
    Native Google ADK `BaseLlm` adapter for local Ollama models (`ollama/qwen3:8b`,
    `ollama/qwen2.5-coder:7b`, `ollama/llama3.1`, etc.) with tool-calling support.
    """

    model: str
    base_url: str = Field(
        default_factory=lambda: os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    )
    num_ctx: int = Field(default_factory=lambda: int(os.environ.get("OLLAMA_NUM_CTX", "8192")))
    default_temperature: float = Field(
        default_factory=lambda: float(os.environ.get("OLLAMA_TEMPERATURE", "0.0"))
    )
    think_mode: str = Field(
        default_factory=lambda: os.environ.get("OLLAMA_THINK", "false").strip().lower()
    )
    num_predict: int = Field(
        default_factory=lambda: int(os.environ.get("OLLAMA_NUM_PREDICT", "1024"))
    )
    timeout_s: float = Field(default_factory=lambda: float(os.environ.get("OLLAMA_TIMEOUT_S", "120")))

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"ollama/.*"]

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        _ = stream
        ollama_model = strip_ollama_prefix(self.model)
        system_text = _extract_system_text(llm_request)
        tools, declared_names = _extract_ollama_tools(llm_request)
        messages = _contents_to_ollama_messages(system_text, llm_request.contents)

        temp = self.default_temperature
        if llm_request.config and llm_request.config.temperature is not None:
            temp = float(llm_request.config.temperature)

        think_flag: bool | None = None
        if ollama_model.lower().startswith("qwen3"):
            think_flag = self.think_mode in ("true", "1", "yes")

        options: dict[str, Any] = {
            "temperature": temp,
            "num_ctx": self.num_ctx,
            "num_predict": max(self.num_predict, 4096) if think_flag else self.num_predict,
        }
        body: dict[str, Any] = {
            "model": ollama_model,
            "stream": False,
            "messages": messages,
            "options": options,
        }
        if tools:
            body["tools"] = tools
        if think_flag is not None:
            body["think"] = think_flag

        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=body)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Ollama /api/chat failed for model={ollama_model!r} "
                f"(HTTP {resp.status_code}): {resp.text[:400]}"
            )
        data = resp.json()
        msg = data.get("message") or {}
        raw_tool_calls = msg.get("tool_calls") or []
        content_text = str(msg.get("content") or "")

        parts: list[types.Part] = []
        if msg.get("thinking"):
            parts.append(types.Part(text=str(msg["thinking"]), thought=True))

        if raw_tool_calls:
            for idx, tc in enumerate(raw_tool_calls):
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                fn_args = fn.get("arguments") or {}
                if isinstance(fn_args, str):
                    fn_args = json.loads(fn_args)
                call_id = str(tc.get("id") or f"ollama_call_{idx}")
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(
                            id=call_id, name=fn_name, args=dict(fn_args)
                        )
                    )
                )
        else:
            inline_calls = _parse_inline_tool_calls(content_text, declared_names)
            if inline_calls:
                for idx, (fn_name, fn_args) in enumerate(inline_calls):
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                id=f"ollama_inline_{idx}", name=fn_name, args=fn_args
                            )
                        )
                    )
            elif content_text:
                parts.append(types.Part(text=content_text))

        if not parts:
            parts.append(types.Part(text=""))

        prompt_toks = int(data.get("prompt_eval_count") or 0)
        cand_toks = int(data.get("eval_count") or 0)
        yield LlmResponse(
            content=types.Content(role="model", parts=parts),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=prompt_toks,
                candidates_token_count=cand_toks,
                total_token_count=prompt_toks + cand_toks,
            ),
            model_version=ollama_model,
        )
