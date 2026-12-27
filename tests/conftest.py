from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any
import uuid

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
import pytest

from adk_persistent_harness import (
    HarnessPrincipal,
    HarnessRole,
    HarnessSecurityConfig,
)

TEST_JWT_SECRET = "enterprise-persistent-harness-test-secret-2026"


class LlmTurnInspector:
    """Read-only view over the `LlmRequest` contents ADK sends to `BaseLlm`."""

    def __init__(self, llm_request: LlmRequest) -> None:
        self.request = llm_request
        self.contents = list(llm_request.contents or [])

    def system_instruction_text(self) -> str:
        cfg = getattr(self.request, "config", None)
        sys_inst = getattr(cfg, "system_instruction", None) if cfg else None
        if isinstance(sys_inst, str):
            return sys_inst
        if isinstance(sys_inst, types.Content) and sys_inst.parts:
            return "\n".join(p.text for p in sys_inst.parts if p.text)
        return str(sys_inst or "")

    def active_agent_role(self) -> str:
        sys_txt = self.system_instruction_text()
        if "You are the Initializer Subagent" in sys_txt:
            return "initializer_subagent"
        if "You are the Shift Worker Subagent" in sys_txt:
            return "worker_subagent"
        if "You are the Independent Verifier Subagent" in sys_txt:
            return "verifier_subagent"
        if "You are the Scheduler Subagent" in sys_txt:
            return "scheduler_subagent"
        if "You are the Recovery Subagent" in sys_txt:
            return "recovery_subagent"
        if "You are the HITL & External Comms Subagent" in sys_txt:
            return "hitl_comms_subagent"
        return "orchestrator"

    def last_user_text(self) -> str:
        for content in reversed(self.contents):
            if content.role == "user" and content.parts:
                txt = " ".join(p.text for p in content.parts if p.text)
                if txt.strip():
                    return txt.strip()
        return ""

    def function_responses(self) -> list[types.FunctionResponse]:
        out: list[types.FunctionResponse] = []
        for content in self.contents:
            for part in content.parts or []:
                if part.function_response is not None:
                    out.append(part.function_response)
        return out

    def response_for(self, tool_name: str) -> dict[str, Any] | None:
        for fr in reversed(self.function_responses()):
            if fr.name == tool_name:
                if isinstance(fr.response, dict):
                    return fr.response
                return {"result": fr.response}
        return None

    def count_responses_for(self, tool_name: str) -> int:
        return sum(1 for fr in self.function_responses() if fr.name == tool_name)

    def response_in_current_turn(self, tool_name: str) -> dict[str, Any] | None:
        last_user_idx = -1
        for idx, content in enumerate(self.contents):
            if content.role == "user" and any(getattr(p, "text", None) for p in (content.parts or [])):
                last_user_idx = idx
        tail = self.contents[last_user_idx + 1 :] if last_user_idx >= 0 else self.contents
        for content in reversed(tail):
            for part in reversed(content.parts or []):
                if part.function_response is not None and part.function_response.name == tool_name:
                    resp = part.function_response.response
                    return resp if isinstance(resp, dict) else {"result": resp}
        return None


def make_text_response(text: str, *, prompt_tokens: int = 40, completion_tokens: int = 16) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)]),
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt_tokens,
            candidates_token_count=completion_tokens,
            total_token_count=prompt_tokens + completion_tokens,
        ),
    )


def make_tool_call_response(name: str, **kwargs: Any) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id=f"fc_{uuid.uuid4().hex[:12]}",
                        name=name,
                        args=dict(kwargs),
                    )
                )
            ],
        ),
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=50,
            candidates_token_count=20,
            total_token_count=70,
        ),
    )


class ScriptedAdkLlm(BaseLlm):
    """
    Deterministic `BaseLlm` implementation substituting ONLY at the LLM boundary
    while exercising real ADK `Runner`, `App`, `BasePlugin`, `LongRunningFunctionTool`,
    `McpToolset`, `RemoteA2aAgent`, and `CompositeMemoryService`.
    """

    decider: Callable[[LlmTurnInspector], LlmResponse]
    captured_requests: list[LlmRequest] = []

    model_config = {"arbitrary_types_allowed": True}

    def __init__(
        self,
        decider: Callable[[LlmTurnInspector], LlmResponse],
        *,
        model: str = "scripted-adk-llm",
    ) -> None:
        super().__init__(model=model, decider=decider, captured_requests=[])

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        _ = stream
        self.captured_requests.append(llm_request)
        inspector = LlmTurnInspector(llm_request)
        yield self.decider(inspector)


@pytest.fixture
def security_config() -> HarnessSecurityConfig:
    return HarnessSecurityConfig(
        require_auth=True,
        jwt_secret=TEST_JWT_SECRET,
    )


@pytest.fixture
def tenant_a_operator() -> HarnessPrincipal:
    return HarnessPrincipal(
        subject="alice@acme.io",
        tenant_id="tenant_a",
        roles=frozenset(
            {
                HarnessRole.TENANT_OPERATOR,
                HarnessRole.AGENT_CALLER,
                HarnessRole.HUMAN_APPROVER,
            }
        ),
    )


@pytest.fixture
def tenant_b_operator() -> HarnessPrincipal:
    return HarnessPrincipal(
        subject="bob@globex.io",
        tenant_id="tenant_b",
        roles=frozenset(
            {
                HarnessRole.TENANT_OPERATOR,
                HarnessRole.AGENT_CALLER,
                HarnessRole.HUMAN_APPROVER,
            }
        ),
    )


@pytest.fixture
def tenant_a_caller_only() -> HarnessPrincipal:
    return HarnessPrincipal(
        subject="bot-caller@acme.io",
        tenant_id="tenant_a",
        roles=frozenset({HarnessRole.AGENT_CALLER}),
    )


@pytest.fixture
def skills_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "skills"
