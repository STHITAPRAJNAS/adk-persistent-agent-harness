from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx

from .telemetry import HarnessTelemetry


@dataclass
class _PeerStats:
    peer_id: str
    kind: str
    successes: int = 0
    failures: int = 0
    verification_passes: int = 0
    verification_rejections: int = 0
    ewma_latency_ms: float = 0.0

    def record_call(self, *, succeeded: bool, latency_ms: float) -> None:
        if succeeded:
            self.successes += 1
        else:
            self.failures += 1
        alpha = 0.3
        if self.ewma_latency_ms <= 0.0:
            self.ewma_latency_ms = max(0.0, latency_ms)
        else:
            self.ewma_latency_ms = (1.0 - alpha) * self.ewma_latency_ms + alpha * max(0.0, latency_ms)

    def record_verification(self, *, passed: bool) -> None:
        if passed:
            self.verification_passes += 1
        else:
            self.verification_rejections += 1

    @property
    def reliability_score(self) -> float:
        # Laplace-smoothed empirical success probability combined with verification pass rate
        exec_rate = (self.successes + 1.0) / (self.successes + self.failures + 2.0)
        ver_total = self.verification_passes + self.verification_rejections
        if ver_total == 0:
            return round(exec_rate, 4)
        ver_rate = (self.verification_passes + 1.0) / (ver_total + 2.0)
        return round(0.65 * exec_rate + 0.35 * ver_rate, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "peer_id": self.peer_id,
            "kind": self.kind,
            "successes": self.successes,
            "failures": self.failures,
            "verification_passes": self.verification_passes,
            "verification_rejections": self.verification_rejections,
            "ewma_latency_ms": round(self.ewma_latency_ms, 2),
            "reliability_score": self.reliability_score,
        }


class AdaptivePeerScorecard:
    """
    Empirical reliability, verification pass-rate, and EWMA latency tracker across
    local subagents, federated MCP servers, and remote A2A agents.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._peers: dict[str, _PeerStats] = {}

    def record_execution(
        self, *, peer_id: str, kind: str, succeeded: bool, latency_ms: float
    ) -> None:
        with self._lock:
            st = self._peers.setdefault(peer_id, _PeerStats(peer_id=peer_id, kind=kind))
            st.record_call(succeeded=succeeded, latency_ms=latency_ms)

    def record_verification(self, *, peer_id: str, kind: str, passed: bool) -> None:
        with self._lock:
            st = self._peers.setdefault(peer_id, _PeerStats(peer_id=peer_id, kind=kind))
            st.record_verification(passed=passed)

    def ranked_peers(self, *, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            candidates = [
                st.to_dict()
                for st in self._peers.values()
                if kind is None or st.kind == kind
            ]
        candidates.sort(
            key=lambda d: (-float(d["reliability_score"]), float(d["ewma_latency_ms"]))
        )
        return candidates


class RemotePersistentHarnessClient:
    """
    Typed async client connecting local edge CLIs or thin agents to a remote
    `PersistentAgentHarness` over REST, SSE, and the mounted `/mcp/` Central MCP Orchestrator.
    """

    def __init__(
        self,
        base_url: str,
        *,
        bearer_token: str | None = None,
        timeout_seconds: float = 60.0,
        http_client: httpx.AsyncClient | None = None,
        telemetry: HarnessTelemetry | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.bearer_token = bearer_token
        self.timeout_seconds = timeout_seconds
        self._external_client = http_client
        self.telemetry = telemetry
        self._rpc_id = 0

    def _headers(self, *, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        if self.bearer_token:
            hdrs["Authorization"] = (
                self.bearer_token
                if self.bearer_token.lower().startswith("bearer ")
                else f"Bearer {self.bearer_token}"
            )
        if self.telemetry is not None:
            hdrs = self.telemetry.inject_trace_headers(hdrs)
        if extra:
            hdrs.update(extra)
        return hdrs

    @staticmethod
    def _decode_http_response(resp: httpx.Response) -> dict[str, Any]:
        resp.raise_for_status()
        ct = (resp.headers.get("content-type") or "").lower()
        if "text/event-stream" in ct:
            last_data: dict[str, Any] = {}
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    raw_d = line[5:].strip()
                    if raw_d:
                        last_data = json.loads(raw_d)
            return last_data
        return resp.json()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = self._headers(extra=extra_headers)
        if self._external_client is not None:
            resp = await self._external_client.request(
                method, url, json=json_body, headers=headers
            )
            return self._decode_http_response(resp)

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.request(method, url, json=json_body, headers=headers)
            return self._decode_http_response(resp)

    # ------------------------------------------------------------------
    # REST & SSE Control Plane
    # ------------------------------------------------------------------
    async def run_turn(
        self,
        message: str,
        *,
        session_id: str | None = None,
        domain_id: str | None = None,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/agent/run",
            json_body={
                "message": message,
                "session_id": session_id,
                "domain_id": domain_id,
            },
        )

    async def stream_turn_sse(
        self, message: str, *, session_id: str | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        url = f"{self.base_url}/v1/agent/run_sse"
        headers = self._headers()

        async def _iter_lines(client: httpx.AsyncClient) -> AsyncIterator[dict[str, Any]]:
            async with client.stream(
                "POST",
                url,
                json={"message": message, "session_id": session_id},
                headers=headers,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        yield json.loads(line[6:])

        if self._external_client is not None:
            async for item in _iter_lines(self._external_client):
                yield item
        else:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                async for item in _iter_lines(client):
                    yield item

    async def create_goal(
        self,
        *,
        title: str,
        objective: str,
        acceptance_criteria: list[str] | None = None,
        priority: int = 5,
        domain_id: str | None = None,
        auto_schedule: bool = False,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/goals",
            json_body={
                "title": title,
                "objective": objective,
                "acceptance_criteria": acceptance_criteria or [],
                "priority": priority,
                "domain_id": domain_id,
                "auto_schedule": auto_schedule,
            },
        )

    async def list_goals(
        self, *, status: str | None = None, limit: int = 50
    ) -> dict[str, Any]:
        qs = f"?limit={limit}" + (f"&status={status}" if status else "")
        return await self._request("GET", f"/v1/goals{qs}")

    async def decide_hitl_ticket(
        self,
        *,
        ticket_id: str,
        approved: bool,
        note: str = "",
        resume_session: bool = True,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            f"/v1/hitl/tickets/{ticket_id}/decide",
            json_body={
                "approved": approved,
                "note": note,
                "resume_session": resume_session,
            },
        )

    # ------------------------------------------------------------------
    # Streamable-HTTP Central MCP Orchestrator Client (`/mcp/`)
    # ------------------------------------------------------------------
    async def mcp_list_tools(self) -> list[dict[str, Any]]:
        self._rpc_id += 1
        data = await self._request(
            "POST",
            "/mcp/",
            json_body={
                "jsonrpc": "2.0",
                "id": self._rpc_id,
                "method": "tools/list",
                "params": {},
            },
            extra_headers={"Accept": "application/json, text/event-stream"},
        )
        if "error" in data:
            raise RuntimeError(f"MCP tools/list error: {data['error']}")
        return list(data.get("result", {}).get("tools", []))

    async def mcp_call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self._rpc_id += 1
        data = await self._request(
            "POST",
            "/mcp/",
            json_body={
                "jsonrpc": "2.0",
                "id": self._rpc_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            },
            extra_headers={"Accept": "application/json, text/event-stream"},
        )
        if "error" in data:
            raise RuntimeError(f"MCP tools/call '{name}' error: {data['error']}")
        result = data.get("result", {})
        if result.get("isError"):
            text_err = "\n".join(
                c.get("text", "") for c in result.get("content", []) if isinstance(c, dict)
            )
            raise RuntimeError(f"MCP tool '{name}' failed: {text_err or result}")
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        for block in result.get("content", []):
            if isinstance(block, dict) and block.get("type") == "text":
                raw_txt = str(block.get("text") or "").strip()
                if raw_txt.startswith("{") and raw_txt.endswith("}"):
                    try:
                        return json.loads(raw_txt)
                    except json.JSONDecodeError:
                        return {"text": raw_txt}
                return {"text": raw_txt}
        return dict(result)
