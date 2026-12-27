from __future__ import annotations

import logging
import os
import time
from typing import Any, AsyncGenerator, Callable

import httpx
from agentic_composite_memory import AsyncCircuitBreaker
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.events.event import Event
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.mcp_tool import (
    McpToolset,
    SseConnectionParams,
    StdioConnectionParams,
    StreamableHTTPConnectionParams,
)
from mcp.client.stdio import StdioServerParameters
from pydantic import PrivateAttr

from .models import (
    DomainGroupRecord,
    McpTransportKind,
    RegisteredA2aAgentRecord,
    RegisteredMcpServerRecord,
)
from .remote_client import AdaptivePeerScorecard
from .security import (
    CycleDetectedError,
    DomainBoundaryViolationError,
    HarnessAuthorizationError,
    get_current_a2a_call_path,
    get_current_domain_scope,
    get_current_harness_principal,
)
from .store import ControlPlaneStorePort
from .telemetry import HarnessTelemetry

logger = logging.getLogger("adk_persistent_harness.registries")

CALL_PATH_HEADER = "x-harness-call-path"


class TransferableRemoteA2aAgent(RemoteA2aAgent):
    """
    Production-hardened `RemoteA2aAgent` subclass that:
      1. Exposes `disallow_transfer_to_parent` and `disallow_transfer_to_peers` so
         Google ADK's `Runner._is_transferable_across_agent_tree` delivers HITL
         `functionResponse` resumptions back into the parked remote A2A task.
      2. Enforces hop-budget and call-path cycle detection (`CycleDetectedError`)
         before issuing any outbound network call.
      3. Wraps execution in a per-agent `AsyncCircuitBreaker` and records OpenTelemetry
         spans + Prometheus delegation metrics.
    """

    disallow_transfer_to_parent: bool = False
    disallow_transfer_to_peers: bool = False

    _circuit_breaker: AsyncCircuitBreaker = PrivateAttr()
    _max_hop_budget: int = PrivateAttr(default=4)
    _telemetry: HarnessTelemetry | None = PrivateAttr(default=None)
    _scorecard: AdaptivePeerScorecard | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        max_hop_budget: int = 4,
        circuit_breaker: AsyncCircuitBreaker | None = None,
        telemetry: HarnessTelemetry | None = None,
        scorecard: AdaptivePeerScorecard | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._max_hop_budget = max(1, int(max_hop_budget))
        self._circuit_breaker = circuit_breaker or AsyncCircuitBreaker(
            failure_threshold=3, recovery_timeout_sec=30.0
        )
        self._telemetry = telemetry
        self._scorecard = scorecard

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        active_domain = get_current_domain_scope()
        if (
            active_domain is not None
            and active_domain.strict_boundary
            and self.name not in active_domain.allowed_a2a_agents
        ):
            if self._telemetry is not None:
                self._telemetry.metrics.inc_counter(
                    "adk_harness_domain_boundary_blocks_total",
                    labels={
                        "domain_id": active_domain.domain_id,
                        "kind": "a2a",
                        "target": self.name,
                    },
                    help_text="Total cross-domain capability invocations blocked by strict domain boundary",
                )
            raise DomainBoundaryViolationError(
                f"Domain boundary violation: remote A2A agent '{self.name}' is not permitted "
                f"in strict domain '{active_domain.domain_id}' (allowed={active_domain.allowed_a2a_agents})."
            )

        call_path = get_current_a2a_call_path()
        if self.name in call_path:
            chain = " -> ".join((*call_path, self.name))
            if self._telemetry is not None:
                self._telemetry.metrics.inc_counter(
                    "adk_harness_a2a_cycles_blocked_total",
                    labels={"remote_agent": self.name},
                    help_text="Total outbound A2A delegations blocked due to cycle or hop budget",
                )
            raise CycleDetectedError(f"A2A delegation cycle blocked: {chain}")

        if len(call_path) >= self._max_hop_budget:
            chain = " -> ".join((*call_path, self.name))
            if self._telemetry is not None:
                self._telemetry.metrics.inc_counter(
                    "adk_harness_a2a_cycles_blocked_total",
                    labels={"remote_agent": self.name},
                    help_text="Total outbound A2A delegations blocked due to cycle or hop budget",
                )
            raise CycleDetectedError(
                f"A2A hop budget ({self._max_hop_budget}) exceeded on path: {chain}"
            )

        if not self._circuit_breaker.allow_request():
            if self._telemetry is not None:
                self._telemetry.metrics.inc_counter(
                    "adk_harness_a2a_circuit_open_total",
                    labels={"remote_agent": self.name},
                    help_text="Total outbound A2A calls rejected by open circuit breaker",
                )
            raise RuntimeError(
                f"Circuit breaker OPEN for remote A2A agent '{self.name}'; downstream unavailable."
            )

        t0 = time.perf_counter()
        try:
            async for event in super()._run_async_impl(ctx):
                yield event
            elapsed_s = time.perf_counter() - t0
            self._circuit_breaker.record_success()
            if self._scorecard is not None:
                self._scorecard.record_execution(
                    peer_id=f"a2a:{self.name}",
                    kind="a2a",
                    succeeded=True,
                    latency_ms=elapsed_s * 1000.0,
                )
            if self._telemetry is not None:
                self._telemetry.metrics.observe_histogram(
                    "adk_harness_a2a_delegation_duration_seconds",
                    elapsed_s,
                    labels={"remote_agent": self.name},
                    help_text="Duration of outbound A2A delegations in seconds",
                )
        except Exception:
            self._circuit_breaker.record_failure()
            if self._scorecard is not None:
                self._scorecard.record_execution(
                    peer_id=f"a2a:{self.name}",
                    kind="a2a",
                    succeeded=False,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            raise


class DynamicA2aRegistryManager:
    """
    Manages dynamically registered remote A2A agents, outbound `httpx.AsyncClient` pools
    carrying W3C `traceparent` + call-path loop headers + optional bearer credentials,
    and health probing against `/.well-known/agent-card.json`.
    """

    def __init__(
        self,
        *,
        store: ControlPlaneStorePort,
        local_agent_name: str,
        telemetry: HarnessTelemetry | None = None,
        scorecard: AdaptivePeerScorecard | None = None,
        env_resolver: Callable[[str], str | None] | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.store = store
        self.local_agent_name = local_agent_name
        self.telemetry = telemetry
        self.scorecard = scorecard
        self.env_resolver = env_resolver or os.environ.get
        self.http_transport = http_transport
        self._breakers: dict[tuple[str, str, str], AsyncCircuitBreaker] = {}
        self._clients: list[httpx.AsyncClient] = []

    def _build_outbound_client(self, record: RegisteredA2aAgentRecord) -> httpx.AsyncClient:
        telemetry = self.telemetry
        local_name = self.local_agent_name
        env_resolver = self.env_resolver

        async def _on_request(request: httpx.Request) -> None:
            if telemetry is not None:
                injected = telemetry.inject_trace_headers({})
                for hk, hv in injected.items():
                    request.headers[hk] = hv
            active_path = get_current_a2a_call_path()
            next_path = (*active_path, local_name) if local_name not in active_path else active_path
            request.headers[CALL_PATH_HEADER] = ",".join(next_path)
            if record.auth_header_env:
                tok = env_resolver(record.auth_header_env)
                if tok:
                    request.headers["Authorization"] = (
                        tok if tok.lower().startswith("bearer ") else f"Bearer {tok}"
                    )

        client = httpx.AsyncClient(
            timeout=record.timeout_seconds,
            transport=self.http_transport,
            event_hooks={"request": [_on_request]},
        )
        self._clients.append(client)
        return client

    async def build_subagents(
        self,
        *,
        tenant_id: str,
        app_name: str,
        domain_group: DomainGroupRecord | None = None,
    ) -> list[TransferableRemoteA2aAgent]:
        page = await self.store.list_a2a_agents(
            tenant_id, app_name=app_name, enabled_only=True, limit=100
        )
        allowed_set = (
            set(domain_group.allowed_a2a_agents)
            if domain_group is not None and domain_group.strict_boundary
            else None
        )
        agents: list[TransferableRemoteA2aAgent] = []
        for rec in page.items:
            if allowed_set is not None and rec.agent_name not in allowed_set:
                continue
            key = (rec.tenant_id, rec.app_name, rec.agent_name)
            breaker = self._breakers.setdefault(
                key, AsyncCircuitBreaker(failure_threshold=3, recovery_timeout_sec=30.0)
            )
            client = self._build_outbound_client(rec)
            agents.append(
                TransferableRemoteA2aAgent(
                    name=rec.agent_name,
                    description=rec.description,
                    agent_card=rec.agent_card_url,
                    httpx_client=client,
                    timeout=rec.timeout_seconds,
                    max_hop_budget=rec.max_hop_budget,
                    circuit_breaker=breaker,
                    telemetry=self.telemetry,
                    scorecard=self.scorecard,
                )
            )
        return agents

    async def probe_agent_health(
        self, *, tenant_id: str, app_name: str, agent_name: str
    ) -> RegisteredA2aAgentRecord:
        rec = await self.store.get_a2a_agent(tenant_id, app_name, agent_name)
        if rec is None:
            raise KeyError(f"Registered A2A agent '{agent_name}' not found.")
        now = time.time()
        try:
            async with httpx.AsyncClient(
                timeout=min(10.0, rec.timeout_seconds),
                transport=self.http_transport,
            ) as client:
                resp = await client.get(rec.agent_card_url)
                resp.raise_for_status()
                card_data = resp.json()
            skills = [
                str(s.get("id") or s.get("name"))
                for s in (card_data.get("skills") or [])
                if isinstance(s, dict) and (s.get("id") or s.get("name"))
            ]
            rpc_url = card_data.get("url")
            if not rpc_url and isinstance(card_data.get("supportedInterfaces"), list):
                if card_data["supportedInterfaces"]:
                    rpc_url = card_data["supportedInterfaces"][0].get("url")
            updated = rec.model_copy(
                deep=True,
                update={
                    "healthy": True,
                    "last_probe_epoch": now,
                    "last_error": None,
                    "skills": skills or rec.skills,
                    "rpc_url": str(rpc_url) if rpc_url else rec.rpc_url,
                },
            )
        except Exception as exc:
            updated = rec.model_copy(
                deep=True,
                update={
                    "healthy": False,
                    "last_probe_epoch": now,
                    "last_error": f"{type(exc).__name__}: {exc}",
                },
            )
        return await self.store.upsert_a2a_agent(updated)

    async def close(self) -> None:
        while self._clients:
            client = self._clients.pop()
            await client.aclose()


class GovernedMcpToolset(BaseToolset):
    """
    Dynamic, tenant-isolated Google ADK `BaseToolset` backed by `ControlPlaneStorePort`.
    Resolves enabled MCP servers (`stdio`, `sse`, `streamable_http`) for the active
    tenant/app at turn time, enforces RBAC `required_role`, prefixes tool names with
    `<server_name>__`, applies per-server tool allowlists, propagates W3C `traceparent`
    headers, and isolates faulty MCP servers behind `AsyncCircuitBreaker`s.
    """

    def __init__(
        self,
        *,
        store: ControlPlaneStorePort,
        app_name: str,
        default_tenant_id: str = "local",
        telemetry: HarnessTelemetry | None = None,
        scorecard: AdaptivePeerScorecard | None = None,
        env_resolver: Callable[[str], str | None] | None = None,
    ) -> None:
        super().__init__()
        self.store = store
        self.app_name = app_name
        self.default_tenant_id = default_tenant_id
        self.telemetry = telemetry
        self.scorecard = scorecard
        self.env_resolver = env_resolver or os.environ.get
        self._cached_toolsets: dict[tuple[str, str, str], tuple[float, McpToolset]] = {}
        self._breakers: dict[tuple[str, str, str], AsyncCircuitBreaker] = {}

    def _build_mcp_toolset(self, rec: RegisteredMcpServerRecord) -> McpToolset:
        telemetry = self.telemetry

        def _headers(_ctx: Any = None) -> dict[str, str]:
            return telemetry.inject_trace_headers({}) if telemetry is not None else {}

        if rec.transport == McpTransportKind.STDIO:
            if not rec.command:
                raise ValueError(f"MCP server '{rec.server_name}' missing stdio command.")
            env_map: dict[str, str] = {}
            for base_k in ("PATH", "PATHEXT", "SYSTEMROOT", "TEMP", "TMP", "HOME", "PYTHONPATH", "VIRTUAL_ENV"):
                val = os.environ.get(base_k)
                if val is not None:
                    env_map[base_k] = val
            for ek in rec.env_keys:
                resolved = self.env_resolver(ek)
                if resolved is not None:
                    env_map[ek] = resolved
            conn_params: Any = StdioConnectionParams(
                server_params=StdioServerParameters(
                    command=rec.command,
                    args=list(rec.args),
                    env=env_map,
                ),
                timeout=rec.timeout_seconds,
            )
            return McpToolset(
                connection_params=conn_params,
                tool_filter=rec.allowed_tools,
                tool_name_prefix=f"{rec.server_name}_",
            )

        if rec.transport == McpTransportKind.SSE:
            if not rec.endpoint_url:
                raise ValueError(f"MCP server '{rec.server_name}' missing SSE endpoint_url.")
            conn_params = SseConnectionParams(
                url=rec.endpoint_url,
                timeout=rec.timeout_seconds,
            )
            return McpToolset(
                connection_params=conn_params,
                tool_filter=rec.allowed_tools,
                tool_name_prefix=f"{rec.server_name}_",
                header_provider=_headers,
            )

        if rec.transport == McpTransportKind.STREAMABLE_HTTP:
            if not rec.endpoint_url:
                raise ValueError(
                    f"MCP server '{rec.server_name}' missing streamable_http endpoint_url."
                )
            conn_params = StreamableHTTPConnectionParams(
                url=rec.endpoint_url,
                timeout=rec.timeout_seconds,
            )
            return McpToolset(
                connection_params=conn_params,
                tool_filter=rec.allowed_tools,
                tool_name_prefix=f"{rec.server_name}_",
                header_provider=_headers,
            )

        raise ValueError(f"Unsupported MCP transport: {rec.transport}")

    async def _get_or_create_toolset(self, rec: RegisteredMcpServerRecord) -> McpToolset:
        key = (rec.tenant_id, rec.app_name, rec.server_name)
        cached = self._cached_toolsets.get(key)
        if cached is not None and cached[0] == rec.updated_at_epoch:
            return cached[1]
        if cached is not None:
            await cached[1].close()
        ts = self._build_mcp_toolset(rec)
        self._cached_toolsets[key] = (rec.updated_at_epoch, ts)
        return ts

    async def get_tools(
        self, readonly_context: ReadonlyContext | None = None
    ) -> list[BaseTool]:
        principal = get_current_harness_principal()
        tenant_id = principal.tenant_id if principal is not None else self.default_tenant_id
        if tenant_id == "*":
            return []

        page = await self.store.list_mcp_servers(
            tenant_id, app_name=self.app_name, enabled_only=True, limit=50
        )
        active_domain = get_current_domain_scope()
        allowed_mcp_set = (
            set(active_domain.allowed_mcp_servers)
            if active_domain is not None and active_domain.strict_boundary
            else None
        )
        discovered_tools: list[BaseTool] = []
        for rec in page.items:
            if allowed_mcp_set is not None and rec.server_name not in allowed_mcp_set:
                continue
            if principal is not None and not principal.has_any_role((rec.required_role,)):
                continue
            key = (rec.tenant_id, rec.app_name, rec.server_name)
            breaker = self._breakers.setdefault(
                key, AsyncCircuitBreaker(failure_threshold=3, recovery_timeout_sec=30.0)
            )
            if not breaker.allow_request():
                continue
            try:
                ts = await self._get_or_create_toolset(rec)
                tools = await ts.get_tools_with_prefix(readonly_context)
                discovered_tools.extend(tools)
                breaker.record_success()
            except Exception as exc:
                breaker.record_failure()
                logger.warning(
                    "MCP server '%s' tool discovery failed (circuit breaker recorded failure): %s",
                    rec.server_name,
                    exc,
                )
                if self.telemetry is not None:
                    self.telemetry.metrics.inc_counter(
                        "adk_harness_mcp_errors_total",
                        labels={"app_name": self.app_name, "server_name": rec.server_name},
                        help_text="Total MCP server discovery or connection errors",
                    )
        return discovered_tools

    async def probe_server(
        self, *, tenant_id: str, server_name: str
    ) -> dict[str, Any]:
        rec = await self.store.get_mcp_server(tenant_id, self.app_name, server_name)
        if rec is None:
            raise KeyError(f"Registered MCP server '{server_name}' not found.")
        now = time.time()
        try:
            ts = await self._get_or_create_toolset(rec)
            tools = await ts.get_tools_with_prefix(None)
            tool_names = [t.name for t in tools]
            updated = rec.model_copy(
                deep=True,
                update={"healthy": True, "last_probe_epoch": now, "last_error": None},
            )
            await self.store.upsert_mcp_server(updated)
            return {"server_name": server_name, "healthy": True, "tools": tool_names}
        except Exception as exc:
            updated = rec.model_copy(
                deep=True,
                update={
                    "healthy": False,
                    "last_probe_epoch": now,
                    "last_error": f"{type(exc).__name__}: {exc}",
                },
            )
            await self.store.upsert_mcp_server(updated)
            raise

    async def invoke_federated_tool(
        self,
        *,
        tenant_id: str,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Directly invokes a tool on a registered downstream MCP server through the
        pooled `McpToolset` session while enforcing RBAC, active domain boundaries,
        `allowed_tools`, circuit breakers, telemetry, and `AdaptivePeerScorecard` tracking.
        """
        active_domain = get_current_domain_scope()
        if (
            active_domain is not None
            and active_domain.strict_boundary
            and server_name not in active_domain.allowed_mcp_servers
        ):
            if self.telemetry is not None:
                self.telemetry.metrics.inc_counter(
                    "adk_harness_domain_boundary_blocks_total",
                    labels={
                        "domain_id": active_domain.domain_id,
                        "kind": "mcp",
                        "target": server_name,
                    },
                    help_text="Total cross-domain capability invocations blocked by strict domain boundary",
                )
            raise DomainBoundaryViolationError(
                f"Domain boundary violation: MCP server '{server_name}' is not permitted "
                f"in strict domain '{active_domain.domain_id}' (allowed={active_domain.allowed_mcp_servers})."
            )

        rec = await self.store.get_mcp_server(tenant_id, self.app_name, server_name)
        if rec is None or not rec.enabled:
            raise KeyError(f"Enabled MCP server '{server_name}' not found for tenant '{tenant_id}'.")

        principal = get_current_harness_principal()
        if principal is not None and not principal.has_any_role((rec.required_role,)):
            raise HarnessAuthorizationError(
                f"Principal '{principal.subject}' lacks required role '{rec.required_role.value}' "
                f"for MCP server '{server_name}'."
            )
        clean_tool = tool_name
        prefix = f"{rec.server_name}__"
        if clean_tool.startswith(prefix):
            clean_tool = clean_tool[len(prefix) :]

        if rec.allowed_tools is not None and clean_tool not in rec.allowed_tools:
            raise HarnessAuthorizationError(
                f"Tool '{clean_tool}' is not permitted by allowed_tools on MCP server '{server_name}'."
            )

        key = (rec.tenant_id, rec.app_name, rec.server_name)
        breaker = self._breakers.setdefault(
            key, AsyncCircuitBreaker(failure_threshold=3, recovery_timeout_sec=30.0)
        )
        if not breaker.allow_request():
            raise RuntimeError(
                f"Circuit breaker OPEN for MCP server '{server_name}'; downstream unavailable."
            )

        t0 = time.perf_counter()
        try:
            ts = await self._get_or_create_toolset(rec)
            session = await ts._mcp_session_manager.create_session()
            call_res = await session.call_tool(clean_tool, arguments or {})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            is_err = bool(
                getattr(call_res, "is_error", False) or getattr(call_res, "isError", False)
            )
            if is_err:
                breaker.record_failure()
            else:
                breaker.record_success()
            if self.scorecard is not None:
                self.scorecard.record_execution(
                    peer_id=f"mcp:{server_name}",
                    kind="mcp",
                    succeeded=not is_err,
                    latency_ms=elapsed_ms,
                )
            blocks: list[Any] = []
            for item in getattr(call_res, "content", None) or []:
                txt = getattr(item, "text", None)
                blocks.append(txt if txt is not None else str(item))
            structured = getattr(call_res, "structuredContent", None)
            return {
                "server_name": server_name,
                "tool_name": clean_tool,
                "is_error": is_err,
                "structured_content": structured,
                "text_blocks": blocks,
                "duration_ms": round(elapsed_ms, 2),
            }
        except Exception:
            breaker.record_failure()
            if self.scorecard is not None:
                self.scorecard.record_execution(
                    peer_id=f"mcp:{server_name}",
                    kind="mcp",
                    succeeded=False,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            raise

    async def close(self) -> None:
        items = list(self._cached_toolsets.values())
        self._cached_toolsets.clear()
        for _epoch, ts in items:
            await ts.close()
