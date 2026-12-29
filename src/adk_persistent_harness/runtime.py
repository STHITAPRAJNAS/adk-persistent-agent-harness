from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, AsyncGenerator, Sequence
import uuid

from a2a.server.tasks import TaskStore
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.apps.app import App
from google.adk.events.event import Event
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.genai import types
from pydantic import BaseModel, Field
from starlette.applications import Starlette

from .channels import ExternalChannelGateway
from .context_hygiene import ProgressiveSkillRegistry
from .mcp_orchestrator import HarnessMcpOrchestratorServer
from .memory_bridge import CompositeMemoryHarnessBridge
from .models import (
    ChannelSubscriptionRecord,
    DomainGroupRecord,
    HarnessComponentRole,
    HarnessExecutionMode,
    HarnessRole,
    HitlTicketRecord,
    InboundChannelEventRecord,
    ScheduleRecord,
)
from .ollama_llm import resolve_adk_model
from .operations import HarnessOperationsService
from .postgres_store import DurablePostgresA2aTaskStore, DurablePostgresControlStore
from .recovery import TaskRecoverySupervisor
from .registries import DynamicA2aRegistryManager, GovernedMcpToolset
from .remote_client import AdaptivePeerScorecard
from .sandbox import (
    DockerContainerSandboxDriver,
    ExecutionPermissionPolicy,
    LocalJailedSandboxDriver,
    PolicyDecision,
    SandboxDriverPort,
    SandboxPermissionGate,
    SandboxProfile,
    ensure_policy_allows_direct_call,
)
from .scheduler import PersistentSchedulerDaemon
from .security import (
    HarnessPrincipal,
    HarnessSecurityConfig,
    a2a_call_path_context,
    domain_scope_context,
    get_current_a2a_call_path,
    get_current_domain_scope,
    principal_context,
)
from .store import ControlPlaneStorePort, DurableA2aTaskStore, DurableSqliteControlStore
from .subagents import build_persistent_orchestrator_app
from .telemetry import (
    HarnessTelemetry,
    build_otlp_span_exporter_from_env,
    configure_structured_logging,
)


class HarnessDrainingError(RuntimeError):
    """Raised when new execution requests arrive while the container is draining for shutdown."""


class PendingApprovalCall(BaseModel):
    function_call_id: str
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    ticket_id: str | None = None


class HarnessRunResult(BaseModel):
    app_name: str
    tenant_id: str
    user_id: str
    session_id: str
    domain_id: str | None = None
    final_text: str
    status: str = "completed"
    invoked_tools: list[str] = Field(default_factory=list)
    pending_approvals: list[PendingApprovalCall] = Field(default_factory=list)
    event_count: int = 0


class PersistentAgentHarness:
    """
    Enterprise Persistent Agent & Orchestration Runtime built on Google ADK.

    Unifies:
      - Durable Control Plane (`DurableSqliteControlStore` / `ControlPlaneStorePort`)
      - Durable A2A Task Store (`DurableA2aTaskStore`)
      - 3-Tier Ontology-Grounded Composite Memory & CAS Sessions (`CompositeMemoryHarnessBridge`)
      - 6-Subagent Persistent Orchestrator (`App` with `ResumabilityConfig` & `EventsCompactionConfig`)
      - Dynamic A2A Peer Orchestration (`DynamicA2aRegistryManager`) & MCP Servers (`GovernedMcpToolset`)
      - Multi-Replica-Safe Scheduler & Quiet Heartbeats (`PersistentSchedulerDaemon`)
      - Auto-Recovery, Lease Reclamation & DLQ Escalation (`TaskRecoverySupervisor`)
      - Multi-Surface External Watch-Mode Gateway (`ExternalChannelGateway`)
      - OpenTelemetry Tracing + Prometheus Exposition Metrics (`HarnessTelemetry`)
    """

    def __init__(
        self,
        *,
        app_name: str = "persistent_orchestrator",
        model: Any = "gemini-2.5-flash",
        store: ControlPlaneStorePort,
        a2a_task_store: TaskStore,
        memory_bridge: CompositeMemoryHarnessBridge,
        security_config: HarnessSecurityConfig,
        telemetry: HarnessTelemetry | None = None,
        skill_roots: Sequence[str | Path] = (),
        scheduler_poll_seconds: float = 1.0,
        recovery_sweep_seconds: float = 5.0,
        base_retry_delay_sec: float = 1.0,
        compaction_interval: int = 10,
        compaction_overlap: int = 2,
        preserve_recent_tool_results: int = 4,
        max_historical_tool_chars: int = 400,
        extra_tools: list[Any] | None = None,
        extra_plugins: list[BasePlugin] | None = None,
        secret_resolver: Any = None,
        outbound_http_client: Any = None,
        a2a_http_transport: Any = None,
        execution_mode: HarnessExecutionMode = HarnessExecutionMode.HYBRID,
        component_role: HarnessComponentRole = HarnessComponentRole.ALL,
        sandbox_driver: SandboxDriverPort | None = None,
        workspace_root: str | Path | None = None,
        permission_policy: ExecutionPermissionPolicy | None = None,
        bootstrap_domain_bundles: Sequence[str | Path] = (),
    ) -> None:
        security_config.validate_startup()
        self.app_name = app_name
        self.model = resolve_adk_model(model)
        self.execution_mode = execution_mode
        self.component_role = component_role
        self.store = store
        self.a2a_task_store = a2a_task_store
        self.telemetry = telemetry or HarnessTelemetry(service_name=app_name)
        self.security_config = security_config
        self.memory_bridge = memory_bridge
        self._bootstrap_domain_bundles = [Path(p) for p in bootstrap_domain_bundles]
        if self.memory_bridge.telemetry is None:
            self.memory_bridge.telemetry = self.telemetry

        if sandbox_driver is not None:
            self.sandbox_driver: SandboxDriverPort | None = sandbox_driver
        elif workspace_root is not None:
            self.sandbox_driver = LocalJailedSandboxDriver(
                SandboxProfile(workspace_root=Path(workspace_root))
            )
        else:
            self.sandbox_driver = None

        self.peer_scorecard = AdaptivePeerScorecard()
        self.permission_gate = SandboxPermissionGate(
            policy=permission_policy,
            sandbox_driver=self.sandbox_driver,
            telemetry=self.telemetry,
        )
        self.skill_registry = ProgressiveSkillRegistry(skill_roots=skill_roots)
        self.recovery_supervisor = TaskRecoverySupervisor(
            store=self.store,
            telemetry=self.telemetry,
            base_retry_delay_sec=base_retry_delay_sec,
            sweep_interval_seconds=recovery_sweep_seconds,
        )
        self.ops = HarnessOperationsService(
            store=self.store,
            security_config=self.security_config,
            memory_bridge=self.memory_bridge,
            recovery_supervisor=self.recovery_supervisor,
            telemetry=self.telemetry,
            skill_registry=self.skill_registry,
        )
        self.a2a_registry = DynamicA2aRegistryManager(
            store=self.store,
            local_agent_name=self.app_name,
            telemetry=self.telemetry,
            scorecard=self.peer_scorecard,
            env_resolver=secret_resolver,
            http_transport=a2a_http_transport,
        )
        self.mcp_toolset = GovernedMcpToolset(
            store=self.store,
            app_name=self.app_name,
            default_tenant_id=self.security_config.local_dev_tenant_id,
            require_auth=self.security_config.require_auth,
            telemetry=self.telemetry,
            scorecard=self.peer_scorecard,
            env_resolver=secret_resolver,
        )
        self.mcp_orchestrator = HarnessMcpOrchestratorServer(self)
        self.scheduler = PersistentSchedulerDaemon(
            store=self.store,
            dispatch_fn=self._dispatch_scheduled_turn,
            memory_bridge=self.memory_bridge,
            telemetry=self.telemetry,
            poll_interval_seconds=scheduler_poll_seconds,
        )
        self.channel_gateway = ExternalChannelGateway(
            store=self.store,
            agent_dispatch_fn=self._dispatch_channel_turn,
            require_auth=self.security_config.require_auth,
            telemetry=self.telemetry,
            secret_resolver=secret_resolver,
            http_client=outbound_http_client,
        )

        self._compaction_interval = compaction_interval
        self._compaction_overlap = compaction_overlap
        self._preserve_recent_tool_results = preserve_recent_tool_results
        self._max_historical_tool_chars = max_historical_tool_chars
        self._extra_tools = list(extra_tools or [])
        self._extra_plugins = list(extra_plugins or [])

        self._runners: dict[tuple[Any, ...], tuple[App, Runner]] = {}
        self._bootstrapped_tenants: set[str] = set()
        self._started = False
        self._draining = False
        self._inflight_turns = 0
        self._drain_idle_event = asyncio.Event()
        self._drain_idle_event.set()

    @classmethod
    def create_sqlite(
        cls,
        *,
        db_dir: str | Path = ".harness_data",
        app_name: str = "persistent_orchestrator",
        model: Any = "gemini-2.5-flash",
        security_config: HarnessSecurityConfig | None = None,
        memory_bridge: CompositeMemoryHarnessBridge | None = None,
        telemetry: HarnessTelemetry | None = None,
        skill_roots: Sequence[str | Path] = ("skills",),
        **kwargs: Any,
    ) -> "PersistentAgentHarness":
        base_dir = Path(db_dir)
        sec = security_config or HarnessSecurityConfig(require_auth=False)
        tel = telemetry or HarnessTelemetry(service_name=app_name)
        mem = memory_bridge or CompositeMemoryHarnessBridge.create_local(
            default_tenant_id=sec.local_dev_tenant_id,
            telemetry=tel,
        )
        return cls(
            app_name=app_name,
            model=model,
            store=DurableSqliteControlStore(base_dir / "control_plane.sqlite3"),
            a2a_task_store=DurableA2aTaskStore(
                base_dir / "a2a_tasks.sqlite3",
                default_tenant_id=sec.local_dev_tenant_id,
                require_auth=sec.require_auth,
            ),
            memory_bridge=mem,
            security_config=sec,
            telemetry=tel,
            skill_roots=skill_roots,
            **kwargs,
        )

    @classmethod
    def create_postgres(
        cls,
        *,
        postgres_dsn: str,
        app_name: str = "persistent_orchestrator",
        model: Any = "gemini-2.5-flash",
        security_config: HarnessSecurityConfig | None = None,
        memory_bridge: CompositeMemoryHarnessBridge | None = None,
        telemetry: HarnessTelemetry | None = None,
        skill_roots: Sequence[str | Path] = ("skills",),
        min_pool_size: int = 1,
        max_pool_size: int = 10,
        **kwargs: Any,
    ) -> "PersistentAgentHarness":
        """
        Stateless cloud container factory (EKS / ECS Fargate) backed 100% by PostgreSQL
        with `FORCE ROW LEVEL SECURITY` for both control-plane tables and A2A protobuf tasks.
        """
        sec = security_config or HarnessSecurityConfig(require_auth=True)
        tel = telemetry or HarnessTelemetry(service_name=app_name)
        mem = memory_bridge or CompositeMemoryHarnessBridge.create_local(
            default_tenant_id=sec.local_dev_tenant_id,
            telemetry=tel,
        )
        pg_a2a = DurablePostgresA2aTaskStore(
            postgres_dsn,
            default_tenant_id=sec.local_dev_tenant_id,
            min_pool_size=min_pool_size,
            max_pool_size=max(2, max_pool_size // 2),
            apply_ddl_on_init=False,
        )
        pg_a2a.require_auth = sec.require_auth
        return cls(
            app_name=app_name,
            model=model,
            store=DurablePostgresControlStore(
                postgres_dsn,
                min_pool_size=min_pool_size,
                max_pool_size=max_pool_size,
            ),
            a2a_task_store=pg_a2a,
            memory_bridge=mem,
            security_config=sec,
            telemetry=tel,
            skill_roots=skill_roots,
            **kwargs,
        )

    @classmethod
    def from_env(
        cls,
        environ: dict[str, str] | None = None,
        **overrides: Any,
    ) -> "PersistentAgentHarness":
        """
        12-Factor container & local factory reading `HARNESS_*` environment variables
        for seamless portability across developer laptops, Docker Compose, AWS EKS, and AWS ECS.
        """
        env = dict(os.environ if environ is None else environ)
        app_name = str(overrides.pop("app_name", env.get("HARNESS_APP_NAME", "persistent_orchestrator"))).strip()
        model = overrides.pop("model", env.get("HARNESS_MODEL", "gemini-2.5-flash"))
        backend = str(env.get("HARNESS_BACKEND", "")).strip().lower()
        pg_dsn = str(env.get("HARNESS_POSTGRES_DSN", "")).strip()
        if not backend:
            backend = "postgres" if pg_dsn else "sqlite"

        log_fmt = str(env.get("HARNESS_LOG_FORMAT", "text")).strip().lower()
        if log_fmt == "json":
            configure_structured_logging(
                service_name=app_name,
                json_format=True,
                level=str(env.get("HARNESS_LOG_LEVEL", "INFO")),
            )

        otlp_exporter = build_otlp_span_exporter_from_env()
        exporters = [otlp_exporter] if otlp_exporter is not None else None
        telemetry = overrides.pop(
            "telemetry",
            HarnessTelemetry(service_name=app_name, extra_span_exporters=exporters),
        )

        raw_req_auth = str(env.get("HARNESS_REQUIRE_AUTH", "true")).strip().lower()
        require_auth = raw_req_auth not in ("0", "false", "no", "off")
        raw_allow_stdio = str(env.get("HARNESS_ALLOW_STDIO_MCP", "true")).strip().lower()
        allow_stdio = raw_allow_stdio not in ("0", "false", "no", "off")
        sec = overrides.pop(
            "security_config",
            HarnessSecurityConfig(
                require_auth=require_auth,
                jwt_secret=env.get("HARNESS_JWT_SECRET"),
                local_dev_tenant_id=env.get("HARNESS_DEFAULT_TENANT_ID", "local"),
                allow_stdio_mcp_registration=allow_stdio,
            ),
        )

        mem_bridge = overrides.pop("memory_bridge", None)
        if mem_bridge is None:
            mem_url = str(env.get("COMPOSITE_MEMORY_REMOTE_URL", "")).strip()
            if mem_url:
                from agentic_composite_memory import RemoteCompositeMemoryService

                mem_bridge = CompositeMemoryHarnessBridge(
                    RemoteCompositeMemoryService(
                        base_url=mem_url,
                        api_key=env.get("COMPOSITE_MEMORY_API_KEY"),
                    ),
                    telemetry=telemetry,
                )

        exec_mode = HarnessExecutionMode(
            str(env.get("HARNESS_EXECUTION_MODE", "hybrid")).strip().lower()
        )
        comp_role = HarnessComponentRole(
            str(env.get("HARNESS_COMPONENT_ROLE", "all")).strip().lower()
        )

        raw_skills = str(env.get("HARNESS_SKILLS_DIRS", "skills")).strip()
        skill_roots = [s.strip() for s in raw_skills.split(os.pathsep) if s.strip()]

        raw_bundles = str(env.get("HARNESS_DOMAIN_BUNDLES", "")).strip()
        bundle_paths = [
            b.strip()
            for b in raw_bundles.replace(",", os.pathsep).split(os.pathsep)
            if b.strip()
        ]

        policy_name = str(env.get("HARNESS_PERMISSION_POLICY", "strict_enterprise")).strip().lower()
        policy = overrides.pop(
            "permission_policy",
            (
                ExecutionPermissionPolicy.autonomous_local_dev()
                if policy_name in ("autonomous", "autonomous_local_dev", "dev")
                else ExecutionPermissionPolicy.strict_enterprise()
            ),
        )

        sb_kind = str(env.get("HARNESS_SANDBOX_DRIVER", "local_jailed")).strip().lower()
        ws_root_str = str(env.get("HARNESS_WORKSPACE_ROOT", ".")).strip()
        sandbox_driver = overrides.pop("sandbox_driver", None)
        if sandbox_driver is None:
            if sb_kind in ("none", "disabled", "off"):
                sandbox_driver = None
                ws_root_arg: str | Path | None = None
            elif sb_kind == "docker":
                sandbox_driver = DockerContainerSandboxDriver(
                    SandboxProfile(workspace_root=Path(ws_root_str)),
                    image=str(env.get("HARNESS_DOCKER_SANDBOX_IMAGE", "python:3.11-slim")),
                )
                ws_root_arg = None
            else:
                ws_root_arg = ws_root_str
        else:
            ws_root_arg = None

        common_kwargs: dict[str, Any] = {
            "app_name": app_name,
            "model": model,
            "security_config": sec,
            "memory_bridge": mem_bridge,
            "telemetry": telemetry,
            "skill_roots": skill_roots,
            "execution_mode": exec_mode,
            "component_role": comp_role,
            "sandbox_driver": sandbox_driver,
            "workspace_root": ws_root_arg,
            "permission_policy": policy,
            "bootstrap_domain_bundles": bundle_paths,
            **overrides,
        }
        if backend == "postgres":
            if not pg_dsn:
                raise ValueError(
                    "HARNESS_BACKEND=postgres requires HARNESS_POSTGRES_DSN to be configured."
                )
            return cls.create_postgres(postgres_dsn=pg_dsn, **common_kwargs)
        data_dir = str(env.get("HARNESS_DATA_DIR", ".harness_data")).strip()
        return cls.create_sqlite(db_dir=data_dir, **common_kwargs)

    async def start(self, *, start_daemons: bool = True) -> None:
        if self._started:
            return
        self._draining = False
        await self.store.initialize()
        if hasattr(self.a2a_task_store, "initialize"):
            await getattr(self.a2a_task_store, "initialize")()
        await self.memory_bridge.start()

        if self._bootstrap_domain_bundles:
            boot_principal = HarnessPrincipal(
                subject="bootstrap-init",
                tenant_id=self.security_config.local_dev_tenant_id,
                roles=frozenset({HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER}),
            )
            with principal_context(boot_principal):
                for bundle_path in self._bootstrap_domain_bundles:
                    raw_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
                    await self.ops.apply_domain_bundle(
                        app_name=self.app_name,
                        bundle=raw_bundle,
                    )

        should_run_daemons = start_daemons and self.component_role in (
            HarnessComponentRole.ALL,
            HarnessComponentRole.WORKER,
        )
        if should_run_daemons:
            await self.scheduler.start()
            await self.recovery_supervisor.start()
        self._started = True

    async def begin_drain(self, *, timeout_seconds: float = 25.0) -> dict[str, Any]:
        """
        Initiates graceful container shutdown drain (EKS `preStop` / ECS `SIGTERM`):
          1. Flips `_draining = True` so `/readyz` immediately returns `503` to ALB/kube-proxy
             and new turns fail fast with `HarnessDrainingError` (`503`).
          2. Stops background scheduler & recovery pollers so no new background ticks start.
          3. Waits up to `timeout_seconds` for all in-flight ADK turns to finish cleanly.
        """
        self._draining = True
        self.telemetry.metrics.set_gauge(
            "adk_harness_draining",
            1.0,
            labels={"app_name": self.app_name},
            help_text="1 when container is draining for graceful shutdown, else 0",
        )
        await self.scheduler.stop()
        await self.recovery_supervisor.stop()
        drained_cleanly = True
        if self._inflight_turns > 0:
            try:
                await asyncio.wait_for(
                    self._drain_idle_event.wait(),
                    timeout=max(0.1, float(timeout_seconds)),
                )
            except asyncio.TimeoutError:
                drained_cleanly = False
        return {
            "draining": True,
            "drained_cleanly": drained_cleanly,
            "remaining_inflight_turns": self._inflight_turns,
        }

    async def readiness_check(self) -> tuple[bool, dict[str, Any]]:
        db_ok = False
        db_error: str | None = None
        if self._started:
            try:
                db_ok = await self.store.ping()
            except Exception as exc:
                db_ok = False
                db_error = f"{type(exc).__name__}: {exc}"
        is_ready = bool(self._started and (not self._draining) and db_ok)
        details: dict[str, Any] = {
            "status": "ready" if is_ready else ("draining" if self._draining else "not_ready"),
            "app_name": self.app_name,
            "execution_mode": self.execution_mode.value,
            "component_role": self.component_role.value,
            "draining": self._draining,
            "inflight_turns": self._inflight_turns,
            "store_healthy": db_ok,
            "store_error": db_error,
            "skills_loaded": len(self.skill_registry.list_skills()),
            "sandbox_driver": (
                self.sandbox_driver.driver_name if self.sandbox_driver else None
            ),
        }
        return is_ready, details

    async def stop(self, *, drain_timeout_seconds: float = 15.0) -> None:
        teardown_steps = []
        if self._started and not self._draining:
            teardown_steps.append(
                lambda: self.begin_drain(timeout_seconds=drain_timeout_seconds)
            )
        else:
            teardown_steps.append(self.scheduler.stop)
            teardown_steps.append(self.recovery_supervisor.stop)

        runners_to_close = [runner for _app, runner in list(self._runners.values())]
        self._runners.clear()
        for r in runners_to_close:
            teardown_steps.append(r.close)

        teardown_steps.extend(
            [
                self.mcp_toolset.close,
                self.a2a_registry.close,
                self.memory_bridge.close,
            ]
        )
        if hasattr(self.a2a_task_store, "close"):
            teardown_steps.append(getattr(self.a2a_task_store, "close"))
        teardown_steps.append(self.store.close)

        first_err: Exception | None = None
        for step in teardown_steps:
            try:
                await step()
            except Exception as exc:
                if first_err is None:
                    first_err = exc
        self._started = False
        self._draining = False
        if first_err is not None:
            raise first_err

    async def resolve_domain_scope(
        self, *, tenant_id: str, domain_id: str
    ) -> DomainGroupRecord:
        clean_id = domain_id.strip()
        rec = await self.store.get_domain_group(tenant_id, self.app_name, clean_id)
        if rec is None:
            raise KeyError(
                f"Registered domain group '{clean_id}' not found for tenant '{tenant_id}'."
            )
        if not rec.enabled:
            raise ValueError(f"Domain group '{clean_id}' is currently disabled.")
        return rec

    async def _get_or_build_runner(
        self,
        tenant_id: str,
        *,
        domain_group: DomainGroupRecord | None = None,
    ) -> tuple[App, Runner]:
        if tenant_id not in self._bootstrapped_tenants and tenant_id != "*":
            await self.memory_bridge.bootstrap_app_ontology(
                tenant_id=tenant_id, app_name=self.app_name
            )
            self._bootstrapped_tenants.add(tenant_id)

        a2a_page = await self.store.list_a2a_agents(
            tenant_id, app_name=self.app_name, enabled_only=True, limit=100
        )
        topology_sig = tuple((r.agent_name, r.updated_at_epoch) for r in a2a_page.items)
        dom_key = (
            (domain_group.domain_id, domain_group.revision)
            if domain_group is not None
            else ("__generic__", 0)
        )
        cache_key = (tenant_id, dom_key, topology_sig)
        cached = self._runners.get(cache_key)
        if cached is not None:
            return cached

        stale_keys = [
            k for k in self._runners if k[0] == tenant_id and k[1][0] == dom_key[0]
        ]
        for sk in stale_keys:
            _old_app, old_runner = self._runners.pop(sk)
            await old_runner.close()

        from .registries import NonClosingToolsetView

        remote_agents = await self.a2a_registry.build_subagents(
            tenant_id=tenant_id,
            app_name=self.app_name,
            domain_group=domain_group,
        )
        app = build_persistent_orchestrator_app(
            app_name=self.app_name,
            model=self.model,
            ops=self.ops,
            memory_bridge=self.memory_bridge,
            mcp_toolset=NonClosingToolsetView(self.mcp_toolset),
            permission_gate=self.permission_gate,
            sandbox_driver=self.sandbox_driver,
            verify_command_fn=self.verify_task_with_sandbox_command if self.sandbox_driver is not None else None,
            peer_scorecard=self.peer_scorecard,
            remote_a2a_subagents=list(remote_agents),
            compaction_interval=self._compaction_interval,
            compaction_overlap=self._compaction_overlap,
            preserve_recent_tool_results=self._preserve_recent_tool_results,
            max_historical_tool_chars=self._max_historical_tool_chars,
            extra_tools=self._extra_tools,
            extra_plugins=self._extra_plugins,
        )
        runner = Runner(
            app=app,
            session_service=self.memory_bridge.session_service,
            memory_service=self.memory_bridge.memory_service,
            auto_create_session=True,
        )
        self._runners[cache_key] = (app, runner)
        return app, runner

    async def stream_turn(
        self,
        *,
        user_message: str | types.Content,
        session_id: str | None = None,
        user_id: str | None = None,
        domain_id: str | None = None,
        call_path: Sequence[str] | None = None,
    ) -> AsyncGenerator[tuple[Event, str, str, str], None]:
        if self._draining:
            raise HarnessDrainingError(
                f"Harness '{self.app_name}' is draining for graceful shutdown; retry against another replica."
            )
        self._inflight_turns += 1
        self._drain_idle_event.clear()
        self.telemetry.metrics.set_gauge(
            "adk_harness_inflight_turns",
            float(self._inflight_turns),
            labels={"app_name": self.app_name},
            help_text="Number of currently executing ADK agent turns",
        )
        try:
            principal, eff_tenant = self.ops.require_principal(
                (
                    HarnessRole.TENANT_OPERATOR,
                    HarnessRole.AGENT_CALLER,
                    HarnessRole.HUMAN_APPROVER,
                    HarnessRole.WEBHOOK_INGEST,
                ),
                app_name=self.app_name,
            )
            if eff_tenant == "*":
                raise ValueError("Agent execution requires a specific tenant scope, not '*'.")

            active_domain: DomainGroupRecord | None = None
            if domain_id:
                active_domain = await self.resolve_domain_scope(
                    tenant_id=eff_tenant, domain_id=domain_id
                )
            else:
                active_domain = get_current_domain_scope()

            eff_user = (user_id or principal.subject).strip()
            eff_session = (session_id or f"sess_{uuid.uuid4().hex[:12]}").strip()
            content = (
                types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
                if isinstance(user_message, str)
                else user_message
            )

            existing = await self.memory_bridge.session_service.get_session(
                app_name=self.app_name, user_id=eff_user, session_id=eff_session
            )
            if existing is None:
                await self.memory_bridge.session_service.create_session(
                    app_name=self.app_name, user_id=eff_user, session_id=eff_session
                )

            _app, runner = await self._get_or_build_runner(
                eff_tenant, domain_group=active_domain
            )
            inherited_path = tuple(call_path) if call_path is not None else get_current_a2a_call_path()
            active_path = (
                inherited_path
                if self.app_name in inherited_path
                else (*inherited_path, self.app_name)
            )

            with domain_scope_context(active_domain):
                with a2a_call_path_context(active_path):
                    async for event in runner.run_async(
                        user_id=eff_user,
                        session_id=eff_session,
                        new_message=content,
                    ):
                        yield event, eff_tenant, eff_user, eff_session
        finally:
            self._inflight_turns = max(0, self._inflight_turns - 1)
            self.telemetry.metrics.set_gauge(
                "adk_harness_inflight_turns",
                float(self._inflight_turns),
                labels={"app_name": self.app_name},
                help_text="Number of currently executing ADK agent turns",
            )
            if self._inflight_turns == 0:
                self._drain_idle_event.set()

    async def run_turn(
        self,
        *,
        user_message: str | types.Content,
        session_id: str | None = None,
        user_id: str | None = None,
        domain_id: str | None = None,
        call_path: Sequence[str] | None = None,
    ) -> HarnessRunResult:
        if not self._started:
            await self.start(start_daemons=False)

        text_chunks: list[str] = []
        invoked_tools: list[str] = []
        fc_by_id: dict[str, types.FunctionCall] = {}
        fr_by_id: dict[str, dict[str, Any]] = {}
        long_running_ids: set[str] = set()
        resolved_ids: set[str] = set()
        eff_tenant = self.security_config.local_dev_tenant_id
        eff_user = self.security_config.local_dev_subject
        eff_session = session_id or ""
        event_count = 0

        async for event, t_id, u_id, s_id in self.stream_turn(
            user_message=user_message,
            session_id=session_id,
            user_id=user_id,
            domain_id=domain_id,
            call_path=call_path,
        ):
            eff_tenant, eff_user, eff_session = t_id, u_id, s_id
            event_count += 1
            for lr_id in getattr(event, "long_running_tool_ids", None) or []:
                long_running_ids.add(str(lr_id))

            ev_content = getattr(event, "content", None)
            for part in getattr(ev_content, "parts", None) or []:
                if getattr(part, "text", None):
                    text_chunks.append(str(part.text))
                if part.function_call is not None:
                    fc = part.function_call
                    invoked_tools.append(str(fc.name))
                    if fc.id:
                        fc_by_id[str(fc.id)] = fc
                if part.function_response is not None:
                    fr = part.function_response
                    resp_dict = fr.response if isinstance(fr.response, dict) else {"result": fr.response}
                    if fr.id:
                        fr_by_id[str(fr.id)] = resp_dict
                        if resp_dict.get("status") != "pending_human_approval":
                            resolved_ids.add(str(fr.id))

        pending_calls: list[PendingApprovalCall] = []
        for lr_id in sorted(long_running_ids - resolved_ids):
            fc = fc_by_id.get(lr_id)
            fr_payload = fr_by_id.get(lr_id, {})
            pending_calls.append(
                PendingApprovalCall(
                    function_call_id=lr_id,
                    tool_name=str(fc.name) if fc is not None else "long_running_tool",
                    args=dict(fc.args or {}) if fc is not None else {},
                    ticket_id=(
                        str(fr_payload["ticket_id"])
                        if fr_payload.get("ticket_id")
                        else None
                    ),
                )
            )

        final_text = "\n".join(c.strip() for c in text_chunks if c.strip()).strip()
        status = "input_required" if pending_calls else "completed"
        eff_dom = domain_id or (
            get_current_domain_scope().domain_id if get_current_domain_scope() else None
        )
        return HarnessRunResult(
            app_name=self.app_name,
            tenant_id=eff_tenant,
            user_id=eff_user,
            session_id=eff_session,
            domain_id=eff_dom,
            final_text=final_text,
            status=status,
            invoked_tools=invoked_tools,
            pending_approvals=pending_calls,
            event_count=event_count,
        )

    async def decide_and_resume_hitl(
        self,
        *,
        ticket_id: str,
        approved: bool,
        note: str = "",
        resume_session: bool = True,
    ) -> tuple[HitlTicketRecord, HarnessRunResult | None]:
        """
        Records a verified human decision on a HITL approval ticket and, if the ticket
        corresponds to a paused ADK `LongRunningFunctionTool` session, immediately delivers
        the matching `FunctionResponse` part to resume the paused invocation.
        """
        ticket = await self.ops.decide_hitl_ticket(
            ticket_id=ticket_id, approved=approved, note=note
        )
        if approved:
            self.permission_gate.register_approved_grant_from_ticket(ticket)
        if not resume_session or ticket.tool_name in (
            "recover_dead_letter_task",
            "policy_gated_action",
        ):
            return ticket, None

        resume_msg = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=ticket.function_call_id,
                        name=ticket.tool_name,
                        response={
                            "status": ticket.status.value.lower(),
                            "ticket_id": ticket.ticket_id,
                            "approved": approved,
                            "decided_by": ticket.decided_by,
                            "note": ticket.decision_note or "",
                        },
                    )
                )
            ],
        )
        res = await self.run_turn(
            user_message=resume_msg,
            session_id=ticket.session_id,
            user_id=ticket.user_id,
            domain_id=ticket.domain_id,
        )
        return ticket, res

    def require_sandbox_driver(self) -> SandboxDriverPort:
        if self.sandbox_driver is None:
            raise RuntimeError(
                f"PersistentAgentHarness '{self.app_name}' has no configured sandbox_driver or workspace_root."
            )
        return self.sandbox_driver

    async def verify_task_with_sandbox_command(
        self,
        *,
        task_id: str,
        command_argv: list[str],
        cwd_rel: str = ".",
        expected_exit_code: int = 0,
        session_id: str = "sandbox_verifier",
    ) -> dict[str, Any]:
        """
        Objective executable task verification (Anthropic independent verification rule):
        executes an allowlisted check/test command inside the jailed sandbox and updates
        the task's `VerificationVerdict` strictly from real exit code & output.
        """
        principal, eff_tenant = self.ops.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            app_name=self.app_name,
        )
        driver = self.require_sandbox_driver()
        ev = ensure_policy_allows_direct_call(
            gate=self.permission_gate,
            principal=principal,
            tenant_id=eff_tenant,
            session_id=session_id,
            tool_name="verify_task_with_sandbox_command",
            tool_args={"task_id": task_id, "command_argv": list(command_argv), "cwd_rel": cwd_rel},
        )
        if ev.decision == PolicyDecision.REQUIRE_HITL:
            raise PermissionError(
                f"Verification command '{' '.join(command_argv)}' is mutating and requires prior HITL approval."
            )

        task = await self.ops.get_task(task_id)
        cmd_res = await driver.exec_command(command_argv, cwd_rel=cwd_rel)
        passed = (not cmd_res.timed_out) and (cmd_res.exit_code == expected_exit_code)
        self.peer_scorecard.record_verification(
            peer_id=task.assigned_agent or "worker_subagent",
            kind="subagent",
            passed=passed,
        )
        criteria_keys = list(task.acceptance_criteria) or ["command_exit_code_zero"]
        criteria_results = {crit: passed for crit in criteria_keys}
        feedback = ""
        if not passed:
            feedback = (
                f"Command {cmd_res.argv} exited with {cmd_res.exit_code} "
                f"(expected {expected_exit_code}, timed_out={cmd_res.timed_out}). "
                f"stderr={cmd_res.stderr[:300]} stdout={cmd_res.stdout[:300]}"
            )
        verified_task = await self.ops.verify_task_completion(
            task_id=task_id,
            evaluator_id="sandbox_command_verifier",
            criteria_results=criteria_results,
            remediation_feedback=feedback,
        )
        return {
            "task": verified_task.model_dump(mode="json"),
            "command_result": cmd_res.model_dump(mode="json"),
            "passed": passed,
        }

    async def build_a2a_asgi_app(
        self,
        *,
        tenant_id: str | None = None,
        host: str = "127.0.0.1",
        port: int = 8000,
        protocol: str = "http",
        rpc_path: str = "",
    ) -> Starlette:
        if not self._started:
            await self.start(start_daemons=False)
        eff_tenant = tenant_id or self.security_config.local_dev_tenant_id
        app, runner = await self._get_or_build_runner(eff_tenant)
        return to_a2a(
            agent=app.root_agent,
            host=host,
            port=port,
            protocol=protocol,
            rpc_path=rpc_path,
            task_store=self.a2a_task_store,
            runner=runner,
        )

    async def _dispatch_scheduled_turn(self, schedule: ScheduleRecord) -> str:
        res = await self.run_turn(
            user_message=schedule.prompt_payload,
            session_id=f"sched_{schedule.schedule_id}",
            user_id=schedule.user_id,
            domain_id=schedule.domain_id,
        )
        return res.final_text

    async def _dispatch_channel_turn(
        self,
        channel: ChannelSubscriptionRecord,
        inbound: InboundChannelEventRecord,
        effective_prompt: str,
    ) -> str:
        thread_key = inbound.thread_ref or inbound.event_id
        res = await self.run_turn(
            user_message=effective_prompt,
            session_id=f"chan_{channel.channel_id}_{thread_key}",
            user_id=inbound.sender_id,
        )
        return res.final_text
