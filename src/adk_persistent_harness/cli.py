from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

import uvicorn

from .mcp_orchestrator import generate_ide_mcp_config
from .memory_bridge import CompositeMemoryHarnessBridge
from .models import HarnessComponentRole, HarnessExecutionMode, HarnessRole, TriggerKind
from .postgres_store import DurablePostgresA2aTaskStore, DurablePostgresControlStore
from .runtime import PersistentAgentHarness
from .sandbox import (
    DockerContainerSandboxDriver,
    ExecutionPermissionPolicy,
    SandboxProfile,
)
from .security import (
    HarnessPrincipal,
    HarnessSecurityConfig,
    mint_harness_jwt,
    principal_context,
    verify_harness_jwt,
)
from .server import create_harness_fastapi_app
from .store import DurableA2aTaskStore, DurableSqliteControlStore
from .telemetry import (
    HarnessTelemetry,
    build_otlp_span_exporter_from_env,
    configure_structured_logging,
)


def _add_runtime_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--app-name", default=os.environ.get("HARNESS_APP_NAME", "persistent_orchestrator"))
    p.add_argument("--model", default=os.environ.get("HARNESS_MODEL", "gemini-2.5-flash"))
    p.add_argument(
        "--backend",
        choices=("auto", "sqlite", "postgres"),
        default=os.environ.get("HARNESS_BACKEND", "auto"),
        help="Durability backend: 'sqlite' (local WAL) or 'postgres' (stateless multi-pod EKS/ECS RLS)",
    )
    p.add_argument(
        "--postgres-dsn",
        default=os.environ.get("HARNESS_POSTGRES_DSN"),
        help="PostgreSQL connection DSN (or set HARNESS_POSTGRES_DSN)",
    )
    p.add_argument(
        "--data-dir",
        default=os.environ.get("HARNESS_DATA_DIR", ".harness_data"),
        help="Relative SQLite WAL directory when using sqlite backend",
    )
    p.add_argument(
        "--skills-dir",
        default=os.environ.get("HARNESS_SKILLS_DIRS", "skills"),
        help="Relative SKILL.md directory",
    )
    p.add_argument(
        "--workspace-root",
        default=os.environ.get("HARNESS_WORKSPACE_ROOT", "."),
        help="Relative workspace root jailed behind SandboxDriver",
    )
    p.add_argument(
        "--sandbox-driver",
        choices=("local_jailed", "docker", "none"),
        default=os.environ.get("HARNESS_SANDBOX_DRIVER", "local_jailed"),
        help="Sandbox isolation driver ('local_jailed', 'docker', or 'none' for pure remote orchestrator pods)",
    )
    p.add_argument(
        "--component-role",
        choices=("all", "api", "worker"),
        default=os.environ.get("HARNESS_COMPONENT_ROLE", "all"),
        help="Pod role: 'all' (local/single-container), 'api' (stateless HTTP/MCP/A2A replicas), or 'worker' (scheduler/recovery)",
    )
    p.add_argument(
        "--domain-bundle",
        action="append",
        default=[],
        help="Relative path to a declarative DomainBundleManifest JSON file to bootstrap on startup (repeatable)",
    )
    p.add_argument(
        "--strict-policy",
        action="store_true",
        help="Require HITL SHA-256 grants for all filesystem writes/edits and mutating commands",
    )
    p.add_argument(
        "--json-logs",
        action="store_true",
        default=os.environ.get("HARNESS_LOG_FORMAT", "").lower() == "json",
        help="Emit structured JSON logs correlated with OpenTelemetry trace_id/span_id (recommended for EKS/ECS)",
    )
    p.add_argument(
        "--allow-unauthenticated-dev",
        action="store_true",
        help="Disable JWT requirement for local single-user development only",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adk-harness",
        description="Enterprise Persistent Agent & Central MCP/A2A Orchestration Harness for Google ADK",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser(
        "serve",
        help="Start the FastAPI control-plane, Central MCP (/mcp/), and A2A (/a2a) runtime server",
    )
    serve.add_argument("--host", default=os.environ.get("HARNESS_HOST", "127.0.0.1"), help="Bind host (use 0.0.0.0 in EKS/ECS containers)")
    serve.add_argument(
        "--public-host",
        default=os.environ.get("HARNESS_PUBLIC_HOST"),
        help="Advertised DNS hostname/IP placed in A2A /.well-known/agent-card.json (defaults to --host)",
    )
    serve.add_argument("--port", type=int, default=int(os.environ.get("HARNESS_PORT", "8000")), help="Bind port (default: 8000)")
    _add_runtime_args(serve)

    mcp_stdio = sub.add_parser(
        "mcp-stdio",
        help="Run the Persistent Harness as a local stdio Central MCP Orchestrator Server for Claude Code / Antigravity",
    )
    _add_runtime_args(mcp_stdio)

    exec_cmd = sub.add_parser(
        "exec",
        help="Run a generic or domain-scoped task directly from the CLI through the Persistent Agent Harness",
    )
    exec_cmd.add_argument("prompt", help="Task or objective instruction to execute")
    exec_cmd.add_argument("--domain", default=None, help="Optional registered domain_id boundary to enforce")
    exec_cmd.add_argument("--session-id", default=None, help="Optional persistent session ID to resume")
    _add_runtime_args(exec_cmd)

    bundle_cmd = sub.add_parser(
        "apply-bundle",
        help="Idempotently apply a declarative DomainBundleManifest JSON file to the control-plane store",
    )
    bundle_cmd.add_argument("bundle_path", help="Relative path to DomainBundleManifest JSON file")
    bundle_cmd.add_argument("--tenant-id", default=os.environ.get("HARNESS_DEFAULT_TENANT_ID", "local"))
    _add_runtime_args(bundle_cmd)

    sched_cmd = sub.add_parser(
        "schedule",
        help="Human & operator CLI for creating, listing, updating, deleting, or auto-reconciling schedules",
    )
    sched_cmd.add_argument(
        "action",
        choices=("create", "list", "pause", "resume", "delete", "reconcile"),
    )
    sched_cmd.add_argument("--schedule-id", default=None)
    sched_cmd.add_argument("--name", default=None)
    sched_cmd.add_argument("--kind", default="CRON", help="CRON | INTERVAL | ONE_SHOT | HEARTBEAT | AUTO_DREAM")
    sched_cmd.add_argument("--cron", default=None, help="5-field UTC cron expression (e.g. '0 8 * * 1-5')")
    sched_cmd.add_argument("--interval", type=float, default=None, help="Interval in seconds")
    sched_cmd.add_argument("--prompt", default="__heartbeat__")
    sched_cmd.add_argument("--goal-id", default=None)
    sched_cmd.add_argument("--domain", default=None)
    sched_cmd.add_argument("--lock-human", action="store_true", help="Prevent autonomous agents from pausing or deleting this schedule")
    sched_cmd.add_argument("--adaptive", action="store_true", help="Enable adaptive quiet-fire interval backoff")
    sched_cmd.add_argument("--tenant-id", default=os.environ.get("HARNESS_DEFAULT_TENANT_ID", "local"))
    _add_runtime_args(sched_cmd)

    mcp_cfg = sub.add_parser(
        "mcp-config",
        help="Generate portable MCP configuration JSON for Claude Code (.mcp.json) or Antigravity",
    )
    mcp_cfg.add_argument(
        "--target",
        choices=("claude-code", "antigravity"),
        default="claude-code",
    )
    mcp_cfg.add_argument(
        "--mode",
        choices=("stdio", "http"),
        default="stdio",
        help="'stdio' for local child-process harness or 'http' for remote EKS/ECS /mcp/ endpoint",
    )
    mcp_cfg.add_argument("--server-key", default="adk-persistent-harness")
    mcp_cfg.add_argument("--remote-url", default="https://harness.example.internal/mcp/")

    mint = sub.add_parser("mint-token", help="Mint an HS256 JWT for a harness tenant principal")
    mint.add_argument("--subject", required=True, help="Principal subject ID")
    mint.add_argument("--tenant-id", required=True, help="Tenant scope ID")
    mint.add_argument(
        "--roles",
        default="tenant_operator,agent_caller,human_approver",
        help="Comma-separated HarnessRole values",
    )
    mint.add_argument("--ttl-seconds", type=int, default=3600)

    doc = sub.add_parser(
        "doctor", help="Verify ADK, Composite Memory, SQLite WAL, Sandbox, and skills readiness"
    )
    doc.add_argument("--skills-dir", default="skills")

    lab = sub.add_parser(
        "run-lab",
        help="Execute the 7-phase FinTech Payment-Risk & CVE Hotfix Multi-MCP/A2A E2E Proving Ground locally",
    )
    lab.add_argument(
        "--lab-dir",
        default=".harness_lab_run",
        help="Relative directory to seed the proving-ground workspace & SQLite databases",
    )
    lab.add_argument(
        "--ephemeral",
        action="store_true",
        help="Run the proving ground inside a temporary directory and clean up automatically",
    )
    lab.add_argument(
        "--live-model",
        default=None,
        help="Optional live model (e.g. 'ollama/qwen3:8b' or 'gemini-2.5-flash'); omit for deterministic offline lab LLM",
    )
    lab.add_argument("--skills-dir", default="skills")
    return parser


def _build_harness_from_args(
    args: argparse.Namespace, *, mode: HarnessExecutionMode
) -> PersistentAgentHarness:
    if getattr(args, "json_logs", False):
        configure_structured_logging(service_name=args.app_name, json_format=True)

    otlp_exp = build_otlp_span_exporter_from_env()
    tel = HarnessTelemetry(
        service_name=args.app_name,
        extra_span_exporters=[otlp_exp] if otlp_exp is not None else None,
    )

    require_auth = not bool(args.allow_unauthenticated_dev)
    jwt_secret = os.environ.get("HARNESS_JWT_SECRET")
    default_tenant = os.environ.get("HARNESS_DEFAULT_TENANT_ID", "local")
    sec = HarnessSecurityConfig(
        require_auth=require_auth,
        jwt_secret=jwt_secret,
        local_dev_tenant_id=default_tenant,
    )
    mem_url = os.environ.get("COMPOSITE_MEMORY_REMOTE_URL")
    if mem_url:
        from agentic_composite_memory import RemoteCompositeMemoryService

        mem_bridge: CompositeMemoryHarnessBridge | None = CompositeMemoryHarnessBridge(
            RemoteCompositeMemoryService(
                base_url=mem_url,
                api_key=os.environ.get("COMPOSITE_MEMORY_API_KEY"),
            ),
            telemetry=tel,
        )
    else:
        mem_bridge = None

    policy = (
        ExecutionPermissionPolicy.strict_enterprise()
        if args.strict_policy
        else ExecutionPermissionPolicy.autonomous_local_dev()
    )
    sb_driver = getattr(args, "sandbox_driver", "local_jailed")
    sandbox_obj = None
    ws_root: str | None = args.workspace_root
    if sb_driver == "none":
        ws_root = None
    elif sb_driver == "docker":
        sandbox_obj = DockerContainerSandboxDriver(
            SandboxProfile(workspace_root=Path(args.workspace_root)),
            image=os.environ.get("HARNESS_DOCKER_SANDBOX_IMAGE", "python:3.11-slim"),
        )
        ws_root = None

    comp_role = HarnessComponentRole(getattr(args, "component_role", "all"))
    env_bundles = [
        b.strip()
        for b in os.environ.get("HARNESS_DOMAIN_BUNDLES", "").replace(",", os.pathsep).split(os.pathsep)
        if b.strip()
    ]
    bundle_paths = [*env_bundles, *list(getattr(args, "domain_bundle", []) or [])]

    backend = getattr(args, "backend", "auto")
    pg_dsn = getattr(args, "postgres_dsn", None)
    if backend == "auto":
        backend = "postgres" if pg_dsn else "sqlite"

    common_kwargs: dict[str, Any] = {
        "app_name": args.app_name,
        "model": args.model,
        "security_config": sec,
        "memory_bridge": mem_bridge,
        "telemetry": tel,
        "skill_roots": [args.skills_dir],
        "execution_mode": mode,
        "component_role": comp_role,
        "sandbox_driver": sandbox_obj,
        "workspace_root": ws_root,
        "permission_policy": policy,
        "bootstrap_domain_bundles": bundle_paths,
    }
    if backend == "postgres":
        if not pg_dsn:
            raise ValueError("--backend postgres requires --postgres-dsn or HARNESS_POSTGRES_DSN.")
        return PersistentAgentHarness.create_postgres(postgres_dsn=pg_dsn, **common_kwargs)

    return PersistentAgentHarness.create_sqlite(db_dir=args.data_dir, **common_kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "mint-token":
        secret = os.environ.get("HARNESS_JWT_SECRET", "")
        if len(secret) < 16:
            print(
                "Error: HARNESS_JWT_SECRET environment variable must be set (>= 16 chars).",
                file=sys.stderr,
            )
            return 2
        roles = [HarnessRole(r.strip()) for r in args.roles.split(",") if r.strip()]
        token = mint_harness_jwt(
            secret=secret,
            subject=args.subject,
            tenant_id=args.tenant_id,
            roles=roles,
            ttl_seconds=args.ttl_seconds,
        )
        print(token)
        return 0

    if args.command == "doctor":
        import agentic_composite_memory
        import google.adk

        from .context_hygiene import ProgressiveSkillRegistry
        from .mcp_orchestrator import HarnessMcpOrchestratorServer
        from .sandbox import LocalJailedSandboxDriver

        reg = ProgressiveSkillRegistry(skill_roots=[args.skills_dir])
        report = {
            "version": "0.4.0",
            "google_adk_version": getattr(google.adk, "__version__", "installed"),
            "composite_memory_loaded": bool(agentic_composite_memory.CompositeMemoryService),
            "sqlite_store_class": DurableSqliteControlStore.__name__,
            "postgres_store_class": DurablePostgresControlStore.__name__,
            "sqlite_a2a_task_store_class": DurableA2aTaskStore.__name__,
            "postgres_a2a_task_store_class": DurablePostgresA2aTaskStore.__name__,
            "central_mcp_orchestrator_class": HarnessMcpOrchestratorServer.__name__,
            "sandbox_driver_class": LocalJailedSandboxDriver.__name__,
            "discovered_skills": reg.list_skills(),
        }
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "mcp-config":
        cfg = generate_ide_mcp_config(
            target=args.target,
            mode=args.mode,
            server_key=args.server_key,
            remote_url=args.remote_url,
        )
        print(json.dumps(cfg, indent=2))
        return 0

    if args.command == "apply-bundle":
        harness = _build_harness_from_args(args, mode=HarnessExecutionMode.LOCAL)
        raw_manifest = json.loads(Path(args.bundle_path).read_text(encoding="utf-8"))

        async def _apply() -> dict[str, Any]:
            await harness.start(start_daemons=False)
            try:
                op_principal = HarnessPrincipal(
                    subject="cli-bundle-operator",
                    tenant_id=args.tenant_id,
                    roles=frozenset({HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER}),
                )
                with principal_context(op_principal):
                    return await harness.ops.apply_domain_bundle(
                        app_name=harness.app_name,
                        bundle=raw_manifest,
                    )
            finally:
                await harness.stop()

        applied = asyncio.run(_apply())
        print(json.dumps(applied, indent=2))
        return 0

    if args.command == "schedule":
        harness = _build_harness_from_args(args, mode=HarnessExecutionMode.LOCAL)

        async def _run_sched_cli() -> dict[str, Any]:
            await harness.start(start_daemons=False)
            try:
                op_principal = HarnessPrincipal(
                    subject=os.environ.get("HARNESS_SUBJECT", "cli-human-operator"),
                    tenant_id=args.tenant_id,
                    roles=frozenset(
                        {
                            HarnessRole.TENANT_OPERATOR,
                            HarnessRole.HUMAN_APPROVER,
                            HarnessRole.AGENT_CALLER,
                        }
                    ),
                )
                with principal_context(op_principal):
                    if args.action == "list":
                        page = await harness.ops.list_schedules(app_name=harness.app_name)
                        return {
                            "items": [s.model_dump(mode="json") for s in page.items],
                            "truncated": page.truncated,
                        }
                    if args.action == "create":
                        if not args.name:
                            raise ValueError("`adk-harness schedule create` requires `--name`.")
                        rec = await harness.ops.create_schedule(
                            app_name=harness.app_name,
                            name=args.name,
                            trigger_kind=TriggerKind(args.kind.upper()),
                            cron_expr=args.cron,
                            interval_seconds=args.interval,
                            goal_id=args.goal_id,
                            domain_id=args.domain,
                            prompt_payload=args.prompt,
                            locked_by_human=bool(args.lock_human),
                            adaptive_backoff_enabled=bool(args.adaptive),
                        )
                        return rec.model_dump(mode="json")
                    if args.action in ("pause", "resume"):
                        if not args.schedule_id:
                            raise ValueError(f"`adk-harness schedule {args.action}` requires `--schedule-id`.")
                        rec = await harness.ops.update_schedule(
                            schedule_id=args.schedule_id,
                            enabled=(args.action == "resume"),
                            cron_expr=args.cron,
                            interval_seconds=args.interval,
                        )
                        return rec.model_dump(mode="json")
                    if args.action == "delete":
                        if not args.schedule_id:
                            raise ValueError("`adk-harness schedule delete` requires `--schedule-id`.")
                        deleted = await harness.ops.delete_schedule(schedule_id=args.schedule_id)
                        return {"deleted": deleted, "schedule_id": args.schedule_id}
                    return await harness.ops.reconcile_goal_schedules(
                        app_name=harness.app_name, goal_id=args.goal_id
                    )
            finally:
                await harness.stop()

        print(json.dumps(asyncio.run(_run_sched_cli()), indent=2))
        return 0

    if args.command == "exec":
        harness = _build_harness_from_args(args, mode=HarnessExecutionMode.LOCAL)

        async def _exec_once() -> dict[str, Any]:
            await harness.start(start_daemons=False)
            try:
                op_principal = HarnessPrincipal(
                    subject=os.environ.get("HARNESS_SUBJECT", "cli-operator"),
                    tenant_id=os.environ.get("HARNESS_DEFAULT_TENANT_ID", "local"),
                    roles=frozenset(
                        {
                            HarnessRole.TENANT_OPERATOR,
                            HarnessRole.AGENT_CALLER,
                            HarnessRole.HUMAN_APPROVER,
                        }
                    ),
                )
                with principal_context(op_principal):
                    res = await harness.run_turn(
                        user_message=args.prompt,
                        session_id=args.session_id,
                        domain_id=args.domain,
                    )
                    return res.model_dump(mode="json")
            finally:
                await harness.stop()

        out = asyncio.run(_exec_once())
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "mcp-stdio":
        harness = _build_harness_from_args(args, mode=HarnessExecutionMode.LOCAL)
        stdio_principal = None
        if harness.security_config.require_auth:
            raw_tok = os.environ.get("HARNESS_STDIO_JWT", "").strip()
            if not raw_tok or not harness.security_config.jwt_secret:
                print(
                    "Error: mcp-stdio with require_auth=True requires HARNESS_JWT_SECRET and HARNESS_STDIO_JWT.",
                    file=sys.stderr,
                )
                return 2
            stdio_principal = verify_harness_jwt(
                raw_tok,
                secret=harness.security_config.jwt_secret,
                issuer=harness.security_config.jwt_issuer,
                audience=harness.security_config.jwt_audience,
            )
        asyncio.run(harness.mcp_orchestrator.run_stdio_async(stdio_principal=stdio_principal))
        return 0

    if args.command == "run-lab":
        import shutil
        import tempfile

        from .scenarios.fintech_secops_lab import run_fintech_secops_proving_ground

        target_dir = Path(args.lab_dir)
        cleanup = False
        if args.ephemeral or not args.lab_dir:
            target_dir = Path(tempfile.mkdtemp(prefix="adk_harness_lab_"))
            cleanup = True
        try:
            rep = asyncio.run(
                run_fintech_secops_proving_ground(
                    target_dir,
                    live_model=args.live_model,
                    skills_dir=args.skills_dir,
                )
            )
            print(json.dumps(rep.model_dump(mode="json"), indent=2))
            return 0
        finally:
            if cleanup:
                shutil.rmtree(target_dir, ignore_errors=True)

    if args.command == "serve":
        harness = _build_harness_from_args(args, mode=HarnessExecutionMode.HYBRID)
        mount_api_surfaces = harness.component_role in (
            HarnessComponentRole.ALL,
            HarnessComponentRole.API,
        )
        start_bg = harness.component_role in (
            HarnessComponentRole.ALL,
            HarnessComponentRole.WORKER,
        )
        app = create_harness_fastapi_app(
            harness,
            start_daemons_on_startup=start_bg,
            mount_a2a=mount_api_surfaces,
            mount_mcp_orchestrator=mount_api_surfaces,
            a2a_host=args.public_host or args.host,
            a2a_port=args.port,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
