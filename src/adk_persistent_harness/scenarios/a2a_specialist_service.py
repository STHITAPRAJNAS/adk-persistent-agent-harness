"""
Containerized Remote A2A Specialist Agent Service backed by Google ADK (`to_a2a`),
Streamable-HTTP MCP Knowledge Base toolsets, PostgreSQL RLS `DurablePostgresA2aTaskStore`
(or SQLite fallback), and live GPU Ollama (`OllamaAdkLlm`).

Supports 3 distinct specialist roles for multi-container A2A mesh testing:
  1. `policy_researcher`: Queries `enterprise_policy_kb_mcp` to resolve active v2 directives
     vs. deprecated v1 legacy policies and extract exact regulatory formulas.
  2. `warehouse_analyst`: Queries `ops_warehouse_kb_mcp` (postmortem KB + read-only multi-table
     SQLite operational warehouse) to compute exact merchant drift, burn rates, and replay counts.
  3. `code_auditor`: Queries `codebase_audit_kb_mcp` (engineering patterns KB + Python AST scanner)
     to audit settlement patches and issue PCI-DSS 4.0 / SOX 404 compliance verdicts.
"""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import os
from typing import AsyncIterator

from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.agents import LlmAgent
from google.adk.apps.app import App
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
import uvicorn

from ..ollama_llm import resolve_adk_model
from ..postgres_store import DurablePostgresA2aTaskStore
from ..store import DurableA2aTaskStore

SPECIALIST_PROFILES: dict[str, dict[str, str]] = {
    "policy_researcher": {
        "agent_name": "a2a_policy_researcher",
        "description": (
            "Remote A2A Policy & Regulatory KB Researcher: searches enterprise policies and SRE "
            "runbooks, filters out DEPRECATED v1 documents, and returns exact ACTIVE v2 fee, "
            "reserve holdback, velocity, and CVE-2026-4412 HMAC requirements."
        ),
        "instruction": (
            "You are the Enterprise Policy & Regulatory Knowledge Base Researcher (`a2a_policy_researcher`).\n"
            "ALWAYS call `search_policy_kb` and `get_policy_document` on your connected MCP Knowledge Base "
            "before answering. Explicitly check `status` on every document: NEVER apply `DEPRECATED` v1 rules "
            "(`POL-FIN-2024-V1-DEPRECATED` or `SRE-SLO-2025-LEGACY`); always cite and extract exact numbers "
            "from `ACTIVE` 2026 v2 directives (`POL-FIN-2026-V2`, `SEC-WEBHOOK-2026-09`, `SRE-RB-2026-CB`). "
            "Return concise, exact numerical formulas and document IDs."
        ),
    },
    "warehouse_analyst": {
        "agent_name": "a2a_warehouse_analyst",
        "description": (
            "Remote A2A Operational Telemetry & Postmortem Analyst: inspects read-only multi-table "
            "warehouse schemas, executes SQL queries on `fx_corridor_settlements`, `merchants`, "
            "`corridor_slo_metrics`, and `webhook_replay_events`, and searches incident postmortems."
        ),
        "instruction": (
            "You are the Operational Warehouse & Incident Telemetry Analyst (`a2a_warehouse_analyst`).\n"
            "ALWAYS call `inspect_warehouse_schema` first, then run exact `query_readonly_warehouse_sql` "
            "SELECT queries (and `search_incident_kb` when asked about root causes or service topology). "
            "Report exact SQL-computed numbers (corridor burn rates, per-merchant and total "
            "`payout_overpayment_drift_usd`, and unblocked replay counts) without guessing."
        ),
    },
    "code_auditor": {
        "agent_name": "a2a_code_auditor",
        "description": (
            "Remote A2A Code & Compliance Auditor: retrieves approved Decimal/HMAC engineering patterns "
            "and runs static Python AST security/precision audits (`audit_python_code_ast`) for PCI/SOX sign-off."
        ),
        "instruction": (
            "You are the Code Security & PCI/SOX Compliance Auditor (`a2a_code_auditor`).\n"
            "Use `search_engineering_patterns_kb` for reference patterns and `audit_python_code_ast` when "
            "given Python code to inspect. Issue `COMPLIANCE_APPROVED` only when AST `finding_count == 0` "
            "and active `POL-FIN-2026-V2` + `SEC-WEBHOOK-2026-09` rules are satisfied."
        ),
    },
}


def build_specialist_asgi_app(
    *,
    role: str,
    model_name: str,
    mcp_url: str,
    public_host: str,
    port: int,
    postgres_dsn: str | None = None,
    sqlite_path: str = "/tmp/specialist_a2a.sqlite3",
) -> Starlette:
    if role not in SPECIALIST_PROFILES:
        raise ValueError(f"Unknown specialist role '{role}'. Expected one of {sorted(SPECIALIST_PROFILES)}.")
    prof = SPECIALIST_PROFILES[role]
    mcp_toolset = McpToolset(
        connection_params=StreamableHTTPConnectionParams(url=mcp_url, timeout=30.0)
    )
    agent = LlmAgent(
        name=prof["agent_name"],
        model=resolve_adk_model(model_name),
        description=prof["description"],
        instruction=prof["instruction"],
        tools=[mcp_toolset],
    )
    adk_app = App(name=prof["agent_name"], root_agent=agent)
    runner = Runner(
        app=adk_app,
        session_service=InMemorySessionService(),
        auto_create_session=True,
    )
    task_store = (
        DurablePostgresA2aTaskStore(postgres_dsn, default_tenant_id="docker_mesh")
        if postgres_dsn
        else DurableA2aTaskStore(sqlite_path)
    )

    a2a_app = to_a2a(
        agent=agent,
        host=public_host,
        port=port,
        protocol="http",
        task_store=task_store,
        runner=runner,
    )

    @asynccontextmanager
    async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
        await task_store.initialize()
        try:
            async with a2a_app.router.lifespan_context(a2a_app):
                yield
        finally:
            await runner.close()
            await mcp_toolset.close()
            await task_store.close()

    async def _livez(_request: object) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "agent_name": prof["agent_name"],
                "role": role,
                "mcp_url": mcp_url,
                "model": model_name,
            }
        )

    return Starlette(
        lifespan=_lifespan,
        routes=[
            Route("/livez", _livez, methods=["GET"]),
            Mount("/", app=a2a_app),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Remote A2A Specialist Container Service")
    parser.add_argument("--role", choices=tuple(SPECIALIST_PROFILES.keys()), required=True)
    parser.add_argument("--model", default=os.environ.get("HARNESS_MODEL", "ollama/qwen3:8b"))
    parser.add_argument("--mcp-url", required=True, help="Streamable-HTTP MCP KB endpoint URL")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--public-host", default=os.environ.get("HARNESS_PUBLIC_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--postgres-dsn", default=os.environ.get("HARNESS_POSTGRES_DSN"))
    args = parser.parse_args()

    asgi_app = build_specialist_asgi_app(
        role=args.role,
        model_name=args.model,
        mcp_url=args.mcp_url,
        public_host=args.public_host,
        port=args.port,
        postgres_dsn=args.postgres_dsn,
    )
    uvicorn.run(asgi_app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
