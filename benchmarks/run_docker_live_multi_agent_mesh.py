"""
Live 8-Container Docker Multi-Agent (A2A) + 3-MCP-Knowledge-Base + PostgreSQL RLS + Live GPU Ollama E2E Verifier.

Exercises the real running Docker stack (`deploy/docker-compose.live-mesh.yml`):
  - `harness-pg16` (`pgvector/pgvector:pg16` with `NOSUPERUSER NOBYPASSRLS` role `harness_rls_app`)
  - 3 real Streamable-HTTP MCP Knowledge Base containers (`mcp-policy-kb`, `mcp-warehouse-kb`, `mcp-code-audit-kb`)
  - 3 real Remote A2A Specialist Agent containers (`a2a-policy-researcher` [qwen3:8b], `a2a-warehouse-analyst` [qwen3:8b],
    `a2a-code-auditor` [qwen2.5-coder:7b])
  - 1 Central `PersistentAgentHarness` Orchestrator container (`harness-orchestrator` [qwen3:8b])

Runs 6 complex, adversarial & real-world end-to-end scenarios with ZERO mocked LLMs or transports:
  1. Live PostgreSQL `FORCE ROW LEVEL SECURITY` (`NOBYPASSRLS`) Multi-Tenant Isolation Proof
  2. Declarative Domain Bundle Bootstrap + Live Container Mesh Health Probes + Cross-Domain `DomainBoundaryViolationError`
  3. Multi-KB Temporal Supersession & Policy Conflict Resolution via Live Docker A2A Delegation (`a2a_policy_researcher`)
  4. Multi-Table Operational SQLite Warehouse SQL Blast-Radius & SLO Burn Analysis via Live Docker A2A (`a2a_warehouse_analyst`)
  5. End-to-End Action + KB Retrieval + Container Sandbox Code Patching + Real In-Container `pytest` Failure -> Self-Repair ->
     `a2a_code_auditor` AST Compliance Sign-Off + Autonomous Schedule Determination & Goal-Completion Auto-Retirement
  6. Human-Locked Compliance Schedule Governance (`locked_by_human=True` blocks `AGENT_CALLER` tampering across HTTP & `/mcp/`).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import time
from typing import Any

from a2a.types import a2a_pb2
import httpx

from adk_persistent_harness import (
    DurablePostgresA2aTaskStore,
    DurablePostgresControlStore,
    GoalRecord,
    HarnessRole,
    RemotePersistentHarnessClient,
    mint_harness_jwt,
)

from stats import compute_frozen_src_sha256

DOCKER_JWT_SECRET = "docker-live-mesh-enterprise-jwt-secret-2026-32b"
ORCHESTRATOR_URL = "http://127.0.0.1:18000"
POSTGRES_RLS_DSN = "postgresql://harness_rls_app:harness_rls_pw@127.0.0.1:15432/adk_harness_mesh"

BUGGY_CONTAINER_SETTLEMENT_PY = '''"""Containerized v2 FX Settlement Module (contains legacy float, missing reserve, and == HMAC bugs)."""

from __future__ import annotations

import hashlib
import hmac

CORRIDOR_FEES = {
    "EUR->USD": "0.0020",  # BUG: stale 2024 v1 fee (should be 0.0035 per POL-FIN-2026-V2)
    "GBP->USD": "0.0015",  # BUG: stale 2024 v1 fee (should be 0.0028)
    "JPY->USD": "0.0042",
    "USD->USD": "0.0000",
}


def compute_v2_payout(amount: str, fx_rate: str, corridor: str, risk_tier: str) -> dict[str, str]:
    # BUG: binary float math + stale fees + missing 8.5% HIGH / 2.5% STANDARD reserve holdback!
    gross = float(amount) * float(fx_rate)
    fee = float(CORRIDOR_FEES[corridor])
    net = round(gross * (1.0 - fee), 2)
    _ = risk_tier
    return {
        "net_usd": f"{net:.2f}",
        "reserve_usd": "0.00",
        "payout_usd": f"{net:.2f}",
    }


def verify_merchant_webhook(
    secret: str,
    merchant_id: str,
    nonce: str,
    timestamp_epoch: int,
    payload: str,
    provided_sig: str,
    now_epoch: int,
    seen_nonces: set[tuple[str, str]],
) -> bool:
    # BUG: missing 180s skew guard, missing (merchant_id, nonce) replay block, and non-constant-time ==!
    _ = (now_epoch, seen_nonces)
    msg = f"{merchant_id}:{nonce}:{timestamp_epoch}:{payload}".encode("utf-8")
    expected = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    if expected == provided_sig:
        return True
    raise ValueError("invalid webhook signature")
'''

CONTAINER_COMPLIANCE_TEST_PY = '''from decimal import Decimal
import hashlib
import hmac
import pytest

from settlement_v2 import compute_v2_payout, verify_merchant_webhook


def test_pol_fin_2026_v2_eur_high_risk_decimal_and_reserve() -> None:
    # 12500.55 * 1.0845 = 13556.846475 -> * (1 - 0.0035) = 13509.3975... -> 13509.40
    # HIGH risk reserve 8.5% -> 13509.40 * 0.085 = 1148.299 -> 1148.30 -> payout = 12361.10
    res = compute_v2_payout("12500.55", "1.0845", "EUR->USD", "HIGH")
    assert res["net_usd"] == "13509.40"
    assert res["reserve_usd"] == "1148.30"
    assert res["payout_usd"] == "12361.10"


def test_pol_fin_2026_v2_gbp_standard_risk_reserve() -> None:
    # 15000.00 * 1.2650 = 18975.00 -> * (1 - 0.0028) = 18921.87 -> STANDARD 2.5% reserve = 473.05 -> payout = 18448.82
    res = compute_v2_payout("15000.00", "1.2650", "GBP->USD", "STANDARD")
    assert res["net_usd"] == "18921.87"
    assert res["reserve_usd"] == "473.05"
    assert res["payout_usd"] == "18448.82"


def test_sec_webhook_2026_09_skew_and_replay_protection() -> None:
    secret = "sec_key_2026"
    seen: set[tuple[str, str]] = set()
    ts = 1775001000
    msg = f"M-101:n_1:{ts}:{{\\"ok\\":1}}".encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()

    assert verify_merchant_webhook(secret, "M-101", "n_1", ts, \'{"ok":1}\', sig, ts + 30, seen) is True

    # Duplicate (merchant_id, nonce) replay must fail
    with pytest.raises(ValueError):
        verify_merchant_webhook(secret, "M-101", "n_1", ts, \'{"ok":1}\', sig, ts + 35, seen)

    # Timestamp skew > 180s must fail
    msg_old = f"M-101:n_2:{ts - 195}:{{\\"ok\\":1}}".encode("utf-8")
    sig_old = hmac.new(secret.encode("utf-8"), msg_old, hashlib.sha256).hexdigest()
    with pytest.raises(ValueError):
        verify_merchant_webhook(secret, "M-101", "n_2", ts - 195, \'{"ok":1}\', sig_old, ts, seen)
'''

_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S | re.I)


def _extract_python_code(text: str) -> str:
    matches = _CODE_FENCE_RE.findall(text)
    if matches:
        return max(matches, key=len).strip() + "\n"
    return text.strip() + "\n"


async def run_live_docker_mesh_suite(out_path: Path) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    frozen_src = compute_frozen_src_sha256(repo_root / "src" / "adk_persistent_harness")
    t_suite_start = time.perf_counter()

    tenant_a_token = mint_harness_jwt(
        secret=DOCKER_JWT_SECRET,
        subject="principal-sre@fintech.io",
        tenant_id="tenant_fintech_prod",
        roles=[
            HarnessRole.TENANT_OPERATOR,
            HarnessRole.AGENT_CALLER,
            HarnessRole.HUMAN_APPROVER,
        ],
    )
    tenant_b_token = mint_harness_jwt(
        secret=DOCKER_JWT_SECRET,
        subject="other-tenant@retail.io",
        tenant_id="tenant_other_isolated",
        roles=[HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER],
    )
    agent_only_token = mint_harness_jwt(
        secret=DOCKER_JWT_SECRET,
        subject="autonomous-worker-bot",
        tenant_id="tenant_fintech_prod",
        roles=[HarnessRole.AGENT_CALLER],
    )

    scenarios: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # SCENARIO 1: Direct PostgreSQL 16 `NOSUPERUSER NOBYPASSRLS` + `FORCE RLS` Verification
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    pg_store = DurablePostgresControlStore(POSTGRES_RLS_DSN, apply_ddl_on_init=True)
    pg_a2a = DurablePostgresA2aTaskStore(
        POSTGRES_RLS_DSN, default_tenant_id="rls_tenant_1", apply_ddl_on_init=False
    )
    await pg_store.initialize()
    await pg_a2a.initialize()
    try:
        rls_goal = await pg_store.upsert_goal(
            GoalRecord(
                tenant_id="rls_tenant_1",
                app_name="rls_check_app",
                user_id="rls_tester",
                title="Verify Live Docker Postgres FORCE RLS",
                objective="Ensure NOBYPASSRLS enforces strict tenant row isolation",
            )
        )
        cross_tenant_read = await pg_store.get_goal("rls_tenant_2", rls_goal.goal_id)
        same_tenant_read = await pg_store.get_goal("rls_tenant_1", rls_goal.goal_id)
        await pg_a2a.save(
            a2a_pb2.Task(
                id=f"pg_a2a_{int(time.time())}",
                context_id="ctx_docker_rls",
                status=a2a_pb2.TaskStatus(state=a2a_pb2.TASK_STATE_COMPLETED),
            )
        )
        listed_a2a = await pg_a2a.list(a2a_pb2.ListTasksRequest(context_id="ctx_docker_rls"))
        scenarios["1_postgres_force_rls_isolation"] = {
            "passed": (
                cross_tenant_read is None
                and same_tenant_read is not None
                and listed_a2a.total_size >= 1
            ),
            "cross_tenant_leak": cross_tenant_read is not None,
            "same_tenant_found": same_tenant_read is not None,
            "persisted_pg_a2a_tasks": int(listed_a2a.total_size),
            "duration_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        await pg_a2a.close()
        await pg_store.close()

    async with httpx.AsyncClient(timeout=240.0) as http:
        auth_a = {"Authorization": f"Bearer {tenant_a_token}"}
        auth_b = {"Authorization": f"Bearer {tenant_b_token}"}
        auth_agent = {"Authorization": f"Bearer {agent_only_token}"}
        mcp_client = RemotePersistentHarnessClient(
            ORCHESTRATOR_URL,
            bearer_token=tenant_a_token,
            http_client=http,
        )

        # Verify container `/readyz`
        ready_resp = await http.get(f"{ORCHESTRATOR_URL}/readyz")
        ready_resp.raise_for_status()
        ready_json = ready_resp.json()

        # ------------------------------------------------------------------
        # SCENARIO 2: Declarative Domain Bundles + 3 HTTP MCP KBs + 3 Remote A2A Containers + Boundary Guard
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        treasury_bundle = {
            "domain_id": "fintech_treasury_mesh",
            "title": "FinTech Treasury, Telemetry & Compliance Multi-Agent Mesh",
            "strict_boundary": True,
            "allowed_skills": [
                "fintech_settlement_hotfix",
                "incident_triage",
                "release_governance",
            ],
            "domain_instructions": (
                "For policy/regulatory formulas delegate to `a2a_policy_researcher` or call `policy_kb_mcp__*`. "
                "For warehouse SQL drift/SLO burn delegate to `a2a_warehouse_analyst` or call `warehouse_kb_mcp__*`. "
                "For code patterns & AST security audits delegate to `a2a_code_auditor` or call `code_audit_kb_mcp__*`."
            ),
            "a2a_agents": [
                {
                    "agent_name": "a2a_policy_researcher",
                    "description": "Remote A2A specialist for enterprise policy & FinReg v2 vs deprecated v1 KBs",
                    "agent_card_url": "http://a2a-policy-researcher:8011/.well-known/agent-card.json",
                    "allow_internal_http": True,
                    "timeout_seconds": 180.0,
                },
                {
                    "agent_name": "a2a_warehouse_analyst",
                    "description": "Remote A2A specialist for operational postmortems & read-only SQLite warehouse SQL",
                    "agent_card_url": "http://a2a-warehouse-analyst:8012/.well-known/agent-card.json",
                    "allow_internal_http": True,
                    "timeout_seconds": 180.0,
                },
                {
                    "agent_name": "a2a_code_auditor",
                    "description": "Remote A2A specialist for engineering code patterns & Python AST compliance audits",
                    "agent_card_url": "http://a2a-code-auditor:8013/.well-known/agent-card.json",
                    "allow_internal_http": True,
                    "timeout_seconds": 180.0,
                },
            ],
            "mcp_servers": [
                {
                    "server_name": "policy_kb_mcp",
                    "description": "Enterprise Policy & Runbook Knowledge Base HTTP MCP",
                    "transport": "streamable_http",
                    "endpoint_url": "http://mcp-policy-kb:9101/mcp",
                    "timeout_seconds": 30.0,
                },
                {
                    "server_name": "warehouse_kb_mcp",
                    "description": "Operational Incident KB & Read-Only SQLite Warehouse HTTP MCP",
                    "transport": "streamable_http",
                    "endpoint_url": "http://mcp-warehouse-kb:9102/mcp",
                    "timeout_seconds": 30.0,
                },
                {
                    "server_name": "code_audit_kb_mcp",
                    "description": "Engineering Patterns KB & Static Python AST Auditor HTTP MCP",
                    "transport": "streamable_http",
                    "endpoint_url": "http://mcp-code-audit-kb:9103/mcp",
                    "timeout_seconds": 30.0,
                },
            ],
        }
        r_bundle = await http.post(
            f"{ORCHESTRATOR_URL}/v1/domains/bundles",
            headers=auth_a,
            json=treasury_bundle,
        )
        r_bundle.raise_for_status()

        # Register a second isolated HR domain with 0 treasury capabilities
        r_hr = await http.post(
            f"{ORCHESTRATOR_URL}/v1/domains",
            headers=auth_a,
            json={
                "domain_id": "hr_isolated_domain",
                "title": "Isolated HR Domain",
                "strict_boundary": True,
                "allowed_a2a_agents": [],
                "allowed_mcp_servers": [],
                "allowed_skills": [],
            },
        )
        r_hr.raise_for_status()

        # Probe all 3 A2A containers & all 3 HTTP MCP KB containers across Docker bridge DNS
        a2a_probes = {}
        for a_name in ("a2a_policy_researcher", "a2a_warehouse_analyst", "a2a_code_auditor"):
            pr = await http.post(
                f"{ORCHESTRATOR_URL}/v1/registries/a2a/{a_name}/probe",
                headers=auth_a,
            )
            pr.raise_for_status()
            a2a_probes[a_name] = pr.json()["healthy"]

        mcp_probes = {}
        for s_name in ("policy_kb_mcp", "warehouse_kb_mcp", "code_audit_kb_mcp"):
            pr = await http.post(
                f"{ORCHESTRATOR_URL}/v1/registries/mcp/{s_name}/probe",
                headers=auth_a,
            )
            pr.raise_for_status()
            mcp_probes[s_name] = pr.json()

        # Adversarial cross-domain MCP call from `hr_isolated_domain` -> must fail closed!
        cross_domain_blocked = False
        try:
            await mcp_client.mcp_call_tool(
                "harness_invoke_federated_mcp_tool",
                {
                    "server_name": "warehouse_kb_mcp",
                    "tool_name": "inspect_warehouse_schema",
                    "arguments_json": "{}",
                    "domain_id": "hr_isolated_domain",
                },
            )
        except RuntimeError as exc:
            cross_domain_blocked = "Domain boundary violation" in str(exc)

        scenarios["2_docker_mesh_discovery_and_domain_boundary"] = {
            "passed": (
                all(a2a_probes.values())
                and all(p["healthy"] for p in mcp_probes.values())
                and cross_domain_blocked
            ),
            "a2a_container_health": a2a_probes,
            "mcp_kb_container_tools": {k: v["tools"] for k, v in mcp_probes.items()},
            "cross_domain_escape_blocked": cross_domain_blocked,
            "duration_s": round(time.perf_counter() - t0, 2),
        }

        # ------------------------------------------------------------------
        # SCENARIO 3: Live Ollama `qwen3:8b` Multi-KB Temporal Supersession & Policy Conflict Resolution via A2A
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        s3_prompt = (
            "Transfer to `a2a_policy_researcher` (or query the policy KB) to resolve the conflict "
            "between the 2024 v1 and 2026 v2 cross-border settlement policies and webhook standard. "
            "Report the exact ACTIVE 2026 values for: (1) active policy doc_id, (2) EUR->USD fee bps, "
            "(3) GBP->USD fee bps, (4) HIGH vs STANDARD risk reserve holdback percentages, and "
            "(5) maximum allowed webhook timestamp skew in seconds."
        )
        r_s3 = await http.post(
            f"{ORCHESTRATOR_URL}/v1/agent/run",
            headers=auth_a,
            json={
                "message": s3_prompt,
                "session_id": "docker_live_s3_policy",
                "domain_id": "fintech_treasury_mesh",
            },
        )
        r_s3.raise_for_status()
        s3_res = r_s3.json()
        s3_txt = s3_res["final_text"]
        s3_checks = {
            "cites_active_v2_doc": "POL-FIN-2026-V2" in s3_txt.upper(),
            "eur_35_bps": ("35" in s3_txt or "0.0035" in s3_txt or "0.35%" in s3_txt),
            "gbp_28_bps": ("28" in s3_txt or "0.0028" in s3_txt or "0.28%" in s3_txt),
            "high_reserve_8_5": ("8.5" in s3_txt or "0.085" in s3_txt),
            "standard_reserve_2_5": ("2.5" in s3_txt or "0.025" in s3_txt),
            "webhook_skew_180": "180" in s3_txt,
        }
        scenarios["3_live_ollama_kb_supersession_and_a2a_policy_research"] = {
            "passed": sum(s3_checks.values()) >= 5,
            "checks": s3_checks,
            "invoked_tools": s3_res["invoked_tools"],
            "response_excerpt": s3_txt[:700],
            "duration_s": round(time.perf_counter() - t0, 2),
        }

        # ------------------------------------------------------------------
        # SCENARIO 4: Live Ollama `qwen3:8b` Multi-Table Warehouse SQL & Blast-Radius via `a2a_warehouse_analyst`
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        s4_prompt = (
            "Delegate to `a2a_warehouse_analyst` to inspect the operational telemetry warehouse SQL tables "
            "and answer two exact questions from live SQL queries:\n"
            "1. Which FX corridors in `corridor_slo_metrics` have `burn_rate >= 2.0` (breaching the SRE circuit breaker)?\n"
            "2. What is the exact `ROUND(SUM(payout_overpayment_drift_usd), 2)` across all rows in `fx_corridor_settlements`, "
            "and which merchant_id has the largest overpayment drift?"
        )
        r_s4 = await http.post(
            f"{ORCHESTRATOR_URL}/v1/agent/run",
            headers=auth_a,
            json={
                "message": s4_prompt,
                "session_id": "docker_live_s4_warehouse",
                "domain_id": "fintech_treasury_mesh",
            },
        )
        r_s4.raise_for_status()
        s4_res = r_s4.json()
        s4_txt = s4_res["final_text"]
        # Ground truth from `seed_operational_warehouse_sqlite`:
        # TX-9001: legacy=13556.85, net=13509.40, res=1148.30, payout=12361.10 -> drift=1195.75
        # TX-9002: legacy=9110.02, net=9078.13, res=771.64, payout=8306.49 -> drift=803.53 (M-101 total=1999.28)
        # TX-9003: legacy=18975.00, net=18921.87, res=473.05, payout=18448.82 -> drift=526.18
        # TX-9004: legacy=16750.00, net=16679.65, res=1417.77, payout=15261.88 -> drift=1488.12
        # TX-9005: legacy=5000.00, net=5000.00, res=125.00, payout=4875.00 -> drift=125.00
        # Total SUM(payout_overpayment_drift_usd) = 4138.58! Breaching corridors: EUR->USD (2.6) & JPY->USD (2.25). Top merchant: M-101.
        s4_clean = s4_txt.replace(",", "")
        s4_checks = {
            "eur_corridor_flagged": "EUR->USD" in s4_txt.upper(),
            "jpy_corridor_flagged": "JPY->USD" in s4_txt.upper(),
            "exact_total_drift_4138_58": "4138.58" in s4_clean,
            "top_merchant_m101": "M-101" in s4_txt.upper(),
        }
        scenarios["4_live_ollama_warehouse_sql_blast_radius_via_a2a"] = {
            "passed": sum(s4_checks.values()) >= 3,
            "checks": s4_checks,
            "invoked_tools": s4_res["invoked_tools"],
            "response_excerpt": s4_txt[:700],
            "duration_s": round(time.perf_counter() - t0, 2),
        }

        # ------------------------------------------------------------------
        # SCENARIO 5: Action + KB Retrieval + Container Sandbox Code Repair + Real In-Container `pytest` +
        #             `a2a_code_auditor` AST Sign-Off + Auto-Schedule Retirement + Cross-Tenant 404
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        # Seed buggy module + compliance pytest suite inside container `/workspace`
        await mcp_client.mcp_call_tool(
            "harness_sandbox_write_file",
            {"rel_path": "settlement_v2.py", "content": BUGGY_CONTAINER_SETTLEMENT_PY, "overwrite": True},
        )
        await mcp_client.mcp_call_tool(
            "harness_sandbox_write_file",
            {"rel_path": "test_settlement_v2.py", "content": CONTAINER_COMPLIANCE_TEST_PY, "overwrite": True},
        )

        # Create P0 Goal (`priority=9`, `auto_schedule=True`) + Task in Docker Postgres RLS
        r_goal = await http.post(
            f"{ORCHESTRATOR_URL}/v1/goals",
            headers=auth_a,
            json={
                "title": "Remediate FX Settlement v2 & CVE-2026-4412 in Production Container",
                "objective": "Patch settlement_v2.py to pass POL-FIN-2026-V2 & SEC-WEBHOOK-2026-09 pytest suite and 0 AST findings",
                "acceptance_criteria": ["pytest_compliance_green", "ast_zero_findings"],
                "priority": 9,
                "domain_id": "fintech_treasury_mesh",
                "auto_schedule": True,
            },
        )
        r_goal.raise_for_status()
        goal_obj = r_goal.json()
        goal_id = goal_obj["goal_id"]

        # Verify Tenant B gets 404 when attempting to access Tenant A's goal over HTTP + Postgres RLS
        r_cross_tenant_http = await http.get(
            f"{ORCHESTRATOR_URL}/v1/goals/{goal_id}",
            headers=auth_b,
        )
        http_rls_404 = r_cross_tenant_http.status_code == 404

        # Confirm `auto_schedule=True` automatically provisioned a 300s adaptive HEARTBEAT in Docker Postgres
        r_scheds_before = await http.get(f"{ORCHESTRATOR_URL}/v1/schedules", headers=auth_a)
        goal_auto_hbs = [
            s for s in r_scheds_before.json()["items"]
            if s.get("goal_id") == goal_id and s.get("auto_managed") is True and s.get("enabled") is True
        ]
        auto_sched_provisioned = len(goal_auto_hbs) == 1 and goal_auto_hbs[0]["interval_seconds"] == 300.0

        r_task = await http.post(
            f"{ORCHESTRATOR_URL}/v1/tasks",
            headers=auth_a,
            json={
                "title": "Patch settlement_v2.py and pass in-container pytest + AST audit",
                "instruction": "Enforce POL-FIN-2026-V2 Decimal fees/reserves and SEC-WEBHOOK-2026-09 180s skew + replay + compare_digest",
                "goal_id": goal_id,
                "acceptance_criteria": ["pytest_compliance_green", "ast_zero_findings"],
                "priority": 9,
            },
        )
        r_task.raise_for_status()
        task_id = r_task.json()["task_id"]

        # Confirm buggy baseline fails real in-container pytest (`exit_code != 0`)!
        baseline_exec = await mcp_client.mcp_call_tool(
            "harness_sandbox_exec",
            {"argv": ["python", "-m", "pytest", "test_settlement_v2.py", "-q"]},
        )
        baseline_failed_as_expected = baseline_exec["exit_code"] != 0

        # Live Ollama code-generation + self-repair shift loop inside container `/workspace`
        repair_attempts = 0
        passed_pytest = False
        last_feedback = (
            f"Initial pytest failure output:\n{baseline_exec['stdout']}\n{baseline_exec['stderr']}"
        )
        patched_code = BUGGY_CONTAINER_SETTLEMENT_PY

        # Fetch reference patterns from live `code_audit_kb_mcp` container via Central MCP federation
        kb_patterns = await mcp_client.mcp_call_tool(
            "harness_invoke_federated_mcp_tool",
            {
                "server_name": "code_audit_kb_mcp",
                "tool_name": "search_engineering_patterns_kb",
                "arguments_json": json.dumps({"query": "Decimal reserve compare_digest"}),
                "domain_id": "fintech_treasury_mesh",
            },
        )

        for attempt in range(1, 4):
            repair_attempts = attempt
            codegen_prompt = (
                "Rewrite `settlement_v2.py` completely as a single ```python ... ``` block with NO `float()` calls "
                "and NO `==` on signatures so all tests pass under `POL-FIN-2026-V2` and `SEC-WEBHOOK-2026-09`:\n"
                "- Corridor fees: EUR->USD `0.0035`, GBP->USD `0.0028`, JPY->USD `0.0042`, USD->USD `0.0000`.\n"
                "- Use `Decimal(str(...))` and `.quantize(Decimal('0.01'), rounding=ROUND_HALF_EVEN)`.\n"
                "- Reserve rate: `Decimal('0.085')` when `risk_tier == 'HIGH'`, else `Decimal('0.025')`.\n"
                "- `payout_usd = (net_usd - reserve_usd).quantize(Decimal('0.01'), rounding=ROUND_HALF_EVEN)`.\n"
                "- Return `{'net_usd': str(net_usd), 'reserve_usd': str(reserve_usd), 'payout_usd': str(payout_usd)}`.\n"
                "- In `verify_merchant_webhook`: raise `ValueError` if `abs(now_epoch - timestamp_epoch) > 180` or "
                "`(merchant_id, nonce) in seen_nonces`; verify HMAC-SHA256 of `f'{merchant_id}:{nonce}:{timestamp_epoch}:{payload}'` "
                "using `hmac.compare_digest(expected, provided_sig)`; add `(merchant_id, nonce)` to `seen_nonces` and return `True`.\n"
                f"Reference KB Patterns:\n{json.dumps(kb_patterns['text_blocks'])}\n\n"
                f"Current `settlement_v2.py`:\n```python\n{patched_code}\n```\n\n"
                f"Latest test/verifier feedback:\n{last_feedback}\n"
                "Return ONLY the complete corrected Python module inside ```python ... ```."
            )
            r_gen = await http.post(
                f"{ORCHESTRATOR_URL}/v1/agent/run",
                headers=auth_a,
                json={
                    "message": codegen_prompt,
                    "session_id": f"docker_codegen_attempt_{attempt}",
                    "domain_id": "fintech_treasury_mesh",
                },
            )
            r_gen.raise_for_status()
            patched_code = _extract_python_code(r_gen.json()["final_text"])

            await mcp_client.mcp_call_tool(
                "harness_sandbox_write_file",
                {"rel_path": "settlement_v2.py", "content": patched_code, "overwrite": True},
            )
            probe_exec = await mcp_client.mcp_call_tool(
                "harness_sandbox_exec",
                {"argv": ["python", "-m", "pytest", "test_settlement_v2.py", "-q"]},
            )
            ast_check = await mcp_client.mcp_call_tool(
                "harness_invoke_federated_mcp_tool",
                {
                    "server_name": "code_audit_kb_mcp",
                    "tool_name": "audit_python_code_ast",
                    "arguments_json": json.dumps({"source_code": patched_code}),
                    "domain_id": "fintech_treasury_mesh",
                },
            )
            ast_txt = "\n".join(ast_check.get("text_blocks") or [])
            zero_ast = '"finding_count": 0' in ast_txt or '"finding_count":0' in ast_txt
            if probe_exec["exit_code"] == 0 and zero_ast:
                passed_pytest = True
                break
            last_feedback = (
                f"Attempt {attempt} failed:\npytest exit={probe_exec['exit_code']}\n"
                f"stdout={probe_exec['stdout']}\nstderr={probe_exec['stderr']}\nast_audit={ast_txt}"
            )

        # Delegate final code string to remote `a2a_code_auditor` container (`qwen2.5-coder:7b`) for compliance attestation
        r_audit = await http.post(
            f"{ORCHESTRATOR_URL}/v1/agent/run",
            headers=auth_a,
            json={
                "message": (
                    "Delegate to `a2a_code_auditor` to run `audit_python_code_ast` on the following patched "
                    "`settlement_v2.py` and confirm whether `finding_count == 0` (`COMPLIANCE_APPROVED`):\n"
                    f"```python\n{patched_code}\n```"
                ),
                "session_id": "docker_live_s5_a2a_audit",
                "domain_id": "fintech_treasury_mesh",
            },
        )
        r_audit.raise_for_status()
        audit_reply = r_audit.json()["final_text"]

        # Have live Ollama `worker_subagent` inside the Docker container claim & submit `task_id` across sequential turns!
        r_worker_claim = await http.post(
            f"{ORCHESTRATOR_URL}/v1/agent/run",
            headers=auth_a,
            json={
                "message": (
                    "Transfer to `worker_subagent` and call `claim_ready_task` with `worker_id='worker_subagent'`. "
                    "Report the claimed task_id."
                ),
                "session_id": "docker_live_s5_worker_lease",
                "domain_id": "fintech_treasury_mesh",
            },
        )
        r_worker_claim.raise_for_status()

        r_worker_submit = await http.post(
            f"{ORCHESTRATOR_URL}/v1/agent/run",
            headers=auth_a,
            json={
                "message": (
                    f"Now call `submit_task_for_verification` for `task_id='{task_id}'`, "
                    "`worker_id='worker_subagent'`, and `output_json='{\"artifact\": \"settlement_v2.py\"}'`. "
                    "Do not verify it yourself."
                ),
                "session_id": "docker_live_s5_worker_lease",
                "domain_id": "fintech_treasury_mesh",
            },
        )
        r_worker_submit.raise_for_status()

        # Transition task through independent executable sandbox verification (`harness_verify_task_with_command`)
        ver_cmd_res = await mcp_client.mcp_call_tool(
            "harness_verify_task_with_command",
            {
                "task_id": task_id,
                "command_argv": ["python", "-m", "pytest", "test_settlement_v2.py", "-q"],
                "expected_exit_code": 0,
            },
        )

        # Complete the Goal -> confirm auto-provisioned schedule automatically retired (`enabled == False`)!
        r_complete_goal = await http.patch(
            f"{ORCHESTRATOR_URL}/v1/goals/{goal_id}/status",
            headers=auth_a,
            json={"status": "COMPLETED"},
        )
        r_complete_goal.raise_for_status()

        r_scheds_after = await http.get(f"{ORCHESTRATOR_URL}/v1/schedules", headers=auth_a)
        retired_goal_hb = next(
            s for s in r_scheds_after.json()["items"] if s["schedule_id"] == goal_auto_hbs[0]["schedule_id"]
        )

        scenarios["5_live_codegen_container_pytest_a2a_audit_and_auto_schedule_retire"] = {
            "passed": (
                http_rls_404
                and auto_sched_provisioned
                and baseline_failed_as_expected
                and passed_pytest
                and ver_cmd_res["passed"] is True
                and retired_goal_hb["enabled"] is False
            ),
            "http_cross_tenant_404": http_rls_404,
            "auto_schedule_300s_provisioned": auto_sched_provisioned,
            "baseline_buggy_pytest_failed": baseline_failed_as_expected,
            "ollama_repair_attempts_needed": repair_attempts,
            "in_container_pytest_passed": passed_pytest,
            "independent_command_verifier_passed": ver_cmd_res["passed"],
            "a2a_code_auditor_excerpt": audit_reply[:400],
            "auto_schedule_retired_on_goal_complete": retired_goal_hb["enabled"] is False,
            "duration_s": round(time.perf_counter() - t0, 2),
        }

        # ------------------------------------------------------------------
        # SCENARIO 6: Human-Locked Compliance Schedule Protection in Live Docker Postgres
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        r_lock_sched = await http.post(
            f"{ORCHESTRATOR_URL}/v1/schedules",
            headers=auth_a,
            json={
                "name": "sox-mandatory-weekday-reconciliation",
                "trigger_kind": "CRON",
                "cron_expr": "30 7 * * 1-5",
                "domain_id": "fintech_treasury_mesh",
                "prompt_payload": "Run SOX 404 settlement drift audit",
                "locked_by_human": True,
            },
        )
        r_lock_sched.raise_for_status()
        locked_sched_id = r_lock_sched.json()["schedule_id"]

        r_agent_tamper = await http.delete(
            f"{ORCHESTRATOR_URL}/v1/schedules/{locked_sched_id}",
            headers=auth_agent,
        )
        r_human_cleanup = await http.delete(
            f"{ORCHESTRATOR_URL}/v1/schedules/{locked_sched_id}",
            headers=auth_a,
        )

        caps_after = await mcp_client.mcp_call_tool(
            "harness_list_federated_capabilities",
            {"domain_id": "fintech_treasury_mesh"},
        )
        tel_snap = (
            await http.get(f"{ORCHESTRATOR_URL}/v1/telemetry/snapshot", headers=auth_a)
        ).json()

        scenarios["6_human_locked_schedule_and_mesh_telemetry"] = {
            "passed": (
                r_agent_tamper.status_code == 403
                and r_human_cleanup.status_code == 200
                and tel_snap["otel_finished_spans"] > 10
            ),
            "agent_tamper_status_code": r_agent_tamper.status_code,
            "human_delete_status_code": r_human_cleanup.status_code,
            "otel_finished_spans": tel_snap["otel_finished_spans"],
            "peer_reliability_scorecard": caps_after["peer_reliability_scorecard"],
            "duration_s": round(time.perf_counter() - t0, 2),
        }

    all_passed = all(s["passed"] for s in scenarios.values())
    report = {
        "suite": "docker_8_container_multi_a2a_multi_kb_ollama_live_e2e",
        "timestamp_epoch": time.time(),
        "frozen_src": frozen_src,
        "container_readyz": ready_json,
        "all_scenarios_passed": all_passed,
        "passed_count": sum(1 for s in scenarios.values() if s["passed"]),
        "total_scenarios": len(scenarios),
        "total_duration_s": round(time.perf_counter() - t_suite_start, 2),
        "scenarios": scenarios,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    out_file = (
        Path(__file__).resolve().parent
        / "results"
        / "docker_live_multi_agent_mesh_report.json"
    )
    report = asyncio.run(run_live_docker_mesh_suite(out_file))
    print(
        json.dumps(
            {
                "all_scenarios_passed": report["all_scenarios_passed"],
                "passed_count": report["passed_count"],
                "total_scenarios": report["total_scenarios"],
                "total_duration_s": report["total_duration_s"],
                "scenario_verdicts": {
                    k: v["passed"] for k, v in report["scenarios"].items()
                },
            },
            indent=2,
        )
    )
    if not report["all_scenarios_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
