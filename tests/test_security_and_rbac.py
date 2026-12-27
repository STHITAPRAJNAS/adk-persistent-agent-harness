from __future__ import annotations

import hashlib
import hmac
from pathlib import Path
import time

from httpx import ASGITransport, AsyncClient
import pytest

from adk_persistent_harness import (
    GoalStatus,
    HarnessAuthorizationError,
    HarnessPrincipal,
    HarnessRole,
    HarnessSecurityConfig,
    PersistentAgentHarness,
    create_harness_fastapi_app,
    mint_harness_jwt,
    principal_context,
    verify_webhook_hmac_sha256,
)
from adk_persistent_harness.subagents import build_harness_tools

from .conftest import TEST_JWT_SECRET, ScriptedAdkLlm, make_text_response


async def test_shared_rbac_parity_between_agent_tools_and_http_routes(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
    tenant_b_operator: HarnessPrincipal,
    tenant_a_caller_only: HarnessPrincipal,
) -> None:
    llm = ScriptedAdkLlm(lambda _ins: make_text_response("ok"))
    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "rbac_db",
        app_name="gov_orchestrator",
        model=llm,
        security_config=security_config,
    )
    app = create_harness_fastapi_app(harness, start_daemons_on_startup=False, mount_a2a=False)
    tools = build_harness_tools(
        ops=harness.ops, memory_bridge=harness.memory_bridge, app_name=harness.app_name
    )

    await harness.start(start_daemons=False)
    try:
        # 1. Unauthenticated tool call fails closed
        with pytest.raises(HarnessAuthorizationError):
            await tools["list_persistent_goals"]()

        # 2. Tenant A creates a goal + task + HITL ticket
        with principal_context(tenant_a_operator):
            goal = await harness.ops.create_goal(
                app_name=harness.app_name,
                title="Migrate Ledger",
                objective="Zero-downtime migration",
                acceptance_criteria=["row_counts_match"],
            )
            task = await harness.ops.create_task(
                app_name=harness.app_name,
                title="Run backfill",
                instruction="Backfill partitions",
                goal_id=goal.goal_id,
                acceptance_criteria=["row_counts_match"],
            )
            ticket = await harness.ops.open_hitl_ticket(
                app_name=harness.app_name,
                session_id="sess_1",
                function_call_id="fc_1",
                tool_name="request_human_approval",
                action_summary="Cutover primary writer",
                goal_id=goal.goal_id,
                task_id=task.task_id,
            )

            # Premature goal completion (early-victory attempt) MUST fail
            with pytest.raises(ValueError, match="early-victory guard"):
                await harness.ops.update_goal_status(
                    goal_id=goal.goal_id, status=GoalStatus.COMPLETED
                )

        # 3. Tenant B cannot read or mutate Tenant A's goal via direct ops OR HTTP API
        with principal_context(tenant_b_operator):
            with pytest.raises(KeyError):
                await harness.ops.get_goal(goal.goal_id)

        # 4. Caller without HUMAN_APPROVER role cannot decide HITL ticket
        with principal_context(tenant_a_caller_only):
            with pytest.raises(HarnessAuthorizationError, match="RBAC denial"):
                await harness.ops.decide_hitl_ticket(ticket_id=ticket.ticket_id, approved=True)

        # 5. Same guarantees over HTTP routes
        tok_tenant_b = mint_harness_jwt(
            secret=TEST_JWT_SECRET,
            subject=tenant_b_operator.subject,
            tenant_id=tenant_b_operator.tenant_id,
            roles=list(tenant_b_operator.roles),
        )
        tok_caller_a = mint_harness_jwt(
            secret=TEST_JWT_SECRET,
            subject=tenant_a_caller_only.subject,
            tenant_id=tenant_a_caller_only.tenant_id,
            roles=list(tenant_a_caller_only.roles),
        )
        tok_approver_a = mint_harness_jwt(
            secret=TEST_JWT_SECRET,
            subject="ciso@acme.io",
            tenant_id="tenant_a",
            roles=[HarnessRole.HUMAN_APPROVER],
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            r_unauth = await client.get("/v1/goals")
            assert r_unauth.status_code == 401

            r_cross_tenant = await client.get(
                f"/v1/goals/{goal.goal_id}",
                headers={"Authorization": f"Bearer {tok_tenant_b}"},
            )
            assert r_cross_tenant.status_code == 404

            r_forbidden_hitl = await client.post(
                f"/v1/hitl/tickets/{ticket.ticket_id}/decide",
                headers={"Authorization": f"Bearer {tok_caller_a}"},
                json={"approved": True, "note": "self-approve attempt", "resume_session": False},
            )
            assert r_forbidden_hitl.status_code == 403

            r_valid_hitl = await client.post(
                f"/v1/hitl/tickets/{ticket.ticket_id}/decide",
                headers={"Authorization": f"Bearer {tok_approver_a}"},
                json={"approved": True, "note": "Approved by CISO", "resume_session": False},
            )
            assert r_valid_hitl.status_code == 200
            # `decided_by` is bound strictly to verified JWT `sub`
            assert r_valid_hitl.json()["ticket"]["decided_by"] == "ciso@acme.io"
    finally:
        await harness.stop()


async def test_self_grading_prohibition_and_webhook_hmac_replay_guard(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    llm = ScriptedAdkLlm(lambda _ins: make_text_response("ok"))
    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "self_grade_db",
        app_name="gov_orchestrator",
        model=llm,
        security_config=security_config,
    )
    await harness.start(start_daemons=False)
    try:
        with principal_context(tenant_a_operator):
            task = await harness.ops.create_task(
                app_name=harness.app_name,
                title="Generate migration SQL",
                instruction="Write DDL",
                acceptance_criteria=["ddl_is_idempotent"],
            )
            claimed = await harness.ops.claim_next_task(
                app_name=harness.app_name, worker_id="worker_subagent"
            )
            assert claimed is not None
            await harness.ops.submit_task_output(
                task_id=task.task_id,
                worker_id="worker_subagent",
                output_payload={"sql": "CREATE TABLE IF NOT EXISTS t (id INT);"},
            )
            # Worker attempting to verify its own leased work must be rejected
            with pytest.raises(ValueError, match="Self-grading prohibited"):
                await harness.ops.verify_task_completion(
                    task_id=task.task_id,
                    evaluator_id="worker_subagent",
                    criteria_results={"ddl_is_idempotent": True},
                )
    finally:
        await harness.stop()

    # HMAC-SHA256 signature & replay window test
    secret = "webhook-hmac-signing-secret"
    body = b'{"event_id":"ev1","message_text":"hello"}'
    now = 1_750_000_000
    good_sig = "v0=" + hmac.new(
        secret.encode("utf-8"), f"v0:{now}:".encode("utf-8") + body, hashlib.sha256
    ).hexdigest()
    verify_webhook_hmac_sha256(
        secret=secret,
        raw_body=body,
        timestamp_header=str(now),
        signature_header=good_sig,
        now_epoch=float(now + 15),
    )

    # Tampered payload rejected
    with pytest.raises(HarnessAuthorizationError, match="signature mismatch"):
        verify_webhook_hmac_sha256(
            secret=secret,
            raw_body=body + b" ",
            timestamp_header=str(now),
            signature_header=good_sig,
            now_epoch=float(now + 15),
        )

    # Replay outside 300s window rejected
    with pytest.raises(HarnessAuthorizationError, match="replay window"):
        verify_webhook_hmac_sha256(
            secret=secret,
            raw_body=body,
            timestamp_header=str(now - 600),
            signature_header=good_sig,
            now_epoch=float(time.time()),
        )
