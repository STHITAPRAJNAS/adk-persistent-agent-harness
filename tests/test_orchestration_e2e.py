from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from a2a.types import a2a_pb2
import httpx
import pytest

from adk_persistent_harness import (
    ApprovalStatus,
    CycleDetectedError,
    GoalStatus,
    HarnessPrincipal,
    HarnessSecurityConfig,
    McpTransportKind,
    PersistentAgentHarness,
    TaskStatus,
    a2a_call_path_context,
    principal_context,
)

from .conftest import (
    LlmTurnInspector,
    ScriptedAdkLlm,
    make_text_response,
    make_tool_call_response,
)


async def test_multi_shift_initializer_worker_verifier_loop_with_remediation(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    """
    Exercises Anthropic's multi-session Shift Architecture end-to-end through real ADK `Runner`:
      - Shift 1 (`initializer_subagent`): creates Goal + verifiable Task + shift handover.
      - Shift 2 (`worker_subagent`): claims task, submits incomplete draft (missing rollback_plan).
      - Shift 3 (`verifier_subagent`): rejects incomplete draft -> task transitions to RETRY_SCHEDULED
        with remediation feedback stored in checkpoint.
      - Shift 4 (`worker_subagent` -> `verifier_subagent`): re-claims task, submits complete artifact,
        independent verifier approves, and Goal transitions to COMPLETED.
    """
    state_tracker: dict[str, str] = {"phase": "shift_1_init"}

    def _decider(ins: LlmTurnInspector) -> Any:
        phase = state_tracker["phase"]
        role = ins.active_agent_role()

        if phase == "shift_1_init":
            if role != "initializer_subagent":
                return make_tool_call_response(
                    "transfer_to_agent", agent_name="initializer_subagent"
                )
            goal_resp = ins.response_for("create_persistent_goal")
            if goal_resp is None:
                return make_tool_call_response(
                    "create_persistent_goal",
                    title="Upgrade Auth Service",
                    objective="Roll out OIDC v2 verifier",
                    acceptance_criteria=["tests_green", "rollback_plan_attached"],
                )
            task_resp = ins.response_for("create_persistent_task")
            if task_resp is None:
                state_tracker["goal_id"] = goal_resp["goal_id"]
                return make_tool_call_response(
                    "create_persistent_task",
                    title="Deploy OIDC v2 canary",
                    instruction="Run canary and attach rollback runbook",
                    goal_id=goal_resp["goal_id"],
                    acceptance_criteria=["tests_green", "rollback_plan_attached"],
                )
            state_tracker["task_id"] = task_resp["task_id"]
            if ins.response_for("record_shift_handover") is None:
                return make_tool_call_response(
                    "record_shift_handover",
                    shift_agent="initializer_subagent",
                    goal_id=state_tracker["goal_id"],
                    task_id=state_tracker["task_id"],
                    completed_summary="Initialized goal and canary task",
                    next_shift_instructions="Claim canary task and execute deployment",
                )
            return make_text_response("Shift 1 initialization complete.")

        if phase == "shift_2_worker_draft":
            if role != "worker_subagent":
                return make_tool_call_response(
                    "transfer_to_agent", agent_name="worker_subagent"
                )
            claim_resp = ins.response_for("claim_ready_task")
            if claim_resp is None:
                return make_tool_call_response("claim_ready_task", worker_id="worker_subagent")
            if ins.response_for("submit_task_for_verification") is None:
                return make_tool_call_response(
                    "submit_task_for_verification",
                    task_id=state_tracker["task_id"],
                    worker_id="worker_subagent",
                    output_json=json.dumps({"tests_green": True, "rollback_plan": None}),
                )
            return make_text_response("Shift 2 submitted draft for verification.")

        if phase == "shift_3_verifier_reject":
            if role != "verifier_subagent":
                return make_tool_call_response(
                    "transfer_to_agent", agent_name="verifier_subagent"
                )
            if ins.response_for("verify_task_against_criteria") is None:
                return make_tool_call_response(
                    "verify_task_against_criteria",
                    task_id=state_tracker["task_id"],
                    evaluator_id="verifier_subagent",
                    criteria_results_json=json.dumps(
                        {"tests_green": True, "rollback_plan_attached": False}
                    ),
                    remediation_feedback="Attach explicit rollback command script before completion.",
                )
            return make_text_response("Shift 3 verifier rejected draft with remediation feedback.")

        if phase == "shift_4_worker_remediate":
            if role != "worker_subagent":
                return make_tool_call_response(
                    "transfer_to_agent", agent_name="worker_subagent"
                )
            if ins.response_for("claim_ready_task") is None:
                return make_tool_call_response(
                    "claim_ready_task", worker_id="worker_subagent"
                )
            if ins.response_for("submit_task_for_verification") is None:
                return make_tool_call_response(
                    "submit_task_for_verification",
                    task_id=state_tracker["task_id"],
                    worker_id="worker_subagent",
                    output_json=json.dumps(
                        {"tests_green": True, "rollback_plan": "kubectl rollout undo deploy/auth"}
                    ),
                )
            return make_text_response("Shift 4 remediated output and submitted for verification.")

        if phase == "shift_5_verifier_approve":
            if role != "verifier_subagent":
                return make_tool_call_response(
                    "transfer_to_agent", agent_name="verifier_subagent"
                )
            if ins.response_for("verify_task_against_criteria") is None:
                return make_tool_call_response(
                    "verify_task_against_criteria",
                    task_id=state_tracker["task_id"],
                    evaluator_id="verifier_subagent",
                    criteria_results_json=json.dumps(
                        {"tests_green": True, "rollback_plan_attached": True}
                    ),
                )
            if ins.response_for("finalize_goal_status") is None:
                return make_tool_call_response(
                    "finalize_goal_status",
                    goal_id=state_tracker["goal_id"],
                    status="COMPLETED",
                )
            return make_text_response("Shift 5 verified all criteria and completed goal.")

        return make_text_response("done")

    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "shifts_db",
        app_name="shift_orchestrator",
        model=ScriptedAdkLlm(_decider),
        security_config=security_config,
        base_retry_delay_sec=0.01,
    )
    await harness.start(start_daemons=False)
    try:
        with principal_context(tenant_a_operator):
            r1 = await harness.run_turn(
                user_message="Initialize OIDC v2 upgrade", session_id="s1"
            )
            assert r1.status == "completed"
            goal_id = state_tracker["goal_id"]
            task_id = state_tracker["task_id"]

            state_tracker["phase"] = "shift_2_worker_draft"
            r2 = await harness.run_turn(user_message="Run worker shift", session_id="s2")
            assert r2.status == "completed"
            t_awaiting = await harness.ops.get_task(task_id)
            assert t_awaiting.status == TaskStatus.AWAITING_VERIFICATION

            state_tracker["phase"] = "shift_3_verifier_reject"
            r3 = await harness.run_turn(user_message="Verify task output", session_id="s3")
            assert r3.status == "completed"
            t_rejected = await harness.ops.get_task(task_id)
            assert t_rejected.status == TaskStatus.RETRY_SCHEDULED
            assert t_rejected.checkpoint["remediation_history"][0]["hint"].startswith(
                "Attach explicit rollback"
            )

            await asyncio.sleep(0.03)
            state_tracker["phase"] = "shift_4_worker_remediate"
            r4 = await harness.run_turn(
                user_message="Remediate task output", session_id="s4"
            )
            assert r4.status == "completed"

            state_tracker["phase"] = "shift_5_verifier_approve"
            r5 = await harness.run_turn(
                user_message="Independently verify and finalize goal", session_id="s5"
            )
            assert r5.status == "completed"

            t_final = await harness.ops.get_task(task_id)
            assert t_final.status == TaskStatus.COMPLETED
            assert t_final.verification_report is not None
            assert t_final.verification_report.passed is True
            assert t_final.verification_report.evaluated_by == "verifier_subagent"

            g_final = await harness.ops.get_goal(goal_id)
            assert g_final.status == GoalStatus.COMPLETED
    finally:
        await harness.stop()


async def test_native_adk_hitl_long_running_tool_pause_and_resume(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    def _decider(ins: LlmTurnInspector) -> Any:
        approval = ins.response_for("request_human_approval")
        if approval is None:
            return make_tool_call_response(
                "request_human_approval",
                action_summary="Promote checkout-service v3.2.0 to production",
                risk_level="critical",
                payload_json=json.dumps({"service": "checkout-service", "version": "3.2.0"}),
            )
        if approval.get("status") == "pending_human_approval":
            return make_text_response(
                f"Paused awaiting human approval on ticket {approval['ticket_id']}."
            )
        if approval.get("approved") is True:
            return make_text_response(
                f"Deployment executed under approved ticket {approval['ticket_id']} by {approval['decided_by']}."
            )
        return make_text_response("Deployment aborted due to rejection.")

    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "hitl_db",
        app_name="release_orchestrator",
        model=ScriptedAdkLlm(_decider),
        security_config=security_config,
    )
    await harness.start(start_daemons=False)
    try:
        with principal_context(tenant_a_operator):
            paused = await harness.run_turn(
                user_message="Deploy checkout-service v3.2.0 to production",
                session_id="sess_release_hitl",
            )
            assert paused.status == "input_required"
            assert len(paused.pending_approvals) == 1
            ticket_id = paused.pending_approvals[0].ticket_id
            assert ticket_id is not None

            stored_ticket = await harness.ops.get_hitl_ticket(ticket_id)
            assert stored_ticket.status == ApprovalStatus.PENDING

            decided_ticket, resumed_run = await harness.decide_and_resume_hitl(
                ticket_id=ticket_id,
                approved=True,
                note="Change Advisory Board approved",
            )
            assert decided_ticket.status == ApprovalStatus.APPROVED
            assert decided_ticket.decided_by == tenant_a_operator.subject
            assert resumed_run is not None
            assert resumed_run.status == "completed"
            assert f"approved ticket {ticket_id}" in resumed_run.final_text
    finally:
        await harness.stop()


async def test_dynamic_mcp_stdio_server_registration_allowlist_and_execution(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    mcp_script = Path(__file__).resolve().parent / "fixtures_mcp_server.py"

    def _decider(ins: LlmTurnInspector) -> Any:
        burn = ins.response_for("sre_mcp__compute_slo_burn_rate")
        if burn is None:
            return make_tool_call_response(
                "sre_mcp__compute_slo_burn_rate",
                error_count=75,
                error_budget=100,
            )
        return make_text_response(f"MCP burn result: {json.dumps(burn)}")

    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "mcp_db",
        app_name="mcp_orchestrator",
        model=ScriptedAdkLlm(_decider),
        security_config=security_config,
    )
    await harness.start(start_daemons=False)
    try:
        with principal_context(tenant_a_operator):
            await harness.ops.register_mcp_server(
                app_name=harness.app_name,
                server_name="sre_mcp",
                description="SRE SLO Burn Rate MCP Server",
                transport=McpTransportKind.STDIO,
                command=sys.executable,
                args=[str(mcp_script)],
                allowed_tools=["compute_slo_burn_rate"],
                timeout_seconds=20.0,
            )
            probe = await harness.mcp_toolset.probe_server(
                tenant_id=tenant_a_operator.tenant_id,
                server_name="sre_mcp",
            )
            assert probe["healthy"] is True
            # Verify `secret_admin_wipe` was filtered out by `allowed_tools`!
            assert probe["tools"] == ["sre_mcp__compute_slo_burn_rate"]

            res = await harness.run_turn(
                user_message="Compute SLO burn rate for 75 errors out of 100 budget",
                session_id="sess_mcp",
            )
            assert res.status == "completed"
            assert "0.75" in res.final_text
            assert "warning" in res.final_text
    finally:
        await harness.stop()


async def test_live_two_server_a2a_delegation_durable_tasks_and_cycle_guard(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    port = 18891

    # Downstream Specialist A2A Harness
    specialist_harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "a2a_specialist",
        app_name="billing_specialist",
        model=ScriptedAdkLlm(
            lambda ins: make_text_response(
                f"Specialist reconciled invoice ledger for: {ins.last_user_text()}"
            )
        ),
        security_config=HarnessSecurityConfig(
            require_auth=False, local_dev_tenant_id="tenant_a"
        ),
    )
    a2a_asgi = await specialist_harness.build_a2a_asgi_app(
        tenant_id="tenant_a",
        host="127.0.0.1",
        port=port,
        protocol="http",
    )

    delegated_once = False

    def _orch_decider(_ins: LlmTurnInspector) -> Any:
        nonlocal delegated_once
        if not delegated_once:
            delegated_once = True
            return make_tool_call_response("transfer_to_agent", agent_name="billing_specialist")
        return make_text_response("Delegation completed.")

    orchestrator = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "a2a_orchestrator",
        app_name="front_orchestrator",
        model=ScriptedAdkLlm(_orch_decider),
        security_config=security_config,
        a2a_http_transport=httpx.ASGITransport(app=a2a_asgi),
    )
    await orchestrator.start(start_daemons=False)
    try:
        async with a2a_asgi.router.lifespan_context(a2a_asgi):
            card_url = f"http://127.0.0.1:{port}/.well-known/agent-card.json"
            with principal_context(tenant_a_operator):
                await orchestrator.ops.register_a2a_agent(
                    app_name=orchestrator.app_name,
                    agent_name="billing_specialist",
                    description="Remote A2A specialist for invoice and ledger reconciliation",
                    agent_card_url=card_url,
                    max_hop_budget=3,
                )
                probed = await orchestrator.a2a_registry.probe_agent_health(
                    tenant_id=tenant_a_operator.tenant_id,
                    app_name=orchestrator.app_name,
                    agent_name="billing_specialist",
                )
                assert probed.healthy is True

                # Real A2A JSON-RPC wire delegation over ASGI transport
                res = await orchestrator.run_turn(
                    user_message="Reconcile Q4 enterprise invoices",
                    session_id="sess_a2a_1",
                )
                assert res.status == "completed"
                assert "Specialist reconciled invoice ledger" in res.final_text

                # Confirm remote A2A task was persisted in specialist's DurableA2aTaskStore!
                persisted_tasks = await specialist_harness.a2a_task_store.list(
                    a2a_pb2.ListTasksRequest(page_size=10)
                )
                assert persisted_tasks.total_size >= 1

                # Adversarial cycle detection: if `billing_specialist` is already on the call path, block loop!
                delegated_once = False
                with a2a_call_path_context(("billing_specialist", "front_orchestrator")):
                    with pytest.raises(CycleDetectedError, match="cycle blocked"):
                        await orchestrator.run_turn(
                            user_message="Loop back into billing_specialist",
                            session_id="sess_a2a_cycle",
                        )
    finally:
        await orchestrator.stop()
        await specialist_harness.stop()
