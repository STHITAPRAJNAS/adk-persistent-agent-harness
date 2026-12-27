from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from httpx import ASGITransport, AsyncClient
import pytest

from adk_persistent_harness import (
    ApprovalStatus,
    ChannelWatchMode,
    CronExpression,
    DurableSqliteControlStore,
    GoalStatus,
    HarnessAuthorizationError,
    HarnessPrincipal,
    HarnessRole,
    HarnessSecurityConfig,
    PersistentAgentHarness,
    PersistentSchedulerDaemon,
    RemotePersistentHarnessClient,
    TaskRecoverySupervisor,
    TaskStatus,
    TriggerKind,
    create_harness_fastapi_app,
    mint_harness_jwt,
    principal_context,
)

from .conftest import (
    TEST_JWT_SECRET,
    LlmTurnInspector,
    ScriptedAdkLlm,
    make_text_response,
    make_tool_call_response,
)


def test_cron_expression_evaluation_and_validation() -> None:
    # Friday 2026-12-25 07:30 UTC -> next weekday 08:15 UTC is 2026-12-25 08:15 UTC
    fri_0730 = datetime(2026, 12, 25, 7, 30, tzinfo=timezone.utc).timestamp()
    cron = CronExpression("15 8 * * 1-5")
    next_ts = cron.next_after(fri_0730)
    assert datetime.fromtimestamp(next_ts, tz=timezone.utc) == datetime(
        2026, 12, 25, 8, 15, tzinfo=timezone.utc
    )

    # Friday 2026-12-25 09:00 UTC -> skips Saturday/Sunday to Monday 2026-12-28 08:15 UTC
    fri_0900 = datetime(2026, 12, 25, 9, 0, tzinfo=timezone.utc).timestamp()
    next_mon = cron.next_after(fri_0900)
    assert datetime.fromtimestamp(next_mon, tz=timezone.utc) == datetime(
        2026, 12, 28, 8, 15, tzinfo=timezone.utc
    )

    with pytest.raises(ValueError):
        CronExpression("99 * * * *")
    with pytest.raises(ValueError):
        CronExpression("* * *")


async def test_concurrent_scheduler_cas_single_fire_and_quiet_heartbeat_suppression(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    quiet_mode = True
    dispatch_count = 0

    def _decider(_ins: object) -> object:
        nonlocal dispatch_count
        dispatch_count += 1
        if quiet_mode:
            return make_text_response("[quiet] no milestone changes")
        return make_text_response("Milestone reached: 100% shards healthy!")

    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "sched_db",
        app_name="heartbeat_agent",
        model=ScriptedAdkLlm(_decider),
        security_config=security_config,
    )
    await harness.start(start_daemons=False)
    try:
        base_now = 1_800_000_000.0
        with principal_context(tenant_a_operator):
            goal = await harness.ops.create_goal(
                app_name=harness.app_name,
                title="Monitor Shard Rebalance",
                objective="Track shard rebalance to completion",
            )
            await harness.ops.register_channel(
                app_name=harness.app_name,
                surface="slack",
                external_channel_ref="#sre-alerts",
                watch_mode=ChannelWatchMode.WATCH_ALL,
                webhook_url="https://hooks.slack.example/services/T1/B1/X",
            )
            sched = await harness.ops.create_schedule(
                app_name=harness.app_name,
                name="hourly-goal-heartbeat",
                trigger_kind=TriggerKind.HEARTBEAT,
                interval_seconds=60.0,
                goal_id=goal.goal_id,
                prompt_payload="__heartbeat__",
                quiet_if_noop=True,
                now_epoch=base_now,
            )

        # 5 concurrent scheduler instances race at base_now + 61s -> CAS allows only 1 fire!
        replica_daemons = [
            PersistentSchedulerDaemon(
                store=harness.store,
                dispatch_fn=harness._dispatch_scheduled_turn,
                memory_bridge=harness.memory_bridge,
                telemetry=harness.telemetry,
            )
            for _ in range(5)
        ]
        results = await asyncio.gather(
            *[d.tick_once(now_epoch=base_now + 61.0) for d in replica_daemons]
        )
        fired_outcomes = [item for batch in results for item in batch]
        assert len(fired_outcomes) == 1
        assert fired_outcomes[0]["status"] == "quiet_noop"
        assert fired_outcomes[0]["notified_channels"] == 0
        assert dispatch_count == 1

        # Verify zero outbound notifications were queued during `[quiet]` heartbeat
        due_out = await harness.store.list_due_outbound_deliveries()
        assert len(due_out.items) == 0

        # Next tick when milestone is reached (`quiet_mode = False`) enqueues outbound delivery!
        quiet_mode = False
        second_tick = await harness.scheduler.tick_once(now_epoch=base_now + 125.0)
        assert len(second_tick) == 1
        assert second_tick[0]["status"] == "executed"
        assert second_tick[0]["notified_channels"] == 1
        due_out_2 = await harness.store.list_due_outbound_deliveries()
        assert len(due_out_2.items) == 1
        assert "Milestone reached" in due_out_2.items[0].payload["text"]
        _ = sched
    finally:
        await harness.stop()


async def test_auto_recovery_retries_dlq_hitl_escalation_and_zombie_lease_reclamation(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    store = DurableSqliteControlStore(tmp_path / "rec.sqlite3")
    await store.initialize()
    supervisor = TaskRecoverySupervisor(store=store, base_retry_delay_sec=5.0)
    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "rec_harness",
        app_name="rec_agent",
        model=ScriptedAdkLlm(lambda _ins: make_text_response("ok")),
        security_config=security_config,
        base_retry_delay_sec=5.0,
    )
    await harness.start(start_daemons=False)
    try:
        now = 1_800_000_000.0
        with principal_context(tenant_a_operator):
            goal = await harness.ops.create_goal(
                app_name=harness.app_name,
                title="Sync Warehouse Catalog",
                objective="Ingest Delta metadata",
            )
            task = await harness.ops.create_task(
                app_name=harness.app_name,
                title="Fetch Unity Catalog page",
                instruction="Call UC API",
                goal_id=goal.goal_id,
                max_attempts=2,
            )

            # Attempt 1 acquires a 10s lease, then worker crashes (lease expires at now + 10)
            claimed_1 = await harness.store.claim_next_ready_task(
                tenant_id=tenant_a_operator.tenant_id,
                app_name=harness.app_name,
                worker_id="crashed_pod_1",
                lease_seconds=10.0,
                now_epoch=now,
            )
            assert claimed_1 is not None
            assert claimed_1.attempt_count == 1

            # Recovery sweep at now + 15 detects expired zombie lease and schedules retry
            sweep = await harness.recovery_supervisor.sweep_expired_leases_and_slas(
                now_epoch=now + 15.0
            )
            assert sweep["reclaimed_tasks"] == [task.task_id]

            after_reclaim = await harness.ops.get_task(task.task_id)
            assert after_reclaim.status == TaskStatus.RETRY_SCHEDULED
            assert after_reclaim.lease_owner is None

            # Attempt 2 runs after backoff and hits another transient timeout -> exhausts max_attempts=2 -> DEAD_LETTER + HITL ticket!
            claimed_2 = await harness.store.claim_next_ready_task(
                tenant_id=tenant_a_operator.tenant_id,
                app_name=harness.app_name,
                worker_id="pod_2",
                lease_seconds=30.0,
                now_epoch=now + 100.0,
            )
            assert claimed_2 is not None
            assert claimed_2.attempt_count == 2

            dead = await harness.recovery_supervisor.handle_task_failure(
                claimed_2,
                TimeoutError("Upstream gateway 504 timeout"),
                now_epoch=now + 105.0,
            )
            assert dead.status == TaskStatus.DEAD_LETTER
            assert dead.hitl_ticket_id is not None

            # Parent goal automatically marked BLOCKED and HITL ticket is PENDING
            blocked_goal = await harness.ops.get_goal(goal.goal_id)
            assert blocked_goal.status == GoalStatus.BLOCKED
            ticket = await harness.ops.get_hitl_ticket(dead.hitl_ticket_id)
            assert ticket.status == ApprovalStatus.PENDING

            # Operator re-queues remediated DLQ task -> goal unblocks back to ACTIVE
            requeued = await harness.ops.retry_dead_letter_task(
                task_id=task.task_id,
                remediation_note="Increased upstream timeout and verified endpoint",
            )
            assert requeued.status == TaskStatus.READY
            assert requeued.attempt_count == 0
            unblocked_goal = await harness.ops.get_goal(goal.goal_id)
            assert unblocked_goal.status == GoalStatus.ACTIVE
            _ = supervisor
    finally:
        await harness.stop()
        await store.close()


async def test_autonomous_schedule_planning_adaptive_backoff_goal_retire_and_human_lock(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
    tenant_a_caller_only: HarnessPrincipal,
) -> None:
    """
    Verifies both Autonomous Self-Scheduling AND Human Schedule Governance:
      1. `scheduler_subagent` calls `auto_plan_goal_schedules`, automatically determining a
         `300s` adaptive Heartbeat (`priority=9`) + an app-level `AUTO_DREAM` consolidation
         schedule for a 2-task goal (idempotent on repeated runs).
      2. Consecutive `[quiet]` fires adaptively double the heartbeat interval (`300s -> 600s -> 1200s`),
         and an actionable milestone immediately snaps it back to `300s`.
      3. Completing the Goal automatically retires (`enabled=False`) its auto-managed heartbeat.
      4. Humans can create schedules via REST (`/v1/schedules`) and Central MCP (`/mcp/`), and
         `locked_by_human=True` schedules fail closed (`403` / `HarnessAuthorizationError`) if an
         autonomous `AGENT_CALLER` tries to pause, edit, or delete them.
    """
    heartbeat_reply = {"text": "[quiet]"}

    def _decider(ins: LlmTurnInspector) -> object:
        user_txt = ins.last_user_text()
        if "__heartbeat__" in user_txt:
            return make_text_response(heartbeat_reply["text"])
        if ins.active_agent_role() == "scheduler_subagent":
            if ins.response_for("auto_plan_goal_schedules") is None:
                return make_tool_call_response("auto_plan_goal_schedules")
            return make_text_response("Autonomously planned and provisioned goal schedules.")
        if "auto-manage schedules" in user_txt.lower():
            return make_tool_call_response(
                "transfer_to_agent", agent_name="scheduler_subagent"
            )
        return make_text_response("ok")

    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "auto_sched_db",
        app_name="self_scheduling_orchestrator",
        model=ScriptedAdkLlm(_decider),
        security_config=security_config,
    )
    app = create_harness_fastapi_app(
        harness,
        start_daemons_on_startup=False,
        mount_a2a=False,
        mount_mcp_orchestrator=True,
    )

    base_now = 1_900_000_000.0
    async with app.router.lifespan_context(app):
        with principal_context(tenant_a_operator):
            goal = await harness.ops.create_goal(
                app_name=harness.app_name,
                title="Roll Out Global Fraud Engine",
                objective="Migrate 2 regional clusters with zero packet loss",
                priority=9,
            )
            t1 = await harness.ops.create_task(
                app_name=harness.app_name,
                title="Migrate US-East",
                instruction="Cutover us-east-1",
                goal_id=goal.goal_id,
            )
            t2 = await harness.ops.create_task(
                app_name=harness.app_name,
                title="Migrate EU-West",
                instruction="Cutover eu-west-1",
                goal_id=goal.goal_id,
            )

            # 1. Agent autonomously determines & provisions schedules via `scheduler_subagent`
            turn_res = await harness.run_turn(
                user_message="Please auto-manage schedules for our active goals",
                session_id="sess_auto_sched",
            )
            assert turn_res.status == "completed"
            assert "auto_plan_goal_schedules" in turn_res.invoked_tools

            # Second reconciliation is 100% idempotent (0 duplicates)
            second_plan = await harness.ops.reconcile_goal_schedules(
                app_name=harness.app_name, goal_id=goal.goal_id
            )
            assert second_plan["created_schedules"] == []

            sched_page = await harness.ops.list_schedules(app_name=harness.app_name)
            kinds = {s.trigger_kind: s for s in sched_page.items}
            assert TriggerKind.HEARTBEAT in kinds
            assert TriggerKind.AUTO_DREAM in kinds

            hb = kinds[TriggerKind.HEARTBEAT]
            assert hb.auto_managed is True
            assert hb.adaptive_backoff_enabled is True
            assert hb.auto_retire_on_goal_complete is True
            assert hb.interval_seconds == 300.0
            assert hb.max_interval_seconds == 1800.0

            # Pin `next_fire_epoch` to deterministic clock for adaptive backoff test
            hb = await harness.store.upsert_schedule(
                hb.model_copy(deep=True, update={"next_fire_epoch": base_now + 300.0})
            )

        # 2. Adaptive `[quiet]` backoff: quiet #1 keeps 300s, quiet #2 backs off -> 600s, quiet #3 -> 1200s
        await harness.scheduler.tick_once(now_epoch=base_now + 305.0)
        hb_q1 = await harness.store.get_schedule("tenant_a", hb.schedule_id)
        assert hb_q1 is not None and hb_q1.interval_seconds == 300.0
        assert hb_q1.consecutive_quiet_fires == 1

        await harness.scheduler.tick_once(now_epoch=base_now + 610.0)
        hb_q2 = await harness.store.get_schedule("tenant_a", hb.schedule_id)
        assert hb_q2 is not None and hb_q2.interval_seconds == 600.0
        assert hb_q2.consecutive_quiet_fires == 2

        await harness.scheduler.tick_once(now_epoch=base_now + 1220.0)
        hb_q3 = await harness.store.get_schedule("tenant_a", hb.schedule_id)
        assert hb_q3 is not None and hb_q3.interval_seconds == 1200.0
        assert hb_q3.consecutive_quiet_fires == 3

        # Actionable milestone fires -> interval immediately snaps back to 300s!
        heartbeat_reply["text"] = "US-East cutover reached 100% traffic!"
        await harness.scheduler.tick_once(now_epoch=base_now + 2430.0)
        hb_snap = await harness.store.get_schedule("tenant_a", hb.schedule_id)
        assert hb_snap is not None and hb_snap.interval_seconds == 300.0
        assert hb_snap.consecutive_quiet_fires == 0

        # 3. Completing tasks & Goal automatically retires the goal's auto-managed heartbeat!
        with principal_context(tenant_a_operator):
            for tk in (t1, t2):
                claimed = await harness.ops.claim_next_task(
                    app_name=harness.app_name, worker_id="worker_subagent"
                )
                assert claimed is not None
                await harness.ops.submit_task_output(
                    task_id=claimed.task_id,
                    worker_id="worker_subagent",
                    output_payload={"done": True},
                )
                _ = tk
            await harness.ops.update_goal_status(
                goal_id=goal.goal_id, status=GoalStatus.COMPLETED
            )
            retired_hb = await harness.store.get_schedule("tenant_a", hb.schedule_id)
            assert retired_hb is not None and retired_hb.enabled is False

        # 4. Human creates a `locked_by_human=True` schedule via REST + Central MCP; agent cannot tamper with it!
        human_tok = mint_harness_jwt(
            secret=TEST_JWT_SECRET,
            subject=tenant_a_operator.subject,
            tenant_id=tenant_a_operator.tenant_id,
            roles=[HarnessRole.TENANT_OPERATOR, HarnessRole.HUMAN_APPROVER],
        )
        agent_tok = mint_harness_jwt(
            secret=TEST_JWT_SECRET,
            subject=tenant_a_caller_only.subject,
            tenant_id=tenant_a_caller_only.tenant_id,
            roles=[HarnessRole.AGENT_CALLER],
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost:8000"
        ) as client:
            # Human creates a locked weekday compliance cron via HTTP REST
            r_human_create = await client.post(
                "/v1/schedules",
                headers={"Authorization": f"Bearer {human_tok}"},
                json={
                    "name": "sox-daily-8am-audit",
                    "trigger_kind": "CRON",
                    "cron_expr": "0 8 * * 1-5",
                    "prompt_payload": "Run daily SOX ledger reconciliation",
                    "locked_by_human": True,
                },
            )
            assert r_human_create.status_code == 200
            locked_id = r_human_create.json()["schedule_id"]
            assert r_human_create.json()["locked_by_human"] is True

            # Autonomous AGENT_CALLER can create & delete its own schedule over Central MCP (`/mcp/`)
            agent_mcp = RemotePersistentHarnessClient(
                "http://localhost:8000",
                bearer_token=agent_tok,
                http_client=client,
            )
            agent_sched = await agent_mcp.mcp_call_tool(
                "harness_create_schedule",
                {
                    "name": "agent-temp-canary-poll",
                    "trigger_kind": "INTERVAL",
                    "interval_seconds": 180.0,
                    "prompt_payload": "Check canary metrics",
                },
            )
            assert agent_sched["created_by_kind"] == "agent"
            del_own = await agent_mcp.mcp_call_tool(
                "harness_delete_schedule",
                {"schedule_id": agent_sched["schedule_id"]},
            )
            assert del_own["deleted"] is True

            # Adversarial check: AGENT_CALLER trying to pause or delete the human-locked schedule MUST fail closed (403 / MCP error)!
            r_agent_pause = await client.patch(
                f"/v1/schedules/{locked_id}",
                headers={"Authorization": f"Bearer {agent_tok}"},
                json={"enabled": False},
            )
            assert r_agent_pause.status_code == 403

            with pytest.raises(RuntimeError, match="locked_by_human=True"):
                await agent_mcp.mcp_call_tool(
                    "harness_delete_schedule",
                    {"schedule_id": locked_id},
                )

            with principal_context(tenant_a_caller_only):
                with pytest.raises(HarnessAuthorizationError, match="locked_by_human=True"):
                    await harness.ops.delete_schedule(schedule_id=locked_id)

            # Human operator can pause and delete their locked schedule cleanly
            r_human_del = await client.delete(
                f"/v1/schedules/{locked_id}",
                headers={"Authorization": f"Bearer {human_tok}"},
            )
            assert r_human_del.status_code == 200
            assert r_human_del.json()["deleted"] is True
