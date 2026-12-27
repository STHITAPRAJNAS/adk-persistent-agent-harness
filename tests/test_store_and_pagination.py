from __future__ import annotations

import asyncio
from pathlib import Path

from a2a.types import a2a_pb2
import pytest

from adk_persistent_harness import (
    DurableA2aTaskStore,
    DurablePostgresControlStore,
    DurableSqliteControlStore,
    GoalRecord,
    POSTGRES_RLS_DDL,
    StaleControlRevisionError,
    TaskRecord,
    TaskStatus,
)


async def test_sqlite_limit_plus_one_truncation_and_cas_locking(tmp_path: Path) -> None:
    store = DurableSqliteControlStore(tmp_path / "control.sqlite3")
    await store.initialize()
    try:
        g1 = await store.upsert_goal(
            GoalRecord(
                tenant_id="t_alpha",
                app_name="ops_app",
                user_id="u1",
                title="Goal 1",
                objective="Obj 1",
            ),
            expected_revision=0,
        )
        assert g1.revision == 1

        # Stale CAS update at revision 0 must fail loudly
        with pytest.raises(StaleControlRevisionError):
            await store.upsert_goal(g1, expected_revision=0)

        await store.upsert_goal(
            GoalRecord(
                tenant_id="t_alpha",
                app_name="ops_app",
                user_id="u1",
                title="Goal 2",
                objective="Obj 2",
            )
        )
        await store.upsert_goal(
            GoalRecord(
                tenant_id="t_alpha",
                app_name="ops_app",
                user_id="u1",
                title="Goal 3",
                objective="Obj 3",
            )
        )
        # Other tenant record must never bleed into t_alpha results
        await store.upsert_goal(
            GoalRecord(
                tenant_id="t_beta",
                app_name="ops_app",
                user_id="u2",
                title="Other Tenant Goal",
                objective="Isolated",
            )
        )

        page_2 = await store.list_goals("t_alpha", app_name="ops_app", limit=2)
        assert len(page_2.items) == 2
        assert page_2.truncated is True

        page_3 = await store.list_goals("t_alpha", app_name="ops_app", limit=3)
        assert len(page_3.items) == 3
        assert page_3.truncated is False
        assert all(item.tenant_id == "t_alpha" for item in page_3.items)
    finally:
        await store.close()


async def test_concurrent_task_lease_claiming_and_dag_promotion(tmp_path: Path) -> None:
    store = DurableSqliteControlStore(tmp_path / "leases.sqlite3")
    await store.initialize()
    try:
        t_root_a = await store.upsert_task(
            TaskRecord(
                goal_id="g_dag",
                tenant_id="t_alpha",
                app_name="ops_app",
                user_id="u1",
                title="Root A",
                instruction="Step A",
                status=TaskStatus.READY,
                priority=8,
            )
        )
        t_root_b = await store.upsert_task(
            TaskRecord(
                goal_id="g_dag",
                tenant_id="t_alpha",
                app_name="ops_app",
                user_id="u1",
                title="Root B",
                instruction="Step B",
                status=TaskStatus.READY,
                priority=6,
            )
        )
        t_child = await store.upsert_task(
            TaskRecord(
                goal_id="g_dag",
                tenant_id="t_alpha",
                app_name="ops_app",
                user_id="u1",
                title="Dependent Child",
                instruction="Step C after A and B",
                depends_on=[t_root_a.task_id, t_root_b.task_id],
                status=TaskStatus.PENDING,
            )
        )

        # 8 concurrent workers race to claim 2 ready root tasks
        claims = await asyncio.gather(
            *[
                store.claim_next_ready_task(
                    tenant_id="t_alpha",
                    app_name="ops_app",
                    worker_id=f"worker_{idx}",
                    lease_seconds=30.0,
                )
                for idx in range(8)
            ]
        )
        non_null = [c for c in claims if c is not None]
        assert len(non_null) == 2
        assert {c.task_id for c in non_null} == {t_root_a.task_id, t_root_b.task_id}
        assert len({c.lease_owner for c in non_null}) == 2

        # Completing only Root A must NOT prematurely promote Dependent Child
        await store.upsert_task(
            non_null[0].model_copy(deep=True, update={"status": TaskStatus.COMPLETED})
        )
        promoted_partial = await store.promote_dependents_if_ready("t_alpha", "g_dag")
        assert promoted_partial == 0

        # Completing Root B as well promotes Dependent Child -> READY
        await store.upsert_task(
            non_null[1].model_copy(deep=True, update={"status": TaskStatus.COMPLETED})
        )
        promoted_all = await store.promote_dependents_if_ready("t_alpha", "g_dag")
        assert promoted_all == 1
        refreshed_child = await store.get_task("t_alpha", t_child.task_id)
        assert refreshed_child is not None
        assert refreshed_child.status == TaskStatus.READY
    finally:
        await store.close()


async def test_durable_a2a_task_store_survives_restart_and_paginates(tmp_path: Path) -> None:
    db_file = tmp_path / "a2a_tasks.sqlite3"
    a2a_store = DurableA2aTaskStore(db_file)
    await a2a_store.initialize()
    for idx in range(3):
        proto_task = a2a_pb2.Task(
            id=f"a2a_task_{idx}",
            context_id="ctx_release_42",
            status=a2a_pb2.TaskStatus(state=a2a_pb2.TASK_STATE_INPUT_REQUIRED),
        )
        await a2a_store.save(proto_task)
    await a2a_store.close()

    # Re-open store from disk (simulating pod restart)
    reopened = DurableA2aTaskStore(db_file)
    await reopened.initialize()
    try:
        loaded = await reopened.get("a2a_task_1")
        assert loaded is not None
        assert loaded.id == "a2a_task_1"
        assert loaded.context_id == "ctx_release_42"
        assert loaded.status.state == a2a_pb2.TASK_STATE_INPUT_REQUIRED

        page_1 = await reopened.list(
            a2a_pb2.ListTasksRequest(context_id="ctx_release_42", page_size=2)
        )
        assert len(page_1.tasks) == 2
        assert page_1.total_size == 3
        assert page_1.next_page_token == "2"

        page_2 = await reopened.list(
            a2a_pb2.ListTasksRequest(
                context_id="ctx_release_42",
                page_size=2,
                page_token=page_1.next_page_token,
            )
        )
        assert len(page_2.tasks) == 1
        assert page_2.next_page_token == ""
    finally:
        await reopened.close()


async def test_postgres_rls_store_validation_and_live_integration_when_online() -> None:
    import os

    assert "FORCE ROW LEVEL SECURITY" in POSTGRES_RLS_DDL
    assert "FOR UPDATE SKIP LOCKED" in open(
        Path(__file__).resolve().parent.parent / "src" / "adk_persistent_harness" / "postgres_store.py",
        encoding="utf-8",
    ).read()

    with pytest.raises(ValueError, match="valid 'postgresql://' DSN"):
        DurablePostgresControlStore("sqlite:///wrong.db")

    dsn = os.environ.get("HARNESS_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("HARNESS_TEST_POSTGRES_DSN not set; skipping live PostgreSQL RLS integration check.")

    pg_store = DurablePostgresControlStore(dsn)
    await pg_store.initialize()
    try:
        saved = await pg_store.upsert_goal(
            GoalRecord(
                tenant_id="pg_t1",
                app_name="pg_app",
                user_id="pg_user",
                title="PG Goal",
                objective="Verify FORCE RLS",
            )
        )
        assert await pg_store.get_goal("pg_t2", saved.goal_id) is None
        loaded = await pg_store.get_goal("pg_t1", saved.goal_id)
        assert loaded is not None and loaded.goal_id == saved.goal_id
    finally:
        await pg_store.close()
