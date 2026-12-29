from __future__ import annotations

import time
from typing import Any

from a2a.server.context import ServerCallContext
from a2a.server.tasks import TaskStore
from a2a.types import a2a_pb2
import asyncpg
from google.protobuf import json_format

from .models import (
    ApprovalStatus,
    ChannelSubscriptionRecord,
    DomainGroupRecord,
    GoalRecord,
    GoalStatus,
    HitlTicketRecord,
    InboundChannelEventRecord,
    OutboundDeliveryRecord,
    PaginatedList,
    ProgressLedgerEntry,
    RegisteredA2aAgentRecord,
    RegisteredMcpServerRecord,
    ScheduleRecord,
    TaskRecord,
    TaskStatus,
)
from .security import StaleControlRevisionError, get_current_harness_principal
from .store import ControlPlaneStorePort, _paginate

POSTGRES_RLS_DDL = """
CREATE TABLE IF NOT EXISTS harness_goals (
    goal_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    priority INTEGER NOT NULL,
    revision INTEGER NOT NULL,
    updated_at_epoch DOUBLE PRECISION NOT NULL,
    payload_json JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS harness_tasks (
    task_id TEXT PRIMARY KEY,
    goal_id TEXT,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    priority INTEGER NOT NULL,
    next_run_epoch DOUBLE PRECISION NOT NULL,
    lease_owner TEXT,
    lease_expires_epoch DOUBLE PRECISION,
    revision INTEGER NOT NULL,
    updated_at_epoch DOUBLE PRECISION NOT NULL,
    payload_json JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS harness_progress_ledger (
    entry_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    goal_id TEXT,
    task_id TEXT,
    created_at_epoch DOUBLE PRECISION NOT NULL,
    payload_json JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS harness_schedules (
    schedule_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    enabled BOOLEAN NOT NULL,
    next_fire_epoch DOUBLE PRECISION NOT NULL,
    revision INTEGER NOT NULL,
    payload_json JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS harness_hitl_tickets (
    ticket_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    status TEXT NOT NULL,
    sla_expires_epoch DOUBLE PRECISION NOT NULL,
    revision INTEGER NOT NULL,
    created_at_epoch DOUBLE PRECISION NOT NULL,
    payload_json JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS harness_a2a_registry (
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    enabled BOOLEAN NOT NULL,
    updated_at_epoch DOUBLE PRECISION NOT NULL,
    payload_json JSONB NOT NULL,
    PRIMARY KEY (tenant_id, app_name, agent_name)
);
CREATE TABLE IF NOT EXISTS harness_mcp_registry (
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    server_name TEXT NOT NULL,
    enabled BOOLEAN NOT NULL,
    updated_at_epoch DOUBLE PRECISION NOT NULL,
    payload_json JSONB NOT NULL,
    PRIMARY KEY (tenant_id, app_name, server_name)
);
CREATE TABLE IF NOT EXISTS harness_channels (
    channel_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    surface TEXT NOT NULL,
    enabled BOOLEAN NOT NULL,
    payload_json JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS harness_inbound_events (
    tenant_id TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    received_at_epoch DOUBLE PRECISION NOT NULL,
    payload_json JSONB NOT NULL,
    PRIMARY KEY (tenant_id, channel_id, event_id)
);
CREATE TABLE IF NOT EXISTS harness_outbound_deliveries (
    delivery_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    status TEXT NOT NULL,
    next_attempt_epoch DOUBLE PRECISION NOT NULL,
    created_at_epoch DOUBLE PRECISION NOT NULL,
    payload_json JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS harness_domain_groups (
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    domain_id TEXT NOT NULL,
    enabled BOOLEAN NOT NULL,
    revision INTEGER NOT NULL,
    updated_at_epoch DOUBLE PRECISION NOT NULL,
    payload_json JSONB NOT NULL,
    PRIMARY KEY (tenant_id, app_name, domain_id)
);
CREATE TABLE IF NOT EXISTS harness_a2a_tasks (
    task_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    context_id TEXT NOT NULL,
    status_state INTEGER NOT NULL,
    updated_at_epoch DOUBLE PRECISION NOT NULL,
    task_proto_json JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pg_harness_goals_tenant_status
    ON harness_goals (tenant_id, app_name, status, priority DESC, updated_at_epoch DESC);
CREATE INDEX IF NOT EXISTS idx_pg_harness_tasks_ready
    ON harness_tasks (tenant_id, app_name, status, next_run_epoch ASC, priority DESC);
CREATE INDEX IF NOT EXISTS idx_pg_harness_tasks_leases
    ON harness_tasks (status, lease_expires_epoch ASC);
CREATE INDEX IF NOT EXISTS idx_pg_harness_tasks_goal
    ON harness_tasks (tenant_id, goal_id);
CREATE INDEX IF NOT EXISTS idx_pg_harness_ledger_scope
    ON harness_progress_ledger (tenant_id, app_name, created_at_epoch DESC);
CREATE INDEX IF NOT EXISTS idx_pg_harness_schedules_due
    ON harness_schedules (enabled, next_fire_epoch ASC);
CREATE INDEX IF NOT EXISTS idx_pg_harness_hitl_sla
    ON harness_hitl_tickets (status, sla_expires_epoch ASC);
CREATE INDEX IF NOT EXISTS idx_pg_harness_outbound_due
    ON harness_outbound_deliveries (status, next_attempt_epoch ASC);
CREATE INDEX IF NOT EXISTS idx_pg_harness_a2a_ctx
    ON harness_a2a_tasks (tenant_id, context_id, updated_at_epoch DESC);

DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'harness_goals',
        'harness_tasks',
        'harness_progress_ledger',
        'harness_schedules',
        'harness_hitl_tickets',
        'harness_a2a_registry',
        'harness_mcp_registry',
        'harness_channels',
        'harness_inbound_events',
        'harness_outbound_deliveries',
        'harness_domain_groups',
        'harness_a2a_tasks'
    ]
    LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY;', tbl);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY;', tbl);
        EXECUTE format('DROP POLICY IF EXISTS tenant_isolation_policy ON %I;', tbl);
        EXECUTE format(
            'CREATE POLICY tenant_isolation_policy ON %I USING (current_setting(''app.tenant_id'', true) = ''*'' OR tenant_id = current_setting(''app.tenant_id'', true)) WITH CHECK (current_setting(''app.tenant_id'', true) = ''*'' OR tenant_id = current_setting(''app.tenant_id'', true));',
            tbl
        );
    END LOOP;
END $$;
"""


class DurablePostgresControlStore(ControlPlaneStorePort):
    """
    Multi-pod PostgreSQL `ControlPlaneStorePort` using `asyncpg`, `FORCE ROW LEVEL SECURITY`
    (`SELECT set_config('app.tenant_id', $1, true)`), row-level `FOR UPDATE SKIP LOCKED`
    task lease acquisition, optimistic CAS revisions, and `limit + 1` pagination.
    """

    def __init__(
        self,
        dsn: str,
        *,
        min_pool_size: int = 1,
        max_pool_size: int = 10,
        apply_ddl_on_init: bool = True,
    ) -> None:
        if not dsn or not dsn.strip().startswith(("postgres://", "postgresql://")):
            raise ValueError(
                "DurablePostgresControlStore requires a valid 'postgresql://' DSN."
            )
        self.dsn = dsn.strip()
        self.min_pool_size = min_pool_size
        self.max_pool_size = max_pool_size
        self.apply_ddl_on_init = apply_ddl_on_init
        self._pool: asyncpg.Pool | None = None

    async def initialize(self) -> None:
        if self._pool is not None:
            return
        self._pool = await asyncpg.create_pool(
            dsn=self.dsn,
            min_size=self.min_pool_size,
            max_size=self.max_pool_size,
        )
        if self.apply_ddl_on_init:
            async with self._pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT pg_advisory_xact_lock(9942102026)")
                    await conn.execute(POSTGRES_RLS_DDL)

    async def _get_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            await self.initialize()
        assert self._pool is not None
        return self._pool

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def ping(self) -> bool:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            val = await conn.fetchval("SELECT 1")
        return int(val or 0) == 1

    @staticmethod
    def _parse_json(model_cls: Any, raw: Any) -> Any:
        if isinstance(raw, str):
            return model_cls.model_validate_json(raw)
        return model_cls.model_validate(raw)

    async def upsert_goal(
        self, goal: GoalRecord, *, expected_revision: int | None = None
    ) -> GoalRecord:
        pool = await self._get_pool()
        now = time.time()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", goal.tenant_id)
                row = await conn.fetchrow(
                    "SELECT tenant_id, revision FROM harness_goals WHERE goal_id = $1 FOR UPDATE",
                    goal.goal_id,
                )
                cur_rev = int(row["revision"]) if row is not None else 0
                if expected_revision is not None:
                    if (row is None and expected_revision != 0) or (
                        row is not None and cur_rev != expected_revision
                    ):
                        raise StaleControlRevisionError(
                            "goal",
                            goal.goal_id,
                            expected_revision,
                            int(row["revision"]) if row is not None else None,
                        )
                next_rev = cur_rev + 1
                stored = goal.model_copy(
                    deep=True, update={"revision": next_rev, "updated_at_epoch": now}
                )
                await conn.execute(
                    """
                    INSERT INTO harness_goals
                        (goal_id, tenant_id, app_name, user_id, status, priority, revision, updated_at_epoch, payload_json)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb)
                    ON CONFLICT (goal_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        priority = EXCLUDED.priority,
                        revision = EXCLUDED.revision,
                        updated_at_epoch = EXCLUDED.updated_at_epoch,
                        payload_json = EXCLUDED.payload_json
                    """,
                    stored.goal_id,
                    stored.tenant_id,
                    stored.app_name,
                    stored.user_id,
                    stored.status.value,
                    stored.priority,
                    stored.revision,
                    stored.updated_at_epoch,
                    stored.model_dump_json(),
                )
                return stored

    async def get_goal(self, tenant_id: str, goal_id: str) -> GoalRecord | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    "SELECT payload_json FROM harness_goals WHERE goal_id = $1", goal_id
                )
        return self._parse_json(GoalRecord, row["payload_json"]) if row else None

    async def list_goals(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        user_id: str | None = None,
        status: GoalStatus | None = None,
        limit: int = 50,
    ) -> PaginatedList[GoalRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        args: list[Any] = []
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if app_name:
            args.append(app_name)
            clauses.append(f"app_name = ${len(args)}")
        if user_id:
            args.append(user_id)
            clauses.append(f"user_id = ${len(args)}")
        if status is not None:
            args.append(status.value)
            clauses.append(f"status = ${len(args)}")
        args.append(eff_limit + 1)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_goals {where_sql} ORDER BY priority DESC, updated_at_epoch DESC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(GoalRecord, r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[GoalRecord](items=sliced, limit=eff_limit, truncated=truncated)

    async def upsert_task(
        self, task: TaskRecord, *, expected_revision: int | None = None
    ) -> TaskRecord:
        pool = await self._get_pool()
        now = time.time()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", task.tenant_id)
                row = await conn.fetchrow(
                    "SELECT revision FROM harness_tasks WHERE task_id = $1 FOR UPDATE",
                    task.task_id,
                )
                cur_rev = int(row["revision"]) if row is not None else 0
                if expected_revision is not None:
                    if (row is None and expected_revision != 0) or (
                        row is not None and cur_rev != expected_revision
                    ):
                        raise StaleControlRevisionError(
                            "task",
                            task.task_id,
                            expected_revision,
                            int(row["revision"]) if row is not None else None,
                        )
                next_rev = cur_rev + 1
                stored = task.model_copy(
                    deep=True, update={"revision": next_rev, "updated_at_epoch": now}
                )
                await conn.execute(
                    """
                    INSERT INTO harness_tasks
                        (task_id, goal_id, tenant_id, app_name, user_id, status, priority,
                         next_run_epoch, lease_owner, lease_expires_epoch, revision, updated_at_epoch, payload_json)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13::jsonb)
                    ON CONFLICT (task_id) DO UPDATE SET
                        goal_id = EXCLUDED.goal_id,
                        status = EXCLUDED.status,
                        priority = EXCLUDED.priority,
                        next_run_epoch = EXCLUDED.next_run_epoch,
                        lease_owner = EXCLUDED.lease_owner,
                        lease_expires_epoch = EXCLUDED.lease_expires_epoch,
                        revision = EXCLUDED.revision,
                        updated_at_epoch = EXCLUDED.updated_at_epoch,
                        payload_json = EXCLUDED.payload_json
                    """,
                    stored.task_id,
                    stored.goal_id,
                    stored.tenant_id,
                    stored.app_name,
                    stored.user_id,
                    stored.status.value,
                    stored.priority,
                    stored.next_run_epoch,
                    stored.lease_owner,
                    stored.lease_expires_epoch,
                    stored.revision,
                    stored.updated_at_epoch,
                    stored.model_dump_json(),
                )
                return stored

    async def get_task(self, tenant_id: str, task_id: str) -> TaskRecord | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    "SELECT payload_json FROM harness_tasks WHERE task_id = $1", task_id
                )
        return self._parse_json(TaskRecord, row["payload_json"]) if row else None

    async def list_tasks(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        goal_id: str | None = None,
        status: TaskStatus | None = None,
        limit: int = 50,
    ) -> PaginatedList[TaskRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        args: list[Any] = []
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if app_name:
            args.append(app_name)
            clauses.append(f"app_name = ${len(args)}")
        if goal_id:
            args.append(goal_id)
            clauses.append(f"goal_id = ${len(args)}")
        if status is not None:
            args.append(status.value)
            clauses.append(f"status = ${len(args)}")
        args.append(eff_limit + 1)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_tasks {where_sql} ORDER BY priority DESC, updated_at_epoch ASC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(TaskRecord, r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[TaskRecord](items=sliced, limit=eff_limit, truncated=truncated)

    async def promote_dependents_if_ready(self, tenant_id: str, goal_id: str) -> int:
        pool = await self._get_pool()
        now = time.time()
        promoted = 0
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    "SELECT payload_json FROM harness_tasks WHERE tenant_id = $1 AND goal_id = $2 FOR UPDATE",
                    tenant_id,
                    goal_id,
                )
                tasks = {
                    t.task_id: t
                    for t in (self._parse_json(TaskRecord, r["payload_json"]) for r in rows)
                }
                for t in tasks.values():
                    if t.status != TaskStatus.PENDING:
                        continue
                    if all(
                        dep_id in tasks and tasks[dep_id].status == TaskStatus.COMPLETED
                        for dep_id in t.depends_on
                    ):
                        updated = t.model_copy(
                            deep=True,
                            update={
                                "status": TaskStatus.READY,
                                "revision": t.revision + 1,
                                "updated_at_epoch": now,
                            },
                        )
                        await conn.execute(
                            "UPDATE harness_tasks SET status = $1, revision = $2, updated_at_epoch = $3, payload_json = $4::jsonb WHERE task_id = $5",
                            updated.status.value,
                            updated.revision,
                            updated.updated_at_epoch,
                            updated.model_dump_json(),
                            updated.task_id,
                        )
                        promoted += 1
        return promoted

    async def claim_next_ready_task(
        self,
        *,
        tenant_id: str,
        app_name: str | None,
        worker_id: str,
        lease_seconds: float = 60.0,
        now_epoch: float | None = None,
    ) -> TaskRecord | None:
        pool = await self._get_pool()
        now = float(now_epoch if now_epoch is not None else time.time())
        clauses = ["status IN ('READY', 'RETRY_SCHEDULED')", "next_run_epoch <= $1"]
        args: list[Any] = [now]
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if app_name:
            args.append(app_name)
            clauses.append(f"app_name = ${len(args)}")

        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"""
                    SELECT payload_json FROM harness_tasks
                    WHERE {' AND '.join(clauses)}
                    ORDER BY priority DESC, next_run_epoch ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT 25
                    """,
                    *args,
                )
                chosen: TaskRecord | None = None
                for r in rows:
                    cand = self._parse_json(TaskRecord, r["payload_json"])
                    if not cand.depends_on:
                        chosen = cand
                        break
                    cnt = await conn.fetchval(
                        "SELECT COUNT(*) FROM harness_tasks WHERE tenant_id = $1 AND task_id = ANY($2::text[]) AND status = 'COMPLETED'",
                        cand.tenant_id,
                        cand.depends_on,
                    )
                    if int(cnt or 0) == len(set(cand.depends_on)):
                        chosen = cand
                        break
                if chosen is None:
                    return None

                claimed = chosen.model_copy(
                    deep=True,
                    update={
                        "status": TaskStatus.RUNNING,
                        "lease_owner": worker_id,
                        "lease_expires_epoch": now + max(1.0, float(lease_seconds)),
                        "attempt_count": chosen.attempt_count + 1,
                        "revision": chosen.revision + 1,
                        "updated_at_epoch": now,
                    },
                )
                await conn.execute(
                    """
                    UPDATE harness_tasks
                    SET status = $1, lease_owner = $2, lease_expires_epoch = $3,
                        revision = $4, updated_at_epoch = $5, payload_json = $6::jsonb
                    WHERE task_id = $7
                    """,
                    claimed.status.value,
                    claimed.lease_owner,
                    claimed.lease_expires_epoch,
                    claimed.revision,
                    claimed.updated_at_epoch,
                    claimed.model_dump_json(),
                    claimed.task_id,
                )
                return claimed

    async def heartbeat_task_lease(
        self,
        *,
        tenant_id: str,
        task_id: str,
        worker_id: str,
        lease_seconds: float = 60.0,
        checkpoint: dict[str, Any] | None = None,
    ) -> TaskRecord:
        existing = await self.get_task(tenant_id, task_id)
        if existing is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if existing.status != TaskStatus.RUNNING or existing.lease_owner != worker_id:
            raise PermissionError(
                f"Worker '{worker_id}' does not hold active RUNNING lease on task '{task_id}'."
            )
        merged = dict(existing.checkpoint)
        if checkpoint:
            merged.update(checkpoint)
        updated = existing.model_copy(
            deep=True,
            update={
                "lease_expires_epoch": time.time() + max(1.0, float(lease_seconds)),
                "checkpoint": merged,
            },
        )
        return await self.upsert_task(updated, expected_revision=existing.revision)

    async def list_expired_lease_tasks(
        self,
        *,
        tenant_id: str = "*",
        now_epoch: float | None = None,
        limit: int = 50,
    ) -> PaginatedList[TaskRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        now = float(now_epoch if now_epoch is not None else time.time())
        clauses = ["status = 'RUNNING'", "lease_expires_epoch IS NOT NULL", "lease_expires_epoch <= $1"]
        args: list[Any] = [now]
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        args.append(eff_limit + 1)
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_tasks WHERE {' AND '.join(clauses)} ORDER BY lease_expires_epoch ASC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(TaskRecord, r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[TaskRecord](items=sliced, limit=eff_limit, truncated=truncated)

    async def append_progress_entry(self, entry: ProgressLedgerEntry) -> ProgressLedgerEntry:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", entry.tenant_id)
                await conn.execute(
                    """
                    INSERT INTO harness_progress_ledger
                        (entry_id, tenant_id, app_name, goal_id, task_id, created_at_epoch, payload_json)
                    VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
                    """,
                    entry.entry_id,
                    entry.tenant_id,
                    entry.app_name,
                    entry.goal_id,
                    entry.task_id,
                    entry.created_at_epoch,
                    entry.model_dump_json(),
                )
        return entry

    async def list_progress_entries(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        goal_id: str | None = None,
        task_id: str | None = None,
        limit: int = 50,
    ) -> PaginatedList[ProgressLedgerEntry]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        args: list[Any] = []
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if app_name:
            args.append(app_name)
            clauses.append(f"app_name = ${len(args)}")
        if goal_id:
            args.append(goal_id)
            clauses.append(f"goal_id = ${len(args)}")
        if task_id:
            args.append(task_id)
            clauses.append(f"task_id = ${len(args)}")
        args.append(eff_limit + 1)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_progress_ledger {where_sql} ORDER BY created_at_epoch DESC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(ProgressLedgerEntry, r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[ProgressLedgerEntry](items=sliced, limit=eff_limit, truncated=truncated)

    async def upsert_schedule(
        self, schedule: ScheduleRecord, *, expected_revision: int | None = None
    ) -> ScheduleRecord:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", schedule.tenant_id)
                row = await conn.fetchrow(
                    "SELECT revision FROM harness_schedules WHERE schedule_id = $1 FOR UPDATE",
                    schedule.schedule_id,
                )
                cur_rev = int(row["revision"]) if row is not None else 0
                if expected_revision is not None:
                    if (row is None and expected_revision != 0) or (
                        row is not None and cur_rev != expected_revision
                    ):
                        raise StaleControlRevisionError(
                            "schedule",
                            schedule.schedule_id,
                            expected_revision,
                            int(row["revision"]) if row is not None else None,
                        )
                stored = schedule.model_copy(deep=True, update={"revision": cur_rev + 1})
                await conn.execute(
                    """
                    INSERT INTO harness_schedules
                        (schedule_id, tenant_id, app_name, enabled, next_fire_epoch, revision, payload_json)
                    VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
                    ON CONFLICT (schedule_id) DO UPDATE SET
                        enabled = EXCLUDED.enabled,
                        next_fire_epoch = EXCLUDED.next_fire_epoch,
                        revision = EXCLUDED.revision,
                        payload_json = EXCLUDED.payload_json
                    """,
                    stored.schedule_id,
                    stored.tenant_id,
                    stored.app_name,
                    stored.enabled,
                    stored.next_fire_epoch,
                    stored.revision,
                    stored.model_dump_json(),
                )
                return stored

    async def get_schedule(self, tenant_id: str, schedule_id: str) -> ScheduleRecord | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    "SELECT payload_json FROM harness_schedules WHERE schedule_id = $1",
                    schedule_id,
                )
        return self._parse_json(ScheduleRecord, row["payload_json"]) if row else None

    async def list_schedules(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[ScheduleRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        args: list[Any] = []
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if app_name:
            args.append(app_name)
            clauses.append(f"app_name = ${len(args)}")
        if enabled_only:
            clauses.append("enabled = TRUE")
        args.append(eff_limit + 1)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_schedules {where_sql} ORDER BY next_fire_epoch ASC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(ScheduleRecord, r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[ScheduleRecord](items=sliced, limit=eff_limit, truncated=truncated)

    async def list_due_schedules(
        self,
        *,
        tenant_id: str = "*",
        now_epoch: float | None = None,
        limit: int = 50,
    ) -> PaginatedList[ScheduleRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        now = float(now_epoch if now_epoch is not None else time.time())
        clauses = ["enabled = TRUE", "next_fire_epoch <= $1"]
        args: list[Any] = [now]
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        args.append(eff_limit + 1)
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_schedules WHERE {' AND '.join(clauses)} ORDER BY next_fire_epoch ASC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(ScheduleRecord, r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[ScheduleRecord](items=sliced, limit=eff_limit, truncated=truncated)

    async def claim_due_schedule(
        self,
        *,
        schedule_id: str,
        expected_revision: int,
        next_fire_epoch: float,
        fired_at_epoch: float,
        disable_after_claim: bool = False,
    ) -> ScheduleRecord | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', '*', true)")
                row = await conn.fetchrow(
                    "SELECT payload_json, revision, enabled FROM harness_schedules WHERE schedule_id = $1 FOR UPDATE",
                    schedule_id,
                )
                if (
                    row is None
                    or not bool(row["enabled"])
                    or int(row["revision"]) != expected_revision
                ):
                    return None
                cur_rec = self._parse_json(ScheduleRecord, row["payload_json"])
                claimed = cur_rec.model_copy(
                    deep=True,
                    update={
                        "next_fire_epoch": next_fire_epoch,
                        "last_fired_epoch": fired_at_epoch,
                        "fire_count": cur_rec.fire_count + 1,
                        "enabled": False if disable_after_claim else cur_rec.enabled,
                        "revision": expected_revision + 1,
                    },
                )
                await conn.execute(
                    "UPDATE harness_schedules SET enabled = $1, next_fire_epoch = $2, revision = $3, payload_json = $4::jsonb WHERE schedule_id = $5",
                    claimed.enabled,
                    claimed.next_fire_epoch,
                    claimed.revision,
                    claimed.model_dump_json(),
                    schedule_id,
                )
                return claimed

    async def delete_schedule(self, tenant_id: str, schedule_id: str) -> bool:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                if tenant_id == "*":
                    res = await conn.execute(
                        "DELETE FROM harness_schedules WHERE schedule_id = $1",
                        schedule_id,
                    )
                else:
                    res = await conn.execute(
                        "DELETE FROM harness_schedules WHERE schedule_id = $1 AND tenant_id = $2",
                        schedule_id,
                        tenant_id,
                    )
        return res.endswith(" 1")

    async def upsert_hitl_ticket(
        self, ticket: HitlTicketRecord, *, expected_revision: int | None = None
    ) -> HitlTicketRecord:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", ticket.tenant_id)
                row = await conn.fetchrow(
                    "SELECT revision FROM harness_hitl_tickets WHERE ticket_id = $1 FOR UPDATE",
                    ticket.ticket_id,
                )
                cur_rev = int(row["revision"]) if row is not None else 0
                if expected_revision is not None:
                    if (row is None and expected_revision != 0) or (
                        row is not None and cur_rev != expected_revision
                    ):
                        raise StaleControlRevisionError(
                            "hitl_ticket",
                            ticket.ticket_id,
                            expected_revision,
                            int(row["revision"]) if row is not None else None,
                        )
                stored = ticket.model_copy(deep=True, update={"revision": cur_rev + 1})
                await conn.execute(
                    """
                    INSERT INTO harness_hitl_tickets
                        (ticket_id, tenant_id, app_name, status, sla_expires_epoch, revision, created_at_epoch, payload_json)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb)
                    ON CONFLICT (ticket_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        sla_expires_epoch = EXCLUDED.sla_expires_epoch,
                        revision = EXCLUDED.revision,
                        payload_json = EXCLUDED.payload_json
                    """,
                    stored.ticket_id,
                    stored.tenant_id,
                    stored.app_name,
                    stored.status.value,
                    stored.sla_expires_epoch,
                    stored.revision,
                    stored.created_at_epoch,
                    stored.model_dump_json(),
                )
                return stored

    async def get_hitl_ticket(self, tenant_id: str, ticket_id: str) -> HitlTicketRecord | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    "SELECT payload_json FROM harness_hitl_tickets WHERE ticket_id = $1",
                    ticket_id,
                )
        return self._parse_json(HitlTicketRecord, row["payload_json"]) if row else None

    async def list_hitl_tickets(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        status: ApprovalStatus | None = None,
        limit: int = 50,
    ) -> PaginatedList[HitlTicketRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        args: list[Any] = []
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if app_name:
            args.append(app_name)
            clauses.append(f"app_name = ${len(args)}")
        if status is not None:
            args.append(status.value)
            clauses.append(f"status = ${len(args)}")
        args.append(eff_limit + 1)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_hitl_tickets {where_sql} ORDER BY created_at_epoch DESC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(HitlTicketRecord, r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[HitlTicketRecord](items=sliced, limit=eff_limit, truncated=truncated)

    async def expire_overdue_hitl_tickets(
        self,
        *,
        tenant_id: str = "*",
        now_epoch: float | None = None,
        limit: int = 50,
    ) -> list[HitlTicketRecord]:
        pool = await self._get_pool()
        now = float(now_epoch if now_epoch is not None else time.time())
        expired: list[HitlTicketRecord] = []
        clauses = ["status = 'PENDING'", "sla_expires_epoch <= $1"]
        args: list[Any] = [now]
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        args.append(max(1, int(limit)))
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_hitl_tickets WHERE {' AND '.join(clauses)} FOR UPDATE SKIP LOCKED LIMIT ${len(args)}",
                    *args,
                )
                for r in rows:
                    rec = self._parse_json(HitlTicketRecord, r["payload_json"])
                    updated = rec.model_copy(
                        deep=True,
                        update={
                            "status": ApprovalStatus.EXPIRED,
                            "decided_at_epoch": now,
                            "decision_note": "SLA expired prior to human decision",
                            "revision": rec.revision + 1,
                        },
                    )
                    await conn.execute(
                        "UPDATE harness_hitl_tickets SET status = $1, revision = $2, payload_json = $3::jsonb WHERE ticket_id = $4",
                        updated.status.value,
                        updated.revision,
                        updated.model_dump_json(),
                        updated.ticket_id,
                    )
                    expired.append(updated)
        return expired

    async def upsert_a2a_agent(
        self, record: RegisteredA2aAgentRecord
    ) -> RegisteredA2aAgentRecord:
        pool = await self._get_pool()
        stored = record.model_copy(deep=True, update={"updated_at_epoch": time.time()})
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", stored.tenant_id)
                await conn.execute(
                    """
                    INSERT INTO harness_a2a_registry
                        (tenant_id, app_name, agent_name, enabled, updated_at_epoch, payload_json)
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb)
                    ON CONFLICT (tenant_id, app_name, agent_name) DO UPDATE SET
                        enabled = EXCLUDED.enabled,
                        updated_at_epoch = EXCLUDED.updated_at_epoch,
                        payload_json = EXCLUDED.payload_json
                    """,
                    stored.tenant_id,
                    stored.app_name,
                    stored.agent_name,
                    stored.enabled,
                    stored.updated_at_epoch,
                    stored.model_dump_json(),
                )
        return stored

    async def get_a2a_agent(
        self, tenant_id: str, app_name: str, agent_name: str
    ) -> RegisteredA2aAgentRecord | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    "SELECT payload_json FROM harness_a2a_registry WHERE tenant_id = $1 AND app_name = $2 AND agent_name = $3",
                    tenant_id,
                    app_name,
                    agent_name,
                )
        return self._parse_json(RegisteredA2aAgentRecord, row["payload_json"]) if row else None

    async def list_a2a_agents(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[RegisteredA2aAgentRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        args: list[Any] = []
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if app_name:
            args.append(app_name)
            clauses.append(f"app_name = ${len(args)}")
        if enabled_only:
            clauses.append("enabled = TRUE")
        args.append(eff_limit + 1)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_a2a_registry {where_sql} ORDER BY agent_name ASC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(RegisteredA2aAgentRecord, r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[RegisteredA2aAgentRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def delete_a2a_agent(self, tenant_id: str, app_name: str, agent_name: str) -> bool:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                res = await conn.execute(
                    "DELETE FROM harness_a2a_registry WHERE tenant_id = $1 AND app_name = $2 AND agent_name = $3",
                    tenant_id,
                    app_name,
                    agent_name,
                )
        return res.endswith(" 1")

    async def upsert_mcp_server(
        self, record: RegisteredMcpServerRecord
    ) -> RegisteredMcpServerRecord:
        pool = await self._get_pool()
        stored = record.model_copy(deep=True, update={"updated_at_epoch": time.time()})
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", stored.tenant_id)
                await conn.execute(
                    """
                    INSERT INTO harness_mcp_registry
                        (tenant_id, app_name, server_name, enabled, updated_at_epoch, payload_json)
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb)
                    ON CONFLICT (tenant_id, app_name, server_name) DO UPDATE SET
                        enabled = EXCLUDED.enabled,
                        updated_at_epoch = EXCLUDED.updated_at_epoch,
                        payload_json = EXCLUDED.payload_json
                    """,
                    stored.tenant_id,
                    stored.app_name,
                    stored.server_name,
                    stored.enabled,
                    stored.updated_at_epoch,
                    stored.model_dump_json(),
                )
        return stored

    async def get_mcp_server(
        self, tenant_id: str, app_name: str, server_name: str
    ) -> RegisteredMcpServerRecord | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    "SELECT payload_json FROM harness_mcp_registry WHERE tenant_id = $1 AND app_name = $2 AND server_name = $3",
                    tenant_id,
                    app_name,
                    server_name,
                )
        return self._parse_json(RegisteredMcpServerRecord, row["payload_json"]) if row else None

    async def list_mcp_servers(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[RegisteredMcpServerRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        args: list[Any] = []
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if app_name:
            args.append(app_name)
            clauses.append(f"app_name = ${len(args)}")
        if enabled_only:
            clauses.append("enabled = TRUE")
        args.append(eff_limit + 1)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_mcp_registry {where_sql} ORDER BY server_name ASC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(RegisteredMcpServerRecord, r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[RegisteredMcpServerRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def delete_mcp_server(self, tenant_id: str, app_name: str, server_name: str) -> bool:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                res = await conn.execute(
                    "DELETE FROM harness_mcp_registry WHERE tenant_id = $1 AND app_name = $2 AND server_name = $3",
                    tenant_id,
                    app_name,
                    server_name,
                )
        return res.endswith(" 1")

    async def upsert_channel(
        self, channel: ChannelSubscriptionRecord
    ) -> ChannelSubscriptionRecord:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", channel.tenant_id)
                await conn.execute(
                    """
                    INSERT INTO harness_channels
                        (channel_id, tenant_id, app_name, surface, enabled, payload_json)
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb)
                    ON CONFLICT (channel_id) DO UPDATE SET
                        surface = EXCLUDED.surface,
                        enabled = EXCLUDED.enabled,
                        payload_json = EXCLUDED.payload_json
                    """,
                    channel.channel_id,
                    channel.tenant_id,
                    channel.app_name,
                    channel.surface,
                    channel.enabled,
                    channel.model_dump_json(),
                )
        return channel

    async def get_channel(
        self, tenant_id: str, channel_id: str
    ) -> ChannelSubscriptionRecord | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    "SELECT payload_json FROM harness_channels WHERE channel_id = $1", channel_id
                )
        return self._parse_json(ChannelSubscriptionRecord, row["payload_json"]) if row else None

    async def list_channels(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        surface: str | None = None,
        limit: int = 50,
    ) -> PaginatedList[ChannelSubscriptionRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        args: list[Any] = []
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if app_name:
            args.append(app_name)
            clauses.append(f"app_name = ${len(args)}")
        if surface:
            args.append(surface)
            clauses.append(f"surface = ${len(args)}")
        args.append(eff_limit + 1)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_channels {where_sql} ORDER BY channel_id ASC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(ChannelSubscriptionRecord, r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[ChannelSubscriptionRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def record_inbound_event_if_new(self, event: InboundChannelEventRecord) -> bool:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", event.tenant_id)
                res = await conn.execute(
                    """
                    INSERT INTO harness_inbound_events
                        (tenant_id, channel_id, event_id, received_at_epoch, payload_json)
                    VALUES ($1, $2, $3, $4, $5::jsonb)
                    ON CONFLICT (tenant_id, channel_id, event_id) DO NOTHING
                    """,
                    event.tenant_id,
                    event.channel_id,
                    event.event_id,
                    event.received_at_epoch,
                    event.model_dump_json(),
                )
        return res.endswith(" 1")

    async def update_inbound_event_outcome(
        self,
        *,
        tenant_id: str,
        channel_id: str,
        event_id: str,
        suppressed_quiet: bool,
        agent_reply: str | None,
    ) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    "SELECT payload_json FROM harness_inbound_events WHERE tenant_id = $1 AND channel_id = $2 AND event_id = $3 FOR UPDATE",
                    tenant_id,
                    channel_id,
                    event_id,
                )
                if row is not None:
                    ev = self._parse_json(InboundChannelEventRecord, row["payload_json"])
                    updated = ev.model_copy(
                        deep=True,
                        update={
                            "suppressed_quiet": suppressed_quiet,
                            "agent_reply": agent_reply,
                        },
                    )
                    await conn.execute(
                        "UPDATE harness_inbound_events SET payload_json = $1::jsonb WHERE tenant_id = $2 AND channel_id = $3 AND event_id = $4",
                        updated.model_dump_json(),
                        tenant_id,
                        channel_id,
                        event_id,
                    )

    async def list_inbound_events(
        self,
        tenant_id: str,
        *,
        channel_id: str | None = None,
        limit: int = 50,
    ) -> PaginatedList[InboundChannelEventRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        args: list[Any] = []
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if channel_id:
            args.append(channel_id)
            clauses.append(f"channel_id = ${len(args)}")
        args.append(eff_limit + 1)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_inbound_events {where_sql} ORDER BY received_at_epoch DESC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(InboundChannelEventRecord, r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[InboundChannelEventRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def enqueue_outbound_delivery(
        self, delivery: OutboundDeliveryRecord
    ) -> OutboundDeliveryRecord:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", delivery.tenant_id
                )
                await conn.execute(
                    """
                    INSERT INTO harness_outbound_deliveries
                        (delivery_id, tenant_id, app_name, status, next_attempt_epoch, created_at_epoch, payload_json)
                    VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
                    """,
                    delivery.delivery_id,
                    delivery.tenant_id,
                    delivery.app_name,
                    delivery.status.value,
                    delivery.next_attempt_epoch,
                    delivery.created_at_epoch,
                    delivery.model_dump_json(),
                )
        return delivery

    async def list_due_outbound_deliveries(
        self, *, tenant_id: str = "*", now_epoch: float | None = None, limit: int = 50
    ) -> PaginatedList[OutboundDeliveryRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        now = float(now_epoch if now_epoch is not None else time.time())
        clauses = ["status IN ('PENDING', 'FAILED')", "next_attempt_epoch <= $1"]
        args: list[Any] = [now]
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        args.append(eff_limit + 1)
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_outbound_deliveries WHERE {' AND '.join(clauses)} ORDER BY next_attempt_epoch ASC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(OutboundDeliveryRecord, r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[OutboundDeliveryRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def update_outbound_delivery(
        self, delivery: OutboundDeliveryRecord
    ) -> OutboundDeliveryRecord:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", delivery.tenant_id
                )
                await conn.execute(
                    """
                    UPDATE harness_outbound_deliveries
                    SET status = $1, next_attempt_epoch = $2, payload_json = $3::jsonb
                    WHERE delivery_id = $4 AND tenant_id = $5
                    """,
                    delivery.status.value,
                    delivery.next_attempt_epoch,
                    delivery.model_dump_json(),
                    delivery.delivery_id,
                    delivery.tenant_id,
                )
        return delivery

    async def upsert_domain_group(
        self, record: DomainGroupRecord, *, expected_revision: int | None = None
    ) -> DomainGroupRecord:
        pool = await self._get_pool()
        now = time.time()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", record.tenant_id
                )
                row = await conn.fetchrow(
                    """
                    SELECT revision FROM harness_domain_groups
                    WHERE tenant_id = $1 AND app_name = $2 AND domain_id = $3
                    FOR UPDATE
                    """,
                    record.tenant_id,
                    record.app_name,
                    record.domain_id,
                )
                cur_rev = int(row["revision"]) if row is not None else 0
                if expected_revision is not None:
                    if (row is None and expected_revision != 0) or (
                        row is not None and cur_rev != expected_revision
                    ):
                        raise StaleControlRevisionError(
                            "domain_group",
                            record.domain_id,
                            expected_revision,
                            int(row["revision"]) if row is not None else None,
                        )
                next_rev = cur_rev + 1
                stored = record.model_copy(
                    deep=True, update={"revision": next_rev, "updated_at_epoch": now}
                )
                await conn.execute(
                    """
                    INSERT INTO harness_domain_groups
                        (tenant_id, app_name, domain_id, enabled, revision, updated_at_epoch, payload_json)
                    VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
                    ON CONFLICT (tenant_id, app_name, domain_id) DO UPDATE SET
                        enabled = EXCLUDED.enabled,
                        revision = EXCLUDED.revision,
                        updated_at_epoch = EXCLUDED.updated_at_epoch,
                        payload_json = EXCLUDED.payload_json
                    """,
                    stored.tenant_id,
                    stored.app_name,
                    stored.domain_id,
                    stored.enabled,
                    stored.revision,
                    stored.updated_at_epoch,
                    stored.model_dump_json(),
                )
                return stored

    async def get_domain_group(
        self, tenant_id: str, app_name: str, domain_id: str
    ) -> DomainGroupRecord | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    """
                    SELECT payload_json FROM harness_domain_groups
                    WHERE tenant_id = $1 AND app_name = $2 AND domain_id = $3
                    """,
                    tenant_id,
                    app_name,
                    domain_id,
                )
        return self._parse_json(DomainGroupRecord, row["payload_json"]) if row else None

    async def list_domain_groups(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[DomainGroupRecord]:
        pool = await self._get_pool()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        args: list[Any] = []
        if tenant_id != "*":
            args.append(tenant_id)
            clauses.append(f"tenant_id = ${len(args)}")
        if app_name:
            args.append(app_name)
            clauses.append(f"app_name = ${len(args)}")
        if enabled_only:
            clauses.append("enabled = TRUE")
        args.append(eff_limit + 1)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                rows = await conn.fetch(
                    f"SELECT payload_json FROM harness_domain_groups {where_sql} ORDER BY domain_id ASC LIMIT ${len(args)}",
                    *args,
                )
        sliced, truncated = _paginate(
            [self._parse_json(DomainGroupRecord, r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[DomainGroupRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def delete_domain_group(
        self, tenant_id: str, app_name: str, domain_id: str
    ) -> bool:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                res = await conn.execute(
                    """
                    DELETE FROM harness_domain_groups
                    WHERE tenant_id = $1 AND app_name = $2 AND domain_id = $3
                    """,
                    tenant_id,
                    app_name,
                    domain_id,
                )
        return res.endswith(" 1")


class DurablePostgresA2aTaskStore(TaskStore):
    """
    Stateless multi-pod `a2a.server.tasks.TaskStore` backed by PostgreSQL (`asyncpg`)
    with `FORCE ROW LEVEL SECURITY` (`app.tenant_id`) and `limit + 1` pagination,
    designed for EKS / ECS Fargate containers without local SQLite storage.
    """

    def __init__(
        self,
        dsn: str,
        *,
        default_tenant_id: str = "local",
        min_pool_size: int = 1,
        max_pool_size: int = 8,
        apply_ddl_on_init: bool = True,
    ) -> None:
        if not dsn or not dsn.strip().startswith(("postgres://", "postgresql://")):
            raise ValueError(
                "DurablePostgresA2aTaskStore requires a valid 'postgresql://' DSN."
            )
        self.dsn = dsn.strip()
        self.default_tenant_id = default_tenant_id
        self.min_pool_size = min_pool_size
        self.max_pool_size = max_pool_size
        self.apply_ddl_on_init = apply_ddl_on_init
        self.require_auth = False
        self._pool: asyncpg.Pool | None = None

    def _effective_tenant(self) -> str:
        from .security import HarnessAuthorizationError

        principal = get_current_harness_principal()
        if principal is None:
            if self.require_auth:
                raise HarnessAuthorizationError("Authentication required for Postgres A2A TaskStore.")
            return self.default_tenant_id
        if principal.tenant_id != "*":
            return principal.tenant_id
        return self.default_tenant_id

    async def initialize(self) -> None:
        if self._pool is not None:
            return
        self._pool = await asyncpg.create_pool(
            dsn=self.dsn,
            min_size=self.min_pool_size,
            max_size=self.max_pool_size,
        )
        if self.apply_ddl_on_init:
            async with self._pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT pg_advisory_xact_lock(9942102026)")
                    await conn.execute(POSTGRES_RLS_DDL)

    async def _get_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            await self.initialize()
        assert self._pool is not None
        return self._pool

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def save(
        self, task: a2a_pb2.Task, context: ServerCallContext | None = None
    ) -> None:
        _ = context
        pool = await self._get_pool()
        tenant_id = self._effective_tenant()
        serialized = json_format.MessageToJson(task, preserving_proto_field_name=True)
        state_int = int(task.status.state) if task.HasField("status") else 0
        now = time.time()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                await conn.execute(
                    """
                    INSERT INTO harness_a2a_tasks
                        (task_id, tenant_id, context_id, status_state, updated_at_epoch, task_proto_json)
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb)
                    ON CONFLICT (task_id) DO UPDATE SET
                        context_id = EXCLUDED.context_id,
                        status_state = EXCLUDED.status_state,
                        updated_at_epoch = EXCLUDED.updated_at_epoch,
                        task_proto_json = EXCLUDED.task_proto_json
                    """,
                    task.id,
                    tenant_id,
                    task.context_id,
                    state_int,
                    now,
                    serialized,
                )

    async def get(
        self, task_id: str, context: ServerCallContext | None = None
    ) -> a2a_pb2.Task | None:
        _ = context
        pool = await self._get_pool()
        tenant_id = self._effective_tenant()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    "SELECT task_proto_json::text AS proto_text FROM harness_a2a_tasks WHERE task_id = $1",
                    task_id,
                )
        if row is None:
            return None
        return json_format.Parse(row["proto_text"], a2a_pb2.Task())

    async def delete(
        self, task_id: str, context: ServerCallContext | None = None
    ) -> None:
        _ = context
        pool = await self._get_pool()
        tenant_id = self._effective_tenant()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                await conn.execute(
                    "DELETE FROM harness_a2a_tasks WHERE task_id = $1", task_id
                )

    async def list(
        self,
        params: a2a_pb2.ListTasksRequest,
        context: ServerCallContext | None = None,
    ) -> a2a_pb2.ListTasksResponse:
        _ = context
        pool = await self._get_pool()
        tenant_id = self._effective_tenant()
        page_size = int(params.page_size) if params.page_size > 0 else 50
        offset = int(params.page_token) if str(params.page_token).isdigit() else 0

        clauses: list[str] = ["tenant_id = $1"]
        args: list[Any] = [tenant_id]
        if params.context_id:
            args.append(params.context_id)
            clauses.append(f"context_id = ${len(args)}")
        if int(params.status) != 0:
            args.append(int(params.status))
            clauses.append(f"status_state = ${len(args)}")
        where_sql = f"WHERE {' AND '.join(clauses)}"

        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                total_val = await conn.fetchval(
                    f"SELECT COUNT(*) FROM harness_a2a_tasks {where_sql}",
                    *args,
                )
                rows = await conn.fetch(
                    f"SELECT task_proto_json::text AS proto_text FROM harness_a2a_tasks {where_sql} "
                    f"ORDER BY updated_at_epoch DESC LIMIT ${len(args) + 1} OFFSET ${len(args) + 2}",
                    *args,
                    page_size + 1,
                    offset,
                )

        has_more = len(rows) > page_size
        tasks = [
            json_format.Parse(r["proto_text"], a2a_pb2.Task())
            for r in rows[:page_size]
        ]
        return a2a_pb2.ListTasksResponse(
            tasks=tasks,
            next_page_token=str(offset + page_size) if has_more else "",
            page_size=page_size,
            total_size=int(total_val or 0),
        )
