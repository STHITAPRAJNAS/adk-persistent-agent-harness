from __future__ import annotations

import abc
import asyncio
from pathlib import Path
import time
from typing import Any

import aiosqlite
from a2a.server.context import ServerCallContext
from a2a.server.tasks import TaskStore
from a2a.types import a2a_pb2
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
from .security import StaleControlRevisionError


def _paginate(rows: list[Any], limit: int) -> tuple[list[Any], bool]:
    eff = max(1, int(limit))
    truncated = len(rows) > eff
    return rows[:eff], truncated


class ControlPlaneStorePort(abc.ABC):
    """
    Hexagonal persistence port for the Persistent Agent Harness control plane.
    Every list method fetches `limit + 1` records and returns `PaginatedList[T]`
    with an explicit `truncated` flag.
    """

    @abc.abstractmethod
    async def initialize(self) -> None: ...

    @abc.abstractmethod
    async def close(self) -> None: ...

    @abc.abstractmethod
    async def ping(self) -> bool: ...

    # Goals
    @abc.abstractmethod
    async def upsert_goal(
        self, goal: GoalRecord, *, expected_revision: int | None = None
    ) -> GoalRecord: ...

    @abc.abstractmethod
    async def get_goal(self, tenant_id: str, goal_id: str) -> GoalRecord | None: ...

    @abc.abstractmethod
    async def list_goals(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        user_id: str | None = None,
        status: GoalStatus | None = None,
        limit: int = 50,
    ) -> PaginatedList[GoalRecord]: ...

    # Tasks & Leases
    @abc.abstractmethod
    async def upsert_task(
        self, task: TaskRecord, *, expected_revision: int | None = None
    ) -> TaskRecord: ...

    @abc.abstractmethod
    async def get_task(self, tenant_id: str, task_id: str) -> TaskRecord | None: ...

    @abc.abstractmethod
    async def list_tasks(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        goal_id: str | None = None,
        status: TaskStatus | None = None,
        limit: int = 50,
    ) -> PaginatedList[TaskRecord]: ...

    @abc.abstractmethod
    async def promote_dependents_if_ready(self, tenant_id: str, goal_id: str) -> int: ...

    @abc.abstractmethod
    async def claim_next_ready_task(
        self,
        *,
        tenant_id: str,
        app_name: str | None,
        worker_id: str,
        lease_seconds: float = 60.0,
        now_epoch: float | None = None,
    ) -> TaskRecord | None: ...

    @abc.abstractmethod
    async def heartbeat_task_lease(
        self,
        *,
        tenant_id: str,
        task_id: str,
        worker_id: str,
        lease_seconds: float = 60.0,
        checkpoint: dict[str, Any] | None = None,
    ) -> TaskRecord: ...

    @abc.abstractmethod
    async def list_expired_lease_tasks(
        self,
        *,
        tenant_id: str = "*",
        now_epoch: float | None = None,
        limit: int = 50,
    ) -> PaginatedList[TaskRecord]: ...

    # Shift Progress Ledger
    @abc.abstractmethod
    async def append_progress_entry(self, entry: ProgressLedgerEntry) -> ProgressLedgerEntry: ...

    @abc.abstractmethod
    async def list_progress_entries(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        goal_id: str | None = None,
        task_id: str | None = None,
        limit: int = 50,
    ) -> PaginatedList[ProgressLedgerEntry]: ...

    # Schedules & Heartbeats
    @abc.abstractmethod
    async def upsert_schedule(
        self, schedule: ScheduleRecord, *, expected_revision: int | None = None
    ) -> ScheduleRecord: ...

    @abc.abstractmethod
    async def get_schedule(self, tenant_id: str, schedule_id: str) -> ScheduleRecord | None: ...

    @abc.abstractmethod
    async def list_schedules(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[ScheduleRecord]: ...

    @abc.abstractmethod
    async def list_due_schedules(
        self,
        *,
        tenant_id: str = "*",
        now_epoch: float | None = None,
        limit: int = 50,
    ) -> PaginatedList[ScheduleRecord]: ...

    @abc.abstractmethod
    async def claim_due_schedule(
        self,
        *,
        schedule_id: str,
        expected_revision: int,
        next_fire_epoch: float,
        fired_at_epoch: float,
        disable_after_claim: bool = False,
    ) -> ScheduleRecord | None: ...

    @abc.abstractmethod
    async def delete_schedule(self, tenant_id: str, schedule_id: str) -> bool: ...

    # HITL Approval Tickets
    @abc.abstractmethod
    async def upsert_hitl_ticket(
        self, ticket: HitlTicketRecord, *, expected_revision: int | None = None
    ) -> HitlTicketRecord: ...

    @abc.abstractmethod
    async def get_hitl_ticket(self, tenant_id: str, ticket_id: str) -> HitlTicketRecord | None: ...

    @abc.abstractmethod
    async def list_hitl_tickets(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        status: ApprovalStatus | None = None,
        limit: int = 50,
    ) -> PaginatedList[HitlTicketRecord]: ...

    @abc.abstractmethod
    async def expire_overdue_hitl_tickets(
        self,
        *,
        tenant_id: str = "*",
        now_epoch: float | None = None,
        limit: int = 50,
    ) -> list[HitlTicketRecord]: ...

    # Dynamic A2A & MCP Registries
    @abc.abstractmethod
    async def upsert_a2a_agent(
        self, record: RegisteredA2aAgentRecord
    ) -> RegisteredA2aAgentRecord: ...

    @abc.abstractmethod
    async def get_a2a_agent(
        self, tenant_id: str, app_name: str, agent_name: str
    ) -> RegisteredA2aAgentRecord | None: ...

    @abc.abstractmethod
    async def list_a2a_agents(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[RegisteredA2aAgentRecord]: ...

    @abc.abstractmethod
    async def delete_a2a_agent(self, tenant_id: str, app_name: str, agent_name: str) -> bool: ...

    @abc.abstractmethod
    async def upsert_mcp_server(
        self, record: RegisteredMcpServerRecord
    ) -> RegisteredMcpServerRecord: ...

    @abc.abstractmethod
    async def get_mcp_server(
        self, tenant_id: str, app_name: str, server_name: str
    ) -> RegisteredMcpServerRecord | None: ...

    @abc.abstractmethod
    async def list_mcp_servers(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[RegisteredMcpServerRecord]: ...

    @abc.abstractmethod
    async def delete_mcp_server(
        self, tenant_id: str, app_name: str, server_name: str
    ) -> bool: ...

    # Channels, Inbound Deduplication & Outbound Outbox
    @abc.abstractmethod
    async def upsert_channel(
        self, channel: ChannelSubscriptionRecord
    ) -> ChannelSubscriptionRecord: ...

    @abc.abstractmethod
    async def get_channel(
        self, tenant_id: str, channel_id: str
    ) -> ChannelSubscriptionRecord | None: ...

    @abc.abstractmethod
    async def list_channels(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        surface: str | None = None,
        limit: int = 50,
    ) -> PaginatedList[ChannelSubscriptionRecord]: ...

    @abc.abstractmethod
    async def record_inbound_event_if_new(self, event: InboundChannelEventRecord) -> bool: ...

    @abc.abstractmethod
    async def update_inbound_event_outcome(
        self,
        *,
        tenant_id: str,
        channel_id: str,
        event_id: str,
        suppressed_quiet: bool,
        agent_reply: str | None,
    ) -> None: ...

    @abc.abstractmethod
    async def list_inbound_events(
        self,
        tenant_id: str,
        *,
        channel_id: str | None = None,
        limit: int = 50,
    ) -> PaginatedList[InboundChannelEventRecord]: ...

    @abc.abstractmethod
    async def enqueue_outbound_delivery(
        self, delivery: OutboundDeliveryRecord
    ) -> OutboundDeliveryRecord: ...

    @abc.abstractmethod
    async def list_due_outbound_deliveries(
        self, *, tenant_id: str = "*", now_epoch: float | None = None, limit: int = 50
    ) -> PaginatedList[OutboundDeliveryRecord]: ...

    @abc.abstractmethod
    async def update_outbound_delivery(
        self, delivery: OutboundDeliveryRecord
    ) -> OutboundDeliveryRecord: ...

    # Domain Capability Groups
    @abc.abstractmethod
    async def upsert_domain_group(
        self, record: DomainGroupRecord, *, expected_revision: int | None = None
    ) -> DomainGroupRecord: ...

    @abc.abstractmethod
    async def get_domain_group(
        self, tenant_id: str, app_name: str, domain_id: str
    ) -> DomainGroupRecord | None: ...

    @abc.abstractmethod
    async def list_domain_groups(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[DomainGroupRecord]: ...

    @abc.abstractmethod
    async def delete_domain_group(
        self, tenant_id: str, app_name: str, domain_id: str
    ) -> bool: ...


_SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS harness_goals (
    goal_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    priority INTEGER NOT NULL,
    revision INTEGER NOT NULL,
    updated_at_epoch REAL NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_harness_goals_tenant_app
    ON harness_goals (tenant_id, app_name, status, priority DESC, updated_at_epoch DESC);

CREATE TABLE IF NOT EXISTS harness_tasks (
    task_id TEXT PRIMARY KEY,
    goal_id TEXT,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    priority INTEGER NOT NULL,
    next_run_epoch REAL NOT NULL,
    lease_owner TEXT,
    lease_expires_epoch REAL,
    revision INTEGER NOT NULL,
    updated_at_epoch REAL NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_harness_tasks_ready
    ON harness_tasks (tenant_id, app_name, status, next_run_epoch, priority DESC);
CREATE INDEX IF NOT EXISTS idx_harness_tasks_lease
    ON harness_tasks (status, lease_expires_epoch);
CREATE INDEX IF NOT EXISTS idx_harness_tasks_goal
    ON harness_tasks (tenant_id, goal_id);

CREATE TABLE IF NOT EXISTS harness_progress_ledger (
    entry_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    goal_id TEXT,
    task_id TEXT,
    created_at_epoch REAL NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_harness_ledger_scope
    ON harness_progress_ledger (tenant_id, app_name, goal_id, created_at_epoch DESC);

CREATE TABLE IF NOT EXISTS harness_schedules (
    schedule_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    enabled INTEGER NOT NULL,
    next_fire_epoch REAL NOT NULL,
    revision INTEGER NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_harness_schedules_due
    ON harness_schedules (enabled, next_fire_epoch);

CREATE TABLE IF NOT EXISTS harness_hitl_tickets (
    ticket_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    status TEXT NOT NULL,
    sla_expires_epoch REAL NOT NULL,
    revision INTEGER NOT NULL,
    created_at_epoch REAL NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_harness_hitl_scope
    ON harness_hitl_tickets (tenant_id, app_name, status, sla_expires_epoch);

CREATE TABLE IF NOT EXISTS harness_a2a_registry (
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    enabled INTEGER NOT NULL,
    updated_at_epoch REAL NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, app_name, agent_name)
);

CREATE TABLE IF NOT EXISTS harness_mcp_registry (
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    server_name TEXT NOT NULL,
    enabled INTEGER NOT NULL,
    updated_at_epoch REAL NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, app_name, server_name)
);

CREATE TABLE IF NOT EXISTS harness_channels (
    channel_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    surface TEXT NOT NULL,
    enabled INTEGER NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS harness_inbound_events (
    tenant_id TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    received_at_epoch REAL NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, channel_id, event_id)
);

CREATE TABLE IF NOT EXISTS harness_outbound_deliveries (
    delivery_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    status TEXT NOT NULL,
    next_attempt_epoch REAL NOT NULL,
    created_at_epoch REAL NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_harness_outbound_due
    ON harness_outbound_deliveries (status, next_attempt_epoch);

CREATE TABLE IF NOT EXISTS harness_domain_groups (
    tenant_id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    domain_id TEXT NOT NULL,
    enabled INTEGER NOT NULL,
    revision INTEGER NOT NULL,
    updated_at_epoch REAL NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, app_name, domain_id)
);
"""


class DurableSqliteControlStore(ControlPlaneStorePort):
    """
    ACID-transactional SQLite (`aiosqlite` WAL mode) control-plane store with
    optimistic CAS `revision` locking, race-free `BEGIN IMMEDIATE` lease claiming,
    tenant isolation, and `limit + 1` pagination (`truncated` flag).
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._tx_lock = asyncio.Lock()

    async def initialize(self) -> None:
        if self._conn is not None:
            return
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self.db_path), isolation_level=None)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA synchronous=NORMAL;")
        await conn.execute("PRAGMA foreign_keys=ON;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        await conn.executescript(_SQLITE_DDL)
        self._conn = conn

    async def _get_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            await self.initialize()
        assert self._conn is not None
        return self._conn

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def ping(self) -> bool:
        conn = await self._get_conn()
        async with conn.execute("SELECT 1 AS ok") as cur:
            row = await cur.fetchone()
        return bool(row is not None and int(row["ok"]) == 1)

    # ------------------------------------------------------------------
    # Goals
    # ------------------------------------------------------------------
    async def upsert_goal(
        self, goal: GoalRecord, *, expected_revision: int | None = None
    ) -> GoalRecord:
        conn = await self._get_conn()
        now = time.time()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    "SELECT tenant_id, revision FROM harness_goals WHERE goal_id = ?",
                    (goal.goal_id,),
                ) as cur:
                    row = await cur.fetchone()
                if row is not None and row["tenant_id"] != goal.tenant_id:
                    raise PermissionError(
                        f"Cross-tenant goal collision rejected for goal_id='{goal.goal_id}'."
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
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(goal_id) DO UPDATE SET
                        status = excluded.status,
                        priority = excluded.priority,
                        revision = excluded.revision,
                        updated_at_epoch = excluded.updated_at_epoch,
                        payload_json = excluded.payload_json
                    """,
                    (
                        stored.goal_id,
                        stored.tenant_id,
                        stored.app_name,
                        stored.user_id,
                        stored.status.value,
                        stored.priority,
                        stored.revision,
                        stored.updated_at_epoch,
                        stored.model_dump_json(),
                    ),
                )
                await conn.execute("COMMIT")
                return stored
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_goal(self, tenant_id: str, goal_id: str) -> GoalRecord | None:
        conn = await self._get_conn()
        sql = "SELECT payload_json FROM harness_goals WHERE goal_id = ?"
        params: list[Any] = [goal_id]
        if tenant_id != "*":
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        async with conn.execute(sql, tuple(params)) as cur:
            row = await cur.fetchone()
        return GoalRecord.model_validate_json(row["payload_json"]) if row else None

    async def list_goals(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        user_id: str | None = None,
        status: GoalStatus | None = None,
        limit: int = 50,
    ) -> PaginatedList[GoalRecord]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if app_name:
            clauses.append("app_name = ?")
            params.append(app_name)
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_goals {where_sql} ORDER BY priority DESC, updated_at_epoch DESC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [GoalRecord.model_validate_json(r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[GoalRecord](items=sliced, limit=eff_limit, truncated=truncated)

    # ------------------------------------------------------------------
    # Tasks & DAG / Lease Management
    # ------------------------------------------------------------------
    async def upsert_task(
        self, task: TaskRecord, *, expected_revision: int | None = None
    ) -> TaskRecord:
        conn = await self._get_conn()
        now = time.time()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    "SELECT tenant_id, revision FROM harness_tasks WHERE task_id = ?",
                    (task.task_id,),
                ) as cur:
                    row = await cur.fetchone()
                if row is not None and row["tenant_id"] != task.tenant_id:
                    raise PermissionError(
                        f"Cross-tenant task collision rejected for task_id='{task.task_id}'."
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
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(task_id) DO UPDATE SET
                        goal_id = excluded.goal_id,
                        status = excluded.status,
                        priority = excluded.priority,
                        next_run_epoch = excluded.next_run_epoch,
                        lease_owner = excluded.lease_owner,
                        lease_expires_epoch = excluded.lease_expires_epoch,
                        revision = excluded.revision,
                        updated_at_epoch = excluded.updated_at_epoch,
                        payload_json = excluded.payload_json
                    """,
                    (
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
                    ),
                )
                await conn.execute("COMMIT")
                return stored
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_task(self, tenant_id: str, task_id: str) -> TaskRecord | None:
        conn = await self._get_conn()
        sql = "SELECT payload_json FROM harness_tasks WHERE task_id = ?"
        params: list[Any] = [task_id]
        if tenant_id != "*":
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        async with conn.execute(sql, tuple(params)) as cur:
            row = await cur.fetchone()
        return TaskRecord.model_validate_json(row["payload_json"]) if row else None

    async def list_tasks(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        goal_id: str | None = None,
        status: TaskStatus | None = None,
        limit: int = 50,
    ) -> PaginatedList[TaskRecord]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if app_name:
            clauses.append("app_name = ?")
            params.append(app_name)
        if goal_id:
            clauses.append("goal_id = ?")
            params.append(goal_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_tasks {where_sql} ORDER BY priority DESC, updated_at_epoch ASC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [TaskRecord.model_validate_json(r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[TaskRecord](items=sliced, limit=eff_limit, truncated=truncated)

    async def promote_dependents_if_ready(self, tenant_id: str, goal_id: str) -> int:
        conn = await self._get_conn()
        now = time.time()
        promoted = 0
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    "SELECT payload_json FROM harness_tasks WHERE tenant_id = ? AND goal_id = ?",
                    (tenant_id, goal_id),
                ) as cur:
                    rows = await cur.fetchall()
                tasks = {
                    t.task_id: t
                    for t in (TaskRecord.model_validate_json(r["payload_json"]) for r in rows)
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
                            """
                            UPDATE harness_tasks
                            SET status = ?, revision = ?, updated_at_epoch = ?, payload_json = ?
                            WHERE task_id = ? AND tenant_id = ?
                            """,
                            (
                                updated.status.value,
                                updated.revision,
                                updated.updated_at_epoch,
                                updated.model_dump_json(),
                                updated.task_id,
                                updated.tenant_id,
                            ),
                        )
                        promoted += 1
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise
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
        conn = await self._get_conn()
        now = float(now_epoch if now_epoch is not None else time.time())
        clauses = ["status IN ('READY', 'RETRY_SCHEDULED')", "next_run_epoch <= ?"]
        params: list[Any] = [now]
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if app_name:
            clauses.append("app_name = ?")
            params.append(app_name)

        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    f"""
                    SELECT payload_json FROM harness_tasks
                    WHERE {' AND '.join(clauses)}
                    ORDER BY priority DESC, next_run_epoch ASC
                    LIMIT 25
                    """,
                    tuple(params),
                ) as cur:
                    candidates = [
                        TaskRecord.model_validate_json(r["payload_json"])
                        for r in await cur.fetchall()
                    ]

                chosen: TaskRecord | None = None
                for cand in candidates:
                    if not cand.depends_on:
                        chosen = cand
                        break
                    placeholders = ",".join("?" for _ in cand.depends_on)
                    async with conn.execute(
                        f"SELECT COUNT(*) AS cnt FROM harness_tasks WHERE tenant_id = ? AND task_id IN ({placeholders}) AND status = 'COMPLETED'",
                        (cand.tenant_id, *cand.depends_on),
                    ) as dep_cur:
                        dep_row = await dep_cur.fetchone()
                    if dep_row and int(dep_row["cnt"]) == len(set(cand.depends_on)):
                        chosen = cand
                        break

                if chosen is None:
                    await conn.execute("COMMIT")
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
                    SET status = ?, lease_owner = ?, lease_expires_epoch = ?,
                        revision = ?, updated_at_epoch = ?, payload_json = ?
                    WHERE task_id = ? AND revision = ?
                    """,
                    (
                        claimed.status.value,
                        claimed.lease_owner,
                        claimed.lease_expires_epoch,
                        claimed.revision,
                        claimed.updated_at_epoch,
                        claimed.model_dump_json(),
                        claimed.task_id,
                        chosen.revision,
                    ),
                )
                await conn.execute("COMMIT")
                return claimed
            except Exception:
                await conn.execute("ROLLBACK")
                raise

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
                f"Worker '{worker_id}' does not hold active RUNNING lease on task '{task_id}' "
                f"(status={existing.status.value}, owner={existing.lease_owner})."
            )
        now = time.time()
        merged_ckpt = dict(existing.checkpoint)
        if checkpoint:
            merged_ckpt.update(checkpoint)
        updated = existing.model_copy(
            deep=True,
            update={
                "lease_expires_epoch": now + max(1.0, float(lease_seconds)),
                "checkpoint": merged_ckpt,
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
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        now = float(now_epoch if now_epoch is not None else time.time())
        clauses = ["status = 'RUNNING'", "lease_expires_epoch IS NOT NULL", "lease_expires_epoch <= ?"]
        params: list[Any] = [now]
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_tasks WHERE {' AND '.join(clauses)} ORDER BY lease_expires_epoch ASC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [TaskRecord.model_validate_json(r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[TaskRecord](items=sliced, limit=eff_limit, truncated=truncated)

    # ------------------------------------------------------------------
    # Shift Progress Ledger
    # ------------------------------------------------------------------
    async def append_progress_entry(self, entry: ProgressLedgerEntry) -> ProgressLedgerEntry:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    INSERT INTO harness_progress_ledger
                        (entry_id, tenant_id, app_name, goal_id, task_id, created_at_epoch, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.entry_id,
                        entry.tenant_id,
                        entry.app_name,
                        entry.goal_id,
                        entry.task_id,
                        entry.created_at_epoch,
                        entry.model_dump_json(),
                    ),
                )
                await conn.execute("COMMIT")
                return entry
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def list_progress_entries(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        goal_id: str | None = None,
        task_id: str | None = None,
        limit: int = 50,
    ) -> PaginatedList[ProgressLedgerEntry]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if app_name:
            clauses.append("app_name = ?")
            params.append(app_name)
        if goal_id:
            clauses.append("goal_id = ?")
            params.append(goal_id)
        if task_id:
            clauses.append("task_id = ?")
            params.append(task_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_progress_ledger {where_sql} ORDER BY created_at_epoch DESC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [ProgressLedgerEntry.model_validate_json(r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[ProgressLedgerEntry](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    # ------------------------------------------------------------------
    # Schedules & Heartbeats
    # ------------------------------------------------------------------
    async def upsert_schedule(
        self, schedule: ScheduleRecord, *, expected_revision: int | None = None
    ) -> ScheduleRecord:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    "SELECT tenant_id, revision FROM harness_schedules WHERE schedule_id = ?",
                    (schedule.schedule_id,),
                ) as cur:
                    row = await cur.fetchone()
                if row is not None and row["tenant_id"] != schedule.tenant_id:
                    raise PermissionError(
                        f"Cross-tenant schedule collision rejected for '{schedule.schedule_id}'."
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
                next_rev = cur_rev + 1
                stored = schedule.model_copy(deep=True, update={"revision": next_rev})
                await conn.execute(
                    """
                    INSERT INTO harness_schedules
                        (schedule_id, tenant_id, app_name, enabled, next_fire_epoch, revision, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(schedule_id) DO UPDATE SET
                        enabled = excluded.enabled,
                        next_fire_epoch = excluded.next_fire_epoch,
                        revision = excluded.revision,
                        payload_json = excluded.payload_json
                    """,
                    (
                        stored.schedule_id,
                        stored.tenant_id,
                        stored.app_name,
                        1 if stored.enabled else 0,
                        stored.next_fire_epoch,
                        stored.revision,
                        stored.model_dump_json(),
                    ),
                )
                await conn.execute("COMMIT")
                return stored
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_schedule(self, tenant_id: str, schedule_id: str) -> ScheduleRecord | None:
        conn = await self._get_conn()
        sql = "SELECT payload_json FROM harness_schedules WHERE schedule_id = ?"
        params: list[Any] = [schedule_id]
        if tenant_id != "*":
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        async with conn.execute(sql, tuple(params)) as cur:
            row = await cur.fetchone()
        return ScheduleRecord.model_validate_json(row["payload_json"]) if row else None

    async def list_schedules(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[ScheduleRecord]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if app_name:
            clauses.append("app_name = ?")
            params.append(app_name)
        if enabled_only:
            clauses.append("enabled = 1")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_schedules {where_sql} ORDER BY next_fire_epoch ASC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [ScheduleRecord.model_validate_json(r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[ScheduleRecord](items=sliced, limit=eff_limit, truncated=truncated)

    async def list_due_schedules(
        self,
        *,
        tenant_id: str = "*",
        now_epoch: float | None = None,
        limit: int = 50,
    ) -> PaginatedList[ScheduleRecord]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        now = float(now_epoch if now_epoch is not None else time.time())
        clauses = ["enabled = 1", "next_fire_epoch <= ?"]
        params: list[Any] = [now]
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_schedules WHERE {' AND '.join(clauses)} ORDER BY next_fire_epoch ASC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [ScheduleRecord.model_validate_json(r["payload_json"]) for r in rows], eff_limit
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
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    "SELECT payload_json, revision, enabled FROM harness_schedules WHERE schedule_id = ?",
                    (schedule_id,),
                ) as cur:
                    row = await cur.fetchone()
                if (
                    row is None
                    or int(row["enabled"]) != 1
                    or int(row["revision"]) != expected_revision
                ):
                    await conn.execute("COMMIT")
                    return None
                cur_rec = ScheduleRecord.model_validate_json(row["payload_json"])
                new_enabled = False if disable_after_claim else cur_rec.enabled
                claimed = cur_rec.model_copy(
                    deep=True,
                    update={
                        "next_fire_epoch": next_fire_epoch,
                        "last_fired_epoch": fired_at_epoch,
                        "fire_count": cur_rec.fire_count + 1,
                        "enabled": new_enabled,
                        "revision": expected_revision + 1,
                    },
                )
                res = await conn.execute(
                    """
                    UPDATE harness_schedules
                    SET enabled = ?, next_fire_epoch = ?, revision = ?, payload_json = ?
                    WHERE schedule_id = ? AND revision = ? AND enabled = 1
                    """,
                    (
                        1 if claimed.enabled else 0,
                        claimed.next_fire_epoch,
                        claimed.revision,
                        claimed.model_dump_json(),
                        schedule_id,
                        expected_revision,
                    ),
                )
                if res.rowcount != 1:
                    await conn.execute("COMMIT")
                    return None
                await conn.execute("COMMIT")
                return claimed
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def delete_schedule(self, tenant_id: str, schedule_id: str) -> bool:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                if tenant_id == "*":
                    cur = await conn.execute(
                        "DELETE FROM harness_schedules WHERE schedule_id = ?",
                        (schedule_id,),
                    )
                else:
                    cur = await conn.execute(
                        "DELETE FROM harness_schedules WHERE schedule_id = ? AND tenant_id = ?",
                        (schedule_id, tenant_id),
                    )
                deleted = cur.rowcount > 0
                await conn.execute("COMMIT")
                return deleted
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # HITL Approval Tickets
    # ------------------------------------------------------------------
    async def upsert_hitl_ticket(
        self, ticket: HitlTicketRecord, *, expected_revision: int | None = None
    ) -> HitlTicketRecord:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    "SELECT tenant_id, revision FROM harness_hitl_tickets WHERE ticket_id = ?",
                    (ticket.ticket_id,),
                ) as cur:
                    row = await cur.fetchone()
                if row is not None and row["tenant_id"] != ticket.tenant_id:
                    raise PermissionError(
                        f"Cross-tenant HITL ticket collision rejected for '{ticket.ticket_id}'."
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
                next_rev = cur_rev + 1
                stored = ticket.model_copy(deep=True, update={"revision": next_rev})
                await conn.execute(
                    """
                    INSERT INTO harness_hitl_tickets
                        (ticket_id, tenant_id, app_name, status, sla_expires_epoch, revision, created_at_epoch, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(ticket_id) DO UPDATE SET
                        status = excluded.status,
                        sla_expires_epoch = excluded.sla_expires_epoch,
                        revision = excluded.revision,
                        payload_json = excluded.payload_json
                    """,
                    (
                        stored.ticket_id,
                        stored.tenant_id,
                        stored.app_name,
                        stored.status.value,
                        stored.sla_expires_epoch,
                        stored.revision,
                        stored.created_at_epoch,
                        stored.model_dump_json(),
                    ),
                )
                await conn.execute("COMMIT")
                return stored
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_hitl_ticket(self, tenant_id: str, ticket_id: str) -> HitlTicketRecord | None:
        conn = await self._get_conn()
        sql = "SELECT payload_json FROM harness_hitl_tickets WHERE ticket_id = ?"
        params: list[Any] = [ticket_id]
        if tenant_id != "*":
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        async with conn.execute(sql, tuple(params)) as cur:
            row = await cur.fetchone()
        return HitlTicketRecord.model_validate_json(row["payload_json"]) if row else None

    async def list_hitl_tickets(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        status: ApprovalStatus | None = None,
        limit: int = 50,
    ) -> PaginatedList[HitlTicketRecord]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if app_name:
            clauses.append("app_name = ?")
            params.append(app_name)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_hitl_tickets {where_sql} ORDER BY created_at_epoch DESC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [HitlTicketRecord.model_validate_json(r["payload_json"]) for r in rows], eff_limit
        )
        return PaginatedList[HitlTicketRecord](items=sliced, limit=eff_limit, truncated=truncated)

    async def expire_overdue_hitl_tickets(
        self,
        *,
        tenant_id: str = "*",
        now_epoch: float | None = None,
        limit: int = 50,
    ) -> list[HitlTicketRecord]:
        conn = await self._get_conn()
        now = float(now_epoch if now_epoch is not None else time.time())
        expired: list[HitlTicketRecord] = []
        clauses = ["status = 'PENDING'", "sla_expires_epoch <= ?"]
        params: list[Any] = [now]
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        params.append(max(1, int(limit)))
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    f"SELECT payload_json FROM harness_hitl_tickets WHERE {' AND '.join(clauses)} LIMIT ?",
                    tuple(params),
                ) as cur:
                    rows = await cur.fetchall()
                for r in rows:
                    rec = HitlTicketRecord.model_validate_json(r["payload_json"])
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
                        "UPDATE harness_hitl_tickets SET status = ?, revision = ?, payload_json = ? WHERE ticket_id = ?",
                        (
                            updated.status.value,
                            updated.revision,
                            updated.model_dump_json(),
                            updated.ticket_id,
                        ),
                    )
                    expired.append(updated)
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise
        return expired

    # ------------------------------------------------------------------
    # Dynamic A2A & MCP Registries
    # ------------------------------------------------------------------
    async def upsert_a2a_agent(
        self, record: RegisteredA2aAgentRecord
    ) -> RegisteredA2aAgentRecord:
        conn = await self._get_conn()
        stored = record.model_copy(deep=True, update={"updated_at_epoch": time.time()})
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    INSERT INTO harness_a2a_registry
                        (tenant_id, app_name, agent_name, enabled, updated_at_epoch, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(tenant_id, app_name, agent_name) DO UPDATE SET
                        enabled = excluded.enabled,
                        updated_at_epoch = excluded.updated_at_epoch,
                        payload_json = excluded.payload_json
                    """,
                    (
                        stored.tenant_id,
                        stored.app_name,
                        stored.agent_name,
                        1 if stored.enabled else 0,
                        stored.updated_at_epoch,
                        stored.model_dump_json(),
                    ),
                )
                await conn.execute("COMMIT")
                return stored
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_a2a_agent(
        self, tenant_id: str, app_name: str, agent_name: str
    ) -> RegisteredA2aAgentRecord | None:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT payload_json FROM harness_a2a_registry WHERE tenant_id = ? AND app_name = ? AND agent_name = ?",
            (tenant_id, app_name, agent_name),
        ) as cur:
            row = await cur.fetchone()
        return RegisteredA2aAgentRecord.model_validate_json(row["payload_json"]) if row else None

    async def list_a2a_agents(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[RegisteredA2aAgentRecord]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if app_name:
            clauses.append("app_name = ?")
            params.append(app_name)
        if enabled_only:
            clauses.append("enabled = 1")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_a2a_registry {where_sql} ORDER BY agent_name ASC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [RegisteredA2aAgentRecord.model_validate_json(r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[RegisteredA2aAgentRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def delete_a2a_agent(self, tenant_id: str, app_name: str, agent_name: str) -> bool:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                cur = await conn.execute(
                    "DELETE FROM harness_a2a_registry WHERE tenant_id = ? AND app_name = ? AND agent_name = ?",
                    (tenant_id, app_name, agent_name),
                )
                await conn.execute("COMMIT")
                return cur.rowcount > 0
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def upsert_mcp_server(
        self, record: RegisteredMcpServerRecord
    ) -> RegisteredMcpServerRecord:
        conn = await self._get_conn()
        stored = record.model_copy(deep=True, update={"updated_at_epoch": time.time()})
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    INSERT INTO harness_mcp_registry
                        (tenant_id, app_name, server_name, enabled, updated_at_epoch, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(tenant_id, app_name, server_name) DO UPDATE SET
                        enabled = excluded.enabled,
                        updated_at_epoch = excluded.updated_at_epoch,
                        payload_json = excluded.payload_json
                    """,
                    (
                        stored.tenant_id,
                        stored.app_name,
                        stored.server_name,
                        1 if stored.enabled else 0,
                        stored.updated_at_epoch,
                        stored.model_dump_json(),
                    ),
                )
                await conn.execute("COMMIT")
                return stored
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_mcp_server(
        self, tenant_id: str, app_name: str, server_name: str
    ) -> RegisteredMcpServerRecord | None:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT payload_json FROM harness_mcp_registry WHERE tenant_id = ? AND app_name = ? AND server_name = ?",
            (tenant_id, app_name, server_name),
        ) as cur:
            row = await cur.fetchone()
        return RegisteredMcpServerRecord.model_validate_json(row["payload_json"]) if row else None

    async def list_mcp_servers(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[RegisteredMcpServerRecord]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if app_name:
            clauses.append("app_name = ?")
            params.append(app_name)
        if enabled_only:
            clauses.append("enabled = 1")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_mcp_registry {where_sql} ORDER BY server_name ASC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [RegisteredMcpServerRecord.model_validate_json(r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[RegisteredMcpServerRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def delete_mcp_server(self, tenant_id: str, app_name: str, server_name: str) -> bool:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                cur = await conn.execute(
                    "DELETE FROM harness_mcp_registry WHERE tenant_id = ? AND app_name = ? AND server_name = ?",
                    (tenant_id, app_name, server_name),
                )
                await conn.execute("COMMIT")
                return cur.rowcount > 0
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # Channels, Inbound Idempotency & Outbound Delivery Outbox
    # ------------------------------------------------------------------
    async def upsert_channel(
        self, channel: ChannelSubscriptionRecord
    ) -> ChannelSubscriptionRecord:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    "SELECT tenant_id FROM harness_channels WHERE channel_id = ?",
                    (channel.channel_id,),
                ) as cur:
                    row = await cur.fetchone()
                if row is not None and row["tenant_id"] != channel.tenant_id:
                    raise PermissionError(
                        f"Cross-tenant channel collision rejected for '{channel.channel_id}'."
                    )
                await conn.execute(
                    """
                    INSERT INTO harness_channels
                        (channel_id, tenant_id, app_name, surface, enabled, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(channel_id) DO UPDATE SET
                        surface = excluded.surface,
                        enabled = excluded.enabled,
                        payload_json = excluded.payload_json
                    """,
                    (
                        channel.channel_id,
                        channel.tenant_id,
                        channel.app_name,
                        channel.surface,
                        1 if channel.enabled else 0,
                        channel.model_dump_json(),
                    ),
                )
                await conn.execute("COMMIT")
                return channel
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_channel(
        self, tenant_id: str, channel_id: str
    ) -> ChannelSubscriptionRecord | None:
        conn = await self._get_conn()
        sql = "SELECT payload_json FROM harness_channels WHERE channel_id = ?"
        params: list[Any] = [channel_id]
        if tenant_id != "*":
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        async with conn.execute(sql, tuple(params)) as cur:
            row = await cur.fetchone()
        return ChannelSubscriptionRecord.model_validate_json(row["payload_json"]) if row else None

    async def list_channels(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        surface: str | None = None,
        limit: int = 50,
    ) -> PaginatedList[ChannelSubscriptionRecord]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if app_name:
            clauses.append("app_name = ?")
            params.append(app_name)
        if surface:
            clauses.append("surface = ?")
            params.append(surface)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_channels {where_sql} ORDER BY channel_id ASC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [ChannelSubscriptionRecord.model_validate_json(r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[ChannelSubscriptionRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def record_inbound_event_if_new(self, event: InboundChannelEventRecord) -> bool:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                cur = await conn.execute(
                    """
                    INSERT INTO harness_inbound_events
                        (tenant_id, channel_id, event_id, received_at_epoch, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(tenant_id, channel_id, event_id) DO NOTHING
                    """,
                    (
                        event.tenant_id,
                        event.channel_id,
                        event.event_id,
                        event.received_at_epoch,
                        event.model_dump_json(),
                    ),
                )
                await conn.execute("COMMIT")
                return cur.rowcount == 1
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def update_inbound_event_outcome(
        self,
        *,
        tenant_id: str,
        channel_id: str,
        event_id: str,
        suppressed_quiet: bool,
        agent_reply: str | None,
    ) -> None:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    "SELECT payload_json FROM harness_inbound_events WHERE tenant_id = ? AND channel_id = ? AND event_id = ?",
                    (tenant_id, channel_id, event_id),
                ) as cur:
                    row = await cur.fetchone()
                if row is not None:
                    ev = InboundChannelEventRecord.model_validate_json(row["payload_json"])
                    updated = ev.model_copy(
                        deep=True,
                        update={
                            "suppressed_quiet": suppressed_quiet,
                            "agent_reply": agent_reply,
                        },
                    )
                    await conn.execute(
                        "UPDATE harness_inbound_events SET payload_json = ? WHERE tenant_id = ? AND channel_id = ? AND event_id = ?",
                        (updated.model_dump_json(), tenant_id, channel_id, event_id),
                    )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def list_inbound_events(
        self,
        tenant_id: str,
        *,
        channel_id: str | None = None,
        limit: int = 50,
    ) -> PaginatedList[InboundChannelEventRecord]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if channel_id:
            clauses.append("channel_id = ?")
            params.append(channel_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_inbound_events {where_sql} ORDER BY received_at_epoch DESC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [InboundChannelEventRecord.model_validate_json(r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[InboundChannelEventRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def enqueue_outbound_delivery(
        self, delivery: OutboundDeliveryRecord
    ) -> OutboundDeliveryRecord:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    INSERT INTO harness_outbound_deliveries
                        (delivery_id, tenant_id, app_name, status, next_attempt_epoch, created_at_epoch, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        delivery.delivery_id,
                        delivery.tenant_id,
                        delivery.app_name,
                        delivery.status.value,
                        delivery.next_attempt_epoch,
                        delivery.created_at_epoch,
                        delivery.model_dump_json(),
                    ),
                )
                await conn.execute("COMMIT")
                return delivery
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def list_due_outbound_deliveries(
        self, *, tenant_id: str = "*", now_epoch: float | None = None, limit: int = 50
    ) -> PaginatedList[OutboundDeliveryRecord]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        now = float(now_epoch if now_epoch is not None else time.time())
        clauses = ["status IN ('PENDING', 'FAILED')", "next_attempt_epoch <= ?"]
        params: list[Any] = [now]
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_outbound_deliveries WHERE {' AND '.join(clauses)} ORDER BY next_attempt_epoch ASC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [OutboundDeliveryRecord.model_validate_json(r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[OutboundDeliveryRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def update_outbound_delivery(
        self, delivery: OutboundDeliveryRecord
    ) -> OutboundDeliveryRecord:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    UPDATE harness_outbound_deliveries
                    SET status = ?, next_attempt_epoch = ?, payload_json = ?
                    WHERE delivery_id = ? AND tenant_id = ?
                    """,
                    (
                        delivery.status.value,
                        delivery.next_attempt_epoch,
                        delivery.model_dump_json(),
                        delivery.delivery_id,
                        delivery.tenant_id,
                    ),
                )
                await conn.execute("COMMIT")
                return delivery
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # Domain Capability Groups
    # ------------------------------------------------------------------
    async def upsert_domain_group(
        self, record: DomainGroupRecord, *, expected_revision: int | None = None
    ) -> DomainGroupRecord:
        conn = await self._get_conn()
        now = time.time()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    """
                    SELECT revision FROM harness_domain_groups
                    WHERE tenant_id = ? AND app_name = ? AND domain_id = ?
                    """,
                    (record.tenant_id, record.app_name, record.domain_id),
                ) as cur:
                    row = await cur.fetchone()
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
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(tenant_id, app_name, domain_id) DO UPDATE SET
                        enabled = excluded.enabled,
                        revision = excluded.revision,
                        updated_at_epoch = excluded.updated_at_epoch,
                        payload_json = excluded.payload_json
                    """,
                    (
                        stored.tenant_id,
                        stored.app_name,
                        stored.domain_id,
                        1 if stored.enabled else 0,
                        stored.revision,
                        stored.updated_at_epoch,
                        stored.model_dump_json(),
                    ),
                )
                await conn.execute("COMMIT")
                return stored
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_domain_group(
        self, tenant_id: str, app_name: str, domain_id: str
    ) -> DomainGroupRecord | None:
        conn = await self._get_conn()
        async with conn.execute(
            """
            SELECT payload_json FROM harness_domain_groups
            WHERE tenant_id = ? AND app_name = ? AND domain_id = ?
            """,
            (tenant_id, app_name, domain_id),
        ) as cur:
            row = await cur.fetchone()
        return DomainGroupRecord.model_validate_json(row["payload_json"]) if row else None

    async def list_domain_groups(
        self,
        tenant_id: str,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
    ) -> PaginatedList[DomainGroupRecord]:
        conn = await self._get_conn()
        eff_limit = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id != "*":
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if app_name:
            clauses.append("app_name = ?")
            params.append(app_name)
        if enabled_only:
            clauses.append("enabled = 1")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        async with conn.execute(
            f"SELECT payload_json FROM harness_domain_groups {where_sql} ORDER BY domain_id ASC LIMIT ?",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        sliced, truncated = _paginate(
            [DomainGroupRecord.model_validate_json(r["payload_json"]) for r in rows],
            eff_limit,
        )
        return PaginatedList[DomainGroupRecord](
            items=sliced, limit=eff_limit, truncated=truncated
        )

    async def delete_domain_group(
        self, tenant_id: str, app_name: str, domain_id: str
    ) -> bool:
        conn = await self._get_conn()
        async with self._tx_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                cur = await conn.execute(
                    """
                    DELETE FROM harness_domain_groups
                    WHERE tenant_id = ? AND app_name = ? AND domain_id = ?
                    """,
                    (tenant_id, app_name, domain_id),
                )
                deleted = cur.rowcount > 0
                await conn.execute("COMMIT")
                return deleted
            except Exception:
                await conn.execute("ROLLBACK")
                raise


class DurableA2aTaskStore(TaskStore):
    """
    Restart-safe `a2a.server.tasks.TaskStore` implementation backed by SQLite WAL (`aiosqlite`).
    Persists full A2A v1 protobuf `Task` state (`submitted`, `working`, `input-required`,
    `completed`, `failed`, `canceled`) across container restarts and multi-hop resumptions.
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        default_tenant_id: str = "local",
        require_auth: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.default_tenant_id = default_tenant_id
        self.require_auth = require_auth
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    def _effective_tenant(self) -> str:
        from .security import HarnessAuthorizationError, get_current_harness_principal

        principal = get_current_harness_principal()
        if principal is None:
            if self.require_auth:
                raise HarnessAuthorizationError("Authentication required for A2A TaskStore.")
            return self.default_tenant_id
        if principal.tenant_id != "*":
            return principal.tenant_id
        return self.default_tenant_id

    async def initialize(self) -> None:
        if self._conn is not None:
            return
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self.db_path), isolation_level=None)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA synchronous=NORMAL;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS harness_a2a_tasks (
                task_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL DEFAULT 'local',
                context_id TEXT NOT NULL,
                status_state INTEGER NOT NULL,
                updated_at_epoch REAL NOT NULL,
                task_proto_json TEXT NOT NULL
            )
            """
        )
        async with conn.execute("PRAGMA table_info(harness_a2a_tasks)") as info_cur:
            cols = {str(r["name"]) for r in await info_cur.fetchall()}
        if "tenant_id" not in cols:
            await conn.execute(
                "ALTER TABLE harness_a2a_tasks ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'local'"
            )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_harness_a2a_ctx ON harness_a2a_tasks (tenant_id, context_id, updated_at_epoch DESC)"
        )
        self._conn = conn

    async def _get_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            await self.initialize()
        assert self._conn is not None
        return self._conn

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def ping(self) -> bool:
        conn = await self._get_conn()
        async with conn.execute("SELECT 1 AS ok") as cur:
            row = await cur.fetchone()
        return bool(row is not None and int(row["ok"]) == 1)

    async def save(
        self, task: a2a_pb2.Task, context: ServerCallContext | None = None
    ) -> None:
        _ = context
        conn = await self._get_conn()
        tenant_id = self._effective_tenant()
        serialized = json_format.MessageToJson(task, preserving_proto_field_name=True)
        state_int = int(task.status.state) if task.HasField("status") else 0
        now = time.time()
        async with self._lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    INSERT INTO harness_a2a_tasks
                        (task_id, tenant_id, context_id, status_state, updated_at_epoch, task_proto_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(task_id) DO UPDATE SET
                        context_id = excluded.context_id,
                        status_state = excluded.status_state,
                        updated_at_epoch = excluded.updated_at_epoch,
                        task_proto_json = excluded.task_proto_json
                    WHERE harness_a2a_tasks.tenant_id = excluded.tenant_id
                    """,
                    (task.id, tenant_id, task.context_id, state_int, now, serialized),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get(
        self, task_id: str, context: ServerCallContext | None = None
    ) -> a2a_pb2.Task | None:
        _ = context
        conn = await self._get_conn()
        tenant_id = self._effective_tenant()
        async with conn.execute(
            "SELECT task_proto_json FROM harness_a2a_tasks WHERE task_id = ? AND tenant_id = ?",
            (task_id, tenant_id),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        return json_format.Parse(row["task_proto_json"], a2a_pb2.Task())

    async def delete(
        self, task_id: str, context: ServerCallContext | None = None
    ) -> None:
        _ = context
        conn = await self._get_conn()
        tenant_id = self._effective_tenant()
        async with self._lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    "DELETE FROM harness_a2a_tasks WHERE task_id = ? AND tenant_id = ?",
                    (task_id, tenant_id),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def list(
        self,
        params: a2a_pb2.ListTasksRequest,
        context: ServerCallContext | None = None,
    ) -> a2a_pb2.ListTasksResponse:
        _ = context
        conn = await self._get_conn()
        tenant_id = self._effective_tenant()
        page_size = int(params.page_size) if params.page_size > 0 else 50
        offset = int(params.page_token) if str(params.page_token).isdigit() else 0

        clauses: list[str] = ["tenant_id = ?"]
        sql_params: list[Any] = [tenant_id]
        if params.context_id:
            clauses.append("context_id = ?")
            sql_params.append(params.context_id)
        if int(params.status) != 0:
            clauses.append("status_state = ?")
            sql_params.append(int(params.status))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        async with conn.execute(
            f"SELECT COUNT(*) AS total FROM harness_a2a_tasks {where_sql}",
            tuple(sql_params),
        ) as cnt_cur:
            cnt_row = await cnt_cur.fetchone()
        total_size = int(cnt_row["total"]) if cnt_row else 0

        async with conn.execute(
            f"SELECT task_proto_json FROM harness_a2a_tasks {where_sql} ORDER BY updated_at_epoch DESC LIMIT ? OFFSET ?",
            (*sql_params, page_size + 1, offset),
        ) as cur:
            rows = await cur.fetchall()

        has_more = len(rows) > page_size
        tasks = [
            json_format.Parse(r["task_proto_json"], a2a_pb2.Task())
            for r in rows[:page_size]
        ]
        next_token = str(offset + page_size) if has_more else ""
        return a2a_pb2.ListTasksResponse(
            tasks=tasks,
            next_page_token=next_token,
            page_size=page_size,
            total_size=total_size,
        )
