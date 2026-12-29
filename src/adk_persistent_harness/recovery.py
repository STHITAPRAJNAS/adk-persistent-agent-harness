from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from typing import Any

import httpx

from .models import (
    ApprovalStatus,
    FailureCategory,
    GoalStatus,
    HitlTicketRecord,
    TaskRecord,
    TaskStatus,
)
from .security import HarnessAuthorizationError
from .store import ControlPlaneStorePort
from .telemetry import HarnessTelemetry

logger = logging.getLogger("adk_persistent_harness.recovery")

_NON_RETRYABLE_CATEGORIES = frozenset(
    {FailureCategory.POLICY_DENIED, FailureCategory.DETERMINISTIC}
)


class FailureClassifier:
    """
    Classifies task and subagent failures into actionable recovery categories.
    """

    @staticmethod
    def classify(error: Exception | str) -> FailureCategory:
        if isinstance(error, (HarnessAuthorizationError, PermissionError)):
            return FailureCategory.POLICY_DENIED
        if isinstance(error, (TimeoutError, asyncio.TimeoutError, ConnectionError, httpx.TransportError)):
            return FailureCategory.TRANSIENT
        if isinstance(error, (ValueError, KeyError, TypeError)):
            return FailureCategory.DETERMINISTIC

        msg = str(error).lower()
        if any(tok in msg for tok in ("rbac denial", "tenant isolation", "unauthorized", "403", "401", "denied_by_policy")):
            return FailureCategory.POLICY_DENIED
        if any(tok in msg for tok in ("429", "rate limit", "quota exceeded", "too many requests")):
            return FailureCategory.RATE_LIMIT
        if any(tok in msg for tok in ("acceptance criteria", "verification failed", "verifier rejected")):
            return FailureCategory.VALIDATION_FAILED
        if any(tok in msg for tok in ("circuit breaker", "upstream agent", "mcp server unavailable", "a2a")):
            return FailureCategory.DEPENDENCY
        if any(tok in msg for tok in ("timeout", "timed out", "502", "503", "504", "connection", "lease expired")):
            return FailureCategory.TRANSIENT
        return FailureCategory.DETERMINISTIC


def compute_retry_backoff_seconds(
    attempt: int,
    category: FailureCategory,
    *,
    task_id: str = "",
    base_delay_sec: float = 1.0,
    max_delay_sec: float = 300.0,
) -> float:
    multiplier = 3.0 if category == FailureCategory.RATE_LIMIT else 2.0
    exp_delay = base_delay_sec * (multiplier ** max(0, attempt - 1))
    # Deterministic jitter in [0.85, 1.15] seeded by (task_id, attempt) to prevent thundering herds
    digest = hashlib.sha256(f"{task_id}:{attempt}".encode("utf-8")).digest()
    jitter_factor = 0.85 + (digest[0] / 255.0) * 0.30
    return round(min(max_delay_sec, exp_delay * jitter_factor), 3)


class TaskRecoverySupervisor:
    """
    Automated failure management, zombie lease reclamation, retry scheduling,
    Dead-Letter Queue (DLQ) quarantine, and automatic Human-in-the-Loop escalation.
    """

    def __init__(
        self,
        *,
        store: ControlPlaneStorePort,
        telemetry: HarnessTelemetry | None = None,
        base_retry_delay_sec: float = 1.0,
        max_retry_delay_sec: float = 300.0,
        sweep_interval_seconds: float = 5.0,
    ) -> None:
        self.store = store
        self.telemetry = telemetry
        self.base_retry_delay_sec = base_retry_delay_sec
        self.max_retry_delay_sec = max_retry_delay_sec
        self.sweep_interval_seconds = max(0.1, float(sweep_interval_seconds))
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop(), name="adk-harness-recovery-sweeper")

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
            self._task = None

    async def _loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await self.sweep_expired_leases_and_slas()
            except Exception as exc:
                logger.exception("Recovery sweep failed: %s", exc)
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self.sweep_interval_seconds
                )
            except asyncio.TimeoutError:
                pass

    async def handle_task_failure(
        self,
        task: TaskRecord,
        error: Exception | str,
        *,
        category_override: FailureCategory | None = None,
        remediation_hint: str | None = None,
        escalate_to_hitl_on_dlq: bool = True,
        now_epoch: float | None = None,
    ) -> TaskRecord:
        now = float(now_epoch if now_epoch is not None else time.time())
        category = category_override or FailureClassifier.classify(error)
        err_msg = f"{type(error).__name__}: {error}" if isinstance(error, Exception) else str(error)

        ckpt = dict(task.checkpoint)
        if remediation_hint:
            history = list(ckpt.get("remediation_history") or [])
            history.append({"attempt": task.attempt_count, "hint": remediation_hint, "at": now})
            ckpt["remediation_history"] = history

        can_retry = (
            category not in _NON_RETRYABLE_CATEGORIES
            and task.attempt_count < task.max_attempts
        )

        if can_retry:
            delay = compute_retry_backoff_seconds(
                max(1, task.attempt_count),
                category,
                task_id=task.task_id,
                base_delay_sec=self.base_retry_delay_sec,
                max_delay_sec=self.max_retry_delay_sec,
            )
            scheduled = task.model_copy(
                deep=True,
                update={
                    "status": TaskStatus.RETRY_SCHEDULED,
                    "next_run_epoch": now + delay,
                    "lease_owner": None,
                    "lease_expires_epoch": None,
                    "last_error": err_msg,
                    "failure_category": category,
                    "checkpoint": ckpt,
                },
            )
            saved = await self.store.upsert_task(scheduled, expected_revision=task.revision)
            if self.telemetry is not None:
                self.telemetry.metrics.inc_counter(
                    "adk_harness_task_retries_total",
                    labels={"app_name": task.app_name, "category": category.value},
                    help_text="Total automatic task retries scheduled by recovery supervisor",
                )
            return saved

        from .security import StaleControlRevisionError

        dlq_reason = (
            f"Non-retryable failure ({category.value}): {err_msg}"
            if category in _NON_RETRYABLE_CATEGORIES
            else f"Exhausted {task.attempt_count}/{task.max_attempts} attempts ({category.value}): {err_msg}"
        )
        # Perform atomic CAS transition to DEAD_LETTER first so losing multi-pod races
        # never leave orphaned pending HITL tickets in the database.
        dead_task = task.model_copy(
            deep=True,
            update={
                "status": TaskStatus.DEAD_LETTER,
                "lease_owner": None,
                "lease_expires_epoch": None,
                "last_error": err_msg,
                "failure_category": category,
                "dead_letter_reason": dlq_reason,
                "checkpoint": ckpt,
            },
        )
        saved_dead = await self.store.upsert_task(dead_task, expected_revision=task.revision)

        if escalate_to_hitl_on_dlq:
            ticket = await self.store.upsert_hitl_ticket(
                HitlTicketRecord(
                    tenant_id=task.tenant_id,
                    app_name=task.app_name,
                    user_id=task.user_id,
                    domain_id=task.domain_id,
                    session_id=f"recovery_{task.task_id}",
                    function_call_id=f"fc_dlq_{task.task_id}",
                    tool_name="recover_dead_letter_task",
                    action_summary=f"Task '{task.title}' entered DEAD_LETTER: {dlq_reason}",
                    risk_level="high",
                    requested_payload={
                        "task_id": task.task_id,
                        "goal_id": task.goal_id,
                        "failure_category": category.value,
                        "last_error": err_msg,
                    },
                    goal_id=task.goal_id,
                    task_id=task.task_id,
                )
            )
            try:
                saved_dead = await self.store.upsert_task(
                    saved_dead.model_copy(
                        deep=True, update={"hitl_ticket_id": ticket.ticket_id}
                    ),
                    expected_revision=saved_dead.revision,
                )
            except StaleControlRevisionError:
                pass

        if task.goal_id:
            goal = await self.store.get_goal(task.tenant_id, task.goal_id)
            if goal is not None and goal.status == GoalStatus.ACTIVE:
                try:
                    await self.store.upsert_goal(
                        goal.model_copy(
                            deep=True,
                            update={
                                "status": GoalStatus.BLOCKED,
                                "blocker_summary": f"Task {task.task_id} dead-lettered: {dlq_reason}",
                            },
                        ),
                        expected_revision=goal.revision,
                    )
                except StaleControlRevisionError:
                    pass

        if self.telemetry is not None:
            self.telemetry.metrics.inc_counter(
                "adk_harness_tasks_dead_letter_total",
                labels={"app_name": task.app_name, "category": category.value},
                help_text="Total tasks moved to DEAD_LETTER queue",
            )
        return saved_dead

    async def sweep_expired_leases_and_slas(
        self, *, tenant_id: str = "*", now_epoch: float | None = None
    ) -> dict[str, Any]:
        from .security import StaleControlRevisionError

        now = float(now_epoch if now_epoch is not None else time.time())
        expired_leases = await self.store.list_expired_lease_tasks(
            tenant_id=tenant_id, now_epoch=now, limit=50
        )
        reclaimed_ids: list[str] = []
        for zombie in expired_leases.items:
            try:
                updated = await self.handle_task_failure(
                    zombie,
                    "Worker lease expired prior to completion (crash or hang detected)",
                    category_override=FailureCategory.TRANSIENT,
                    now_epoch=now,
                )
                reclaimed_ids.append(updated.task_id)
            except StaleControlRevisionError:
                continue

        expired_tickets = await self.store.expire_overdue_hitl_tickets(
            tenant_id=tenant_id, now_epoch=now, limit=50
        )
        expired_ticket_ids: list[str] = []
        for ticket in expired_tickets:
            expired_ticket_ids.append(ticket.ticket_id)
            if ticket.task_id:
                waiting_task = await self.store.get_task(ticket.tenant_id, ticket.task_id)
                if waiting_task is not None and waiting_task.status == TaskStatus.WAITING_APPROVAL:
                    try:
                        await self.store.upsert_task(
                            waiting_task.model_copy(
                                deep=True,
                                update={
                                    "status": TaskStatus.DEAD_LETTER,
                                    "dead_letter_reason": f"HITL approval ticket {ticket.ticket_id} SLA expired",
                                },
                            ),
                            expected_revision=waiting_task.revision,
                        )
                    except StaleControlRevisionError:
                        pass
            if ticket.goal_id:
                goal = await self.store.get_goal(ticket.tenant_id, ticket.goal_id)
                if goal is not None and goal.status in (GoalStatus.ACTIVE, GoalStatus.WAITING_APPROVAL):
                    try:
                        await self.store.upsert_goal(
                            goal.model_copy(
                                deep=True,
                                update={
                                    "status": GoalStatus.BLOCKED,
                                    "blocker_summary": f"Approval ticket {ticket.ticket_id} expired",
                                },
                            ),
                            expected_revision=goal.revision,
                        )
                    except StaleControlRevisionError:
                        pass
        if self.telemetry is not None and reclaimed_ids:
            self.telemetry.metrics.inc_counter(
                "adk_harness_zombie_leases_reclaimed_total",
                float(len(reclaimed_ids)),
                help_text="Total expired task leases reclaimed by recovery supervisor",
            )
        return {
            "reclaimed_tasks": reclaimed_ids,
            "expired_hitl_tickets": expired_ticket_ids,
            "leases_truncated": expired_leases.truncated,
            "expired_status": ApprovalStatus.EXPIRED.value,
        }
