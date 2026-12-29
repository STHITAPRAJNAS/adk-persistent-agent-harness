from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import inspect
import logging
import math
import time
from typing import Any, Awaitable, Callable, Sequence

from pydantic import BaseModel

from .memory_bridge import CompositeMemoryHarnessBridge
from .models import (
    GoalRecord,
    GoalStatus,
    HarnessRole,
    OutboundDeliveryRecord,
    ScheduleRecord,
    TaskRecord,
    TaskStatus,
    TriggerKind,
)
from .security import HarnessPrincipal, principal_context
from .store import ControlPlaneStorePort
from .telemetry import HarnessTelemetry

logger = logging.getLogger("adk_persistent_harness.scheduler")

QUIET_TOKEN = "[quiet]"


def is_quiet_response(text: str | None) -> bool:
    if text is None:
        return True
    cleaned = text.strip()
    if not cleaned:
        return True
    return cleaned.lower().startswith(QUIET_TOKEN)


class CronExpression:
    """
    Deterministic 5-field UTC Cron evaluator (`minute hour day_of_month month day_of_week`).
    Supports `*`, `*/step`, `start-end`, `start-end/step`, and comma-separated lists.
    In `day_of_week`, both `0` and `7` represent Sunday (`1` = Monday .. `6` = Saturday).
    """

    def __init__(self, expr: str) -> None:
        parts = expr.strip().split()
        if len(parts) != 5:
            raise ValueError(
                f"Invalid 5-field cron expression '{expr}': expected 'min hour dom month dow'."
            )
        self.raw = expr.strip()
        self.minutes = self._parse_field(parts[0], 0, 59)
        self.hours = self._parse_field(parts[1], 0, 23)
        self.dom_wildcard = parts[2] == "*"
        self.dow_wildcard = parts[4] == "*"
        self.days_of_month = self._parse_field(parts[2], 1, 31)
        self.months = self._parse_field(parts[3], 1, 12)
        raw_dow = self._parse_field(parts[4], 0, 7)
        self.days_of_week = {(0 if d == 7 else d) for d in raw_dow}

    @staticmethod
    def _parse_field(token: str, min_val: int, max_val: int) -> set[int]:
        values: set[int] = set()
        for segment in token.split(","):
            seg = segment.strip()
            if not seg:
                raise ValueError(f"Empty segment in cron field '{token}'.")
            step = 1
            if "/" in seg:
                base_str, step_str = seg.split("/", 1)
                step = int(step_str)
                if step <= 0:
                    raise ValueError(f"Cron step must be positive in '{token}'.")
            else:
                base_str = seg

            if base_str == "*":
                lo, hi = min_val, max_val
            elif "-" in base_str:
                lo_s, hi_s = base_str.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
            else:
                lo = hi = int(base_str)

            if lo < min_val or hi > max_val or lo > hi:
                raise ValueError(
                    f"Cron value out of bounds [{min_val}..{max_val}] in '{token}'."
                )
            for v in range(lo, hi + 1, step):
                values.add(v)
        if not values:
            raise ValueError(f"Cron field '{token}' resolved to empty set.")
        return values

    def _matches_day(self, dt: datetime) -> bool:
        cron_dow = (dt.weekday() + 1) % 7  # Python Mon=0..Sun=6 -> Cron Sun=0..Sat=6
        dom_match = dt.day in self.days_of_month
        dow_match = cron_dow in self.days_of_week
        if self.dom_wildcard and self.dow_wildcard:
            return True
        if self.dom_wildcard:
            return dow_match
        if self.dow_wildcard:
            return dom_match
        # Standard Vixie cron OR semantics when both DOM and DOW are restricted
        return dom_match or dow_match

    def next_after(self, after_epoch: float) -> float:
        base = datetime.fromtimestamp(after_epoch, tz=timezone.utc).replace(
            second=0, microsecond=0
        ) + timedelta(minutes=1)
        limit_dt = base + timedelta(days=366 * 4)
        cur = base
        while cur <= limit_dt:
            if cur.month not in self.months:
                if cur.month == 12:
                    cur = cur.replace(year=cur.year + 1, month=1, day=1, hour=0, minute=0)
                else:
                    cur = cur.replace(month=cur.month + 1, day=1, hour=0, minute=0)
                continue
            if not self._matches_day(cur):
                cur = (cur + timedelta(days=1)).replace(hour=0, minute=0)
                continue
            if cur.hour not in self.hours:
                cur = (cur + timedelta(hours=1)).replace(minute=0)
                continue
            if cur.minute not in self.minutes:
                cur += timedelta(minutes=1)
                continue
            return cur.timestamp()
        raise RuntimeError(f"Cron expression '{self.raw}' did not match within 4 years.")


def compute_next_fire_epoch(schedule: ScheduleRecord, after_epoch: float) -> tuple[float, bool]:
    """
    Returns `(next_fire_epoch, disable_after_claim)`.
    """
    if schedule.trigger_kind == TriggerKind.CRON:
        if not schedule.cron_expr:
            raise ValueError(f"Schedule '{schedule.schedule_id}' (CRON) requires `cron_expr`.")
        return CronExpression(schedule.cron_expr).next_after(after_epoch), False

    if schedule.trigger_kind in (
        TriggerKind.INTERVAL,
        TriggerKind.HEARTBEAT,
        TriggerKind.AUTO_DREAM,
        TriggerKind.CONDITION,
    ):
        default_iv = 60.0 if schedule.trigger_kind == TriggerKind.CONDITION else 3600.0
        iv = float(schedule.interval_seconds or default_iv)
        if iv <= 0:
            raise ValueError(f"Schedule '{schedule.schedule_id}' interval_seconds must be > 0.")
        return after_epoch + iv, False

    if schedule.trigger_kind == TriggerKind.ONE_SHOT:
        target = float(schedule.run_at_epoch or after_epoch)
        return target, True

    raise ValueError(f"Unsupported TriggerKind: {schedule.trigger_kind}")


class PlannedScheduleSpec(BaseModel):
    name: str
    trigger_kind: TriggerKind
    goal_id: str | None = None
    domain_id: str | None = None
    cron_expr: str | None = None
    interval_seconds: float | None = None
    base_interval_seconds: float | None = None
    max_interval_seconds: float | None = None
    prompt_payload: str = "__heartbeat__"
    quiet_if_noop: bool = True
    adaptive_backoff_enabled: bool = True
    auto_retire_on_goal_complete: bool = True
    rationale: str = ""


class AutoSchedulePlanner:
    """
    Autonomous schedule determination engine for long-running goals & multi-task DAGs.
    Determines heartbeat/cron cadences from goal priority, SLA metadata, and blocked/waiting
    task states, pairs multi-task goals with an app-level `AUTO_DREAM` consolidation schedule,
    and stays idempotent against existing active schedules.
    """

    @staticmethod
    def determine_goal_schedule_needs(
        *,
        goal: GoalRecord,
        tasks: Sequence[TaskRecord] = (),
        existing_schedules: Sequence[ScheduleRecord] = (),
    ) -> list[PlannedScheduleSpec]:
        if goal.status in (GoalStatus.COMPLETED, GoalStatus.FAILED):
            return []

        specs: list[PlannedScheduleSpec] = []
        has_goal_monitor = any(
            (s.enabled or s.locked_by_human)
            and s.goal_id == goal.goal_id
            and s.trigger_kind in (TriggerKind.HEARTBEAT, TriggerKind.CRON, TriggerKind.INTERVAL)
            for s in existing_schedules
        )
        if not has_goal_monitor:
            watch_cron = str(goal.metadata.get("watch_cron") or "").strip()
            if watch_cron:
                CronExpression(watch_cron)
                specs.append(
                    PlannedScheduleSpec(
                        name=f"auto-goal-cron-{goal.goal_id[-8:]}",
                        trigger_kind=TriggerKind.CRON,
                        goal_id=goal.goal_id,
                        domain_id=goal.domain_id,
                        cron_expr=watch_cron,
                        prompt_payload=f"__heartbeat__ Evaluate goal '{goal.title}' ({goal.goal_id}) progress and blockers.",
                        quiet_if_noop=True,
                        adaptive_backoff_enabled=False,
                        auto_retire_on_goal_complete=True,
                        rationale=f"Goal metadata requested explicit watch_cron='{watch_cron}'.",
                    )
                )
            else:
                if goal.priority >= 8:
                    base_iv, max_iv = 300.0, 1800.0
                elif goal.priority >= 5:
                    base_iv, max_iv = 900.0, 3600.0
                else:
                    base_iv, max_iv = 3600.0, 14400.0

                raw_sla_min = goal.metadata.get("sla_minutes")
                if raw_sla_min is not None:
                    try:
                        sla_val = float(raw_sla_min)
                    except (TypeError, ValueError):
                        sla_val = 0.0
                    if math.isfinite(sla_val) and sla_val > 0:
                        sla_quarter = max(60.0, (sla_val * 60.0) / 4.0)
                        base_iv = min(base_iv, sla_quarter)
                        max_iv = max(base_iv * 2.0, min(max_iv, sla_val * 60.0))

                has_urgent_wait = any(
                    t.status in (TaskStatus.WAITING_APPROVAL, TaskStatus.RETRY_SCHEDULED)
                    for t in tasks
                )
                if has_urgent_wait:
                    base_iv = min(base_iv, 300.0)

                specs.append(
                    PlannedScheduleSpec(
                        name=f"auto-goal-heartbeat-{goal.goal_id[-8:]}",
                        trigger_kind=TriggerKind.HEARTBEAT,
                        goal_id=goal.goal_id,
                        domain_id=goal.domain_id,
                        interval_seconds=base_iv,
                        base_interval_seconds=base_iv,
                        max_interval_seconds=max_iv,
                        prompt_payload=(
                            f"__heartbeat__ Check active tasks, retries, and blockers for goal "
                            f"'{goal.title}' ({goal.goal_id}); reply [quiet] if unchanged."
                        ),
                        quiet_if_noop=True,
                        adaptive_backoff_enabled=True,
                        auto_retire_on_goal_complete=True,
                        rationale=(
                            f"Priority={goal.priority} (urgent_wait={has_urgent_wait}) -> "
                            f"adaptive heartbeat [{base_iv}s .. {max_iv}s]."
                        ),
                    )
                )

        has_dream = any(
            (s.enabled or s.locked_by_human) and s.trigger_kind == TriggerKind.AUTO_DREAM
            for s in existing_schedules
        )
        wants_dream = len(tasks) >= 2 or bool(goal.metadata.get("enable_auto_dream"))
        if wants_dream and not has_dream:
            specs.append(
                PlannedScheduleSpec(
                    name=f"auto-dream-consolidation-{goal.app_name}",
                    trigger_kind=TriggerKind.AUTO_DREAM,
                    goal_id=None,
                    domain_id=goal.domain_id,
                    interval_seconds=3600.0,
                    base_interval_seconds=3600.0,
                    max_interval_seconds=14400.0,
                    prompt_payload="__auto_dream__",
                    quiet_if_noop=True,
                    adaptive_backoff_enabled=False,
                    auto_retire_on_goal_complete=False,
                    rationale=f"Multi-task goal ({len(tasks)} tasks) benefits from periodic 7-stage Auto-Dreaming.",
                )
            )

        return specs


ScheduleDispatchFn = Callable[[ScheduleRecord], Awaitable[str]]
ConditionPredicateFn = Callable[[ScheduleRecord], Any]


class PersistentSchedulerDaemon:
    """
    Multi-replica-safe persistent scheduler & Heartbeat enforcement loop.
    Uses atomic CAS schedule claiming (`claim_due_schedule`) so concurrent workers
    never double-fire the same tick, and enforces `[quiet]` suppression on Heartbeats.
    """

    def __init__(
        self,
        *,
        store: ControlPlaneStorePort,
        dispatch_fn: ScheduleDispatchFn,
        memory_bridge: CompositeMemoryHarnessBridge | None = None,
        telemetry: HarnessTelemetry | None = None,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        self.store = store
        self.dispatch_fn = dispatch_fn
        self.memory_bridge = memory_bridge
        self.telemetry = telemetry
        self.poll_interval_seconds = max(0.05, float(poll_interval_seconds))
        self._conditions: dict[str, ConditionPredicateFn] = {}
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None

    def register_condition(self, key: str, predicate: ConditionPredicateFn) -> None:
        if not key.strip():
            raise ValueError("Condition key must be non-empty.")
        self._conditions[key.strip()] = predicate

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop(), name="adk-harness-scheduler")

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
                await self.tick_once()
            except Exception as exc:
                logger.exception("Scheduler tick error: %s", exc)
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self.poll_interval_seconds
                )
            except asyncio.TimeoutError:
                pass

    async def tick_once(
        self, *, tenant_id: str = "*", now_epoch: float | None = None
    ) -> list[dict[str, Any]]:
        now = float(now_epoch if now_epoch is not None else time.time())
        due_page = await self.store.list_due_schedules(
            tenant_id=tenant_id, now_epoch=now, limit=50
        )
        outcomes: list[dict[str, Any]] = []

        for sched in due_page.items:
            next_fire, disable_after = compute_next_fire_epoch(sched, now)
            lateness = now - sched.next_fire_epoch
            if (
                sched.trigger_kind != TriggerKind.ONE_SHOT
                and lateness > sched.misfire_grace_seconds
            ):
                claimed_misfire = await self.store.claim_due_schedule(
                    schedule_id=sched.schedule_id,
                    expected_revision=sched.revision,
                    next_fire_epoch=next_fire,
                    fired_at_epoch=now,
                    disable_after_claim=False,
                )
                if claimed_misfire is not None:
                    if self.telemetry is not None:
                        self.telemetry.metrics.inc_counter(
                            "adk_harness_schedule_misfires_total",
                            labels={"app_name": sched.app_name, "kind": sched.trigger_kind.value},
                            help_text="Total scheduled runs skipped due to misfire grace window",
                        )
                    outcomes.append(
                        {"schedule_id": sched.schedule_id, "status": "misfire_skipped"}
                    )
                continue

            claimed = await self.store.claim_due_schedule(
                schedule_id=sched.schedule_id,
                expected_revision=sched.revision,
                next_fire_epoch=next_fire,
                fired_at_epoch=now,
                disable_after_claim=disable_after,
            )
            if claimed is None:
                # Another worker replica claimed this schedule revision first
                continue

            try:
                outcome = await self._execute_claimed_schedule(claimed, now=now)
                outcomes.append(outcome)
            except Exception as exc:
                logger.exception(
                    "Execution error on claimed schedule '%s': %s",
                    claimed.schedule_id,
                    exc,
                )
                outcomes.append(
                    {
                        "schedule_id": claimed.schedule_id,
                        "status": "execution_error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        return outcomes

    async def _execute_claimed_schedule(
        self, sched: ScheduleRecord, *, now: float
    ) -> dict[str, Any]:
        if sched.trigger_kind == TriggerKind.CONDITION:
            pred = self._conditions.get(sched.condition_key or "")
            if pred is None:
                raise KeyError(
                    f"Condition predicate '{sched.condition_key}' is not registered for schedule '{sched.schedule_id}'."
                )
            raw_eval = pred(sched)
            should_fire = bool(await raw_eval if inspect.isawaitable(raw_eval) else raw_eval)
            if not should_fire:
                return {"schedule_id": sched.schedule_id, "status": "condition_false"}

        # Scheduled agent turns run strictly with AGENT_CALLER (never TENANT_OPERATOR / HUMAN_APPROVER)
        # so agent-created schedules cannot escalate privileges to mutate locked_by_human schedules or approve HITL.
        scheduler_principal = HarnessPrincipal(
            subject=f"scheduler:{sched.schedule_id}",
            tenant_id=sched.tenant_id,
            roles=frozenset({HarnessRole.AGENT_CALLER}),
            allowed_apps=frozenset({sched.app_name}),
        )

        async def _cas_merge_schedule_runtime_updates(
            base_sched: ScheduleRecord, updates: dict[str, Any]
        ) -> None:
            from .security import StaleControlRevisionError

            try:
                await self.store.upsert_schedule(
                    base_sched.model_copy(deep=True, update=updates),
                    expected_revision=base_sched.revision,
                )
            except StaleControlRevisionError:
                live = await self.store.get_schedule(
                    base_sched.tenant_id, base_sched.schedule_id
                )
                # If deleted or concurrently disabled/locked by a human operator, never overwrite or resurrect
                if live is None:
                    return
                safe_updates = {
                    k: v
                    for k, v in updates.items()
                    if k == "last_outcome_summary" or (live.enabled and k != "enabled")
                }
                if not safe_updates:
                    return
                try:
                    await self.store.upsert_schedule(
                        live.model_copy(deep=True, update=safe_updates),
                        expected_revision=live.revision,
                    )
                except StaleControlRevisionError:
                    pass

        with principal_context(scheduler_principal):
            if (
                sched.goal_id
                and not sched.locked_by_human
                and sched.auto_retire_on_goal_complete
            ):
                pre_goal = await self.store.get_goal(sched.tenant_id, sched.goal_id)
                if pre_goal is not None and pre_goal.status in (
                    GoalStatus.COMPLETED,
                    GoalStatus.FAILED,
                ):
                    await _cas_merge_schedule_runtime_updates(
                        sched,
                        {
                            "enabled": False,
                            "last_outcome_summary": f"auto_retired:{pre_goal.status.value}",
                        },
                    )
                    return {
                        "schedule_id": sched.schedule_id,
                        "status": f"auto_retired_goal_{pre_goal.status.value.lower()}",
                        "quiet": True,
                        "notified_channels": 0,
                    }

            if sched.trigger_kind == TriggerKind.AUTO_DREAM:
                if self.memory_bridge is None:
                    raise RuntimeError("AUTO_DREAM schedule fired without a configured memory_bridge.")
                rep = await self.memory_bridge.run_dream_consolidation(
                    app_name=sched.app_name, tenant_id=sched.tenant_id, wait=True
                )
                summary = f"auto_dream_completed:{rep.get('triggered_by', 'scheduler')}"
                await _cas_merge_schedule_runtime_updates(
                    sched, {"last_outcome_summary": summary}
                )
                return {"schedule_id": sched.schedule_id, "status": "dream_completed", "report": rep}

            reply_text = await self.dispatch_fn(sched)
            quiet = sched.quiet_if_noop and is_quiet_response(reply_text)

            if sched.goal_id:
                from .security import StaleControlRevisionError

                goal = await self.store.get_goal(sched.tenant_id, sched.goal_id)
                if goal is not None:
                    try:
                        await self.store.upsert_goal(
                            goal.model_copy(deep=True, update={"last_heartbeat_epoch": now}),
                            expected_revision=goal.revision,
                        )
                    except StaleControlRevisionError:
                        pass

            sched_updates: dict[str, Any] = {
                "last_outcome_summary": "[quiet]" if quiet else reply_text[:500],
            }
            if sched.adaptive_backoff_enabled and sched.trigger_kind in (
                TriggerKind.HEARTBEAT,
                TriggerKind.INTERVAL,
            ):
                base_iv = float(
                    sched.base_interval_seconds or sched.interval_seconds or 300.0
                )
                max_iv = float(sched.max_interval_seconds or (base_iv * 4.0))
                if quiet:
                    next_quiet_cnt = sched.consecutive_quiet_fires + 1
                    cur_iv = float(sched.interval_seconds or base_iv)
                    tuned_iv = (
                        min(max_iv, cur_iv * 2.0) if next_quiet_cnt >= 2 else cur_iv
                    )
                else:
                    next_quiet_cnt = 0
                    tuned_iv = base_iv
                sched_updates.update(
                    {
                        "interval_seconds": tuned_iv,
                        "base_interval_seconds": base_iv,
                        "max_interval_seconds": max_iv,
                        "consecutive_quiet_fires": next_quiet_cnt,
                        "next_fire_epoch": now + tuned_iv,
                    }
                )

            await _cas_merge_schedule_runtime_updates(sched, sched_updates)

            if self.telemetry is not None:
                self.telemetry.metrics.inc_counter(
                    "adk_harness_schedule_fires_total",
                    labels={
                        "app_name": sched.app_name,
                        "kind": sched.trigger_kind.value,
                        "quiet": str(quiet).lower(),
                    },
                    help_text="Total scheduled triggers executed",
                )

            notified_channels = 0
            if not quiet:
                channels_page = await self.store.list_channels(
                    sched.tenant_id, app_name=sched.app_name, limit=10
                )
                for ch in channels_page.items:
                    if ch.enabled and ch.webhook_url:
                        await self.store.enqueue_outbound_delivery(
                            OutboundDeliveryRecord(
                                tenant_id=sched.tenant_id,
                                app_name=sched.app_name,
                                channel_id=ch.channel_id,
                                webhook_url=ch.webhook_url,
                                payload={
                                    "source": "persistent_schedule",
                                    "schedule_id": sched.schedule_id,
                                    "schedule_name": sched.name,
                                    "goal_id": sched.goal_id,
                                    "text": reply_text,
                                },
                            )
                        )
                        notified_channels += 1

            return {
                "schedule_id": sched.schedule_id,
                "status": "quiet_noop" if quiet else "executed",
                "quiet": quiet,
                "reply": reply_text,
                "notified_channels": notified_channels,
            }
