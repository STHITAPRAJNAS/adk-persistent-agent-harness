from __future__ import annotations

import time
from typing import Any, Sequence

from .context_hygiene import ProgressiveSkillRegistry
from .memory_bridge import CompositeMemoryHarnessBridge
from .models import (
    ApprovalStatus,
    ChannelSubscriptionRecord,
    ChannelWatchMode,
    DomainBundleManifest,
    DomainGroupRecord,
    FailureCategory,
    GoalRecord,
    GoalStatus,
    HarnessRole,
    HitlTicketRecord,
    InboundChannelEventRecord,
    McpTransportKind,
    PaginatedList,
    ProgressLedgerEntry,
    RegisteredA2aAgentRecord,
    RegisteredMcpServerRecord,
    ScheduleRecord,
    SkillDescriptor,
    TaskRecord,
    TaskStatus,
    TriggerKind,
    VerificationVerdict,
)
from .recovery import TaskRecoverySupervisor
from .scheduler import AutoSchedulePlanner, compute_next_fire_epoch
from .security import (
    DomainBoundaryViolationError,
    HarnessAuthorizationError,
    HarnessPrincipal,
    HarnessSecurityConfig,
    StaleControlRevisionError,
    get_current_domain_scope,
    get_current_harness_principal,
)
from .store import ControlPlaneStorePort
from .telemetry import HarnessTelemetry


class HarnessOperationsService:
    """
    Single shared operations & governance service invoked identically by BOTH
    FastAPI HTTP routes and Google ADK agent tools so authentication, RBAC,
    tenant isolation, and structural lifecycle invariants never drift.
    """

    def __init__(
        self,
        *,
        store: ControlPlaneStorePort,
        security_config: HarnessSecurityConfig,
        memory_bridge: CompositeMemoryHarnessBridge,
        recovery_supervisor: TaskRecoverySupervisor,
        telemetry: HarnessTelemetry,
        skill_registry: ProgressiveSkillRegistry | None = None,
    ) -> None:
        self.store = store
        self.security_config = security_config
        self.memory_bridge = memory_bridge
        self.recovery_supervisor = recovery_supervisor
        self.telemetry = telemetry
        self.skill_registry = skill_registry or ProgressiveSkillRegistry()

    # ------------------------------------------------------------------
    # Unified Authentication & RBAC Enforcement
    # ------------------------------------------------------------------
    def require_principal(
        self,
        required_roles: Sequence[HarnessRole],
        *,
        app_name: str | None = None,
        requested_tenant_id: str | None = None,
    ) -> tuple[HarnessPrincipal, str]:
        principal = get_current_harness_principal()
        if principal is None:
            if self.security_config.require_auth:
                raise HarnessAuthorizationError(
                    "Authentication required: no verified HarnessPrincipal in execution context."
                )
            principal = HarnessPrincipal(
                subject=self.security_config.local_dev_subject,
                tenant_id=self.security_config.local_dev_tenant_id,
                roles=frozenset(
                    {
                        HarnessRole.TENANT_OPERATOR,
                        HarnessRole.AGENT_CALLER,
                        HarnessRole.HUMAN_APPROVER,
                        HarnessRole.WEBHOOK_INGEST,
                    }
                ),
            )
        principal.assert_roles(required_roles)
        effective_tenant = principal.assert_tenant_and_app(
            app_name=app_name, requested_tenant_id=requested_tenant_id
        )
        return principal, effective_tenant

    # ------------------------------------------------------------------
    # Goals
    # ------------------------------------------------------------------
    async def create_goal(
        self,
        *,
        app_name: str,
        title: str,
        objective: str,
        acceptance_criteria: list[str] | None = None,
        priority: int = 5,
        domain_id: str | None = None,
        active_playbook_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        auto_schedule: bool = False,
        tenant_id: str | None = None,
    ) -> GoalRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        if eff_tenant == "*":
            raise ValueError("Creating a goal as global admin requires an explicit `tenant_id`.")
        active_dom = get_current_domain_scope()
        if (
            active_dom is not None
            and active_dom.strict_boundary
            and domain_id is not None
            and domain_id.strip() != active_dom.domain_id
        ):
            raise DomainBoundaryViolationError(
                f"Cannot create goal in domain '{domain_id}' while confined to strict domain '{active_dom.domain_id}'."
            )
        eff_domain = domain_id or (active_dom.domain_id if active_dom is not None else None)
        goal = GoalRecord(
            tenant_id=eff_tenant,
            app_name=app_name,
            user_id=principal.subject,
            domain_id=eff_domain,
            title=title.strip(),
            objective=objective.strip(),
            acceptance_criteria=[c.strip() for c in (acceptance_criteria or []) if c.strip()],
            priority=priority,
            active_playbook_id=active_playbook_id,
            metadata=dict(metadata or {}),
        )
        saved = await self.store.upsert_goal(goal, expected_revision=0)
        await self.memory_bridge.pin_goal_to_working_memory(
            app_name=app_name, user_id=principal.subject, goal=saved
        )
        self.telemetry.metrics.inc_counter(
            "adk_harness_goals_created_total",
            labels={"app_name": app_name},
            help_text="Total long-horizon goals created",
        )
        self.telemetry.record_audit_event(
            "goal.created",
            tenant_id=eff_tenant,
            app_name=app_name,
            actor=principal.subject,
            details={"goal_id": saved.goal_id, "title": saved.title, "auto_schedule": auto_schedule},
        )
        if auto_schedule:
            await self.reconcile_goal_schedules(
                app_name=app_name, goal_id=saved.goal_id, tenant_id=eff_tenant
            )
        return saved

    async def get_goal(self, goal_id: str, *, tenant_id: str | None = None) -> GoalRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            requested_tenant_id=tenant_id,
        )
        goal = await self.store.get_goal(eff_tenant, goal_id)
        if goal is None:
            raise KeyError(f"Goal '{goal_id}' not found.")
        principal.assert_tenant_and_app(app_name=goal.app_name, requested_tenant_id=goal.tenant_id)
        return goal

    async def list_goals(
        self,
        *,
        app_name: str | None = None,
        status: GoalStatus | None = None,
        limit: int = 50,
        tenant_id: str | None = None,
    ) -> PaginatedList[GoalRecord]:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        return await self.store.list_goals(
            eff_tenant, app_name=app_name, status=status, limit=limit
        )

    async def update_goal_status(
        self,
        *,
        goal_id: str,
        status: GoalStatus,
        blocker_summary: str | None = None,
        tenant_id: str | None = None,
    ) -> GoalRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            requested_tenant_id=tenant_id,
        )
        goal = await self.store.get_goal(eff_tenant, goal_id)
        if goal is None:
            raise KeyError(f"Goal '{goal_id}' not found.")
        principal.assert_tenant_and_app(app_name=goal.app_name, requested_tenant_id=goal.tenant_id)

        if status == GoalStatus.COMPLETED:
            tasks_page = await self.store.list_tasks(
                goal.tenant_id, app_name=goal.app_name, goal_id=goal.goal_id, limit=500
            )
            incomplete: list[str] = []
            for t in tasks_page.items:
                if t.status != TaskStatus.COMPLETED:
                    incomplete.append(f"{t.task_id}({t.status.value})")
                elif t.acceptance_criteria and (
                    t.verification_report is None or not t.verification_report.passed
                ):
                    incomplete.append(f"{t.task_id}(unverified)")
            if incomplete or tasks_page.truncated:
                raise ValueError(
                    "Premature goal completion rejected (early-victory guard): all goal tasks "
                    f"must be independently verified and COMPLETED first. Pending: {incomplete}"
                )

        updated = goal.model_copy(
            deep=True,
            update={"status": status, "blocker_summary": blocker_summary},
        )
        saved = await self.store.upsert_goal(updated, expected_revision=goal.revision)
        await self.memory_bridge.pin_goal_to_working_memory(
            app_name=saved.app_name, user_id=saved.user_id, goal=saved
        )
        retired_ids: list[str] = []
        if status in (GoalStatus.COMPLETED, GoalStatus.FAILED):
            scheds_page = await self.store.list_schedules(
                saved.tenant_id, app_name=saved.app_name, enabled_only=True, limit=200
            )
            for s in scheds_page.items:
                if (
                    s.goal_id == saved.goal_id
                    and not s.locked_by_human
                    and s.auto_retire_on_goal_complete
                ):
                    try:
                        await self.store.upsert_schedule(
                            s.model_copy(
                                deep=True,
                                update={
                                    "enabled": False,
                                    "last_outcome_summary": f"auto_retired_on_goal_{status.value.lower()}",
                                },
                            ),
                            expected_revision=s.revision,
                        )
                        retired_ids.append(s.schedule_id)
                    except StaleControlRevisionError:
                        pass
        self.telemetry.record_audit_event(
            "goal.status_updated",
            tenant_id=saved.tenant_id,
            app_name=saved.app_name,
            actor=principal.subject,
            details={
                "goal_id": saved.goal_id,
                "status": saved.status.value,
                "auto_retired_schedules": retired_ids,
            },
        )
        return saved

    # ------------------------------------------------------------------
    # Tasks & Independent Generator-Evaluator Verification
    # ------------------------------------------------------------------
    async def create_task(
        self,
        *,
        app_name: str,
        title: str,
        instruction: str,
        goal_id: str | None = None,
        domain_id: str | None = None,
        assigned_agent: str = "worker_subagent",
        depends_on: list[str] | None = None,
        acceptance_criteria: list[str] | None = None,
        priority: int = 5,
        max_attempts: int = 3,
        tenant_id: str | None = None,
    ) -> TaskRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        if eff_tenant == "*":
            raise ValueError("Creating a task as global admin requires an explicit `tenant_id`.")

        active_dom = get_current_domain_scope()
        if (
            active_dom is not None
            and active_dom.strict_boundary
            and domain_id is not None
            and domain_id.strip() != active_dom.domain_id
        ):
            raise DomainBoundaryViolationError(
                f"Cannot create task in domain '{domain_id}' while confined to strict domain '{active_dom.domain_id}'."
            )
        eff_domain = domain_id
        if eff_domain is None and goal_id:
            parent_goal = await self.store.get_goal(eff_tenant, goal_id)
            if parent_goal is not None:
                eff_domain = parent_goal.domain_id
        if eff_domain is None and active_dom is not None:
            eff_domain = active_dom.domain_id

        deps = [d.strip() for d in (depends_on or []) if d.strip()]
        initial_status = TaskStatus.READY
        if deps:
            for dep_id in deps:
                dep_task = await self.store.get_task(eff_tenant, dep_id)
                if dep_task is None:
                    raise KeyError(
                        f"Dependency task '{dep_id}' does not exist in tenant '{eff_tenant}'."
                    )
                if dep_task.status != TaskStatus.COMPLETED:
                    initial_status = TaskStatus.PENDING

        task = TaskRecord(
            goal_id=goal_id,
            tenant_id=eff_tenant,
            app_name=app_name,
            user_id=principal.subject,
            domain_id=eff_domain,
            title=title.strip(),
            instruction=instruction.strip(),
            assigned_agent=assigned_agent.strip() or "worker_subagent",
            depends_on=deps,
            acceptance_criteria=[c.strip() for c in (acceptance_criteria or []) if c.strip()],
            status=initial_status,
            priority=priority,
            max_attempts=max_attempts,
        )
        saved = await self.store.upsert_task(task, expected_revision=0)
        self.telemetry.metrics.inc_counter(
            "adk_harness_tasks_created_total",
            labels={"app_name": app_name, "initial_status": initial_status.value},
            help_text="Total persistent tasks created",
        )
        return saved

    async def get_task(self, task_id: str, *, tenant_id: str | None = None) -> TaskRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            requested_tenant_id=tenant_id,
        )
        task = await self.store.get_task(eff_tenant, task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        principal.assert_tenant_and_app(app_name=task.app_name, requested_tenant_id=task.tenant_id)
        return task

    async def list_tasks(
        self,
        *,
        app_name: str | None = None,
        goal_id: str | None = None,
        status: TaskStatus | None = None,
        limit: int = 50,
        tenant_id: str | None = None,
    ) -> PaginatedList[TaskRecord]:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        return await self.store.list_tasks(
            eff_tenant, app_name=app_name, goal_id=goal_id, status=status, limit=limit
        )

    async def claim_next_task(
        self,
        *,
        app_name: str,
        worker_id: str,
        lease_seconds: float = 60.0,
        tenant_id: str | None = None,
    ) -> TaskRecord | None:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        claimed = await self.store.claim_next_ready_task(
            tenant_id=eff_tenant,
            app_name=app_name,
            worker_id=worker_id,
            lease_seconds=lease_seconds,
        )
        if claimed is not None:
            self.telemetry.metrics.inc_counter(
                "adk_harness_tasks_claimed_total",
                labels={"app_name": app_name},
                help_text="Total tasks claimed under worker leases",
            )
        return claimed

    async def checkpoint_task(
        self,
        *,
        task_id: str,
        worker_id: str,
        checkpoint: dict[str, Any],
        lease_seconds: float = 60.0,
        tenant_id: str | None = None,
    ) -> TaskRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            requested_tenant_id=tenant_id,
        )
        task = await self.get_task(task_id, tenant_id=eff_tenant)
        principal.assert_tenant_and_app(app_name=task.app_name, requested_tenant_id=task.tenant_id)
        return await self.store.heartbeat_task_lease(
            tenant_id=task.tenant_id,
            task_id=task_id,
            worker_id=worker_id,
            lease_seconds=lease_seconds,
            checkpoint=checkpoint,
        )

    async def submit_task_output(
        self,
        *,
        task_id: str,
        worker_id: str,
        output_payload: dict[str, Any],
        tenant_id: str | None = None,
    ) -> TaskRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            requested_tenant_id=tenant_id,
        )
        task = await self.get_task(task_id, tenant_id=eff_tenant)
        principal.assert_tenant_and_app(app_name=task.app_name, requested_tenant_id=task.tenant_id)
        if task.status != TaskStatus.RUNNING:
            raise ValueError(
                f"Task '{task_id}' must be RUNNING to submit output (current={task.status.value})."
            )
        if task.lease_owner and task.lease_owner != worker_id:
            raise PermissionError(
                f"Worker '{worker_id}' cannot submit output for task leased by '{task.lease_owner}'."
            )

        if task.acceptance_criteria:
            updated = task.model_copy(
                deep=True,
                update={
                    "status": TaskStatus.AWAITING_VERIFICATION,
                    "output_payload": dict(output_payload),
                },
            )
            return await self.store.upsert_task(updated, expected_revision=task.revision)

        completed = task.model_copy(
            deep=True,
            update={
                "status": TaskStatus.COMPLETED,
                "lease_owner": None,
                "lease_expires_epoch": None,
                "output_payload": dict(output_payload),
            },
        )
        saved = await self.store.upsert_task(completed, expected_revision=task.revision)
        if saved.goal_id:
            await self.store.promote_dependents_if_ready(saved.tenant_id, saved.goal_id)
        return saved

    async def verify_task_completion(
        self,
        *,
        task_id: str,
        evaluator_id: str,
        criteria_results: dict[str, bool],
        remediation_feedback: str = "",
        tenant_id: str | None = None,
    ) -> TaskRecord:
        """
        Independent Generator-Evaluator gate (Anthropic harness verification pattern).
        Rejects self-grading when `evaluator_id == task.lease_owner` and requires every
        criterion in `task.acceptance_criteria` to pass explicitly.
        """
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            requested_tenant_id=tenant_id,
        )
        task = await self.get_task(task_id, tenant_id=eff_tenant)
        principal.assert_tenant_and_app(app_name=task.app_name, requested_tenant_id=task.tenant_id)

        if task.status != TaskStatus.AWAITING_VERIFICATION:
            raise ValueError(
                f"Task '{task_id}' is not AWAITING_VERIFICATION (current={task.status.value})."
            )
        if task.lease_owner and evaluator_id.strip() == task.lease_owner.strip():
            raise ValueError(
                f"Self-grading prohibited: worker '{evaluator_id}' cannot verify its own task '{task_id}'."
            )

        missing_or_failed = [
            crit for crit in task.acceptance_criteria if not bool(criteria_results.get(crit, False))
        ]
        passed = len(missing_or_failed) == 0
        verdict = VerificationVerdict(
            passed=passed,
            evaluated_by=evaluator_id.strip() or principal.subject,
            criteria_results={str(k): bool(v) for k, v in criteria_results.items()},
            remediation_feedback=remediation_feedback.strip(),
        )

        if passed:
            completed = task.model_copy(
                deep=True,
                update={
                    "status": TaskStatus.COMPLETED,
                    "lease_owner": None,
                    "lease_expires_epoch": None,
                    "verification_report": verdict,
                    "last_error": None,
                },
            )
            saved = await self.store.upsert_task(completed, expected_revision=task.revision)
            if saved.goal_id:
                await self.store.promote_dependents_if_ready(saved.tenant_id, saved.goal_id)
            self.telemetry.metrics.inc_counter(
                "adk_harness_task_verifications_total",
                labels={"app_name": task.app_name, "outcome": "passed"},
                help_text="Total independent task verification evaluations",
            )
            return saved

        task_with_verdict = await self.store.upsert_task(
            task.model_copy(deep=True, update={"verification_report": verdict}),
            expected_revision=task.revision,
        )
        self.telemetry.metrics.inc_counter(
            "adk_harness_task_verifications_total",
            labels={"app_name": task.app_name, "outcome": "rejected"},
            help_text="Total independent task verification evaluations",
        )
        feedback = remediation_feedback.strip() or (
            f"Failed acceptance criteria: {', '.join(missing_or_failed)}"
        )
        return await self.recovery_supervisor.handle_task_failure(
            task_with_verdict,
            f"Verifier '{verdict.evaluated_by}' rejected task output: {feedback}",
            category_override=FailureCategory.VALIDATION_FAILED,
            remediation_hint=feedback,
        )

    async def fail_task(
        self,
        *,
        task_id: str,
        error_message: str,
        category: FailureCategory | None = None,
        tenant_id: str | None = None,
    ) -> TaskRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            requested_tenant_id=tenant_id,
        )
        task = await self.get_task(task_id, tenant_id=eff_tenant)
        principal.assert_tenant_and_app(app_name=task.app_name, requested_tenant_id=task.tenant_id)
        return await self.recovery_supervisor.handle_task_failure(
            task, error_message, category_override=category
        )

    async def retry_dead_letter_task(
        self,
        *,
        task_id: str,
        reset_attempts: bool = True,
        remediation_note: str = "",
        tenant_id: str | None = None,
    ) -> TaskRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.HUMAN_APPROVER),
            requested_tenant_id=tenant_id,
        )
        task = await self.get_task(task_id, tenant_id=eff_tenant)
        principal.assert_tenant_and_app(app_name=task.app_name, requested_tenant_id=task.tenant_id)
        if task.status not in (TaskStatus.DEAD_LETTER, TaskStatus.CANCELED):
            raise ValueError(
                f"Only DEAD_LETTER or CANCELED tasks can be manually re-queued (current={task.status.value})."
            )
        ckpt = dict(task.checkpoint)
        if remediation_note:
            notes = list(ckpt.get("operator_notes") or [])
            notes.append({"by": principal.subject, "note": remediation_note, "at": time.time()})
            ckpt["operator_notes"] = notes

        requeued = task.model_copy(
            deep=True,
            update={
                "status": TaskStatus.READY,
                "attempt_count": 0 if reset_attempts else task.attempt_count,
                "next_run_epoch": time.time(),
                "dead_letter_reason": None,
                "lease_owner": None,
                "lease_expires_epoch": None,
                "checkpoint": ckpt,
            },
        )
        saved = await self.store.upsert_task(requeued, expected_revision=task.revision)
        if saved.goal_id:
            goal = await self.store.get_goal(saved.tenant_id, saved.goal_id)
            if goal is not None and goal.status == GoalStatus.BLOCKED:
                await self.store.upsert_goal(
                    goal.model_copy(
                        deep=True,
                        update={"status": GoalStatus.ACTIVE, "blocker_summary": None},
                    )
                )
        self.telemetry.record_audit_event(
            "task.dead_letter_requeued",
            tenant_id=saved.tenant_id,
            app_name=saved.app_name,
            actor=principal.subject,
            details={"task_id": saved.task_id, "reset_attempts": reset_attempts},
        )
        return saved

    # ------------------------------------------------------------------
    # Shift Progress Ledger
    # ------------------------------------------------------------------
    async def record_shift_progress(
        self,
        *,
        app_name: str,
        session_id: str,
        shift_agent: str,
        completed_summary: str,
        goal_id: str | None = None,
        task_id: str | None = None,
        artifacts_touched: list[str] | None = None,
        verification_summary: str = "",
        next_shift_instructions: str = "",
        blockers: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> ProgressLedgerEntry:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        if eff_tenant == "*":
            raise ValueError("Recording shift progress requires an explicit tenant scope.")
        entry = ProgressLedgerEntry(
            tenant_id=eff_tenant,
            app_name=app_name,
            user_id=principal.subject,
            goal_id=goal_id,
            task_id=task_id,
            session_id=session_id,
            shift_agent=shift_agent,
            completed_summary=completed_summary,
            artifacts_touched=list(artifacts_touched or []),
            verification_summary=verification_summary,
            next_shift_instructions=next_shift_instructions,
            blockers=list(blockers or []),
        )
        saved = await self.store.append_progress_entry(entry)
        await self.memory_bridge.pin_shift_handover_to_working_memory(
            app_name=app_name, user_id=principal.subject, entry=saved
        )
        return saved

    async def list_shift_progress(
        self,
        *,
        app_name: str | None = None,
        goal_id: str | None = None,
        task_id: str | None = None,
        limit: int = 50,
        tenant_id: str | None = None,
    ) -> PaginatedList[ProgressLedgerEntry]:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        return await self.store.list_progress_entries(
            eff_tenant,
            app_name=app_name,
            goal_id=goal_id,
            task_id=task_id,
            limit=limit,
        )

    # ------------------------------------------------------------------
    # Schedules & Heartbeats
    # ------------------------------------------------------------------
    async def create_schedule(
        self,
        *,
        app_name: str,
        name: str,
        trigger_kind: TriggerKind,
        cron_expr: str | None = None,
        interval_seconds: float | None = None,
        run_at_epoch: float | None = None,
        condition_key: str | None = None,
        goal_id: str | None = None,
        domain_id: str | None = None,
        playbook_id: str | None = None,
        prompt_payload: str = "__heartbeat__",
        quiet_if_noop: bool = True,
        misfire_grace_seconds: float = 120.0,
        created_by_kind: str | None = None,
        auto_managed: bool = False,
        locked_by_human: bool = False,
        auto_retire_on_goal_complete: bool | None = None,
        adaptive_backoff_enabled: bool = False,
        base_interval_seconds: float | None = None,
        max_interval_seconds: float | None = None,
        now_epoch: float | None = None,
        tenant_id: str | None = None,
    ) -> ScheduleRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        if eff_tenant == "*":
            raise ValueError("Creating a schedule requires an explicit tenant scope.")

        is_human_priv = principal.has_any_role(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.HUMAN_APPROVER)
        )
        if locked_by_human and not is_human_priv:
            raise HarnessAuthorizationError(
                f"RBAC denial for '{principal.subject}': only TENANT_OPERATOR or HUMAN_APPROVER "
                "may mark a schedule `locked_by_human=True`."
            )

        active_dom = get_current_domain_scope()
        if (
            active_dom is not None
            and active_dom.strict_boundary
            and domain_id is not None
            and domain_id.strip() != active_dom.domain_id
        ):
            raise DomainBoundaryViolationError(
                f"Cannot create schedule in domain '{domain_id}' while confined to strict domain '{active_dom.domain_id}'."
            )
        eff_domain = domain_id
        if eff_domain is None and goal_id:
            parent_goal = await self.store.get_goal(eff_tenant, goal_id)
            if parent_goal is not None:
                if (
                    active_dom is not None
                    and active_dom.strict_boundary
                    and parent_goal.domain_id
                    and parent_goal.domain_id != active_dom.domain_id
                ):
                    raise DomainBoundaryViolationError(
                        f"Cannot bind schedule to cross-domain goal '{goal_id}' outside '{active_dom.domain_id}'."
                    )
                eff_domain = parent_goal.domain_id
        if eff_domain is None and active_dom is not None:
            eff_domain = active_dom.domain_id

        eff_creator_kind = created_by_kind or (
            "auto_harness" if auto_managed else ("human" if is_human_priv else "agent")
        )
        eff_auto_retire = (
            bool(auto_managed)
            if auto_retire_on_goal_complete is None
            else bool(auto_retire_on_goal_complete)
        )
        eff_base_iv = base_interval_seconds or interval_seconds
        eff_max_iv = max_interval_seconds or (
            eff_base_iv * 4.0 if (adaptive_backoff_enabled and eff_base_iv) else None
        )

        now = float(now_epoch if now_epoch is not None else time.time())
        draft = ScheduleRecord(
            tenant_id=eff_tenant,
            app_name=app_name,
            user_id=principal.subject,
            domain_id=eff_domain,
            name=name.strip(),
            trigger_kind=trigger_kind,
            cron_expr=cron_expr,
            interval_seconds=interval_seconds,
            run_at_epoch=run_at_epoch,
            condition_key=condition_key,
            goal_id=goal_id,
            playbook_id=playbook_id,
            prompt_payload=prompt_payload,
            quiet_if_noop=quiet_if_noop,
            misfire_grace_seconds=misfire_grace_seconds,
            created_by_kind=eff_creator_kind,
            auto_managed=bool(auto_managed),
            locked_by_human=bool(locked_by_human),
            auto_retire_on_goal_complete=eff_auto_retire,
            adaptive_backoff_enabled=bool(adaptive_backoff_enabled),
            base_interval_seconds=eff_base_iv,
            max_interval_seconds=eff_max_iv,
            next_fire_epoch=now,
        )
        next_fire, _ = compute_next_fire_epoch(draft, now)
        draft = draft.model_copy(deep=True, update={"next_fire_epoch": next_fire})
        saved = await self.store.upsert_schedule(draft, expected_revision=0)
        self.telemetry.record_audit_event(
            "schedule.created",
            tenant_id=eff_tenant,
            app_name=app_name,
            actor=principal.subject,
            details={
                "schedule_id": saved.schedule_id,
                "kind": saved.trigger_kind.value,
                "created_by_kind": saved.created_by_kind,
                "auto_managed": saved.auto_managed,
                "locked_by_human": saved.locked_by_human,
            },
        )
        return saved

    async def list_schedules(
        self,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
        tenant_id: str | None = None,
    ) -> PaginatedList[ScheduleRecord]:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        return await self.store.list_schedules(
            eff_tenant, app_name=app_name, enabled_only=enabled_only, limit=limit
        )

    def _assert_can_mutate_schedule(
        self, principal: HarnessPrincipal, sched: ScheduleRecord
    ) -> None:
        principal.assert_tenant_and_app(app_name=sched.app_name, requested_tenant_id=sched.tenant_id)
        if sched.locked_by_human and not principal.has_any_role(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.HUMAN_APPROVER)
        ):
            raise HarnessAuthorizationError(
                f"Schedule '{sched.schedule_id}' ('{sched.name}') is locked_by_human=True and "
                f"cannot be modified, paused, or deleted by autonomous agent '{principal.subject}'."
            )

    async def update_schedule(
        self,
        *,
        schedule_id: str,
        enabled: bool | None = None,
        cron_expr: str | None = None,
        interval_seconds: float | None = None,
        prompt_payload: str | None = None,
        quiet_if_noop: bool | None = None,
        adaptive_backoff_enabled: bool | None = None,
        locked_by_human: bool | None = None,
        now_epoch: float | None = None,
        tenant_id: str | None = None,
    ) -> ScheduleRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            requested_tenant_id=tenant_id,
        )
        sched = await self.store.get_schedule(eff_tenant, schedule_id)
        if sched is None:
            raise KeyError(f"Schedule '{schedule_id}' not found.")
        self._assert_can_mutate_schedule(principal, sched)

        if locked_by_human is not None and not principal.has_any_role(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.HUMAN_APPROVER)
        ):
            raise HarnessAuthorizationError(
                f"RBAC denial for '{principal.subject}': only human operators may toggle `locked_by_human`."
            )

        updates: dict[str, Any] = {}
        recompute_fire = False
        if enabled is not None:
            updates["enabled"] = bool(enabled)
            if enabled and not sched.enabled:
                recompute_fire = True
        if cron_expr is not None:
            updates["cron_expr"] = cron_expr.strip() or None
            recompute_fire = True
        if interval_seconds is not None:
            if interval_seconds <= 0:
                raise ValueError("`interval_seconds` must be > 0.")
            new_iv = float(interval_seconds)
            updates["interval_seconds"] = new_iv
            updates["base_interval_seconds"] = new_iv
            if sched.max_interval_seconds is not None and sched.max_interval_seconds < new_iv:
                updates["max_interval_seconds"] = new_iv * 2.0
            updates["consecutive_quiet_fires"] = 0
            recompute_fire = True
        if prompt_payload is not None:
            updates["prompt_payload"] = prompt_payload
        if quiet_if_noop is not None:
            updates["quiet_if_noop"] = bool(quiet_if_noop)
        if adaptive_backoff_enabled is not None:
            updates["adaptive_backoff_enabled"] = bool(adaptive_backoff_enabled)
        if locked_by_human is not None:
            updates["locked_by_human"] = bool(locked_by_human)

        mutated = sched.model_copy(deep=True, update=updates)
        if recompute_fire:
            now = float(now_epoch if now_epoch is not None else time.time())
            next_fire, _ = compute_next_fire_epoch(mutated, now)
            mutated = mutated.model_copy(deep=True, update={"next_fire_epoch": next_fire})

        saved = await self.store.upsert_schedule(mutated, expected_revision=sched.revision)
        self.telemetry.record_audit_event(
            "schedule.updated",
            tenant_id=saved.tenant_id,
            app_name=saved.app_name,
            actor=principal.subject,
            details={"schedule_id": saved.schedule_id, "updates": list(updates.keys())},
        )
        return saved

    async def set_schedule_enabled(
        self, *, schedule_id: str, enabled: bool, tenant_id: str | None = None
    ) -> ScheduleRecord:
        return await self.update_schedule(
            schedule_id=schedule_id, enabled=enabled, tenant_id=tenant_id
        )

    async def delete_schedule(
        self, *, schedule_id: str, tenant_id: str | None = None
    ) -> bool:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            requested_tenant_id=tenant_id,
        )
        sched = await self.store.get_schedule(eff_tenant, schedule_id)
        if sched is None:
            raise KeyError(f"Schedule '{schedule_id}' not found.")
        self._assert_can_mutate_schedule(principal, sched)
        deleted = await self.store.delete_schedule(eff_tenant, schedule_id)
        if deleted:
            self.telemetry.record_audit_event(
                "schedule.deleted",
                tenant_id=sched.tenant_id,
                app_name=sched.app_name,
                actor=principal.subject,
                details={"schedule_id": schedule_id, "name": sched.name},
            )
        return deleted

    async def reconcile_goal_schedules(
        self,
        *,
        app_name: str,
        goal_id: str | None = None,
        now_epoch: float | None = None,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Autonomously inspects goal priority, SLAs, and DAG tasks to determine required
        schedules (`AutoSchedulePlanner`), provisions missing heartbeats / Auto-Dream
        jobs idempotently, and retires stale auto-managed schedules on completed/failed goals.
        """
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        existing_page = await self.store.list_schedules(
            eff_tenant, app_name=app_name, enabled_only=False, limit=250
        )
        working_schedules = list(existing_page.items)

        if goal_id:
            target_goal = await self.store.get_goal(eff_tenant, goal_id)
            if target_goal is None:
                raise KeyError(f"Goal '{goal_id}' not found.")
            goals_to_check = [target_goal]
        else:
            g_page = await self.store.list_goals(eff_tenant, app_name=app_name, limit=100)
            goals_to_check = list(g_page.items)

        created_records: list[dict[str, Any]] = []
        retired_ids: list[str] = []

        for g in goals_to_check:
            if g.status in (GoalStatus.COMPLETED, GoalStatus.FAILED):
                for s in list(working_schedules):
                    if (
                        s.enabled
                        and not s.locked_by_human
                        and s.goal_id == g.goal_id
                        and s.auto_retire_on_goal_complete
                    ):
                        disabled = await self.update_schedule(
                            schedule_id=s.schedule_id,
                            enabled=False,
                            now_epoch=now_epoch,
                            tenant_id=eff_tenant,
                        )
                        retired_ids.append(disabled.schedule_id)
                continue

            t_page = await self.store.list_tasks(
                eff_tenant, app_name=app_name, goal_id=g.goal_id, limit=200
            )
            planned = AutoSchedulePlanner.determine_goal_schedule_needs(
                goal=g,
                tasks=t_page.items,
                existing_schedules=working_schedules,
            )
            for spec in planned:
                created = await self.create_schedule(
                    app_name=app_name,
                    name=spec.name,
                    trigger_kind=spec.trigger_kind,
                    cron_expr=spec.cron_expr,
                    interval_seconds=spec.interval_seconds,
                    goal_id=spec.goal_id,
                    domain_id=spec.domain_id,
                    prompt_payload=spec.prompt_payload,
                    quiet_if_noop=spec.quiet_if_noop,
                    created_by_kind="auto_harness",
                    auto_managed=True,
                    locked_by_human=False,
                    auto_retire_on_goal_complete=spec.auto_retire_on_goal_complete,
                    adaptive_backoff_enabled=spec.adaptive_backoff_enabled,
                    base_interval_seconds=spec.base_interval_seconds,
                    max_interval_seconds=spec.max_interval_seconds,
                    now_epoch=now_epoch,
                    tenant_id=eff_tenant,
                )
                working_schedules.append(created)
                created_records.append(
                    {
                        "schedule": created.model_dump(mode="json"),
                        "rationale": spec.rationale,
                    }
                )

        return {
            "created_schedules": created_records,
            "retired_schedule_ids": retired_ids,
        }

    # ------------------------------------------------------------------
    # Human-in-the-Loop (HITL) Approvals
    # ------------------------------------------------------------------
    async def open_hitl_ticket(
        self,
        *,
        app_name: str,
        session_id: str,
        function_call_id: str,
        tool_name: str,
        action_summary: str,
        risk_level: str = "high",
        requested_payload: dict[str, Any] | None = None,
        invocation_id: str | None = None,
        goal_id: str | None = None,
        task_id: str | None = None,
        sla_seconds: float = 86400.0,
        tenant_id: str | None = None,
    ) -> HitlTicketRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        if eff_tenant == "*":
            raise ValueError("Opening a HITL ticket requires an explicit tenant scope.")
        now = time.time()
        active_dom = get_current_domain_scope()
        eff_domain = active_dom.domain_id if active_dom is not None else None
        if eff_domain is None and task_id:
            t_lookup = await self.store.get_task(eff_tenant, task_id)
            if t_lookup is not None:
                eff_domain = t_lookup.domain_id
        if eff_domain is None and goal_id:
            g_lookup = await self.store.get_goal(eff_tenant, goal_id)
            if g_lookup is not None:
                eff_domain = g_lookup.domain_id
        ticket = HitlTicketRecord(
            tenant_id=eff_tenant,
            app_name=app_name,
            user_id=principal.subject,
            domain_id=eff_domain,
            session_id=session_id,
            invocation_id=invocation_id,
            function_call_id=function_call_id,
            tool_name=tool_name,
            action_summary=action_summary,
            risk_level=risk_level,
            requested_payload=dict(requested_payload or {}),
            goal_id=goal_id,
            task_id=task_id,
            sla_expires_epoch=now + max(10.0, float(sla_seconds)),
        )
        saved = await self.store.upsert_hitl_ticket(ticket, expected_revision=0)
        if task_id:
            t = await self.store.get_task(eff_tenant, task_id)
            if t is not None and t.status in (TaskStatus.RUNNING, TaskStatus.READY):
                await self.store.upsert_task(
                    t.model_copy(
                        deep=True,
                        update={
                            "status": TaskStatus.WAITING_APPROVAL,
                            "hitl_ticket_id": saved.ticket_id,
                        },
                    )
                )
        if goal_id:
            g = await self.store.get_goal(eff_tenant, goal_id)
            if g is not None and g.status == GoalStatus.ACTIVE:
                await self.store.upsert_goal(
                    g.model_copy(deep=True, update={"status": GoalStatus.WAITING_APPROVAL})
                )
        self.telemetry.metrics.inc_counter(
            "adk_harness_hitl_tickets_opened_total",
            labels={"app_name": app_name, "risk_level": risk_level},
            help_text="Total Human-in-the-Loop approval tickets opened",
        )
        self.telemetry.record_audit_event(
            "hitl.opened",
            tenant_id=eff_tenant,
            app_name=app_name,
            actor=principal.subject,
            details={"ticket_id": saved.ticket_id, "tool_name": tool_name},
        )
        return saved

    async def get_hitl_ticket(
        self, ticket_id: str, *, tenant_id: str | None = None
    ) -> HitlTicketRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            requested_tenant_id=tenant_id,
        )
        ticket = await self.store.get_hitl_ticket(eff_tenant, ticket_id)
        if ticket is None:
            raise KeyError(f"HITL ticket '{ticket_id}' not found.")
        principal.assert_tenant_and_app(
            app_name=ticket.app_name, requested_tenant_id=ticket.tenant_id
        )
        return ticket

    async def list_hitl_tickets(
        self,
        *,
        app_name: str | None = None,
        status: ApprovalStatus | None = None,
        limit: int = 50,
        tenant_id: str | None = None,
    ) -> PaginatedList[HitlTicketRecord]:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        return await self.store.list_hitl_tickets(
            eff_tenant, app_name=app_name, status=status, limit=limit
        )

    async def decide_hitl_ticket(
        self,
        *,
        ticket_id: str,
        approved: bool,
        note: str = "",
        tenant_id: str | None = None,
    ) -> HitlTicketRecord:
        """
        Records a human approval/rejection decision.
        `decided_by` is strictly bound to the authenticated `HarnessPrincipal.subject`.
        """
        principal, eff_tenant = self.require_principal(
            (HarnessRole.HUMAN_APPROVER, HarnessRole.TENANT_OPERATOR),
            requested_tenant_id=tenant_id,
        )
        ticket = await self.store.get_hitl_ticket(eff_tenant, ticket_id)
        if ticket is None:
            raise KeyError(f"HITL ticket '{ticket_id}' not found.")
        principal.assert_tenant_and_app(
            app_name=ticket.app_name, requested_tenant_id=ticket.tenant_id
        )

        now = time.time()
        if ticket.status != ApprovalStatus.PENDING:
            raise ValueError(
                f"HITL ticket '{ticket_id}' is already finalized ({ticket.status.value})."
            )
        if ticket.sla_expires_epoch <= now:
            await self.store.expire_overdue_hitl_tickets(now_epoch=now)
            raise ValueError(f"HITL ticket '{ticket_id}' SLA has already expired.")

        next_status = ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
        decided = ticket.model_copy(
            deep=True,
            update={
                "status": next_status,
                "decided_by": principal.subject,
                "decision_note": note.strip(),
                "decided_at_epoch": now,
            },
        )
        saved = await self.store.upsert_hitl_ticket(decided, expected_revision=ticket.revision)

        if ticket.task_id:
            t = await self.store.get_task(ticket.tenant_id, ticket.task_id)
            if t is not None and t.status in (TaskStatus.WAITING_APPROVAL, TaskStatus.DEAD_LETTER):
                new_t_status = TaskStatus.READY if approved else TaskStatus.CANCELED
                await self.store.upsert_task(
                    t.model_copy(
                        deep=True,
                        update={
                            "status": new_t_status,
                            "attempt_count": 0 if approved else t.attempt_count,
                        },
                    )
                )
        if ticket.goal_id:
            g = await self.store.get_goal(ticket.tenant_id, ticket.goal_id)
            if g is not None and g.status in (GoalStatus.WAITING_APPROVAL, GoalStatus.BLOCKED):
                await self.store.upsert_goal(
                    g.model_copy(
                        deep=True,
                        update={
                            "status": GoalStatus.ACTIVE if approved else GoalStatus.BLOCKED,
                            "blocker_summary": None if approved else f"Rejected by {principal.subject}: {note}",
                        },
                    )
                )

        self.telemetry.metrics.inc_counter(
            "adk_harness_hitl_decisions_total",
            labels={"app_name": saved.app_name, "decision": next_status.value},
            help_text="Total finalized Human-in-the-Loop decisions",
        )
        self.telemetry.record_audit_event(
            "hitl.decided",
            tenant_id=saved.tenant_id,
            app_name=saved.app_name,
            actor=principal.subject,
            details={"ticket_id": saved.ticket_id, "decision": next_status.value},
        )
        return saved

    # ------------------------------------------------------------------
    # Dynamic A2A & MCP Registries
    # ------------------------------------------------------------------
    async def register_a2a_agent(
        self,
        *,
        app_name: str,
        agent_name: str,
        description: str,
        agent_card_url: str,
        domain_id: str | None = None,
        rpc_url: str | None = None,
        skills: list[str] | None = None,
        auth_header_env: str | None = None,
        allow_internal_http: bool = False,
        timeout_seconds: float = 120.0,
        max_hop_budget: int = 4,
        tenant_id: str | None = None,
    ) -> RegisteredA2aAgentRecord:
        from .registries import validate_a2a_card_url_transport
        from .security import validate_safe_peer_env_key

        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR,),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        if eff_tenant == "*":
            raise ValueError("Registering an A2A agent requires an explicit tenant scope.")
        clean_card_url = agent_card_url.strip()
        validate_a2a_card_url_transport(
            clean_card_url, allow_internal_http=bool(allow_internal_http)
        )
        clean_auth_env = (
            validate_safe_peer_env_key(auth_header_env) if auth_header_env else None
        )
        rec = RegisteredA2aAgentRecord(
            agent_name=agent_name.strip(),
            tenant_id=eff_tenant,
            app_name=app_name,
            domain_id=domain_id.strip() if domain_id else None,
            description=description.strip(),
            agent_card_url=clean_card_url,
            rpc_url=rpc_url.strip() if rpc_url else None,
            skills=list(skills or []),
            auth_header_env=clean_auth_env,
            allow_internal_http=bool(allow_internal_http),
            timeout_seconds=timeout_seconds,
            max_hop_budget=max_hop_budget,
        )
        saved = await self.store.upsert_a2a_agent(rec)
        self.telemetry.record_audit_event(
            "registry.a2a_registered",
            tenant_id=eff_tenant,
            app_name=app_name,
            actor=principal.subject,
            details={"agent_name": saved.agent_name, "agent_card_url": saved.agent_card_url},
        )
        return saved

    async def list_a2a_agents(
        self,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
        tenant_id: str | None = None,
    ) -> PaginatedList[RegisteredA2aAgentRecord]:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        return await self.store.list_a2a_agents(
            eff_tenant, app_name=app_name, enabled_only=enabled_only, limit=limit
        )

    async def unregister_a2a_agent(
        self, *, app_name: str, agent_name: str, tenant_id: str | None = None
    ) -> bool:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR,),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        deleted = await self.store.delete_a2a_agent(eff_tenant, app_name, agent_name)
        if deleted:
            self.telemetry.record_audit_event(
                "registry.a2a_unregistered",
                tenant_id=eff_tenant,
                app_name=app_name,
                actor=principal.subject,
                details={"agent_name": agent_name},
            )
        return deleted

    async def register_mcp_server(
        self,
        *,
        app_name: str,
        server_name: str,
        description: str,
        transport: McpTransportKind,
        domain_id: str | None = None,
        command: str | None = None,
        args: list[str] | None = None,
        env_keys: list[str] | None = None,
        endpoint_url: str | None = None,
        allowed_tools: list[str] | None = None,
        required_role: HarnessRole = HarnessRole.AGENT_CALLER,
        timeout_seconds: float = 15.0,
        tenant_id: str | None = None,
    ) -> RegisteredMcpServerRecord:
        from .registries import validate_outbound_endpoint_url
        from .security import validate_safe_peer_env_key

        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR,),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        if eff_tenant == "*":
            raise ValueError("Registering an MCP server requires an explicit tenant scope.")
        if transport == McpTransportKind.STDIO:
            if not self.security_config.allow_stdio_mcp_registration and not principal.has_any_role(
                (HarnessRole.PLATFORM_ADMIN,)
            ):
                raise HarnessAuthorizationError(
                    "STDIO MCP child-process registration is disabled for tenant operators on this cluster; use streamable_http or sse."
                )
            if not command:
                raise ValueError("STDIO MCP server registration requires `command`.")
        clean_endpoint = endpoint_url
        if transport in (McpTransportKind.SSE, McpTransportKind.STREAMABLE_HTTP):
            if not endpoint_url:
                raise ValueError(f"{transport.value} MCP server registration requires `endpoint_url`.")
            clean_endpoint = validate_outbound_endpoint_url(
                endpoint_url, field_name="endpoint_url"
            )
        clean_env_keys = [validate_safe_peer_env_key(k) for k in (env_keys or [])]

        rec = RegisteredMcpServerRecord(
            server_name=server_name.strip(),
            tenant_id=eff_tenant,
            app_name=app_name,
            domain_id=domain_id.strip() if domain_id else None,
            description=description.strip(),
            transport=transport,
            command=command,
            args=list(args or []),
            env_keys=clean_env_keys,
            endpoint_url=clean_endpoint,
            allowed_tools=list(allowed_tools) if allowed_tools is not None else None,
            required_role=required_role,
            timeout_seconds=timeout_seconds,
        )
        saved = await self.store.upsert_mcp_server(rec)
        self.telemetry.record_audit_event(
            "registry.mcp_registered",
            tenant_id=eff_tenant,
            app_name=app_name,
            actor=principal.subject,
            details={"server_name": saved.server_name, "transport": saved.transport.value},
        )
        return saved

    async def list_mcp_servers(
        self,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
        tenant_id: str | None = None,
    ) -> PaginatedList[RegisteredMcpServerRecord]:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        return await self.store.list_mcp_servers(
            eff_tenant, app_name=app_name, enabled_only=enabled_only, limit=limit
        )

    async def unregister_mcp_server(
        self, *, app_name: str, server_name: str, tenant_id: str | None = None
    ) -> bool:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR,),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        deleted = await self.store.delete_mcp_server(eff_tenant, app_name, server_name)
        if deleted:
            self.telemetry.record_audit_event(
                "registry.mcp_unregistered",
                tenant_id=eff_tenant,
                app_name=app_name,
                actor=principal.subject,
                details={"server_name": server_name},
            )
        return deleted

    # ------------------------------------------------------------------
    # Channels & Progressive Skills
    # ------------------------------------------------------------------
    async def register_channel(
        self,
        *,
        app_name: str,
        surface: str,
        external_channel_ref: str,
        watch_mode: ChannelWatchMode = ChannelWatchMode.WATCH_ALL,
        webhook_url: str | None = None,
        signing_secret_env: str | None = None,
        tenant_id: str | None = None,
    ) -> ChannelSubscriptionRecord:
        from .registries import validate_outbound_endpoint_url
        from .security import validate_safe_peer_env_key

        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR,),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        if eff_tenant == "*":
            raise ValueError("Registering a channel requires an explicit tenant scope.")
        clean_webhook = (
            validate_outbound_endpoint_url(webhook_url, field_name="webhook_url")
            if webhook_url
            else None
        )
        clean_secret_env = (
            validate_safe_peer_env_key(signing_secret_env)
            if signing_secret_env
            else None
        )
        rec = ChannelSubscriptionRecord(
            tenant_id=eff_tenant,
            app_name=app_name,
            user_id=principal.subject,
            surface=surface.strip(),
            external_channel_ref=external_channel_ref.strip(),
            watch_mode=watch_mode,
            webhook_url=clean_webhook,
            signing_secret_env=clean_secret_env,
        )
        return await self.store.upsert_channel(rec)

    async def list_channels(
        self,
        *,
        app_name: str | None = None,
        surface: str | None = None,
        limit: int = 50,
        tenant_id: str | None = None,
    ) -> PaginatedList[ChannelSubscriptionRecord]:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        return await self.store.list_channels(
            eff_tenant, app_name=app_name, surface=surface, limit=limit
        )

    async def list_inbound_events(
        self,
        *,
        channel_id: str | None = None,
        limit: int = 50,
        tenant_id: str | None = None,
    ) -> PaginatedList[InboundChannelEventRecord]:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
            requested_tenant_id=tenant_id,
        )
        return await self.store.list_inbound_events(
            eff_tenant, channel_id=channel_id, limit=limit
        )

    def list_skills(self, *, domain_id: str | None = None) -> list[dict[str, Any]]:
        self.require_principal((HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER))
        active_dom = get_current_domain_scope()
        allowed: list[str] | None = None
        if active_dom is not None and active_dom.strict_boundary:
            allowed = active_dom.allowed_skills
        _ = domain_id
        return self.skill_registry.list_skills(allowed_skills=allowed)

    def load_skill_instructions(self, skill_name: str) -> SkillDescriptor:
        self.require_principal((HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER))
        active_dom = get_current_domain_scope()
        allowed = (
            active_dom.allowed_skills
            if active_dom is not None and active_dom.strict_boundary
            else None
        )
        return self.skill_registry.load_skill(
            skill_name,
            allowed_skills=allowed,
            domain_id=active_dom.domain_id if active_dom is not None else None,
        )

    # ------------------------------------------------------------------
    # Domain Capability Groups & Declarative Domain Bundles
    # ------------------------------------------------------------------
    async def register_domain_group(
        self,
        *,
        app_name: str,
        domain_id: str,
        title: str,
        description: str = "",
        allowed_a2a_agents: list[str] | None = None,
        allowed_mcp_servers: list[str] | None = None,
        allowed_skills: list[str] | None = None,
        ontology_pack_id: str | None = None,
        domain_instructions: str = "",
        strict_boundary: bool = True,
        metadata: dict[str, Any] | None = None,
        enabled: bool = True,
        tenant_id: str | None = None,
    ) -> DomainGroupRecord:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR,),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        if eff_tenant == "*":
            raise ValueError("Registering a domain group requires an explicit tenant scope.")
        clean_id = domain_id.strip()
        if not clean_id:
            raise ValueError("`domain_id` must be non-empty.")
        rec = DomainGroupRecord(
            domain_id=clean_id,
            tenant_id=eff_tenant,
            app_name=app_name,
            title=title.strip() or clean_id,
            description=description.strip(),
            allowed_a2a_agents=[a.strip() for a in (allowed_a2a_agents or []) if a.strip()],
            allowed_mcp_servers=[s.strip() for s in (allowed_mcp_servers or []) if s.strip()],
            allowed_skills=(
                [sk.strip() for sk in allowed_skills if sk.strip()]
                if allowed_skills is not None
                else None
            ),
            ontology_pack_id=ontology_pack_id.strip() if ontology_pack_id else None,
            domain_instructions=domain_instructions.strip(),
            strict_boundary=bool(strict_boundary),
            metadata=dict(metadata or {}),
            enabled=bool(enabled),
        )
        saved = await self.store.upsert_domain_group(rec)
        self.telemetry.record_audit_event(
            "domain.registered",
            tenant_id=eff_tenant,
            app_name=app_name,
            actor=principal.subject,
            details={
                "domain_id": saved.domain_id,
                "strict_boundary": saved.strict_boundary,
                "allowed_a2a_agents": saved.allowed_a2a_agents,
                "allowed_mcp_servers": saved.allowed_mcp_servers,
            },
        )
        return saved

    async def get_domain_group(
        self,
        *,
        app_name: str,
        domain_id: str,
        tenant_id: str | None = None,
    ) -> DomainGroupRecord:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        rec = await self.store.get_domain_group(eff_tenant, app_name, domain_id.strip())
        if rec is None:
            raise KeyError(f"Domain group '{domain_id}' not found for app '{app_name}'.")
        return rec

    async def list_domain_groups(
        self,
        *,
        app_name: str | None = None,
        enabled_only: bool = False,
        limit: int = 50,
        tenant_id: str | None = None,
    ) -> PaginatedList[DomainGroupRecord]:
        _principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER, HarnessRole.HUMAN_APPROVER),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        return await self.store.list_domain_groups(
            eff_tenant, app_name=app_name, enabled_only=enabled_only, limit=limit
        )

    async def delete_domain_group(
        self,
        *,
        app_name: str,
        domain_id: str,
        tenant_id: str | None = None,
    ) -> bool:
        principal, eff_tenant = self.require_principal(
            (HarnessRole.TENANT_OPERATOR,),
            app_name=app_name,
            requested_tenant_id=tenant_id,
        )
        deleted = await self.store.delete_domain_group(eff_tenant, app_name, domain_id.strip())
        if deleted:
            self.telemetry.record_audit_event(
                "domain.deleted",
                tenant_id=eff_tenant,
                app_name=app_name,
                actor=principal.subject,
                details={"domain_id": domain_id},
            )
        return deleted

    async def apply_domain_bundle(
        self,
        *,
        app_name: str,
        bundle: DomainBundleManifest | dict[str, Any],
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Idempotently registers all MCP servers, remote A2A agents, schedules, and
        the governing `DomainGroupRecord` from a declarative GitOps domain bundle.
        """
        manifest = (
            bundle
            if isinstance(bundle, DomainBundleManifest)
            else DomainBundleManifest.model_validate(bundle)
        )
        registered_mcps: list[str] = []
        for mcp_cfg in manifest.mcp_servers:
            rec = await self.register_mcp_server(
                app_name=app_name,
                server_name=str(mcp_cfg["server_name"]),
                description=str(mcp_cfg.get("description") or mcp_cfg["server_name"]),
                transport=McpTransportKind(str(mcp_cfg["transport"]).lower()),
                domain_id=manifest.domain_id,
                command=mcp_cfg.get("command"),
                args=list(mcp_cfg.get("args") or []),
                env_keys=list(mcp_cfg.get("env_keys") or []),
                endpoint_url=mcp_cfg.get("endpoint_url"),
                allowed_tools=mcp_cfg.get("allowed_tools"),
                required_role=HarnessRole(
                    str(mcp_cfg.get("required_role") or HarnessRole.AGENT_CALLER.value)
                ),
                timeout_seconds=float(mcp_cfg.get("timeout_seconds") or 15.0),
                tenant_id=tenant_id,
            )
            registered_mcps.append(rec.server_name)

        registered_a2as: list[str] = []
        for a2a_cfg in manifest.a2a_agents:
            rec_a = await self.register_a2a_agent(
                app_name=app_name,
                agent_name=str(a2a_cfg["agent_name"]),
                description=str(a2a_cfg.get("description") or a2a_cfg["agent_name"]),
                agent_card_url=str(a2a_cfg["agent_card_url"]),
                domain_id=manifest.domain_id,
                rpc_url=a2a_cfg.get("rpc_url"),
                skills=list(a2a_cfg.get("skills") or []),
                auth_header_env=a2a_cfg.get("auth_header_env"),
                allow_internal_http=bool(a2a_cfg.get("allow_internal_http", False)),
                timeout_seconds=float(a2a_cfg.get("timeout_seconds") or 120.0),
                max_hop_budget=int(a2a_cfg.get("max_hop_budget") or 4),
                tenant_id=tenant_id,
            )
            registered_a2as.append(rec_a.agent_name)

        eff_allowed_mcps = (
            list(manifest.allowed_mcp_servers)
            if manifest.allowed_mcp_servers is not None
            else registered_mcps
        )
        eff_allowed_a2as = (
            list(manifest.allowed_a2a_agents)
            if manifest.allowed_a2a_agents is not None
            else registered_a2as
        )
        domain_rec = await self.register_domain_group(
            app_name=app_name,
            domain_id=manifest.domain_id,
            title=manifest.title,
            description=manifest.description,
            allowed_a2a_agents=eff_allowed_a2as,
            allowed_mcp_servers=eff_allowed_mcps,
            allowed_skills=manifest.allowed_skills,
            ontology_pack_id=manifest.ontology_pack_id,
            domain_instructions=manifest.domain_instructions,
            strict_boundary=manifest.strict_boundary,
            metadata=manifest.metadata,
            tenant_id=tenant_id,
        )

        created_schedules: list[str] = []
        existing_scheds_page = await self.list_schedules(
            app_name=app_name, enabled_only=False, limit=250, tenant_id=tenant_id
        )
        by_name = {
            (s.domain_id, s.name): s for s in existing_scheds_page.items
        }
        for sched_cfg in manifest.schedules:
            s_name = str(sched_cfg["name"]).strip()
            existing_s = by_name.get((manifest.domain_id, s_name))
            if existing_s is not None:
                s_rec = await self.update_schedule(
                    schedule_id=existing_s.schedule_id,
                    cron_expr=sched_cfg.get("cron_expr"),
                    interval_seconds=sched_cfg.get("interval_seconds"),
                    prompt_payload=str(sched_cfg.get("prompt_payload") or "__heartbeat__"),
                    quiet_if_noop=bool(sched_cfg.get("quiet_if_noop", True)),
                    tenant_id=tenant_id,
                )
            else:
                s_rec = await self.create_schedule(
                    app_name=app_name,
                    name=s_name,
                    trigger_kind=TriggerKind(str(sched_cfg["trigger_kind"]).upper()),
                    domain_id=manifest.domain_id,
                    cron_expr=sched_cfg.get("cron_expr"),
                    interval_seconds=sched_cfg.get("interval_seconds"),
                    condition_key=sched_cfg.get("condition_key"),
                    prompt_payload=str(sched_cfg.get("prompt_payload") or "__heartbeat__"),
                    quiet_if_noop=bool(sched_cfg.get("quiet_if_noop", True)),
                    tenant_id=tenant_id,
                )
                by_name[(manifest.domain_id, s_name)] = s_rec
            created_schedules.append(s_rec.schedule_id)

        return {
            "domain": domain_rec.model_dump(mode="json"),
            "registered_mcp_servers": registered_mcps,
            "registered_a2a_agents": registered_a2as,
            "created_schedules": created_schedules,
        }
