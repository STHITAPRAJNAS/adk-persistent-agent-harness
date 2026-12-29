from __future__ import annotations

import json
from typing import Any
import uuid

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import LongRunningFunctionTool, ToolContext

from .context_hygiene import ContextHygieneAdkPlugin
from .memory_bridge import CompositeMemoryHarnessBridge
from .models import (
    ApprovalStatus,
    ChannelWatchMode,
    GoalStatus,
    TaskStatus,
    TriggerKind,
)
from .operations import HarnessOperationsService
from .registries import GovernedMcpToolset
from .remote_client import AdaptivePeerScorecard
from .sandbox import ExecutionPolicyAdkPlugin, SandboxDriverPort, SandboxPermissionGate
from .telemetry import TelemetryAdkPlugin


def build_harness_tools(
    *,
    ops: HarnessOperationsService,
    memory_bridge: CompositeMemoryHarnessBridge,
    app_name: str,
    sandbox_driver: SandboxDriverPort | None = None,
    verify_command_fn: Any = None,
) -> dict[str, Any]:
    """
    Constructs typed Google ADK tool functions backed exclusively by the shared
    `HarnessOperationsService` and `CompositeMemoryHarnessBridge`.
    """

    async def create_persistent_goal(
        title: str,
        objective: str,
        acceptance_criteria: list[str],
        priority: int = 5,
        domain_id: str | None = None,
        auto_schedule: bool = False,
    ) -> dict[str, Any]:
        """Create a durable long-horizon Goal with explicit acceptance criteria, pin it in Working Memory, and optionally auto-provision monitoring schedules."""
        rec = await ops.create_goal(
            app_name=app_name,
            title=title,
            objective=objective,
            acceptance_criteria=acceptance_criteria,
            priority=priority,
            domain_id=domain_id,
            auto_schedule=auto_schedule,
        )
        return rec.model_dump(mode="json")

    async def list_persistent_goals(
        status: str | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        """List persistent goals for this application with explicit truncation reporting."""
        st = GoalStatus(status.upper()) if status else None
        page = await ops.list_goals(app_name=app_name, status=st, limit=limit)
        return {
            "goals": [g.model_dump(mode="json") for g in page.items],
            "limit": page.limit,
            "truncated": page.truncated,
        }

    async def finalize_goal_status(
        goal_id: str,
        status: str,
        blocker_summary: str = "",
    ) -> dict[str, Any]:
        """Update goal status (ACTIVE, BLOCKED, PAUSED, COMPLETED). Rejects COMPLETED if tasks remain unverified."""
        rec = await ops.update_goal_status(
            goal_id=goal_id,
            status=GoalStatus(status.upper()),
            blocker_summary=blocker_summary or None,
        )
        return rec.model_dump(mode="json")

    async def create_persistent_task(
        title: str,
        instruction: str,
        acceptance_criteria: list[str],
        goal_id: str | None = None,
        domain_id: str | None = None,
        depends_on: list[str] | None = None,
        assigned_agent: str = "worker_subagent",
        priority: int = 5,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        """Create an atomic persistent task in the DAG ledger with explicit verifiable acceptance criteria."""
        rec = await ops.create_task(
            app_name=app_name,
            title=title,
            instruction=instruction,
            goal_id=goal_id,
            domain_id=domain_id,
            assigned_agent=assigned_agent,
            depends_on=depends_on,
            acceptance_criteria=acceptance_criteria,
            priority=priority,
            max_attempts=max_attempts,
        )
        return rec.model_dump(mode="json")

    async def list_persistent_tasks(
        goal_id: str | None = None,
        status: str | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        """List persistent tasks filtered by goal or status."""
        st = TaskStatus(status.upper()) if status else None
        page = await ops.list_tasks(
            app_name=app_name, goal_id=goal_id, status=st, limit=limit
        )
        return {
            "tasks": [t.model_dump(mode="json") for t in page.items],
            "limit": page.limit,
            "truncated": page.truncated,
        }

    async def claim_ready_task(
        worker_id: str = "worker_subagent",
        lease_seconds: float = 60.0,
    ) -> dict[str, Any]:
        """Atomically claim a lease on the highest-priority READY or due RETRY_SCHEDULED task."""
        rec = await ops.claim_next_task(
            app_name=app_name, worker_id=worker_id, lease_seconds=lease_seconds
        )
        if rec is None:
            return {"claimed": False, "task": None}
        return {"claimed": True, "task": rec.model_dump(mode="json")}

    async def checkpoint_running_task(
        task_id: str,
        checkpoint_json: str,
        worker_id: str = "worker_subagent",
        lease_seconds: float = 60.0,
    ) -> dict[str, Any]:
        """Renew worker lease and persist JSON checkpoint state for an in-flight long-running task."""
        try:
            parsed = json.loads(checkpoint_json) if checkpoint_json.strip() else {}
            rec = await ops.checkpoint_task(
                task_id=task_id,
                worker_id=worker_id,
                checkpoint=parsed,
                lease_seconds=lease_seconds,
            )
            return rec.model_dump(mode="json")
        except (ValueError, json.JSONDecodeError) as exc:
            return {
                "ok": False,
                "error": str(exc),
                "remediation": "Ensure the task is claimed via claim_ready_task (status=RUNNING) and checkpoint_json is valid JSON.",
            }

    async def submit_task_for_verification(
        task_id: str,
        output_json: str,
        worker_id: str = "worker_subagent",
    ) -> dict[str, Any]:
        """Submit completed task output. Tasks with acceptance_criteria transition to AWAITING_VERIFICATION."""
        try:
            parsed = json.loads(output_json) if output_json.strip() else {}
            rec = await ops.submit_task_output(
                task_id=task_id, worker_id=worker_id, output_payload=parsed
            )
            return rec.model_dump(mode="json")
        except (ValueError, json.JSONDecodeError) as exc:
            return {
                "ok": False,
                "error": str(exc),
                "remediation": "Call claim_ready_task first so the task is RUNNING before calling submit_task_for_verification.",
            }

    async def verify_task_against_criteria(
        task_id: str,
        criteria_results_json: str,
        remediation_feedback: str = "",
        evaluator_id: str = "verifier_subagent",
    ) -> dict[str, Any]:
        """Independent verifier evaluation checking each acceptance criterion (`{criterion: bool}`)."""
        parsed = json.loads(criteria_results_json)
        rec = await ops.verify_task_completion(
            task_id=task_id,
            evaluator_id=evaluator_id,
            criteria_results={str(k): bool(v) for k, v in parsed.items()},
            remediation_feedback=remediation_feedback,
        )
        return rec.model_dump(mode="json")

    async def report_task_failure(
        task_id: str,
        error_message: str,
    ) -> dict[str, Any]:
        """Report a task execution error to trigger FailureClassifier retry scheduling or DLQ escalation."""
        rec = await ops.fail_task(task_id=task_id, error_message=error_message)
        return rec.model_dump(mode="json")

    async def requeue_dead_letter_task(
        task_id: str,
        remediation_note: str = "",
        reset_attempts: bool = True,
    ) -> dict[str, Any]:
        """Re-queue a DEAD_LETTER task after operator/recovery remediation."""
        rec = await ops.retry_dead_letter_task(
            task_id=task_id,
            reset_attempts=reset_attempts,
            remediation_note=remediation_note,
        )
        return rec.model_dump(mode="json")

    async def run_recovery_lease_sweep() -> dict[str, Any]:
        """Reclaim expired zombie worker leases and expire overdue HITL approval SLAs for the active tenant."""
        from .models import HarnessRole

        _p, eff_tenant = ops.require_principal(
            (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER), app_name=app_name
        )
        return await ops.recovery_supervisor.sweep_expired_leases_and_slas(
            tenant_id=eff_tenant
        )

    async def record_shift_handover(
        completed_summary: str,
        next_shift_instructions: str,
        shift_agent: str = "worker_subagent",
        goal_id: str | None = None,
        task_id: str | None = None,
        artifacts_touched: list[str] | None = None,
        verification_summary: str = "",
        blockers: list[str] | None = None,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Append an immutable shift handover entry to the Progress Ledger and pin it in Working Memory."""
        sess = getattr(tool_context, "session", None) if tool_context is not None else None
        session_id = str(getattr(sess, "id", None) or "shift_session")
        entry = await ops.record_shift_progress(
            app_name=app_name,
            session_id=session_id,
            shift_agent=shift_agent,
            completed_summary=completed_summary,
            goal_id=goal_id,
            task_id=task_id,
            artifacts_touched=artifacts_touched,
            verification_summary=verification_summary,
            next_shift_instructions=next_shift_instructions,
            blockers=blockers,
        )
        return entry.model_dump(mode="json")

    async def schedule_persistent_trigger(
        name: str,
        trigger_kind: str,
        prompt_payload: str = "__heartbeat__",
        cron_expr: str | None = None,
        interval_seconds: float | None = None,
        condition_key: str | None = None,
        goal_id: str | None = None,
        domain_id: str | None = None,
        quiet_if_noop: bool = True,
        adaptive_backoff_enabled: bool = True,
        auto_retire_on_goal_complete: bool = True,
    ) -> dict[str, Any]:
        """Register a durable CRON, INTERVAL, ONE_SHOT, CONDITION, HEARTBEAT, or AUTO_DREAM schedule."""
        rec = await ops.create_schedule(
            app_name=app_name,
            name=name,
            trigger_kind=TriggerKind(trigger_kind.upper()),
            cron_expr=cron_expr,
            interval_seconds=interval_seconds,
            condition_key=condition_key,
            goal_id=goal_id,
            domain_id=domain_id,
            prompt_payload=prompt_payload,
            quiet_if_noop=quiet_if_noop,
            created_by_kind="agent",
            auto_managed=True,
            auto_retire_on_goal_complete=auto_retire_on_goal_complete,
            adaptive_backoff_enabled=adaptive_backoff_enabled,
        )
        return rec.model_dump(mode="json")

    async def update_persistent_schedule(
        schedule_id: str,
        enabled: bool | None = None,
        cron_expr: str | None = None,
        interval_seconds: float | None = None,
        prompt_payload: str | None = None,
        adaptive_backoff_enabled: bool | None = None,
    ) -> dict[str, Any]:
        """Pause, resume, or retune an existing schedule (cannot override `locked_by_human=True` schedules unless caller is a human operator)."""
        rec = await ops.update_schedule(
            schedule_id=schedule_id,
            enabled=enabled,
            cron_expr=cron_expr,
            interval_seconds=interval_seconds,
            prompt_payload=prompt_payload,
            adaptive_backoff_enabled=adaptive_backoff_enabled,
        )
        return rec.model_dump(mode="json")

    async def delete_persistent_schedule(schedule_id: str) -> dict[str, Any]:
        """Delete an obsolete schedule (cannot delete `locked_by_human=True` schedules unless caller is a human operator)."""
        deleted = await ops.delete_schedule(schedule_id=schedule_id)
        return {"deleted": deleted, "schedule_id": schedule_id}

    async def auto_plan_goal_schedules(goal_id: str | None = None) -> dict[str, Any]:
        """Autonomously determine schedule needs from goal priority, SLAs, and DAG task counts, provision adaptive heartbeats + Auto-Dreaming, and retire completed-goal schedules."""
        return await ops.reconcile_goal_schedules(app_name=app_name, goal_id=goal_id)

    async def list_persistent_schedules(enabled_only: bool = False) -> dict[str, Any]:
        """List registered schedules and heartbeat jobs."""
        page = await ops.list_schedules(app_name=app_name, enabled_only=enabled_only)
        return {
            "schedules": [s.model_dump(mode="json") for s in page.items],
            "limit": page.limit,
            "truncated": page.truncated,
        }

    async def request_human_approval(
        action_summary: str,
        risk_level: str = "high",
        payload_json: str = "{}",
        goal_id: str | None = None,
        task_id: str | None = None,
        sla_seconds: float = 86400.0,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Pause execution on a native ADK LongRunningFunctionTool gate until an authorized human approves or rejects."""
        fc_id = (
            str(getattr(tool_context, "function_call_id", None) or "")
            if tool_context is not None
            else ""
        ) or f"fc_{uuid.uuid4().hex[:12]}"
        sess = getattr(tool_context, "session", None) if tool_context is not None else None
        session_id = str(getattr(sess, "id", None) or "hitl_session")
        inv_id = (
            str(getattr(tool_context, "invocation_id", None) or "")
            if tool_context is not None
            else None
        ) or None
        parsed_payload = json.loads(payload_json) if payload_json.strip() else {}
        ticket = await ops.open_hitl_ticket(
            app_name=app_name,
            session_id=session_id,
            invocation_id=inv_id,
            function_call_id=fc_id,
            tool_name="request_human_approval",
            action_summary=action_summary,
            risk_level=risk_level,
            requested_payload=parsed_payload,
            goal_id=goal_id,
            task_id=task_id,
            sla_seconds=sla_seconds,
        )
        return {
            "status": "pending_human_approval",
            "ticket_id": ticket.ticket_id,
            "function_call_id": ticket.function_call_id,
            "session_id": ticket.session_id,
            "action_summary": ticket.action_summary,
            "risk_level": ticket.risk_level,
        }

    async def list_approval_tickets(status: str | None = None) -> dict[str, Any]:
        """List Human-in-the-Loop approval tickets."""
        st = ApprovalStatus(status.upper()) if status else None
        page = await ops.list_hitl_tickets(app_name=app_name, status=st)
        return {
            "tickets": [t.model_dump(mode="json") for t in page.items],
            "limit": page.limit,
            "truncated": page.truncated,
        }

    async def register_external_channel(
        surface: str,
        external_channel_ref: str,
        watch_mode: str = "watch_all",
        webhook_url: str | None = None,
    ) -> dict[str, Any]:
        """Subscribe an external channel (Slack, GitHub, Teams, Webhook) with mentions_only or watch_all mode."""
        rec = await ops.register_channel(
            app_name=app_name,
            surface=surface,
            external_channel_ref=external_channel_ref,
            watch_mode=ChannelWatchMode(watch_mode.lower()),
            webhook_url=webhook_url,
        )
        return rec.model_dump(mode="json")

    async def list_available_skills() -> dict[str, Any]:
        """List modular SKILL.md capabilities available for progressive on-demand loading."""
        return {"skills": ops.list_skills()}

    async def load_skill_instructions(skill_name: str) -> dict[str, Any]:
        """Load the full SKILL.md operational instructions for a specific capability."""
        desc = ops.load_skill_instructions(skill_name)
        return desc.model_dump(mode="json")

    async def register_procedural_playbook(
        trigger_intent: str,
        workflow_steps: list[str],
        resolution_summary: str,
    ) -> dict[str, Any]:
        """Save a verified multi-step procedure as a reusable Tier-3 Playbook in Composite Memory."""
        principal, _ = ops.require_principal(
            (
                __import__("adk_persistent_harness.models", fromlist=["HarnessRole"]).HarnessRole.TENANT_OPERATOR,
                __import__("adk_persistent_harness.models", fromlist=["HarnessRole"]).HarnessRole.AGENT_CALLER,
            ),
            app_name=app_name,
        )
        return await memory_bridge.register_playbook(
            app_name=app_name,
            user_id=principal.subject,
            trigger_intent=trigger_intent,
            workflow_steps=workflow_steps,
            resolution_summary=resolution_summary,
        )

    hitl_long_running_tool = LongRunningFunctionTool(request_human_approval)

    sandbox_tools: dict[str, Any] = {}
    if sandbox_driver is not None:
        from .models import HarnessRole

        async def sandbox_read_file(rel_path: str, max_bytes: int = 65536) -> dict[str, Any]:
            """Read a workspace-relative file inside the jailed workspace sandbox."""
            ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER), app_name=app_name
            )
            res = await sandbox_driver.read_file(rel_path, max_bytes=max_bytes)
            return res.model_dump(mode="json")

        async def sandbox_write_file(
            rel_path: str, content: str, overwrite: bool = True
        ) -> dict[str, Any]:
            """Write a workspace-relative file inside the jailed workspace sandbox."""
            ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER), app_name=app_name
            )
            res = await sandbox_driver.write_file(rel_path, content, overwrite=overwrite)
            return res.model_dump(mode="json")

        async def sandbox_list_files(rel_dir: str = ".", limit: int = 100) -> dict[str, Any]:
            """List workspace-relative files inside the jailed sandbox with explicit truncation reporting."""
            ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER), app_name=app_name
            )
            items, truncated = await sandbox_driver.list_files(rel_dir, limit=limit)
            return {"files": items, "limit": limit, "truncated": truncated}

        async def sandbox_exec_command(
            argv: list[str], cwd_rel: str = ".", timeout_seconds: float = 30.0
        ) -> dict[str, Any]:
            """Execute an allowlisted command (`shell=False`) inside the jailed sandbox."""
            ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER), app_name=app_name
            )
            res = await sandbox_driver.exec_command(
                argv, cwd_rel=cwd_rel, timeout_seconds=timeout_seconds
            )
            return res.model_dump(mode="json")

        async def sandbox_edit_file(
            rel_path: str,
            target_text: str,
            replacement_text: str,
            replace_all: bool = False,
        ) -> dict[str, Any]:
            """Surgically replace an exact target text block inside a workspace-relative file in the jailed sandbox."""
            ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER), app_name=app_name
            )
            res = await sandbox_driver.edit_file(
                rel_path,
                target_text,
                replacement_text,
                replace_all=replace_all,
            )
            return res.model_dump(mode="json")

        async def sandbox_grep_files(
            pattern: str,
            rel_dir: str = ".",
            file_glob: str = "*",
            limit: int = 50,
            case_sensitive: bool = True,
        ) -> dict[str, Any]:
            """Search workspace files by regular expression inside the jailed sandbox (excluding protected secret files)."""
            ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER), app_name=app_name
            )
            res = await sandbox_driver.grep_files(
                pattern,
                rel_dir=rel_dir,
                file_glob=file_glob,
                limit=limit,
                case_sensitive=case_sensitive,
            )
            return res.model_dump(mode="json")

        sandbox_tools = {
            "sandbox_read_file": sandbox_read_file,
            "sandbox_write_file": sandbox_write_file,
            "sandbox_edit_file": sandbox_edit_file,
            "sandbox_grep_files": sandbox_grep_files,
            "sandbox_list_files": sandbox_list_files,
            "sandbox_exec_command": sandbox_exec_command,
        }
        if verify_command_fn is not None:

            async def verify_task_with_sandbox_command(
                task_id: str,
                command_argv: list[str],
                cwd_rel: str = ".",
                expected_exit_code: int = 0,
            ) -> dict[str, Any]:
                """Execute an independent check/test command in the sandbox to objectively verify task completion."""
                return await verify_command_fn(
                    task_id=task_id,
                    command_argv=command_argv,
                    cwd_rel=cwd_rel,
                    expected_exit_code=expected_exit_code,
                )

            sandbox_tools["verify_task_with_sandbox_command"] = verify_task_with_sandbox_command

    return {
        "create_persistent_goal": create_persistent_goal,
        "list_persistent_goals": list_persistent_goals,
        "finalize_goal_status": finalize_goal_status,
        "create_persistent_task": create_persistent_task,
        "list_persistent_tasks": list_persistent_tasks,
        "claim_ready_task": claim_ready_task,
        "checkpoint_running_task": checkpoint_running_task,
        "submit_task_for_verification": submit_task_for_verification,
        "verify_task_against_criteria": verify_task_against_criteria,
        "report_task_failure": report_task_failure,
        "requeue_dead_letter_task": requeue_dead_letter_task,
        "run_recovery_lease_sweep": run_recovery_lease_sweep,
        "record_shift_handover": record_shift_handover,
        "schedule_persistent_trigger": schedule_persistent_trigger,
        "update_persistent_schedule": update_persistent_schedule,
        "delete_persistent_schedule": delete_persistent_schedule,
        "auto_plan_goal_schedules": auto_plan_goal_schedules,
        "list_persistent_schedules": list_persistent_schedules,
        "request_human_approval_tool": hitl_long_running_tool,
        "list_approval_tickets": list_approval_tickets,
        "register_external_channel": register_external_channel,
        "list_available_skills": list_available_skills,
        "load_skill_instructions": load_skill_instructions,
        "register_procedural_playbook": register_procedural_playbook,
        **sandbox_tools,
    }


def build_persistent_orchestrator_app(
    *,
    app_name: str,
    model: Any,
    ops: HarnessOperationsService,
    memory_bridge: CompositeMemoryHarnessBridge,
    mcp_toolset: GovernedMcpToolset,
    permission_gate: SandboxPermissionGate | None = None,
    sandbox_driver: SandboxDriverPort | None = None,
    verify_command_fn: Any = None,
    peer_scorecard: AdaptivePeerScorecard | None = None,
    remote_a2a_subagents: list[BaseAgent] | None = None,
    compaction_interval: int = 10,
    compaction_overlap: int = 2,
    preserve_recent_tool_results: int = 4,
    max_historical_tool_chars: int = 400,
    extra_tools: list[Any] | None = None,
    extra_plugins: list[BasePlugin] | None = None,
) -> App:
    t = build_harness_tools(
        ops=ops,
        memory_bridge=memory_bridge,
        app_name=app_name,
        sandbox_driver=sandbox_driver,
        verify_command_fn=verify_command_fn,
    )
    cm_tools = memory_bridge.build_memory_tools(app_name=app_name)
    worker_sandbox_tools = [
        t[k]
        for k in (
            "sandbox_read_file",
            "sandbox_write_file",
            "sandbox_edit_file",
            "sandbox_grep_files",
            "sandbox_list_files",
            "sandbox_exec_command",
        )
        if k in t
    ]
    verifier_sandbox_tools = [
        t[k]
        for k in (
            "sandbox_read_file",
            "sandbox_grep_files",
            "sandbox_list_files",
            "verify_task_with_sandbox_command",
        )
        if k in t
    ]

    initializer_subagent = LlmAgent(
        name="initializer_subagent",
        model=model,
        description=(
            "Goal & DAG Initializer: decomposes high-level objectives into durable Goals and "
            "verifiable Tasks with explicit acceptance_criteria, loads SKILL.md playbooks, and "
            "records initial shift handover notes."
        ),
        instruction=(
            "You are the Initializer Subagent. Break complex objectives into a durable Goal "
            "(`create_persistent_goal`) and granular DAG Tasks (`create_persistent_task`) with "
            "machine-verifiable `acceptance_criteria`, auto-provision required monitoring and "
            "Auto-Dream schedules (`auto_plan_goal_schedules`), and record an initial shift handover "
            "note (`record_shift_handover`) before transferring back."
        ),
        tools=[
            t["create_persistent_goal"],
            t["list_persistent_goals"],
            t["create_persistent_task"],
            t["list_persistent_tasks"],
            t["auto_plan_goal_schedules"],
            t["list_available_skills"],
            t["load_skill_instructions"],
            t["record_shift_handover"],
        ],
    )

    worker_subagent = LlmAgent(
        name="worker_subagent",
        model=model,
        description=(
            "Incremental Shift Worker: claims leased tasks, executes work via local/MCP tools "
            "and Composite Memory, checkpoints intermediate state, submits output for verification, "
            "and writes clean shift handover notes."
        ),
        instruction=(
            "You are the Shift Worker Subagent. Claim ready tasks (`claim_ready_task`), execute "
            "them incrementally using Composite Memory and registered MCP tools, checkpoint long "
            "work (`checkpoint_running_task`), submit results (`submit_task_for_verification`), "
            "and always record a shift handover (`record_shift_handover`). Never self-verify."
        ),
        tools=[
            t["claim_ready_task"],
            t["checkpoint_running_task"],
            t["submit_task_for_verification"],
            t["report_task_failure"],
            t["record_shift_handover"],
            t["load_skill_instructions"],
            t["register_procedural_playbook"],
            *cm_tools,
            mcp_toolset,
            *worker_sandbox_tools,
            *list(extra_tools or []),
        ],
    )

    verifier_subagent = LlmAgent(
        name="verifier_subagent",
        model=model,
        description=(
            "Independent Quality-Gate Verifier: evaluates AWAITING_VERIFICATION tasks strictly "
            "against acceptance_criteria and prevents premature goal completion."
        ),
        instruction=(
            "You are the Independent Verifier Subagent (Generator-Evaluator gate). Inspect tasks "
            "in AWAITING_VERIFICATION (`list_persistent_tasks`), evaluate every acceptance criterion "
            "honestly via `verify_task_against_criteria` with `evaluator_id='verifier_subagent'`, "
            "reject incomplete work with concrete remediation feedback, and only finalize a goal "
            "(`finalize_goal_status`) once every task passes verification."
        ),
        tools=[
            t["list_persistent_tasks"],
            t["verify_task_against_criteria"],
            t["finalize_goal_status"],
            t["list_persistent_goals"],
            *verifier_sandbox_tools,
        ],
    )

    scheduler_subagent = LlmAgent(
        name="scheduler_subagent",
        model=model,
        description=(
            "Autonomous & Human-Cooperative Persistent Scheduler: auto-determines goal schedule "
            "needs, retunes adaptive cadences, pauses/deletes obsolete agent schedules, and "
            "manages cron, interval, condition, Auto-Dream, and quiet-aware Heartbeat triggers."
        ),
        instruction=(
            "You are the Scheduler Subagent. Autonomously determine and reconcile goal schedule "
            "needs (`auto_plan_goal_schedules`), create custom schedules (`schedule_persistent_trigger`), "
            "retune or pause/delete agent-managed schedules (`update_persistent_schedule`, "
            "`delete_persistent_schedule`), and respect `locked_by_human=True` operator schedules."
        ),
        tools=[
            t["auto_plan_goal_schedules"],
            t["schedule_persistent_trigger"],
            t["update_persistent_schedule"],
            t["delete_persistent_schedule"],
            t["list_persistent_schedules"],
        ],
    )

    recovery_subagent = LlmAgent(
        name="recovery_subagent",
        model=model,
        description=(
            "Auto-Recovery & DLQ Supervisor: diagnoses failed or zombie-leased tasks, sweeps "
            "expired leases, and re-queues remediated dead-letter tasks."
        ),
        instruction=(
            "You are the Recovery Subagent. Inspect failed or DEAD_LETTER tasks, run lease sweeps "
            "(`run_recovery_lease_sweep`), and re-queue remediated tasks (`requeue_dead_letter_task`)."
        ),
        tools=[
            t["list_persistent_tasks"],
            t["run_recovery_lease_sweep"],
            t["requeue_dead_letter_task"],
        ],
    )

    hitl_comms_subagent = LlmAgent(
        name="hitl_comms_subagent",
        model=model,
        description=(
            "Human-in-the-Loop & Multi-Surface Comms Subagent: pauses high-risk actions on "
            "resumable approval tickets and configures Watch-Mode external channels."
        ),
        instruction=(
            "You are the HITL & External Comms Subagent. Use `request_human_approval` to pause "
            "high-risk mutations until an authorized human approves, and manage Watch-Mode channel "
            "subscriptions (`register_external_channel`)."
        ),
        tools=[
            t["request_human_approval_tool"],
            t["list_approval_tickets"],
            t["register_external_channel"],
        ],
    )

    all_subagents: list[BaseAgent] = [
        initializer_subagent,
        worker_subagent,
        verifier_subagent,
        scheduler_subagent,
        recovery_subagent,
        hitl_comms_subagent,
        *list(remote_a2a_subagents or []),
    ]

    orchestrator = LlmAgent(
        name=app_name,
        model=model,
        description=(
            "Enterprise Persistent Orchestrator coordinating long-horizon Goals, Shift Workers, "
            "Independent Verification, Schedules/Heartbeats, Auto-Recovery, HITL Approvals, "
            "Composite Memory, MCP servers, and Remote A2A Agents."
        ),
        instruction=(
            "You are the Persistent Agent Orchestrator.\n"
            "1. For new multi-step or long-horizon objectives, delegate to `initializer_subagent` to create "
            "a Goal and verifiable Task DAG.\n"
            "2. Delegate execution shifts to `worker_subagent` (or registered remote A2A agents when specialized) "
            "and always require `verifier_subagent` to independently verify `acceptance_criteria` before declaring completion.\n"
            "3. For high-risk actions, pause via `request_human_approval` (directly or via `hitl_comms_subagent`).\n"
            "4. On `__heartbeat__` or `[WATCH_MODE_PASSIVE_OBSERVATION]` turns, respond with `[quiet]` if there "
            "is no actionable milestone progress, blocker, or high-signal contribution."
        ),
        tools=[
            t["list_persistent_goals"],
            t["list_persistent_tasks"],
            t["request_human_approval_tool"],
            t["list_available_skills"],
            t["load_skill_instructions"],
            *cm_tools,
            mcp_toolset,
            *worker_sandbox_tools,
            *list(extra_tools or []),
        ],
        sub_agents=all_subagents,
    )

    plugins: list[BasePlugin] = [
        TelemetryAdkPlugin(ops.telemetry),
    ]
    if permission_gate is not None:
        plugins.append(
            ExecutionPolicyAdkPlugin(gate=permission_gate, ops=ops, app_name=app_name)
        )
    plugins.extend(
        [
            memory_bridge.build_adk_plugin(app_name=app_name),
            ContextHygieneAdkPlugin(
                store=ops.store,
                skill_registry=ops.skill_registry,
                peer_scorecard=peer_scorecard,
                telemetry=ops.telemetry,
                default_tenant_id=ops.security_config.local_dev_tenant_id,
                preserve_recent_tool_results=preserve_recent_tool_results,
                max_historical_tool_chars=max_historical_tool_chars,
            ),
            *list(extra_plugins or []),
        ]
    )

    return App(
        name=app_name,
        root_agent=orchestrator,
        resumability_config=ResumabilityConfig(is_resumable=True),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=compaction_interval,
            overlap_size=compaction_overlap,
        ),
        plugins=plugins,
    )
