from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
import uuid

from starlette.applications import Starlette

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError as McpToolError
except ImportError:  # pragma: no cover - compatibility with mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
    McpToolError = RuntimeError  # type: ignore[misc,assignment]

from .models import ApprovalStatus, GoalStatus, HarnessRole, TaskStatus, TriggerKind
from .sandbox import PolicyDecision, SandboxViolationError, ensure_policy_allows_direct_call
from .security import (
    DomainBoundaryViolationError,
    HarnessAuthorizationError,
    HarnessPrincipal,
    domain_scope_context,
    get_current_domain_scope,
    principal_context,
)

if TYPE_CHECKING:
    from .runtime import PersistentAgentHarness


def generate_ide_mcp_config(
    *,
    target: str = "claude-code",
    mode: str = "stdio",
    server_key: str = "adk-persistent-harness",
    remote_url: str = "https://harness.example.internal/mcp/",
) -> dict[str, Any]:
    """Builds portable MCP configuration snippets (no OS-hardcoded paths) for Claude Code & Antigravity."""
    if mode == "http":
        entry: dict[str, Any] = {
            "type": "streamable-http" if target == "claude-code" else "http",
            "url": remote_url,
            "headers": {"Authorization": "Bearer ${HARNESS_BEARER_TOKEN}"},
        }
    else:
        entry = {
            "command": "adk-harness",
            "args": [
                "mcp-stdio",
                "--data-dir",
                ".harness_data",
                "--skills-dir",
                "skills",
                "--workspace-root",
                ".",
                "--allow-unauthenticated-dev",
            ],
        }
    return {"mcpServers": {server_key: entry}}


class HarnessMcpOrchestratorServer:
    """
    Exposes `PersistentAgentHarness` itself as a **Central MCP Orchestrator Server**
    over both:
      1. **Local Stdio (`run_stdio_async`)** — for local IDEs and coding agents
         (Antigravity, Claude Code, Cursor, Gemini CLI).
      2. **Remote Streamable-HTTP (`build_streamable_http_app`)** — mounted at `/mcp`
         on FastAPI behind Bearer JWT authentication, tenant isolation, and W3C `traceparent`.

    Every MCP tool delegates exclusively to `harness.ops`, `harness.permission_gate`,
    `harness.sandbox_driver`, `harness.mcp_toolset`, and `harness.memory_bridge`.
    """

    def __init__(self, harness: "PersistentAgentHarness") -> None:
        self.harness = harness
        self.mcp = MCPServer(
            f"{harness.app_name}_mcp_orchestrator",
            instructions=(
                "Enterprise Persistent Agent & Central Federation Orchestrator. "
                "Manage long-horizon Goals, DAG Tasks, Independent Sandbox Verification, "
                "Shift Handover Ledgers, HITL Approvals, Composite Memory, and Federated MCP/A2A tools."
            ),
        )
        self._register_tools()

    async def _check_gate_or_open_hitl(
        self,
        *,
        principal: HarnessPrincipal,
        tenant_id: str,
        session_id: str,
        tool_name: str,
        tool_args: dict[str, Any],
    ) -> dict[str, Any] | None:
        ev = ensure_policy_allows_direct_call(
            gate=self.harness.permission_gate,
            principal=principal,
            tenant_id=tenant_id,
            session_id=session_id,
            tool_name=tool_name,
            tool_args=tool_args,
        )
        if ev.decision == PolicyDecision.ALLOW:
            return None

        ticket = await self.harness.ops.open_hitl_ticket(
            app_name=self.harness.app_name,
            session_id=session_id,
            function_call_id=f"fc_mcp_{uuid.uuid4().hex[:10]}",
            tool_name="policy_gated_action",
            action_summary=(
                f"Central MCP policy gate requires approval for '{tool_name}' "
                f"(capability={ev.capability.value})"
            ),
            risk_level="high",
            requested_payload={
                "gated_tool_name": tool_name,
                "tool_args": tool_args,
                "capability": ev.capability.value,
                "action_sha256": ev.action_sha256,
            },
        )
        return {
            "status": "pending_human_approval",
            "approval_required": True,
            "ticket_id": ticket.ticket_id,
            "tool_name": tool_name,
            "capability": ev.capability.value,
            "action_sha256": ev.action_sha256,
            "message": (
                f"Action paused pending human approval of ticket '{ticket.ticket_id}' "
                "(bound by SHA-256 to exact arguments)."
            ),
        }

    def _register_tools(self) -> None:
        harness = self.harness

        @self.mcp.tool()
        async def harness_orchestrate_turn(
            message: str,
            session_id: str | None = None,
            domain_id: str | None = None,
        ) -> dict[str, Any]:
            """Execute a persistent orchestrator turn across built-in subagents, Composite Memory, MCP, and A2A peers (optionally scoped to a registered `domain_id`)."""
            res = await harness.run_turn(
                user_message=message, session_id=session_id, domain_id=domain_id
            )
            return res.model_dump(mode="json")

        @self.mcp.tool()
        async def harness_create_goal(
            title: str,
            objective: str,
            acceptance_criteria: list[str],
            priority: int = 5,
            domain_id: str | None = None,
            auto_schedule: bool = False,
        ) -> dict[str, Any]:
            """Create a durable long-horizon Goal, pin it in Composite Working Memory, and optionally auto-provision monitoring schedules."""
            rec = await harness.ops.create_goal(
                app_name=harness.app_name,
                title=title,
                objective=objective,
                acceptance_criteria=acceptance_criteria,
                priority=priority,
                domain_id=domain_id,
                auto_schedule=auto_schedule,
            )
            return rec.model_dump(mode="json")

        @self.mcp.tool()
        async def harness_list_goals(
            status: str | None = None,
            limit: int = 25,
        ) -> dict[str, Any]:
            """List tenant-scoped persistent goals with explicit limit+1 truncation reporting."""
            st = GoalStatus(status.upper()) if status else None
            page = await harness.ops.list_goals(
                app_name=harness.app_name, status=st, limit=limit
            )
            return {
                "items": [g.model_dump(mode="json") for g in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }

        @self.mcp.tool()
        async def harness_create_task(
            title: str,
            instruction: str,
            acceptance_criteria: list[str],
            goal_id: str | None = None,
            domain_id: str | None = None,
            depends_on: list[str] | None = None,
            priority: int = 5,
        ) -> dict[str, Any]:
            """Create a verifiable persistent DAG Task."""
            rec = await harness.ops.create_task(
                app_name=harness.app_name,
                title=title,
                instruction=instruction,
                goal_id=goal_id,
                domain_id=domain_id,
                depends_on=depends_on,
                acceptance_criteria=acceptance_criteria,
                priority=priority,
            )
            return rec.model_dump(mode="json")

        @self.mcp.tool()
        async def harness_list_tasks(
            goal_id: str | None = None,
            status: str | None = None,
            limit: int = 25,
        ) -> dict[str, Any]:
            """List persistent DAG tasks filtered by goal or status."""
            st = TaskStatus(status.upper()) if status else None
            page = await harness.ops.list_tasks(
                app_name=harness.app_name, goal_id=goal_id, status=st, limit=limit
            )
            return {
                "items": [t.model_dump(mode="json") for t in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }

        @self.mcp.tool()
        async def harness_record_shift_progress(
            session_id: str,
            shift_agent: str,
            completed_summary: str,
            next_shift_instructions: str,
            goal_id: str | None = None,
            task_id: str | None = None,
            artifacts_touched: list[str] | None = None,
        ) -> dict[str, Any]:
            """Append an immutable shift handover entry to the Progress Ledger and pin it in Working Memory."""
            rec = await harness.ops.record_shift_progress(
                app_name=harness.app_name,
                session_id=session_id,
                shift_agent=shift_agent,
                completed_summary=completed_summary,
                next_shift_instructions=next_shift_instructions,
                goal_id=goal_id,
                task_id=task_id,
                artifacts_touched=artifacts_touched,
            )
            return rec.model_dump(mode="json")

        @self.mcp.tool()
        async def harness_list_domains(
            enabled_only: bool = True,
            limit: int = 50,
        ) -> dict[str, Any]:
            """List registered Domain Capability Groups (`DomainGroupRecord`) and their allowed A2A/MCP/skill boundaries."""
            page = await harness.ops.list_domain_groups(
                app_name=harness.app_name, enabled_only=enabled_only, limit=limit
            )
            return {
                "items": [d.model_dump(mode="json") for d in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }

        @self.mcp.tool()
        async def harness_register_domain_group(
            domain_id: str,
            title: str,
            description: str = "",
            allowed_a2a_agents: list[str] | None = None,
            allowed_mcp_servers: list[str] | None = None,
            allowed_skills: list[str] | None = None,
            domain_instructions: str = "",
            strict_boundary: bool = True,
        ) -> dict[str, Any]:
            """Register or update a Domain Capability Group tying A2A agents, MCP servers, and skills into an enforced domain boundary."""
            rec = await harness.ops.register_domain_group(
                app_name=harness.app_name,
                domain_id=domain_id,
                title=title,
                description=description,
                allowed_a2a_agents=allowed_a2a_agents,
                allowed_mcp_servers=allowed_mcp_servers,
                allowed_skills=allowed_skills,
                domain_instructions=domain_instructions,
                strict_boundary=strict_boundary,
            )
            return rec.model_dump(mode="json")

        @self.mcp.tool()
        async def harness_list_federated_capabilities(
            domain_id: str | None = None,
        ) -> dict[str, Any]:
            """Inspect registered downstream MCP servers, remote A2A agents, skills, domain groups, sandbox policy, and empirical peer reliability scores."""
            _principal, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
                app_name=harness.app_name,
            )
            active_domain = None
            if domain_id:
                active_domain = await harness.resolve_domain_scope(
                    tenant_id=eff_tenant, domain_id=domain_id
                )
            with domain_scope_context(active_domain):
                mcp_page = await harness.ops.list_mcp_servers(
                    app_name=harness.app_name, enabled_only=True, limit=50
                )
                a2a_page = await harness.ops.list_a2a_agents(
                    app_name=harness.app_name, enabled_only=True, limit=50
                )
                dom_page = await harness.ops.list_domain_groups(
                    app_name=harness.app_name, enabled_only=True, limit=50
                )
                mcps = mcp_page.items
                a2as = a2a_page.items
                if active_domain is not None and active_domain.strict_boundary:
                    mcps = [m for m in mcps if m.server_name in active_domain.allowed_mcp_servers]
                    a2as = [a for a in a2as if a.agent_name in active_domain.allowed_a2a_agents]
                sandbox_info: dict[str, Any] | None = None
                if harness.sandbox_driver is not None:
                    prof = harness.sandbox_driver.profile
                    sandbox_info = {
                        "driver": harness.sandbox_driver.driver_name,
                        "allowed_binaries": sorted(prof.allowed_binaries),
                        "allow_network": prof.allow_network,
                        "writable_subdirs": list(prof.writable_subdirs) if prof.writable_subdirs else None,
                    }
                return {
                    "execution_mode": harness.execution_mode.value,
                    "active_domain": active_domain.domain_id if active_domain else None,
                    "domains": [d.model_dump(mode="json") for d in dom_page.items],
                    "domains_truncated": dom_page.truncated,
                    "mcp_servers": [m.model_dump(mode="json") for m in mcps],
                    "mcp_truncated": mcp_page.truncated,
                    "a2a_agents": [a.model_dump(mode="json") for a in a2as],
                    "a2a_truncated": a2a_page.truncated,
                    "skills": harness.ops.list_skills(),
                    "sandbox": sandbox_info,
                    "peer_reliability_scorecard": harness.peer_scorecard.ranked_peers(),
                }

        @self.mcp.tool()
        async def harness_invoke_federated_mcp_tool(
            server_name: str,
            tool_name: str,
            arguments_json: str = "{}",
            session_id: str = "mcp_federation",
            domain_id: str | None = None,
        ) -> dict[str, Any]:
            """Centrally route, policy-check, domain-boundary-check, circuit-break, and execute a tool on a registered downstream MCP server."""
            principal, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
                app_name=harness.app_name,
            )
            parsed_args = json.loads(arguments_json) if arguments_json.strip() else {}
            fq_tool = f"{server_name}__{tool_name}"
            try:
                active_domain = (
                    await harness.resolve_domain_scope(tenant_id=eff_tenant, domain_id=domain_id)
                    if domain_id
                    else get_current_domain_scope()
                )
                if (
                    active_domain is not None
                    and active_domain.strict_boundary
                    and server_name not in active_domain.allowed_mcp_servers
                ):
                    raise DomainBoundaryViolationError(
                        f"Domain boundary violation: MCP server '{server_name}' is not permitted "
                        f"in strict domain '{active_domain.domain_id}' (allowed={active_domain.allowed_mcp_servers})."
                    )
                gated = await self._check_gate_or_open_hitl(
                    principal=principal,
                    tenant_id=eff_tenant,
                    session_id=session_id,
                    tool_name=fq_tool,
                    tool_args=parsed_args,
                )
                if gated is not None:
                    return gated

                with domain_scope_context(active_domain):
                    return await harness.mcp_toolset.invoke_federated_tool(
                        tenant_id=eff_tenant,
                        server_name=server_name,
                        tool_name=tool_name,
                        arguments=parsed_args,
                    )
            except (DomainBoundaryViolationError, HarnessAuthorizationError, SandboxViolationError) as exc:
                raise McpToolError(str(exc)) from exc

        @self.mcp.tool()
        async def harness_sandbox_read_file(
            rel_path: str,
            max_bytes: int | None = None,
            session_id: str = "mcp_sandbox",
        ) -> dict[str, Any]:
            """Read a workspace-relative file inside the jailed sandbox with explicit truncation reporting."""
            principal, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
                app_name=harness.app_name,
            )
            driver = harness.require_sandbox_driver()
            gated = await self._check_gate_or_open_hitl(
                principal=principal,
                tenant_id=eff_tenant,
                session_id=session_id,
                tool_name="harness_sandbox_read_file",
                tool_args={"rel_path": rel_path},
            )
            if gated is not None:
                return gated
            res = await driver.read_file(rel_path, max_bytes=max_bytes)
            return res.model_dump(mode="json")

        @self.mcp.tool()
        async def harness_sandbox_write_file(
            rel_path: str,
            content: str,
            overwrite: bool = True,
            session_id: str = "mcp_sandbox",
        ) -> dict[str, Any]:
            """Write a workspace-relative file inside the jailed sandbox (subject to SandboxPermissionGate & HITL)."""
            principal, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
                app_name=harness.app_name,
            )
            driver = harness.require_sandbox_driver()
            call_args = {"rel_path": rel_path, "content": content, "overwrite": overwrite}
            gated = await self._check_gate_or_open_hitl(
                principal=principal,
                tenant_id=eff_tenant,
                session_id=session_id,
                tool_name="harness_sandbox_write_file",
                tool_args=call_args,
            )
            if gated is not None:
                return gated
            res = await driver.write_file(rel_path, content, overwrite=overwrite)
            return res.model_dump(mode="json")

        @self.mcp.tool()
        async def harness_sandbox_edit_file(
            rel_path: str,
            target_text: str,
            replacement_text: str,
            replace_all: bool = False,
            session_id: str = "mcp_sandbox",
        ) -> dict[str, Any]:
            """Surgically edit an exact text block inside a workspace-relative file in the jailed sandbox (subject to SandboxPermissionGate & HITL)."""
            principal, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
                app_name=harness.app_name,
            )
            driver = harness.require_sandbox_driver()
            call_args = {
                "rel_path": rel_path,
                "target_text": target_text,
                "replacement_text": replacement_text,
                "replace_all": replace_all,
            }
            gated = await self._check_gate_or_open_hitl(
                principal=principal,
                tenant_id=eff_tenant,
                session_id=session_id,
                tool_name="harness_sandbox_edit_file",
                tool_args=call_args,
            )
            if gated is not None:
                return gated
            try:
                res = await driver.edit_file(
                    rel_path, target_text, replacement_text, replace_all=replace_all
                )
                return res.model_dump(mode="json")
            except (SandboxViolationError, ValueError, FileNotFoundError) as exc:
                raise McpToolError(str(exc)) from exc

        @self.mcp.tool()
        async def harness_sandbox_grep_files(
            pattern: str,
            rel_dir: str = ".",
            file_glob: str = "*",
            limit: int = 50,
            case_sensitive: bool = True,
        ) -> dict[str, Any]:
            """Search workspace files by regular expression inside the jailed sandbox (excluding protected `.env` & secret files)."""
            principal, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
                app_name=harness.app_name,
            )
            driver = harness.require_sandbox_driver()
            gated = await self._check_gate_or_open_hitl(
                principal=principal,
                tenant_id=eff_tenant,
                session_id="mcp_sandbox",
                tool_name="harness_sandbox_grep_files",
                tool_args={"pattern": pattern, "rel_dir": rel_dir, "file_glob": file_glob},
            )
            if gated is not None:
                return gated
            try:
                res = await driver.grep_files(
                    pattern,
                    rel_dir=rel_dir,
                    file_glob=file_glob,
                    limit=limit,
                    case_sensitive=case_sensitive,
                )
                return res.model_dump(mode="json")
            except (SandboxViolationError, ValueError, FileNotFoundError) as exc:
                raise McpToolError(str(exc)) from exc

        @self.mcp.tool()
        async def harness_sandbox_exec(
            argv: list[str],
            cwd_rel: str = ".",
            timeout_seconds: float | None = None,
            session_id: str = "mcp_sandbox",
        ) -> dict[str, Any]:
            """Execute an allowlisted command (`shell=False`) inside the jailed sandbox with scrubbed environment."""
            principal, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
                app_name=harness.app_name,
            )
            driver = harness.require_sandbox_driver()
            call_args = {"argv": list(argv), "cwd_rel": cwd_rel}
            gated = await self._check_gate_or_open_hitl(
                principal=principal,
                tenant_id=eff_tenant,
                session_id=session_id,
                tool_name="harness_sandbox_exec",
                tool_args=call_args,
            )
            if gated is not None:
                return gated
            res = await driver.exec_command(
                argv, cwd_rel=cwd_rel, timeout_seconds=timeout_seconds
            )
            return res.model_dump(mode="json")

        @self.mcp.tool()
        async def harness_verify_task_with_command(
            task_id: str,
            command_argv: list[str],
            cwd_rel: str = ".",
            expected_exit_code: int = 0,
            session_id: str = "mcp_verifier",
        ) -> dict[str, Any]:
            """
            Independent executable verification gate: executes an allowlisted check/test command
            inside the jailed sandbox and verifies `task_id` strictly from real exit code & output.
            """
            return await harness.verify_task_with_sandbox_command(
                task_id=task_id,
                command_argv=command_argv,
                cwd_rel=cwd_rel,
                expected_exit_code=expected_exit_code,
                session_id=session_id,
            )

        @self.mcp.tool()
        async def harness_list_hitl_tickets(
            status: str | None = None,
            limit: int = 25,
        ) -> dict[str, Any]:
            """List Human-in-the-Loop approval tickets."""
            st = ApprovalStatus(status.upper()) if status else None
            page = await harness.ops.list_hitl_tickets(
                app_name=harness.app_name, status=st, limit=limit
            )
            return {
                "items": [t.model_dump(mode="json") for t in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }

        @self.mcp.tool()
        async def harness_decide_hitl_ticket(
            ticket_id: str,
            approved: bool,
            note: str = "",
            resume_session: bool = True,
        ) -> dict[str, Any]:
            """Record a human approval/rejection decision, mint exact-arg SHA-256 grants, and optionally resume ADK session."""
            ticket, resumed = await harness.decide_and_resume_hitl(
                ticket_id=ticket_id,
                approved=approved,
                note=note,
                resume_session=resume_session,
            )
            return {
                "ticket": ticket.model_dump(mode="json"),
                "resumed_run": resumed.model_dump(mode="json") if resumed else None,
            }

        @self.mcp.tool()
        async def harness_recall_memory(query: str) -> dict[str, Any]:
            """Search 3-Tier Composite Memory (Working Blocks + Playbooks + Bi-Temporal Graph + Episodic)."""
            principal, _ = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
                app_name=harness.app_name,
            )
            resp = await harness.memory_bridge.memory_service.search_memory(
                app_name=harness.app_name,
                user_id=principal.subject,
                query=query,
            )
            entries = []
            for m in resp.memories:
                if getattr(m, "content", None) and getattr(m.content, "parts", None):
                    txt = "\n".join(p.text for p in m.content.parts if getattr(p, "text", None))
                    entries.append({"author": m.author, "timestamp": m.timestamp, "text": txt})
            return {"query": query, "memories": entries}

        @self.mcp.tool()
        async def harness_trigger_auto_dream() -> dict[str, Any]:
            """Trigger a 7-stage Auto-Dreaming cognitive consolidation cycle in Composite Memory."""
            _p, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR,), app_name=harness.app_name
            )
            return await harness.memory_bridge.run_dream_consolidation(
                app_name=harness.app_name, tenant_id=eff_tenant, wait=True
            )

        @self.mcp.tool()
        async def harness_create_schedule(
            name: str,
            trigger_kind: str,
            prompt_payload: str = "__heartbeat__",
            cron_expr: str | None = None,
            interval_seconds: float | None = None,
            goal_id: str | None = None,
            domain_id: str | None = None,
            quiet_if_noop: bool = True,
            locked_by_human: bool = False,
            adaptive_backoff_enabled: bool = False,
            auto_retire_on_goal_complete: bool | None = None,
        ) -> dict[str, Any]:
            """Create a human-defined or agent-managed persistent schedule (`CRON`, `INTERVAL`, `ONE_SHOT`, `CONDITION`, `HEARTBEAT`, `AUTO_DREAM`)."""
            try:
                rec = await harness.ops.create_schedule(
                    app_name=harness.app_name,
                    name=name,
                    trigger_kind=TriggerKind(trigger_kind.upper()),
                    cron_expr=cron_expr,
                    interval_seconds=interval_seconds,
                    goal_id=goal_id,
                    domain_id=domain_id,
                    prompt_payload=prompt_payload,
                    quiet_if_noop=quiet_if_noop,
                    locked_by_human=locked_by_human,
                    adaptive_backoff_enabled=adaptive_backoff_enabled,
                    auto_retire_on_goal_complete=auto_retire_on_goal_complete,
                )
                return rec.model_dump(mode="json")
            except (HarnessAuthorizationError, ValueError) as exc:
                raise McpToolError(str(exc)) from exc

        @self.mcp.tool()
        async def harness_list_schedules(
            enabled_only: bool = False,
            limit: int = 50,
        ) -> dict[str, Any]:
            """List all human-created and auto-managed persistent schedules."""
            page = await harness.ops.list_schedules(
                app_name=harness.app_name, enabled_only=enabled_only, limit=limit
            )
            return {
                "items": [s.model_dump(mode="json") for s in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }

        @self.mcp.tool()
        async def harness_update_schedule(
            schedule_id: str,
            enabled: bool | None = None,
            cron_expr: str | None = None,
            interval_seconds: float | None = None,
            prompt_payload: str | None = None,
            adaptive_backoff_enabled: bool | None = None,
            locked_by_human: bool | None = None,
        ) -> dict[str, Any]:
            """Update, pause, resume, or retune a persistent schedule (respects `locked_by_human` protection)."""
            try:
                rec = await harness.ops.update_schedule(
                    schedule_id=schedule_id,
                    enabled=enabled,
                    cron_expr=cron_expr,
                    interval_seconds=interval_seconds,
                    prompt_payload=prompt_payload,
                    adaptive_backoff_enabled=adaptive_backoff_enabled,
                    locked_by_human=locked_by_human,
                )
                return rec.model_dump(mode="json")
            except (HarnessAuthorizationError, KeyError, ValueError) as exc:
                raise McpToolError(str(exc)) from exc

        @self.mcp.tool()
        async def harness_delete_schedule(schedule_id: str) -> dict[str, Any]:
            """Delete a persistent schedule (respects `locked_by_human` protection)."""
            try:
                deleted = await harness.ops.delete_schedule(schedule_id=schedule_id)
                return {"deleted": deleted, "schedule_id": schedule_id}
            except (HarnessAuthorizationError, KeyError) as exc:
                raise McpToolError(str(exc)) from exc

        @self.mcp.tool()
        async def harness_auto_reconcile_schedules(
            goal_id: str | None = None,
        ) -> dict[str, Any]:
            """Autonomously determine schedule needs for active goals, provision adaptive heartbeats/Auto-Dreaming, and retire schedules for completed goals."""
            return await harness.ops.reconcile_goal_schedules(
                app_name=harness.app_name, goal_id=goal_id
            )

    def build_streamable_http_app(
        self,
        *,
        path: str = "/",
        host: str = "0.0.0.0",
        stateless_http: bool = True,
        json_response: bool = True,
    ) -> Starlette:
        import inspect

        kwargs: dict[str, Any] = {
            "streamable_http_path": path,
            "stateless_http": stateless_http,
            "json_response": json_response,
        }
        if "host" in inspect.signature(self.mcp.streamable_http_app).parameters:
            kwargs["host"] = host
        return self.mcp.streamable_http_app(**kwargs)

    async def run_stdio_async(
        self, *, stdio_principal: HarnessPrincipal | None = None
    ) -> None:
        if not self.harness._started:
            await self.harness.start(start_daemons=True)
        try:
            with principal_context(stdio_principal):
                await self.mcp.run_stdio_async()
        finally:
            await self.harness.stop()
