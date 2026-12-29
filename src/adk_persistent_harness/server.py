from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager
import json
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .models import (
    ApprovalStatus,
    ChannelWatchMode,
    DomainBundleManifest,
    GoalStatus,
    HarnessRole,
    McpTransportKind,
    TaskStatus,
    TriggerKind,
)
from .registries import CALL_PATH_HEADER
from .runtime import HarnessDrainingError, PersistentAgentHarness
from .security import (
    CycleDetectedError,
    HarnessAuthorizationError,
    StaleControlRevisionError,
    a2a_call_path_context,
    principal_context,
    verify_harness_jwt,
)


class RunAgentRequest(BaseModel):
    message: str
    session_id: str | None = None
    domain_id: str | None = None


class CreateGoalRequest(BaseModel):
    title: str
    objective: str
    acceptance_criteria: list[str] = Field(default_factory=list)
    priority: int = Field(default=5, ge=1, le=10)
    domain_id: str | None = None
    active_playbook_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    auto_schedule: bool = False


class UpdateGoalStatusRequest(BaseModel):
    status: GoalStatus
    blocker_summary: str | None = None


class CreateTaskRequest(BaseModel):
    title: str
    instruction: str
    goal_id: str | None = None
    domain_id: str | None = None
    assigned_agent: str = "worker_subagent"
    depends_on: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    priority: int = Field(default=5, ge=1, le=10)
    max_attempts: int = Field(default=3, ge=1, le=20)


class VerifyTaskRequest(BaseModel):
    evaluator_id: str = "verifier_subagent"
    criteria_results: dict[str, bool]
    remediation_feedback: str = ""


class RetryDeadLetterRequest(BaseModel):
    reset_attempts: bool = True
    remediation_note: str = ""


class CreateLedgerRequest(BaseModel):
    session_id: str
    shift_agent: str
    completed_summary: str
    goal_id: str | None = None
    task_id: str | None = None
    artifacts_touched: list[str] = Field(default_factory=list)
    verification_summary: str = ""
    next_shift_instructions: str = ""
    blockers: list[str] = Field(default_factory=list)


class CreateScheduleRequest(BaseModel):
    name: str
    trigger_kind: TriggerKind
    cron_expr: str | None = None
    interval_seconds: float | None = None
    run_at_epoch: float | None = None
    condition_key: str | None = None
    goal_id: str | None = None
    domain_id: str | None = None
    playbook_id: str | None = None
    prompt_payload: str = "__heartbeat__"
    quiet_if_noop: bool = True
    misfire_grace_seconds: float = 120.0
    locked_by_human: bool = False
    adaptive_backoff_enabled: bool = False
    auto_retire_on_goal_complete: bool | None = None
    base_interval_seconds: float | None = None
    max_interval_seconds: float | None = None


class UpdateScheduleRequest(BaseModel):
    enabled: bool | None = None
    cron_expr: str | None = None
    interval_seconds: float | None = None
    prompt_payload: str | None = None
    quiet_if_noop: bool | None = None
    adaptive_backoff_enabled: bool | None = None
    locked_by_human: bool | None = None


class ReconcileSchedulesRequest(BaseModel):
    goal_id: str | None = None


class DecideHitlRequest(BaseModel):
    approved: bool
    note: str = ""
    resume_session: bool = True


class RegisterA2aRequest(BaseModel):
    agent_name: str
    description: str
    agent_card_url: str
    domain_id: str | None = None
    rpc_url: str | None = None
    skills: list[str] = Field(default_factory=list)
    auth_header_env: str | None = None
    allow_internal_http: bool = False
    timeout_seconds: float = 120.0
    max_hop_budget: int = 4


class RegisterMcpRequest(BaseModel):
    server_name: str
    description: str
    transport: McpTransportKind
    domain_id: str | None = None
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env_keys: list[str] = Field(default_factory=list)
    endpoint_url: str | None = None
    allowed_tools: list[str] | None = None
    required_role: HarnessRole = HarnessRole.AGENT_CALLER
    timeout_seconds: float = 15.0


class RegisterDomainGroupRequest(BaseModel):
    domain_id: str
    title: str
    description: str = ""
    allowed_a2a_agents: list[str] = Field(default_factory=list)
    allowed_mcp_servers: list[str] = Field(default_factory=list)
    allowed_skills: list[str] | None = None
    ontology_pack_id: str | None = None
    domain_instructions: str = ""
    strict_boundary: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class RegisterChannelRequest(BaseModel):
    surface: str = "slack"
    external_channel_ref: str
    watch_mode: ChannelWatchMode = ChannelWatchMode.WATCH_ALL
    webhook_url: str | None = None
    signing_secret_env: str | None = None


class InboundWebhookPayload(BaseModel):
    event_id: str
    sender_id: str
    message_text: str
    is_direct_mention: bool = False
    thread_ref: str | None = None


class RegisterPlaybookRequest(BaseModel):
    trigger_intent: str
    workflow_steps: list[str]
    resolution_summary: str
    share_in_domain: bool = True


def create_harness_fastapi_app(
    harness: PersistentAgentHarness,
    *,
    start_daemons_on_startup: bool = True,
    mount_a2a: bool = True,
    mount_mcp_orchestrator: bool = True,
    a2a_host: str = "127.0.0.1",
    a2a_port: int = 8000,
    a2a_protocol: str = "http",
) -> FastAPI:
    """
    Builds the Enterprise Persistent Agent Harness FastAPI control-plane & runtime server.
    Every `/v1/*` and `/mcp/*` route delegates exclusively to `harness.ops` / `harness`
    so RBAC, sandbox policies, tenant isolation, and lifecycle invariants match ADK tools 1:1.
    """
    mcp_subapp = (
        harness.mcp_orchestrator.build_streamable_http_app(path="/", host=a2a_host)
        if mount_mcp_orchestrator
        else None
    )

    @asynccontextmanager
    async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
        await harness.start(start_daemons=start_daemons_on_startup)
        a2a_subapp = None
        if mount_a2a and not any(getattr(r, "path", "") == "/a2a" for r in app.routes):
            a2a_subapp = await harness.build_a2a_asgi_app(
                host=a2a_host,
                port=a2a_port,
                protocol=a2a_protocol,
                rpc_path="/a2a",
            )
            app.mount("/a2a", a2a_subapp)
        if mcp_subapp is not None and not any(
            getattr(r, "path", "") == "/mcp" for r in app.routes
        ):
            app.mount("/mcp", mcp_subapp)
        try:
            async with AsyncExitStack() as stack:
                if a2a_subapp is not None:
                    await stack.enter_async_context(
                        a2a_subapp.router.lifespan_context(a2a_subapp)
                    )
                if mcp_subapp is not None:
                    await stack.enter_async_context(
                        mcp_subapp.router.lifespan_context(mcp_subapp)
                    )
                yield
        finally:
            await harness.stop()

    app = FastAPI(
        title=f"ADK Persistent Agent Harness ({harness.app_name})",
        version="0.5.0",
        lifespan=_lifespan,
    )
    if mcp_subapp is not None:
        app.mount("/mcp", mcp_subapp)

    @app.middleware("http")
    async def _auth_and_trace_middleware(request: Request, call_next: Any) -> Response:
        parent_ctx = harness.telemetry.extract_trace_context(request.headers)
        raw_call_path = request.headers.get(CALL_PATH_HEADER, "")
        parsed_path = tuple(p.strip() for p in raw_call_path.split(",") if p.strip())

        auth_header = request.headers.get("authorization", "").strip()
        principal = None
        if auth_header:
            if not auth_header.lower().startswith("bearer "):
                return Response(
                    content=json.dumps({"detail": "Authorization header must use Bearer scheme."}),
                    status_code=401,
                    media_type="application/json",
                )
            token = auth_header[7:].strip()
            if not harness.security_config.jwt_secret:
                return Response(
                    content=json.dumps({"detail": "Server JWT verification secret is not configured."}),
                    status_code=500,
                    media_type="application/json",
                )
            try:
                principal = verify_harness_jwt(
                    token,
                    secret=harness.security_config.jwt_secret,
                    issuer=harness.security_config.jwt_issuer,
                    audience=harness.security_config.jwt_audience,
                )
            except HarnessAuthorizationError as exc:
                return Response(
                    content=json.dumps({"detail": str(exc)}),
                    status_code=401,
                    media_type="application/json",
                )

        req_path = request.url.path
        is_mcp_path = req_path.startswith("/mcp")
        is_a2a_path = req_path.startswith("/a2a")
        is_a2a_public_card = (
            is_a2a_path
            and request.method == "GET"
            and req_path.endswith(("/.well-known/agent-card.json", "/.well-known/agent.json"))
        )

        if (
            principal is None
            and harness.security_config.require_auth
            and (is_mcp_path or (is_a2a_path and not is_a2a_public_card))
        ):
            return Response(
                content=json.dumps(
                    {"detail": f"Authentication required for {req_path}."}
                ),
                status_code=401,
                media_type="application/json",
            )

        if harness._draining and (
            is_mcp_path or is_a2a_path or req_path.startswith("/v1/agent/")
        ):
            return Response(
                content=json.dumps(
                    {
                        "detail": f"Harness '{harness.app_name}' is draining for graceful shutdown; retry against another replica."
                    }
                ),
                status_code=503,
                media_type="application/json",
            )

        track_subapp_inflight = is_mcp_path or (is_a2a_path and not is_a2a_public_card)
        if track_subapp_inflight:
            harness._inflight_turns += 1
            harness._drain_idle_event.clear()

        try:
            with harness.telemetry.start_span(
                f"http.{request.method}.{req_path}",
                attributes={"http.method": request.method, "http.path": req_path},
                parent_context=parent_ctx,
            ):
                with a2a_call_path_context(parsed_path):
                    with principal_context(principal):
                        response = await call_next(request)
                        harness.telemetry.metrics.inc_counter(
                            "adk_harness_http_requests_total",
                            labels={
                                "method": request.method,
                                "path": req_path,
                                "status_code": str(response.status_code),
                            },
                            help_text="Total HTTP requests handled by harness control plane",
                        )
                        return response
        finally:
            if track_subapp_inflight:
                harness._inflight_turns = max(0, harness._inflight_turns - 1)
                if harness._inflight_turns == 0:
                    harness._drain_idle_event.set()

    def _map_domain_error(exc: Exception) -> HTTPException:
        if isinstance(exc, HarnessDrainingError):
            return HTTPException(status_code=503, detail=str(exc))
        if isinstance(exc, HarnessAuthorizationError):
            msg = str(exc)
            code = 401 if "Authentication required" in msg or "Invalid bearer" in msg else 403
            return HTTPException(status_code=code, detail=msg)
        if isinstance(exc, KeyError):
            return HTTPException(status_code=404, detail=str(exc).strip("'\""))
        if isinstance(exc, (StaleControlRevisionError, CycleDetectedError)):
            return HTTPException(status_code=409, detail=str(exc))
        if isinstance(exc, (ValueError, PermissionError)):
            return HTTPException(status_code=422, detail=str(exc))
        raise exc

    # ------------------------------------------------------------------
    # Health, Liveness, Readiness & Observability (Kubernetes EKS / AWS ECS)
    # ------------------------------------------------------------------
    @app.get("/healthz")
    @app.get("/livez")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "app_name": harness.app_name,
            "component_role": harness.component_role.value,
        }

    @app.get("/readyz", response_model=None)
    async def readyz() -> Response:
        is_ready, details = await harness.readiness_check()
        details["mcp_orchestrator_mounted"] = mount_mcp_orchestrator
        return JSONResponse(status_code=200 if is_ready else 503, content=details)

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=harness.telemetry.metrics.render_prometheus_text(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/v1/telemetry/snapshot")
    async def telemetry_snapshot(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        try:
            _principal, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.PLATFORM_ADMIN),
                app_name=harness.app_name,
            )
            audit_items, audit_truncated = harness.telemetry.recent_audit_events(
                tenant_id=eff_tenant, limit=limit
            )
            return {
                "metrics": harness.telemetry.metrics.snapshot(),
                "audit_events": audit_items,
                "audit_truncated": audit_truncated,
                "otel_finished_spans": len(harness.telemetry.finished_spans()),
            }
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    # ------------------------------------------------------------------
    # Agent Execution (Sync & SSE)
    # ------------------------------------------------------------------
    @app.post("/v1/agent/run")
    async def run_agent(body: RunAgentRequest) -> dict[str, Any]:
        try:
            res = await harness.run_turn(
                user_message=body.message,
                session_id=body.session_id,
                domain_id=body.domain_id,
            )
            return res.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/agent/run_sse")
    async def run_agent_sse(body: RunAgentRequest) -> StreamingResponse:
        try:
            if harness._draining:
                raise HarnessDrainingError(
                    f"Harness '{harness.app_name}' is draining for graceful shutdown."
                )
            harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
                app_name=harness.app_name,
            )
        except Exception as exc:
            raise _map_domain_error(exc) from exc

        async def _event_stream() -> AsyncIterator[str]:
            async for event, _tid, _uid, sid in harness.stream_turn(
                user_message=body.message,
                session_id=body.session_id,
                domain_id=body.domain_id,
            ):
                payload = {
                    "session_id": sid,
                    "author": getattr(event, "author", "agent"),
                    "event": event.model_dump(mode="json") if hasattr(event, "model_dump") else str(event),
                }
                yield f"data: {json.dumps(payload, default=str)}\n\n"

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    # ------------------------------------------------------------------
    # Goals, Tasks & Shift Progress Ledger
    # ------------------------------------------------------------------
    @app.post("/v1/goals")
    async def create_goal(body: CreateGoalRequest) -> dict[str, Any]:
        try:
            rec = await harness.ops.create_goal(
                app_name=harness.app_name,
                title=body.title,
                objective=body.objective,
                acceptance_criteria=body.acceptance_criteria,
                priority=body.priority,
                domain_id=body.domain_id,
                active_playbook_id=body.active_playbook_id,
                metadata=body.metadata,
                auto_schedule=body.auto_schedule,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/goals")
    async def list_goals(
        status: GoalStatus | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            page = await harness.ops.list_goals(
                app_name=harness.app_name, status=status, limit=limit
            )
            return {
                "items": [g.model_dump(mode="json") for g in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/goals/{goal_id}")
    async def get_goal(goal_id: str) -> dict[str, Any]:
        try:
            rec = await harness.ops.get_goal(goal_id)
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.patch("/v1/goals/{goal_id}/status")
    async def update_goal_status(
        goal_id: str, body: UpdateGoalStatusRequest
    ) -> dict[str, Any]:
        try:
            rec = await harness.ops.update_goal_status(
                goal_id=goal_id,
                status=body.status,
                blocker_summary=body.blocker_summary,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/tasks")
    async def create_task(body: CreateTaskRequest) -> dict[str, Any]:
        try:
            rec = await harness.ops.create_task(
                app_name=harness.app_name,
                title=body.title,
                instruction=body.instruction,
                goal_id=body.goal_id,
                domain_id=body.domain_id,
                assigned_agent=body.assigned_agent,
                depends_on=body.depends_on,
                acceptance_criteria=body.acceptance_criteria,
                priority=body.priority,
                max_attempts=body.max_attempts,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/tasks")
    async def list_tasks(
        goal_id: str | None = None,
        status: TaskStatus | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            page = await harness.ops.list_tasks(
                app_name=harness.app_name,
                goal_id=goal_id,
                status=status,
                limit=limit,
            )
            return {
                "items": [t.model_dump(mode="json") for t in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/tasks/{task_id}/verify")
    async def verify_task(task_id: str, body: VerifyTaskRequest) -> dict[str, Any]:
        try:
            rec = await harness.ops.verify_task_completion(
                task_id=task_id,
                evaluator_id=body.evaluator_id,
                criteria_results=body.criteria_results,
                remediation_feedback=body.remediation_feedback,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/tasks/{task_id}/retry")
    async def retry_task(task_id: str, body: RetryDeadLetterRequest) -> dict[str, Any]:
        try:
            rec = await harness.ops.retry_dead_letter_task(
                task_id=task_id,
                reset_attempts=body.reset_attempts,
                remediation_note=body.remediation_note,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/ledger")
    async def append_ledger(body: CreateLedgerRequest) -> dict[str, Any]:
        try:
            rec = await harness.ops.record_shift_progress(
                app_name=harness.app_name,
                session_id=body.session_id,
                shift_agent=body.shift_agent,
                completed_summary=body.completed_summary,
                goal_id=body.goal_id,
                task_id=body.task_id,
                artifacts_touched=body.artifacts_touched,
                verification_summary=body.verification_summary,
                next_shift_instructions=body.next_shift_instructions,
                blockers=body.blockers,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/ledger")
    async def list_ledger(
        goal_id: str | None = None,
        task_id: str | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            page = await harness.ops.list_shift_progress(
                app_name=harness.app_name,
                goal_id=goal_id,
                task_id=task_id,
                limit=limit,
            )
            return {
                "items": [e.model_dump(mode="json") for e in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    # ------------------------------------------------------------------
    # Schedules & Heartbeats
    # ------------------------------------------------------------------
    @app.post("/v1/schedules")
    async def create_schedule(body: CreateScheduleRequest) -> dict[str, Any]:
        try:
            rec = await harness.ops.create_schedule(
                app_name=harness.app_name,
                name=body.name,
                trigger_kind=body.trigger_kind,
                cron_expr=body.cron_expr,
                interval_seconds=body.interval_seconds,
                run_at_epoch=body.run_at_epoch,
                condition_key=body.condition_key,
                goal_id=body.goal_id,
                domain_id=body.domain_id,
                playbook_id=body.playbook_id,
                prompt_payload=body.prompt_payload,
                quiet_if_noop=body.quiet_if_noop,
                misfire_grace_seconds=body.misfire_grace_seconds,
                locked_by_human=body.locked_by_human,
                adaptive_backoff_enabled=body.adaptive_backoff_enabled,
                auto_retire_on_goal_complete=body.auto_retire_on_goal_complete,
                base_interval_seconds=body.base_interval_seconds,
                max_interval_seconds=body.max_interval_seconds,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/schedules")
    async def list_schedules(
        enabled_only: bool = False,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            page = await harness.ops.list_schedules(
                app_name=harness.app_name, enabled_only=enabled_only, limit=limit
            )
            return {
                "items": [s.model_dump(mode="json") for s in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.patch("/v1/schedules/{schedule_id}")
    async def update_schedule(
        schedule_id: str, body: UpdateScheduleRequest
    ) -> dict[str, Any]:
        try:
            rec = await harness.ops.update_schedule(
                schedule_id=schedule_id,
                enabled=body.enabled,
                cron_expr=body.cron_expr,
                interval_seconds=body.interval_seconds,
                prompt_payload=body.prompt_payload,
                quiet_if_noop=body.quiet_if_noop,
                adaptive_backoff_enabled=body.adaptive_backoff_enabled,
                locked_by_human=body.locked_by_human,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.delete("/v1/schedules/{schedule_id}")
    async def delete_schedule(schedule_id: str) -> dict[str, Any]:
        try:
            deleted = await harness.ops.delete_schedule(schedule_id=schedule_id)
            return {"deleted": deleted, "schedule_id": schedule_id}
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/schedules/reconcile")
    async def reconcile_schedules(
        body: ReconcileSchedulesRequest | None = None,
    ) -> dict[str, Any]:
        try:
            return await harness.ops.reconcile_goal_schedules(
                app_name=harness.app_name,
                goal_id=body.goal_id if body else None,
            )
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/schedules/tick")
    async def manual_scheduler_tick() -> dict[str, Any]:
        try:
            _p, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.PLATFORM_ADMIN),
                app_name=harness.app_name,
            )
            outcomes = await harness.scheduler.tick_once(tenant_id=eff_tenant)
            return {"outcomes": outcomes}
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    # ------------------------------------------------------------------
    # Human-in-the-Loop (HITL)
    # ------------------------------------------------------------------
    @app.get("/v1/hitl/tickets")
    async def list_hitl_tickets(
        status: ApprovalStatus | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            page = await harness.ops.list_hitl_tickets(
                app_name=harness.app_name, status=status, limit=limit
            )
            return {
                "items": [t.model_dump(mode="json") for t in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/hitl/tickets/{ticket_id}/decide")
    async def decide_hitl_ticket(
        ticket_id: str, body: DecideHitlRequest
    ) -> dict[str, Any]:
        try:
            ticket, resumed = await harness.decide_and_resume_hitl(
                ticket_id=ticket_id,
                approved=body.approved,
                note=body.note,
                resume_session=body.resume_session,
            )
            return {
                "ticket": ticket.model_dump(mode="json"),
                "resumed_run": resumed.model_dump(mode="json") if resumed else None,
            }
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    # ------------------------------------------------------------------
    # Dynamic A2A & MCP Registries
    # ------------------------------------------------------------------
    @app.post("/v1/registries/a2a")
    async def register_a2a(body: RegisterA2aRequest) -> dict[str, Any]:
        try:
            rec = await harness.ops.register_a2a_agent(
                app_name=harness.app_name,
                agent_name=body.agent_name,
                description=body.description,
                agent_card_url=body.agent_card_url,
                domain_id=body.domain_id,
                rpc_url=body.rpc_url,
                skills=body.skills,
                auth_header_env=body.auth_header_env,
                allow_internal_http=body.allow_internal_http,
                timeout_seconds=body.timeout_seconds,
                max_hop_budget=body.max_hop_budget,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/registries/a2a")
    async def list_a2a(
        enabled_only: bool = False,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            page = await harness.ops.list_a2a_agents(
                app_name=harness.app_name, enabled_only=enabled_only, limit=limit
            )
            return {
                "items": [r.model_dump(mode="json") for r in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/registries/a2a/{agent_name}/probe")
    async def probe_a2a(agent_name: str) -> dict[str, Any]:
        try:
            _p, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR,), app_name=harness.app_name
            )
            rec = await harness.a2a_registry.probe_agent_health(
                tenant_id=eff_tenant, app_name=harness.app_name, agent_name=agent_name
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.delete("/v1/registries/a2a/{agent_name}")
    async def delete_a2a(agent_name: str) -> dict[str, Any]:
        try:
            deleted = await harness.ops.unregister_a2a_agent(
                app_name=harness.app_name, agent_name=agent_name
            )
            if deleted:
                _p, eff_t = harness.ops.require_principal(
                    (HarnessRole.TENANT_OPERATOR,), app_name=harness.app_name
                )
                await harness.a2a_registry.evict_agent(
                    tenant_id=eff_t, app_name=harness.app_name, agent_name=agent_name
                )
            return {"deleted": deleted, "agent_name": agent_name}
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/registries/mcp")
    async def register_mcp(body: RegisterMcpRequest) -> dict[str, Any]:
        try:
            rec = await harness.ops.register_mcp_server(
                app_name=harness.app_name,
                server_name=body.server_name,
                description=body.description,
                transport=body.transport,
                domain_id=body.domain_id,
                command=body.command,
                args=body.args,
                env_keys=body.env_keys,
                endpoint_url=body.endpoint_url,
                allowed_tools=body.allowed_tools,
                required_role=body.required_role,
                timeout_seconds=body.timeout_seconds,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/registries/mcp")
    async def list_mcp(
        enabled_only: bool = False,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            page = await harness.ops.list_mcp_servers(
                app_name=harness.app_name, enabled_only=enabled_only, limit=limit
            )
            return {
                "items": [r.model_dump(mode="json") for r in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/registries/mcp/{server_name}/probe")
    async def probe_mcp(server_name: str) -> dict[str, Any]:
        try:
            _p, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR,), app_name=harness.app_name
            )
            return await harness.mcp_toolset.probe_server(
                tenant_id=eff_tenant, server_name=server_name
            )
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.delete("/v1/registries/mcp/{server_name}")
    async def delete_mcp(server_name: str) -> dict[str, Any]:
        try:
            deleted = await harness.ops.unregister_mcp_server(
                app_name=harness.app_name, server_name=server_name
            )
            if deleted:
                _p, eff_t = harness.ops.require_principal(
                    (HarnessRole.TENANT_OPERATOR,), app_name=harness.app_name
                )
                await harness.mcp_toolset.evict_server(
                    tenant_id=eff_t, app_name=harness.app_name, server_name=server_name
                )
            return {"deleted": deleted, "server_name": server_name}
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    # ------------------------------------------------------------------
    # Domain Capability Groups & GitOps Domain Bundles
    # ------------------------------------------------------------------
    @app.post("/v1/domains")
    async def register_domain_group(body: RegisterDomainGroupRequest) -> dict[str, Any]:
        try:
            rec = await harness.ops.register_domain_group(
                app_name=harness.app_name,
                domain_id=body.domain_id,
                title=body.title,
                description=body.description,
                allowed_a2a_agents=body.allowed_a2a_agents,
                allowed_mcp_servers=body.allowed_mcp_servers,
                allowed_skills=body.allowed_skills,
                ontology_pack_id=body.ontology_pack_id,
                domain_instructions=body.domain_instructions,
                strict_boundary=body.strict_boundary,
                metadata=body.metadata,
                enabled=body.enabled,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/domains")
    async def list_domain_groups(
        enabled_only: bool = False,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            page = await harness.ops.list_domain_groups(
                app_name=harness.app_name, enabled_only=enabled_only, limit=limit
            )
            return {
                "items": [d.model_dump(mode="json") for d in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/domains/{domain_id}")
    async def get_domain_group(domain_id: str) -> dict[str, Any]:
        try:
            rec = await harness.ops.get_domain_group(
                app_name=harness.app_name, domain_id=domain_id
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.delete("/v1/domains/{domain_id}")
    async def delete_domain_group(domain_id: str) -> dict[str, Any]:
        try:
            deleted = await harness.ops.delete_domain_group(
                app_name=harness.app_name, domain_id=domain_id
            )
            return {"deleted": deleted, "domain_id": domain_id}
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/domains/bundles")
    async def apply_domain_bundle(body: DomainBundleManifest) -> dict[str, Any]:
        try:
            return await harness.ops.apply_domain_bundle(
                app_name=harness.app_name, bundle=body
            )
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    # ------------------------------------------------------------------
    # External Channels (Watch Mode + HMAC Webhooks)
    # ------------------------------------------------------------------
    @app.post("/v1/channels")
    async def register_channel(body: RegisterChannelRequest) -> dict[str, Any]:
        try:
            rec = await harness.ops.register_channel(
                app_name=harness.app_name,
                surface=body.surface,
                external_channel_ref=body.external_channel_ref,
                watch_mode=body.watch_mode,
                webhook_url=body.webhook_url,
                signing_secret_env=body.signing_secret_env,
            )
            return rec.model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/channels")
    async def list_channels(
        surface: str | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            page = await harness.ops.list_channels(
                app_name=harness.app_name, surface=surface, limit=limit
            )
            return {
                "items": [c.model_dump(mode="json") for c in page.items],
                "limit": page.limit,
                "truncated": page.truncated,
            }
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/channels/{tenant_id}/{channel_id}/webhook")
    async def ingest_channel_webhook(
        tenant_id: str,
        channel_id: str,
        request: Request,
    ) -> dict[str, Any]:
        raw_bytes = await request.body()
        try:
            payload = InboundWebhookPayload.model_validate_json(raw_bytes)
            return await harness.channel_gateway.ingest_webhook_event(
                tenant_id=tenant_id,
                channel_id=channel_id,
                event_id=payload.event_id,
                sender_id=payload.sender_id,
                message_text=payload.message_text,
                is_direct_mention=payload.is_direct_mention,
                thread_ref=payload.thread_ref,
                raw_body=raw_bytes,
                timestamp_header=request.headers.get("x-webhook-timestamp"),
                signature_header=request.headers.get("x-webhook-signature"),
            )
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/channels/outbound/flush")
    async def flush_outbound() -> dict[str, Any]:
        try:
            _p, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.PLATFORM_ADMIN),
                app_name=harness.app_name,
            )
            return await harness.channel_gateway.flush_outbound_deliveries(
                tenant_id=eff_tenant
            )
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    # ------------------------------------------------------------------
    # Memory Consolidation, Playbooks & Progressive Skills
    # ------------------------------------------------------------------
    @app.post("/v1/memory/dream")
    async def trigger_dream() -> dict[str, Any]:
        try:
            _p, eff_tenant = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR,), app_name=harness.app_name
            )
            return await harness.memory_bridge.run_dream_consolidation(
                app_name=harness.app_name, tenant_id=eff_tenant, wait=True
            )
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.post("/v1/memory/playbooks")
    async def register_playbook(body: RegisterPlaybookRequest) -> dict[str, Any]:
        try:
            principal, _ = harness.ops.require_principal(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER),
                app_name=harness.app_name,
            )
            return await harness.memory_bridge.register_playbook(
                app_name=harness.app_name,
                user_id=principal.subject,
                trigger_intent=body.trigger_intent,
                workflow_steps=body.workflow_steps,
                resolution_summary=body.resolution_summary,
                share_in_domain=body.share_in_domain,
            )
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/skills")
    async def list_skills() -> dict[str, Any]:
        try:
            return {"skills": harness.ops.list_skills()}
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    @app.get("/v1/skills/{skill_name}")
    async def get_skill(skill_name: str) -> dict[str, Any]:
        try:
            return harness.ops.load_skill_instructions(skill_name).model_dump(mode="json")
        except Exception as exc:
            raise _map_domain_error(exc) from exc

    return app
