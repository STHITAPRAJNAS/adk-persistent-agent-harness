from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


def _utc_epoch() -> float:
    return time.time()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class PaginatedList(BaseModel, Generic[T]):
    """
    Explicitly bounded query result returned across every store, service, tool, and API route.
    Fetched using `limit + 1` slicing so results are never silently truncated.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    items: list[T] = Field(default_factory=list)
    limit: int = Field(ge=1)
    truncated: bool = False


class HarnessRole(str, Enum):
    PLATFORM_ADMIN = "platform_admin"
    TENANT_OPERATOR = "tenant_operator"
    AGENT_CALLER = "agent_caller"
    HUMAN_APPROVER = "human_approver"
    WEBHOOK_INGEST = "webhook_ingest"


class GoalStatus(str, Enum):
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    BLOCKED = "BLOCKED"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class TaskStatus(str, Enum):
    PENDING = "PENDING"
    READY = "READY"
    RUNNING = "RUNNING"
    AWAITING_VERIFICATION = "AWAITING_VERIFICATION"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    RETRY_SCHEDULED = "RETRY_SCHEDULED"
    COMPLETED = "COMPLETED"
    DEAD_LETTER = "DEAD_LETTER"
    CANCELED = "CANCELED"


class FailureCategory(str, Enum):
    TRANSIENT = "TRANSIENT"
    RATE_LIMIT = "RATE_LIMIT"
    DEPENDENCY = "DEPENDENCY"
    POLICY_DENIED = "POLICY_DENIED"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    DETERMINISTIC = "DETERMINISTIC"


class TriggerKind(str, Enum):
    CRON = "CRON"
    INTERVAL = "INTERVAL"
    ONE_SHOT = "ONE_SHOT"
    CONDITION = "CONDITION"
    HEARTBEAT = "HEARTBEAT"
    AUTO_DREAM = "AUTO_DREAM"


class ApprovalStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class McpTransportKind(str, Enum):
    STDIO = "stdio"
    SSE = "sse"
    STREAMABLE_HTTP = "streamable_http"


class ChannelWatchMode(str, Enum):
    MENTIONS_ONLY = "mentions_only"
    WATCH_ALL = "watch_all"


class DeliveryStatus(str, Enum):
    PENDING = "PENDING"
    DELIVERED = "DELIVERED"
    FAILED = "FAILED"
    DEAD_LETTER = "DEAD_LETTER"


class HarnessExecutionMode(str, Enum):
    LOCAL = "local"
    REMOTE = "remote"
    HYBRID = "hybrid"


class HarnessComponentRole(str, Enum):
    """Pod/container runtime role for single-node local or split multi-pod EKS/ECS topologies."""

    ALL = "all"
    API = "api"
    WORKER = "worker"


class DomainGroupRecord(BaseModel):
    """
    Domain-scoped capability boundary grouping registered A2A agents, MCP servers,
    progressive SKILL.md runbooks, and Composite Memory ontology packs.
    When `strict_boundary=True`, tasks and turns running under `domain_id` are
    structurally restricted to only the capabilities listed in this group.
    """

    domain_id: str
    tenant_id: str
    app_name: str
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
    revision: int = 1
    created_at_epoch: float = Field(default_factory=_utc_epoch)
    updated_at_epoch: float = Field(default_factory=_utc_epoch)


class DomainBundleManifest(BaseModel):
    """
    Declarative GitOps manifest for bootstrapping an entire domain capability group
    (MCP servers, remote A2A agents, schedules, and domain boundary rules) idempotently.
    """

    domain_id: str
    title: str
    description: str = ""
    ontology_pack_id: str | None = None
    domain_instructions: str = ""
    strict_boundary: bool = True
    allowed_skills: list[str] | None = None
    allowed_a2a_agents: list[str] | None = None
    allowed_mcp_servers: list[str] | None = None
    a2a_agents: list[dict[str, Any]] = Field(default_factory=list)
    mcp_servers: list[dict[str, Any]] = Field(default_factory=list)
    schedules: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GoalRecord(BaseModel):
    goal_id: str = Field(default_factory=lambda: _new_id("goal"))
    tenant_id: str
    app_name: str
    user_id: str
    domain_id: str | None = None
    title: str
    objective: str
    acceptance_criteria: list[str] = Field(default_factory=list)
    status: GoalStatus = GoalStatus.ACTIVE
    priority: int = Field(default=5, ge=1, le=10)
    active_playbook_id: str | None = None
    blocker_summary: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    revision: int = 1
    created_at_epoch: float = Field(default_factory=_utc_epoch)
    updated_at_epoch: float = Field(default_factory=_utc_epoch)
    last_heartbeat_epoch: float | None = None


class VerificationVerdict(BaseModel):
    passed: bool
    evaluated_by: str
    criteria_results: dict[str, bool] = Field(default_factory=dict)
    remediation_feedback: str = ""
    evaluated_at_epoch: float = Field(default_factory=_utc_epoch)


class TaskRecord(BaseModel):
    task_id: str = Field(default_factory=lambda: _new_id("task"))
    goal_id: str | None = None
    tenant_id: str
    app_name: str
    user_id: str
    domain_id: str | None = None
    title: str
    instruction: str
    assigned_agent: str = "worker_subagent"
    depends_on: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.READY
    priority: int = Field(default=5, ge=1, le=10)
    attempt_count: int = Field(default=0, ge=0)
    max_attempts: int = Field(default=3, ge=1, le=20)
    next_run_epoch: float = Field(default_factory=_utc_epoch)
    lease_owner: str | None = None
    lease_expires_epoch: float | None = None
    checkpoint: dict[str, Any] = Field(default_factory=dict)
    output_payload: dict[str, Any] = Field(default_factory=dict)
    verification_report: VerificationVerdict | None = None
    last_error: str | None = None
    failure_category: FailureCategory | None = None
    dead_letter_reason: str | None = None
    hitl_ticket_id: str | None = None
    revision: int = 1
    created_at_epoch: float = Field(default_factory=_utc_epoch)
    updated_at_epoch: float = Field(default_factory=_utc_epoch)


class ProgressLedgerEntry(BaseModel):
    """
    Append-only shift handover note bridging isolated context windows
    (Anthropic multi-session harness pattern).
    """

    entry_id: str = Field(default_factory=lambda: _new_id("shift"))
    tenant_id: str
    app_name: str
    user_id: str
    goal_id: str | None = None
    task_id: str | None = None
    session_id: str
    shift_agent: str
    completed_summary: str
    artifacts_touched: list[str] = Field(default_factory=list)
    verification_summary: str = ""
    next_shift_instructions: str = ""
    blockers: list[str] = Field(default_factory=list)
    created_at_epoch: float = Field(default_factory=_utc_epoch)


class ScheduleRecord(BaseModel):
    schedule_id: str = Field(default_factory=lambda: _new_id("sched"))
    tenant_id: str
    app_name: str
    user_id: str
    domain_id: str | None = None
    name: str
    trigger_kind: TriggerKind
    cron_expr: str | None = None
    interval_seconds: float | None = Field(default=None, gt=0.0)
    run_at_epoch: float | None = None
    condition_key: str | None = None
    goal_id: str | None = None
    playbook_id: str | None = None
    prompt_payload: str = "__heartbeat__"
    quiet_if_noop: bool = True
    misfire_grace_seconds: float = Field(default=120.0, ge=1.0)
    created_by_kind: str = "human"
    auto_managed: bool = False
    locked_by_human: bool = False
    auto_retire_on_goal_complete: bool = False
    adaptive_backoff_enabled: bool = False
    base_interval_seconds: float | None = Field(default=None, gt=0.0)
    max_interval_seconds: float | None = Field(default=None, gt=0.0)
    consecutive_quiet_fires: int = Field(default=0, ge=0)
    enabled: bool = True
    next_fire_epoch: float = Field(default_factory=_utc_epoch)
    last_fired_epoch: float | None = None
    last_outcome_summary: str | None = None
    fire_count: int = Field(default=0, ge=0)
    revision: int = Field(default=1, ge=0)
    created_at_epoch: float = Field(default_factory=_utc_epoch)


class HitlTicketRecord(BaseModel):
    ticket_id: str = Field(default_factory=lambda: _new_id("hitl"))
    tenant_id: str
    app_name: str
    user_id: str
    domain_id: str | None = None
    session_id: str
    invocation_id: str | None = None
    function_call_id: str
    tool_name: str
    action_summary: str
    risk_level: str = "high"
    requested_payload: dict[str, Any] = Field(default_factory=dict)
    goal_id: str | None = None
    task_id: str | None = None
    status: ApprovalStatus = ApprovalStatus.PENDING
    sla_expires_epoch: float = Field(default_factory=lambda: _utc_epoch() + 86400.0)
    decided_by: str | None = None
    decision_note: str | None = None
    decided_at_epoch: float | None = None
    revision: int = 1
    created_at_epoch: float = Field(default_factory=_utc_epoch)


class RegisteredA2aAgentRecord(BaseModel):
    agent_name: str
    tenant_id: str
    app_name: str
    domain_id: str | None = None
    description: str
    agent_card_url: str
    rpc_url: str | None = None
    skills: list[str] = Field(default_factory=list)
    auth_header_env: str | None = None
    allow_internal_http: bool = False
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    max_hop_budget: int = Field(default=4, ge=1, le=16)
    enabled: bool = True
    healthy: bool = True
    last_probe_epoch: float | None = None
    last_error: str | None = None
    created_at_epoch: float = Field(default_factory=_utc_epoch)
    updated_at_epoch: float = Field(default_factory=_utc_epoch)


class RegisteredMcpServerRecord(BaseModel):
    server_name: str
    tenant_id: str
    app_name: str
    domain_id: str | None = None
    description: str
    transport: McpTransportKind
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env_keys: list[str] = Field(default_factory=list)
    endpoint_url: str | None = None
    allowed_tools: list[str] | None = None
    required_role: HarnessRole = HarnessRole.AGENT_CALLER
    timeout_seconds: float = Field(default=15.0, gt=0.0)
    enabled: bool = True
    healthy: bool = True
    last_probe_epoch: float | None = None
    last_error: str | None = None
    created_at_epoch: float = Field(default_factory=_utc_epoch)
    updated_at_epoch: float = Field(default_factory=_utc_epoch)


class ChannelSubscriptionRecord(BaseModel):
    channel_id: str = Field(default_factory=lambda: _new_id("chan"))
    tenant_id: str
    app_name: str
    user_id: str
    surface: str = "slack"
    external_channel_ref: str
    watch_mode: ChannelWatchMode = ChannelWatchMode.WATCH_ALL
    webhook_url: str | None = None
    signing_secret_env: str | None = None
    enabled: bool = True
    created_at_epoch: float = Field(default_factory=_utc_epoch)


class InboundChannelEventRecord(BaseModel):
    event_id: str
    channel_id: str
    tenant_id: str
    app_name: str
    sender_id: str
    thread_ref: str | None = None
    message_text: str
    is_direct_mention: bool = False
    suppressed_quiet: bool = False
    agent_reply: str | None = None
    received_at_epoch: float = Field(default_factory=_utc_epoch)


class OutboundDeliveryRecord(BaseModel):
    delivery_id: str = Field(default_factory=lambda: _new_id("out"))
    tenant_id: str
    app_name: str
    channel_id: str
    webhook_url: str
    thread_ref: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    status: DeliveryStatus = DeliveryStatus.PENDING
    attempt_count: int = Field(default=0, ge=0)
    max_attempts: int = Field(default=3, ge=1)
    next_attempt_epoch: float = Field(default_factory=_utc_epoch)
    last_error: str | None = None
    created_at_epoch: float = Field(default_factory=_utc_epoch)
    delivered_at_epoch: float | None = None


class SkillDescriptor(BaseModel):
    skill_name: str
    description: str
    relative_path: str
    tags: list[str] = Field(default_factory=list)
    body_markdown: str = ""
