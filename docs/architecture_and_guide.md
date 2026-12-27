# Architecture & Engineering Guide — `adk-persistent-agent-harness`

## 1. System Topology

```mermaid
flowchart TD
    subgraph External["External Surfaces & Upstream Orchestration Clients"]
        REST["Operator / RemotePersistentHarnessClient (REST + SSE + JWT)"]
        MCP_IN["IDE / Remote MCP Client (stdio or POST /mcp/ Streamable-HTTP)"]
        CHAN["Slack / GitHub / Webhook (Watch Mode + HMAC)"]
        PEER_IN["Upstream A2A Caller (JSON-RPC)"]
    end

    subgraph Harness["PersistentAgentHarness (Local, Remote, or Hybrid)"]
        AUTH["Auth, W3C TraceContext & Call-Path Middleware"]
        MCP_SRV["HarnessMcpOrchestratorServer (Central MCP Orchestrator)"]
        OPS["HarnessOperationsService (Single Shared RBAC & Tenant Guard)"]
        GATE["SandboxPermissionGate (Capabilities + TOCTOU SHA-256 HITL Grants)"]
        RUNNER["ADK Runner + App (ResumabilityConfig + EventsCompactionConfig)"]

        subgraph Plugins["ADK BasePlugins"]
            P_TEL["TelemetryAdkPlugin (OTel Spans + Prometheus)"]
            P_POL["ExecutionPolicyAdkPlugin (before_tool_callback Gate)"]
            P_MEM["CompositeMemoryAdkPlugin (3-Tier Recall & Trace Commit)"]
            P_HYG["ContextHygieneAdkPlugin (Tool-Result Clearing + Peer Scorecard Orientation)"]
        end

        subgraph Subagents["Built-In Persistent Subagent Suite"]
            SA_INIT["initializer_subagent"]
            SA_WORK["worker_subagent"]
            SA_VER["verifier_subagent (Independent Gate)"]
            SA_SCHED["scheduler_subagent"]
            SA_REC["recovery_subagent"]
            SA_HITL["hitl_comms_subagent (LongRunningFunctionTool)"]
        end

        subgraph Daemons["Always-On Background Supervisors"]
            D_SCHED["PersistentSchedulerDaemon (Cron / Interval / Condition / Quiet Heartbeat)"]
            D_REC["TaskRecoverySupervisor (Backoff / Zombie Lease Sweep / DLQ -> HITL)"]
            D_OUT["ExternalChannelGateway Outbound Outbox Worker"]
        end
    end

    subgraph Federation["Dynamic Federation & Jailed Sandboxes"]
        SBX["LocalJailedSandboxDriver / DockerContainerSandboxDriver (--network=none --cap-drop=ALL)"]
        MCP["GovernedMcpToolset (Stdio / SSE / StreamableHTTP + Allowlist + CircuitBreaker)"]
        A2A_OUT["DynamicA2aRegistryManager (TransferableRemoteA2aAgent + Cycle Guard)"]
    end

    subgraph Persistence["Durable Storage & Composite Memory"]
        SQL["DurableSqliteControlStore (WAL + CAS Revisions + limit+1 Pagination)"]
        A2A_DB["DurableA2aTaskStore (Protobuf TaskStore)"]
        ACM["agentic-composite-memory (Working Blocks + Playbooks + Bi-Temporal Graph + Episodic + Auto-Dream)"]
    end

    REST --> AUTH --> OPS
    MCP_IN --> AUTH --> MCP_SRV --> OPS
    MCP_SRV --> GATE --> SBX
    CHAN --> AUTH --> D_OUT
    PEER_IN --> A2A_DB --> RUNNER
    OPS --> SQL
    OPS --> ACM
    RUNNER --> Plugins
    P_POL --> GATE
    RUNNER --> Subagents
    RUNNER --> SBX
    RUNNER --> MCP
    RUNNER --> A2A_OUT
    D_SCHED --> SQL
    D_SCHED --> RUNNER
    D_REC --> SQL
```

---

## 2. Structural Invariants & Anti-Failure Guarantees

1. **Zero Permission Drift (`HarnessOperationsService`)**:
   - Every REST endpoint in `server.py` and every ADK tool function in `subagents.py` calls the exact same `HarnessOperationsService` methods.
   - `tenant_id`, `user_id`, and HITL `decided_by` are bound strictly from the cryptographically verified `HarnessPrincipal` in `ContextVar`—never trusted from request JSON fields.
2. **Early-Victory & Self-Grading Prevention (Anthropic Harness Design)**:
   - `update_goal_status(..., status=GoalStatus.COMPLETED)` scans all tasks under the goal and raises `ValueError` if any task is not `COMPLETED` or lacks a passing `VerificationVerdict`.
   - `verify_task_completion` prohibits `evaluator_id == task.lease_owner` (`Self-grading prohibited`), forcing an independent evaluator (`verifier_subagent`) to verify every criterion in `task.acceptance_criteria`.
   - Failed verification attaches remediation feedback to `task.checkpoint["remediation_history"]` and routes through `TaskRecoverySupervisor` (`FailureCategory.VALIDATION_FAILED`).
3. **Explicit `limit + 1` Pagination (`PaginatedList[T]`)**:
   - Every list method in `ControlPlaneStorePort`, `HarnessOperationsService`, ADK tools, and FastAPI routes queries `limit + 1` rows and propagates `truncated: bool` so callers never silently lose tail records.
4. **Multi-Replica Lease & Schedule CAS Safety**:
   - `claim_next_ready_task` executes inside an immediate write transaction (`BEGIN IMMEDIATE`) checking DAG upstream `COMPLETED` status, stamping `lease_owner` + `lease_expires_epoch`, and incrementing `revision`.
   - `claim_due_schedule` uses optimistic CAS (`WHERE schedule_id = ? AND revision = ? AND enabled = 1`) so horizontal replicas never double-fire a cron or heartbeat tick.
5. **Attention-Budget Context Hygiene**:
   - `ContextHygieneAdkPlugin` rewrites bulky historical `function_response` blocks older than `preserve_recent_tool_results` into compact metadata summaries on the in-flight `LlmRequest` while leaving raw events in `CompositeAdkSessionService` intact for audit and Auto-Dreaming consolidation.
6. **A2A HITL Resumption & Loop Protection**:
   - `TransferableRemoteA2aAgent` exposes `disallow_transfer_to_parent = False` and `disallow_transfer_to_peers = False` so ADK's `Runner` routes `FunctionResponse` approvals back to parked remote A2A tasks.
   - Outbound A2A requests propagate `X-Harness-Call-Path` and W3C `traceparent` headers and fail closed with `CycleDetectedError` on re-entrant loops or hop-budget exhaustion.
7. **Jailed Sandbox Execution & TOCTOU-Proof Capability Permission Layer**:
   - `LocalJailedSandboxDriver` enforces canonical `Path.resolve()` root jailing, blocks ancestor symlink escapes and protected secrets (`.env`, `.git/config`, `.ssh`), runs commands strictly with `shell=False` against `allowed_binaries`, scrubs server/API secrets from child environments, kills hung processes on timeout, and tracks `limit + 1` byte truncation (`stdout_truncated`, `stderr_truncated`).
   - `DockerContainerSandboxDriver` runs untrusted remote workloads under `--network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges --pids-limit --memory` and fails loudly if Docker is absent rather than degrading to host execution.
   - `SandboxPermissionGate` + `ExecutionPolicyAdkPlugin` evaluate every ADK and Central MCP tool call (`ALLOW` | `REQUIRE_HITL` | `DENY`) and bind human approvals to `canonical_action_sha256(tool_name, tool_args)` single-use grants so post-approval TOCTOU argument tampering fails closed.
8. **Bidirectional Central MCP Orchestration (`LOCAL`, `REMOTE`, `HYBRID`)**:
   - `HarnessMcpOrchestratorServer` exposes the harness itself over `stdio` (`adk-harness mcp-stdio`) and FastAPI Streamable-HTTP (`POST /mcp/`), allowing upstream IDEs or remote agents to create goals/tasks, federate calls into downstream registered MCP servers (`harness_invoke_federated_mcp_tool`), inspect empirical peer reliability (`AdaptivePeerScorecard`), and verify tasks via real jailed test commands (`harness_verify_task_with_command`).

---

## 3. REST Control-Plane Surface

| Endpoint | Method | Role Required | Purpose |
| :--- | :--- | :--- | :--- |
| `/healthz`, `/readyz` | `GET` | Public | Liveness and readiness probes |
| `/metrics` | `GET` | Public / Scraper | Prometheus `0.0.4` counters, gauges, and latency histograms |
| `/v1/telemetry/snapshot` | `GET` | `tenant_operator` | JSON metrics + tenant-scoped audit trail + OTel span count |
| `/v1/agent/run`, `/v1/agent/run_sse` | `POST` | `agent_caller` | Execute or SSE-stream a persistent orchestrator turn |
| `/v1/goals`, `/v1/goals/{id}/status` | `GET/POST/PATCH` | `agent_caller` | Create, inspect, and transition long-horizon goals |
| `/v1/tasks`, `/v1/tasks/{id}/verify`, `/v1/tasks/{id}/retry` | `GET/POST` | `agent_caller` / `tenant_operator` | Manage DAG tasks, independent verification, and DLQ retries |
| `/v1/ledger` | `GET/POST` | `agent_caller` | Append and query shift handover progress ledger entries |
| `/v1/schedules`, `/v1/schedules/tick` | `GET/POST` | `tenant_operator` | Manage cron/interval/condition/heartbeat triggers |
| `/v1/hitl/tickets`, `/v1/hitl/tickets/{id}/decide` | `GET/POST` | `human_approver` | Inspect pending approvals, record decision, and resume paused ADK session |
| `/v1/registries/a2a`, `/v1/registries/a2a/{name}/probe` | `GET/POST/DELETE` | `tenant_operator` | Dynamically register, health-probe, and remove remote A2A agents |
| `/v1/registries/mcp`, `/v1/registries/mcp/{name}/probe` | `GET/POST/DELETE` | `tenant_operator` | Dynamically register, probe, and remove external MCP servers |
| `/v1/channels`, `/v1/channels/{tenant}/{id}/webhook` | `GET/POST` | `tenant_operator` / HMAC | Configure Watch-Mode channels and ingest signed external events |
| `/v1/memory/dream`, `/v1/memory/playbooks` | `POST` | `tenant_operator` | Trigger 7-stage Auto-Dreaming consolidation and register playbooks |
| `/v1/skills`, `/v1/skills/{name}` | `GET` | `agent_caller` | Inspect and load modular `SKILL.md` operational instructions |
| `/mcp/` | `POST` | Bearer JWT | Streamable-HTTP **Central MCP Orchestrator Server** (`tools/list`, `tools/call`) |
| `/a2a/.well-known/agent-card.json`, `/a2a` | `GET/POST` | A2A Peer | Native A2A discovery card and JSON-RPC endpoint backed by `DurableA2aTaskStore` |
