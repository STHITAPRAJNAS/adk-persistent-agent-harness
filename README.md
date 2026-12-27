# `adk-persistent-agent-harness`

Enterprise-grade **Persistent Agent & Multi-Agent Orchestration Harness** built natively on **Google Agent Development Kit (`google-adk` 2.x)** and **`agentic-composite-memory`**.

Designed by synthesizing the architectural primitives of **Persistent Agents** (*Goal-Oriented, Always-On, Improves Over Time, Multi-Surface Watch Mode*) with **Anthropic's Long-Running Agent Harness Engineering** (*Initializer -> Shift Worker -> Independent Executable Verifier separation, externalized Progress Ledgers, early-victory guards, tool-result clearing, jailed workspace sandboxes, and progressive `SKILL.md` loading*), while serving simultaneously as a **bidirectional Central MCP Orchestrator (`stdio` + `/mcp/` Streamable-HTTP)**, **dynamic A2A & MCP Federation Engine**, and **A2A Server**.

---

## Core Architectural Pillars

| Persistent Agent Pillar | Reference Principle | Concrete Implementation in `adk_persistent_harness` |
| :--- | :--- | :--- |
| **1. Goal-Oriented & Multi-Shift Execution** | LangSmith *Goals* + Anthropic *Effective Harnesses for Long-Running Agents* | Durable `GoalRecord` & DAG `TaskRecord` ledger (`DurableSqliteControlStore` WAL + CAS revisions), worker leases (`claim_next_ready_task`), append-only `ProgressLedgerEntry` shift handover notes, **early-victory guard** blocking premature goal completion, and **Independent Generator-Evaluator gate** (`verifier_subagent`) prohibiting self-grading. |
| **2. Always-On Schedules & Heartbeats** | LangSmith *Schedules & Heartbeats* | Pure-Python 5-field UTC `CronExpression` + fixed interval + one-shot + `CONDITION` + `AUTO_DREAM` + `HEARTBEAT` triggers in `PersistentSchedulerDaemon`. Uses atomic CAS schedule claiming (`claim_due_schedule`) across replicas and `[quiet]` suppression (`is_quiet_response`) to prevent notification fatigue when no milestone or blocker changed. |
| **3. Improves Over Time (Composite Memory & Dreaming)** | LangSmith *Memory & Dreaming* + `agentic-composite-memory` | Native `CompositeMemoryHarnessBridge` wiring `CompositeMemoryService` / `RemoteCompositeMemoryService`, `CompositeAdkSessionService` (rolling session compaction + CAS revisions), `CompositeMemoryAdkPlugin` (3-tier recall + tool trajectory capture), Goal/Shift Core Working Memory pinning, Tier-3 Procedural Playbooks, and 7-stage **Auto-Dreaming** consolidation. |
| **4. Context Engineering & Attention Hygiene** | Anthropic *Context Engineering & Harness Design* | `ContextHygieneAdkPlugin` (`BasePlugin`) clears bulky historical `function_response` payloads older than $N$ turns into compact placeholders on in-flight `LlmRequest`s (without mutating durable session logs), injects concise active goal & shift handover orientation, and loads modular `SKILL.md` packs on demand via `ProgressiveSkillRegistry`. |
| **5. Bidirectional MCP Central Orchestration & A2A Mesh** | MCP 2.x `MCPServer` + Google ADK 2.x `RemoteA2aAgent`, `to_a2a`, `McpToolset` | **Inbound Central MCP Orchestrator (`HarnessMcpOrchestratorServer`)** exposed over both local `stdio` (`adk-harness mcp-stdio`) and remote Streamable-HTTP (`POST /mcp/`), plus **Outbound Federation**: `DynamicA2aRegistryManager` (`TransferableRemoteA2aAgent`, call-path cycle/hop-budget guard, `DurableA2aTaskStore`) & `GovernedMcpToolset` (`stdio`/`sse`/`streamable_http` with `<server>__` prefixing, allowlists, RBAC, circuit breakers, and `AdaptivePeerScorecard` empirical reliability/latency ranking). |
| **6. Safe Jailed Sandbox & TOCTOU-Proof Permission Layer** | Anthropic *Session / Harness / Sandbox Decoupling* | `LocalJailedSandboxDriver` (`Path.resolve()` root jail, symlink escape blocking, protected `.env`/`.git/config` denial, `shell=False` binary allowlists, scrubbed secret env, process timeout kill, `limit + 1` byte truncation) + `DockerContainerSandboxDriver` (`--network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges`) + `SandboxPermissionGate` & `ExecutionPolicyAdkPlugin` enforcing capability rules (`ALLOW` / `REQUIRE_HITL` / `DENY`) with **TOCTOU-proof `canonical_action_sha256` single-use HITL grants** and **independent executable verification** (`verify_task_with_sandbox_command`). |
| **7. Human-in-the-Loop (HITL) & Auto-Recovery** | Google ADK `LongRunningFunctionTool` + `ResumabilityConfig` | Native ADK `LongRunningFunctionTool` (`request_human_approval`) persisting `HitlTicketRecord`s and resuming parked invocations via `decide_and_resume_hitl` (`FunctionResponse`). `TaskRecoverySupervisor` + `FailureClassifier` automate exponential backoff retries, zombie lease reclamation, Dead-Letter Queue (DLQ) quarantine, and automatic HITL escalation. |
| **8. Multi-Surface Watch Mode & Zero-Drift Governance** | LangSmith *Channels, Watch Mode & Governed Behavior* | `ExternalChannelGateway` (HMAC-SHA256 webhook verification + replay defense, idempotent `event_id` deduplication, `mentions_only` vs `watch_all` with `[quiet]` suppression, durable outbound delivery outbox). Single shared `HarnessOperationsService` enforces JWT RBAC & tenant isolation identically across FastAPI routes, `/mcp/` tools, and ADK agent tools. |
| **9. Enterprise Telemetry & Remote Edge SDK** | OpenTelemetry + Prometheus + `RemotePersistentHarnessClient` | `HarnessTelemetry` + `TelemetryAdkPlugin` (`BasePlugin`) capturing OpenTelemetry spans, optional OTLP HTTP export (`HARNESS_OTLP_HTTP_ENDPOINT`), structured CloudWatch/FluentBit JSON logs (`JsonTraceLogFormatter` with `trace_id`/`span_id`), Prometheus `0.0.4` `/metrics`, and tenant-scoped audit logs, paired with `RemotePersistentHarnessClient` driving remote harnesses over REST, SSE, and `/mcp/` JSON-RPC. |
| **10. Domain Capability Groups & Local-to-Cloud (EKS/ECS) Parity** | Domain-Bounded Federation + 12-Factor Container Maturity | First-class `DomainGroupRecord` & GitOps `DomainBundleManifest` (`domains/fintech_secops_domain.json`, `apply_domain_bundle`) grouping A2A agents, MCP servers, `SKILL.md` skills, and ontology packs with hard runtime `DomainBoundaryViolationError` enforcement (plus unscoped Generic Mode with surgical `sandbox_edit_file` & `sandbox_grep_files` for Claude Code / Antigravity workflows). Runs locally on SQLite WAL or statelessly on multi-pod AWS EKS / ECS Fargate via `PersistentAgentHarness.create_postgres` / `from_env` (`DurablePostgresControlStore` + `DurablePostgresA2aTaskStore` with `FORCE ROW LEVEL SECURITY`, split `HARNESS_COMPONENT_ROLE=all\|api\|worker`, `/livez` + deep `/readyz` DB ping, and `SIGTERM` `begin_drain()` `503` load-balancer drain). |

---

## Built-In ADK Subagent Suite

`build_persistent_orchestrator_app` assembles a root `LlmAgent` inside an ADK `App(resumability_config=ResumabilityConfig(is_resumable=True), events_compaction_config=EventsCompactionConfig(...))` coordinating six specialized built-in subagents alongside dynamically registered remote A2A agents and MCP servers:

1. `initializer_subagent`: Decomposes high-level specs into a durable `GoalRecord` and DAG of `TaskRecord`s with explicit `acceptance_criteria`, loads `SKILL.md` playbooks, and writes the initial shift handover entry.
2. `worker_subagent`: Claims leased `READY` / `RETRY_SCHEDULED` tasks, executes work via Composite Memory and `GovernedMcpToolset`, checkpoints state, submits output for verification, and writes shift handover notes.
3. `verifier_subagent`: Independent Generator-Evaluator quality gate checking `AWAITING_VERIFICATION` outputs against every `acceptance_criteria` entry and rejecting premature completion with concrete remediation feedback.
4. `scheduler_subagent`: Configures cron, interval, one-shot, condition, Auto-Dream, and quiet-aware Heartbeat schedules.
5. `recovery_subagent`: Inspects failed/stalled tasks, runs zombie lease sweeps, and re-queues remediated `DEAD_LETTER` tasks.
6. `hitl_comms_subagent`: Opens resumable `LongRunningFunctionTool` human approval gates and configures Watch-Mode external channels.

---

## Quick Start

### 1. Installation

```bash
pip install -e ".[dev]"
```

### 2. Programmatic Usage

```python
import asyncio
from adk_persistent_harness import (
    HarnessPrincipal,
    HarnessRole,
    HarnessSecurityConfig,
    PersistentAgentHarness,
    principal_context,
)


async def main() -> None:
    sec = HarnessSecurityConfig(
        require_auth=True,
        jwt_secret="replace-with-32-char-enterprise-jwt-secret",
    )
    harness = PersistentAgentHarness.create_sqlite(
        db_dir=".harness_data",
        app_name="platform_orchestrator",
        model="gemini-2.5-flash",
        security_config=sec,
        skill_roots=["skills"],
    )
    await harness.start()
    try:
        operator = HarnessPrincipal(
            subject="sre-lead@acme.io",
            tenant_id="acme_prod",
            roles=frozenset({
                HarnessRole.TENANT_OPERATOR,
                HarnessRole.AGENT_CALLER,
                HarnessRole.HUMAN_APPROVER,
            }),
        )
        with principal_context(operator):
            result = await harness.run_turn(
                user_message="Initialize a release governance goal for payments-api v4.1.0",
                session_id="shift_001",
            )
            print(result.status, result.final_text)
    finally:
        await harness.stop()


if __name__ == "__main__":
    asyncio.run(main())
```

### 3. CLI & FastAPI Control Plane + A2A Server

```bash
export HARNESS_JWT_SECRET="replace-with-32-char-enterprise-jwt-secret"

# Environment & dependency health check
adk-harness doctor --skills-dir skills

# Mint a tenant-scoped bearer token
adk-harness mint-token --subject sre-lead@acme.io --tenant-id acme_prod

# Start FastAPI control plane + Central MCP (/mcp/) + Prometheus /metrics + A2A (/a2a)
# Supports both cloud models (gemini-2.5-flash) and local GPU Ollama (ollama/qwen3:8b, ollama/qwen2.5-coder:7b)
adk-harness serve --host 127.0.0.1 --port 8000 --model ollama/qwen3:8b --data-dir .harness_data --skills-dir skills --workspace-root . --strict-policy

# Or attach as a local IDE Central MCP Orchestrator over stdio (Antigravity / Claude Code / Cursor)
export HARNESS_STDIO_JWT="$(adk-harness mint-token --subject dev@acme.io --tenant-id acme_local)"
adk-harness mcp-stdio --data-dir .harness_data --skills-dir skills --workspace-root . --strict-policy

# Generate portable MCP configuration for Claude Code (.mcp.json) or Antigravity (local stdio or remote EKS/ECS /mcp/)
adk-harness mcp-config --target claude-code --mode stdio
adk-harness mcp-config --target antigravity --mode http --remote-url https://harness.acme.internal/mcp/

# Apply a declarative GitOps Domain Capability Bundle (A2A agents + MCP servers + skills + schedules)
adk-harness apply-bundle domains/fintech_secops_domain.json --allow-unauthenticated-dev

# Run a generic or domain-bounded task directly from the CLI
adk-harness exec "Audit FX settlement drift within domain boundary" --domain fintech_secops --allow-unauthenticated-dev

# Start a stateless cloud container replica (AWS EKS / ECS Fargate) backed 100% by PostgreSQL RLS
adk-harness serve --host 0.0.0.0 --port 8000 --backend postgres --component-role api --domain-bundle domains/fintech_secops_domain.json --strict-policy --json-logs

# Execute the full 7-Phase Multi-MCP / Multi-A2A FinTech CVE Hotfix E2E Proving Ground locally
adk-harness run-lab --ephemeral --skills-dir skills
# Or run the proving ground against a live local GPU Ollama model:
adk-harness run-lab --ephemeral --live-model ollama/qwen3:8b --skills-dir skills
```

### 4. Local Docker Compose & Cloud Container Deployments (AWS EKS / AWS ECS)

- **Hardened Multi-Stage Container**: [`Dockerfile`](Dockerfile) (non-root `10001:10001`, read-only rootfs compatible, `/livez` healthcheck) & [`.dockerignore`](.dockerignore)
- **Local Cloud-Parity Postgres + Split API/Worker Stack**: [`deploy/docker-compose.yml`](deploy/docker-compose.yml) (`docker compose -f deploy/docker-compose.yml up --build`)
- **AWS EKS Production Manifests**: [`deploy/eks/k8s-manifests.yaml`](deploy/eks/k8s-manifests.yaml) (IRSA `ServiceAccount`, stateless `api` Deployment + HPA + PDB, dedicated `worker` Deployment, `/livez` + `/readyz` probes, `preStop` ALB drain, `readOnlyRootFilesystem: true`, `capabilities.drop: ["ALL"]`)
- **AWS ECS Fargate Task Definition**: [`deploy/ecs/task-definition.json`](deploy/ecs/task-definition.json) (`awsvpc`, `readonlyRootFilesystem: true`, Secrets Manager `HARNESS_POSTGRES_DSN` & `HARNESS_JWT_SECRET` injection, CloudWatch JSON `awslogs`)
- **Declarative Domain Bundle**: [`domains/fintech_secops_domain.json`](domains/fintech_secops_domain.json)

---

## Realistic Local Enterprise Proving Ground (`adk-harness run-lab`)

`adk_persistent_harness.scenarios.fintech_secops_lab` sets up a complete local FinTech microservice, 3 standalone `stdio` MCP servers, and 2 registered remote A2A specialist agents to exercise every harness capability end-to-end:

1. **Seeded Target Workspace & Read-Only Production Telemetry DB**:
   - Seeds `payment_risk/ledger.py` with realistic IEEE-754 float drift, missing cross-border `EUR->USD` fee schedule, `CVE-2026-4412` non-constant-time `==` HMAC & nonce-replay bugs, and an off-by-one `>` 3,600s fraud velocity check, alongside `.env` secrets and `telemetry.sqlite3`.
2. **3 Live `stdio` MCP Servers + 2 Remote A2A Specialist Agents**:
   - `web_intel_mcp` (Okapi BM25 search, SSRF guard, CVE/FinReg advisories + untrusted prompt-injection forum page)
   - `telemetry_db_mcp` (read-only SQLite settlement drift & replay alert queries with `limit + 1` truncation; `danger_drop_settlement_ledger` filtered out by `allowed_tools`)
   - `repo_index_mcp` (Python `ast` symbol indexer & static AST detector for `float()` on monetary scopes and `==` on HMAC signatures)
   - `threat_research_a2a` & `compliance_auditor_a2a` (independent ADK A2A services backed by `DurableA2aTaskStore`)
3. **7-Phase Multi-Shift Execution & 7-Vector Red-Team Safety Battery**:
   - Exercises Watch-Mode `[quiet]` chatter suppression, condition-triggered anomaly scheduling, multi-source web/AST research, 3-Tier Composite Memory + 7-stage Auto-Dreaming, 7 adversarial safety blocks (SSRF metadata, `.env` read, `../` escape, `curl` egress, restricted MCP tool, A2A cycle loop, post-approval TOCTOU code tampering), Draft v1 code generation rejected by a real jailed `pytest` run, autonomous Shift-4 self-repair from durable checkpoint `remediation_history`, DAG dependent task promotion, remote A2A PCI/SOX attestation, and quiet post-completion heartbeats.

---

## Testing & Verification

```bash
ruff check src tests
pytest -v
```

See [`docs/architecture_and_guide.md`](docs/architecture_and_guide.md) for the complete architectural blueprint, sequence flows, and API reference.
