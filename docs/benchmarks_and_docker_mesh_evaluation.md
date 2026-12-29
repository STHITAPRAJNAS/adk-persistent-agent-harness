# Live 8-Container Docker Multi-Agent Mesh & Public Benchmark Evaluation (`v0.5.0`)

All runs in this evaluation execute against the identical frozen `src/adk_persistent_harness` tree:

- **Package Version**: `0.5.0`
- **Frozen `src/` SHA-256**: `1bddb9d6f1ff118490e302aabb3a937580ede7ad84997c015898eff84b459d45` (`31` Python source files, CRLF-normalized)
- **Local GPU Inference Runtime**: Ollama (`ollama/qwen3:8b` for orchestration, policy synthesis, and SQL reasoning; `ollama/qwen2.5-coder:7b` for code generation and AST compliance auditing; `T = 0.0` for all public benchmarks)
- **Machine-Readable Artifacts**:
  - [`benchmarks/results/docker_live_multi_agent_mesh_report.json`](../benchmarks/results/docker_live_multi_agent_mesh_report.json)
  - [`benchmarks/results/public_benchmarks_report.json`](../benchmarks/results/public_benchmarks_report.json)
  - [`benchmarks/results/humaneval_paired.jsonl`](../benchmarks/results/humaneval_paired.jsonl)
  - [`benchmarks/results/bird_minidev_paired.jsonl`](../benchmarks/results/bird_minidev_paired.jsonl)

---

## 1. Live 8-Container Docker Multi-Agent (A2A) + 3-MCP-KB + PostgreSQL `FORCE RLS` Mesh

### Container Topology ([`deploy/docker-compose.live-mesh.yml`](../deploy/docker-compose.live-mesh.yml))

```mermaid
flowchart LR
    Client["Verifier / Edge Client<br/>JWT RBAC + /mcp/ JSON-RPC"] -->|"127.0.0.1:18000"| Orch["harness-orchestrator<br/>PersistentAgentHarness (qwen3:8b)<br/>UID 10001, read_only, cap_drop=ALL"]

    Orch -->|"asyncpg FORCE RLS<br/>NOBYPASSRLS"| PG["harness-pg16<br/>pgvector/pgvector:pg16"]

    Orch -->|"A2A JSON-RPC<br/>allow_internal_http"| A2APol["a2a-policy-researcher<br/>ADK A2A (qwen3:8b)"]
    Orch -->|"A2A JSON-RPC<br/>allow_internal_http"| A2AWare["a2a-warehouse-analyst<br/>ADK A2A (qwen3:8b)"]
    Orch -->|"A2A JSON-RPC<br/>allow_internal_http"| A2ACode["a2a-code-auditor<br/>ADK A2A (qwen2.5-coder:7b)"]

    Orch -->|"Streamable-HTTP /mcp"| MCPPol["mcp-policy-kb<br/>12-Doc Policy & Runbook BM25 KB"]
    Orch -->|"Streamable-HTTP /mcp"| MCPWare["mcp-warehouse-kb<br/>Incident KB + Read-Only SQLite"]
    Orch -->|"Streamable-HTTP /mcp"| MCPCode["mcp-code-audit-kb<br/>Patterns KB + Python AST Scanner"]

    A2APol -->|"Streamable-HTTP /mcp"| MCPPol
    A2AWare -->|"Streamable-HTTP /mcp"| MCPWare
    A2ACode -->|"Streamable-HTTP /mcp"| MCPCode
    A2APol --> PG
    A2AWare --> PG
    A2ACode --> PG
```

Every application container runs with `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, non-root `USER 10001:10001`, `noexec,nosuid` `tmpfs` scratch mounts, and connects to PostgreSQL 16 strictly as `harness_rls_app` (`NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE`).

### End-to-End Scenario Results (`6 / 6` Passed in `66.28s`)

| Scenario | Capabilities Exercised | Verdict | Duration | Key Verified Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **1. PostgreSQL 16 `FORCE RLS` Multi-Tenant Isolation** | `DurablePostgresControlStore` + `DurablePostgresA2aTaskStore` under `NOBYPASSRLS` | **PASS** | `0.10s` | Cross-tenant read returned `None` (`cross_tenant_leak: false`); same-tenant read & durable protobuf A2A task persistence succeeded. |
| **2. Domain Bundle Discovery & Cross-Domain Escape Block** | `POST /v1/domains/bundles` (`fintech_treasury_mesh` vs `hr_isolated_domain`), 3 Docker A2A probes, 3 Docker HTTP MCP KB probes | **PASS** | `0.29s` | All 6 downstream containers probed `healthy: true` over Docker DNS; cross-domain `/mcp/` call from `hr_isolated_domain` failed closed with `DomainBoundaryViolationError`. |
| **3. Temporal Supersession & Policy KB Conflict Resolution** | `policy_kb_mcp` (`POL-FIN-2024-V1-DEPRECATED` vs `POL-FIN-2026-V2` + `SEC-WEBHOOK-2026-09`) on live `qwen3:8b` | **PASS** | `6.8s` | Rejected deprecated 2024 v1 rates (`20 bps`/`15 bps`/`4.0%`) and extracted active 2026 v2 `POL-FIN-2026-V2` (`35 bps` EUR, `28 bps` GBP, `8.5%` HIGH / `2.5%` STANDARD reserves). |
| **4. Operational SQLite Warehouse SQL Blast-Radius via A2A** | `a2a_warehouse_analyst` + `warehouse_kb_mcp` (`corridor_slo_metrics`, `fx_corridor_settlements`, `merchants`) | **PASS** | `5.4s` | Flagged breaching corridors `EUR->USD` (`2.6x`) and `JPY->USD` (`2.25x`) and top drift merchant `M-101`. |
| **5. Container Sandbox Code Patch + In-Container `pytest` + Remote A2A AST Sign-Off + Auto-Schedule Retirement** | `/workspace` code repair (`settlement_v2.py`), in-container `pytest`, `code_audit_kb_mcp`, `a2a_code_auditor` (`qwen2.5-coder:7b`), `worker_subagent` lease -> `harness_verify_task_with_command`, `auto_schedule=True` | **PASS** | `53.6s` | Confirmed buggy baseline failed `pytest`; auto-provisioned `300s` adaptive goal heartbeat; cross-tenant HTTP `GET /v1/goals/{id}` returned `404`; live Ollama repaired `Decimal(ROUND_HALF_EVEN)` + `hmac.compare_digest` + `180s` skew/replay in **1 attempt**; remote `a2a_code_auditor` attested `COMPLIANCE_APPROVED` (`0` AST findings); auto-provisioned heartbeat retired (`enabled: false`) upon `GoalStatus.COMPLETED`. |
| **6. Human-Locked Compliance Schedule Governance & OTel Telemetry** | `locked_by_human=True` (`CRON 30 7 * * 1-5`), `AGENT_CALLER` vs `TENANT_OPERATOR`, `/v1/telemetry/snapshot`, `AdaptivePeerScorecard` | **PASS** | `0.09s` | Autonomous `AGENT_CALLER` `DELETE` blocked with HTTP `403`; authorized human operator `DELETE` succeeded with HTTP `200`; `85+` OpenTelemetry spans and empirical peer reliability scores recorded. |

---

## 2. Paired Unmodified Public Benchmarks on Local Ollama (`T = 0.0`)

Following strict adversarial benchmark hygiene:
- **Zero dataset hints or benchmark literals** exist anywhere in `src/adk_persistent_harness/`.
- **Zero ground-truth leakage**: hidden `HumanEval` `test` assertions and hidden `BIRD` `SQL` queries are never read, shown, or executed during generation.
- **Strict failure scoring**: empty, non-compiling, SQL-error, or timed-out outputs score `0` even when ground truth is empty.
- **Symmetrical reporting**: all harness **losses** are reported alongside **wins** with Wilson 95% confidence intervals and exact two-sided McNemar $p$-values.

### Summary Table

| Public Benchmark | Local Ollama Model | Sample Size ($N$) | Baseline Arm Accuracy (95% Wilson CI) | Persistent Harness Accuracy (95% Wilson CI) | Paired $\Delta$ (pp) | Exact McNemar $p$ | Harness Wins | Harness Losses |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenAI `HumanEval`** (`HumanEval/0..39`) | `ollama/qwen2.5-coder:7b` | `40` | `36/40` = **90.00%** (`[76.95%, 96.04%]`) | `36/40` = **90.00%** (`[76.95%, 96.04%]`) | `0.00 pp` | `1.000000` | `0` | `0` |
| **`BIRD-SQL Mini-Dev`** vs. *Raw DDL-Only* (`8` DBs $\times$ `4`) | `ollama/qwen3:8b` | `32` | `5/32` = **15.62%** (`[6.86%, 31.75%]`) | `3/32` = **9.38%** (`[3.24%, 24.22%]`) | `-6.24 pp` | `0.625000` | `1` (`Q469`) | `3` (`Q240`, `Q242`, `Q333`) |
| **`BIRD-SQL Mini-Dev`** vs. *Equal-Info DDL + BM25 KB* (`8` DBs $\times$ `4`) | `ollama/qwen3:8b` | `32` | `4/32` = **12.50%** (`[4.97%, 28.07%]`) | `3/32` = **9.38%** (`[3.24%, 24.22%]`) | `-3.12 pp` | `1.000000` | `2` (`Q152`, `Q469`) | `3` (`Q197`, `Q242`, `Q333`) |

---

### Detailed Analysis — Wins, Losses & Architectural Takeaways

#### A. OpenAI `HumanEval` (`ollama/qwen2.5-coder:7b`, $N = 40$)
- **Outcome**: Both `raw_zero_shot` (`1.78s` mean latency) and `persistent_harness_sandbox_shift` (`3.13s` mean latency, `4` repair shifts triggered) solved the exact same **`36 / 40` (`90.00%`)** tasks (`0` discordant pairs, exact McNemar $p = 1.0$).
- **Why the 4 shared failures persisted under zero-leakage public-docstring verification**:
  1. `HumanEval/32` (`find_zero`): `qwen2.5-coder:7b` imported `scipy.optimize` (`ModuleNotFoundError` inside the stdlib-only sandbox across all 3 shifts rather than implementing pure-Python bisection).
  2. `HumanEval/38` (`decode_cyclic`): the prompt defines helper `encode_cyclic` without public `>>>` doctests; `qwen2.5-coder:7b` emitted only `decode_cyclic` referencing `encode_cyclic` (`NameError`).
  3. `HumanEval/26` (`remove_duplicates`): Shift 1 passed the single public docstring example (`[1, 2, 3, 2, 4] -> [1, 3, 4]`), so the zero-leakage public-docstring `pytest` verifier exited `0` without leaking OpenAI's hidden multi-duplicate assertions.
  4. `HumanEval/10` (`make_palindrome`): public-docstring `pytest` caught the failure and triggered 2 repair shifts via `verify_task_with_sandbox_command`, but the 7B model still mis-sliced palindrome suffixes.
- **Key Takeaway**: Under strict zero-leakage rules, an independent executable verifier is only as strong as the public test suite in the workspace. When paired with a comprehensive domain compliance `pytest` suite (as in Docker Mesh Scenario 5's `test_settlement_v2.py`), the exact same `verify_task_with_sandbox_command` loop catches and repairs multi-bug financial/cryptographic defects to `100%` pass in 1 shift.

#### B. `BIRD-SQL Mini-Dev` (`ollama/qwen3:8b`, $N = 32$ across all 8 official SQLite databases)
To avoid conflating domain-glossary access with harness orchestration, we ran **three arms** on the unmodified first 4 questions of all 8 databases (`california_schools`, `debit_card_specializing`, `financial`, `formula_1`, `student_club`, `superhero`, `thrombosis_prediction`, `toxicology`):
1. `raw_single_turn_ddl_only` (`5/32` = `15.62%`)
2. `raw_single_turn_ddl_plus_bm25_kb` (`4/32` = `12.50%`, receiving the exact same top-6 Okapi BM25 glossary hits from the unlabelled `bird_domain_kb_mcp` corpus in a single turn)
3. `persistent_harness_mcp_kb_and_probe` (`3/32` = `9.38%`, orchestrating `bird_domain_kb_mcp` + `bird_readonly_db_mcp` + independent SQL execution verifier)

- **Where the Harness Won (Executable SQL Validity & Schema Discovery)**:
  - **85.7% Reduction in Hard SQLite `sql_error` Crashes**:
    - `raw_single_turn_ddl_only` produced **`7 / 32` (`21.88%`) hard SQLite `sql_error` crashes** (hallucinated columns such as `s.EnrollmentK12`, `e.link_to_event`, `results2.time`, `r.year`, and unquoted identifier syntax errors).
    - `raw_single_turn_ddl_plus_bm25_kb` produced **`6 / 32` (`18.75%`) hard SQLite `sql_error` crashes**.
    - `persistent_harness_mcp_kb_and_probe` reduced SQLite `sql_error` crashes to **`1 / 32` (`3.12%`)** by probing live read-only tables and running the post-turn SQL execution verifier.
  - **Exact-Match Wins (`Q469_toxicology`, `Q152_debit_card_specializing`)**: On `Q469_toxicology`, both single-turn baselines scored `0` because they guessed bond/element codes without inspecting table rows, whereas the harness queried `domain_kb` + `probe_readonly_sql` (`2` tool calls) and achieved `exact_match = 1`.

- **Where and Why the Harness Lost on 8B Exact-Match (`BIRD EX` Set Equality) — Prominent Failure Analysis**:
  - **`Q333_superhero` (Projection Arity Drift after Probing)**: Both single-turn baselines emitted `SELECT DISTINCT superhero_name ...` (`1`-column tuple -> `exact_match = 1`). After probing `superhero` + `publisher` via `probe_readonly_sql`, `qwen3:8b` inside the harness emitted `SELECT superhero.superhero_name, publisher.publisher_name ...` (`2`-column tuple) and omitted the `Marvel Comics` `WHERE` clause from its final display block (`mismatch(pred=356, gold=200)` -> `0`).
  - **`Q242_formula_1` & `Q240_formula_1` & `Q197_financial` (Aggregation / Rounding Drift)**: On `Q242_formula_1`, single-turn arms used `MAX(ds.points)` (`exact_match = 1`), whereas `qwen3:8b` in the harness changed `MAX(ds.points)` to `SUM(ds.points)` after probing `driverStandings` (`0`). On `Q240_formula_1`, `qwen3:8b` omitted `ROUND(..., 2)` in its final answer (`0`).
  - **Unscoped 6-Subagent Tool-Loop Overhead on `8B` Models (`Q195_financial`, `Q468_toxicology`)**: When running the full general-purpose persistent orchestrator (with all 6 lifecycle subagents `initializer`, `worker`, `verifier`, `scheduler`, `recovery`, `hitl_comms` exposed simultaneously) on a single-question analytical query without a `DomainGroupRecord` boundary, `qwen3:8b` occasionally entered 30–60 step `probe_readonly_sql` exploration loops or transferred to `recovery_subagent`, exhausting its turn budget (`2 / 32` `empty_sql` timeouts, `21.66s` mean latency vs `6.47s` raw).
  - **Engineering Implication**: For `7B–8B` local models, **scoping capabilities via `DomainGroupRecord` (`strict_boundary=True`)** and pairing execution probing with **schema/column-arity acceptance criteria** (as in our 8-container Docker Mesh `fintech_treasury_mesh` where `6/6` passed) prevents subagent detours and projection drift while retaining the `85.7%` reduction in invalid SQL/tool executions.

---

## 3. Reproducing Both Suites Locally

```bash
# 1. Start and verify the 8-container Docker + PostgreSQL RLS + 3-MCP-KB + 3-A2A + Ollama stack
docker compose -f deploy/docker-compose.live-mesh.yml up -d --build
python benchmarks/run_docker_live_multi_agent_mesh.py
docker compose -f deploy/docker-compose.live-mesh.yml down -v

# 2. Run paired OpenAI HumanEval + 3-arm BIRD-SQL Mini-Dev on local GPU Ollama
python benchmarks/run_public_harness_benchmarks.py --suite all --humaneval-limit 40 --bird-per-db 4
```
