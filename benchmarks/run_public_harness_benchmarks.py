"""
Paired Unmodified Public Benchmark Runner for `adk-persistent-agent-harness` on Live Local Ollama.

Evaluates two orthogonal, unmodified public benchmarks under strict scientific controls:
  1. **OpenAI HumanEval** (`https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz`):
     - Compares `raw_zero_shot` vs. `persistent_harness_sandbox_shift` on identical `ollama/qwen2.5-coder:7b` (`T=0.0`).
     - STRICT ZERO-LEAKAGE GUARANTEE: The hidden reference `test` assertions (`check(candidate)`) are NEVER
       read, shown, or executed during agent generation. The harness verifier runs `pytest` inside
       `LocalJailedSandboxDriver` strictly against public doctest (`>>>`) examples extracted from the
       public `prompt` docstring plus import/syntax validation, repairing failures across up to 2 shifts.
     - Both arms are then scored once in an isolated subprocess (10s timeout) using OpenAI's unmodified
       official `test` + `check(entry_point)` suite (`failed / timeout / empty = 0`).

  2. **BIRD-SQL Mini-Dev** (unmodified `mini_dev_sqlite.jsonl` + 8 official multi-table SQLite databases):
     - Compares `raw_single_turn_ddl_only` vs. `persistent_harness_mcp_kb_and_probe` on identical `ollama/qwen3:8b` (`T=0.0`).
     - Domain business definitions from the 500-item corpus are served as an unlabelled Okapi BM25 document
       corpus through a real spawned `stdio` MCP Knowledge Base server (`bird_domain_kb_mcp` — stripped of
       `question_id`, `question`, and `SQL`) alongside a read-only SQLite MCP server (`bird_readonly_db_mcp`).
     - Scored strictly by official BIRD Execution Accuracy (`set(pred_rows) == set(gold_rows)` on `mode=ro`
       reference SQLite DB with 15s timeout; failed/empty/timeout queries score `0` even when gold is empty).

Reports frozen `src/` SHA-256 hash, Wilson 95% CIs, exact two-sided McNemar p-values, latency, and all
wins AND losses symmetrically.
"""

from __future__ import annotations

import argparse
import asyncio
import doctest
import gzip
import json
from pathlib import Path
import re
import shutil
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import time
from typing import Any

from google.adk.models.llm_request import LlmRequest
from google.genai import types
import httpx

from adk_persistent_harness import (
    ExecutionPermissionPolicy,
    HarnessPrincipal,
    HarnessRole,
    HarnessSecurityConfig,
    McpTransportKind,
    OllamaAdkLlm,
    PersistentAgentHarness,
    principal_context,
)

from stats import compute_frozen_src_sha256, summarize_paired_arms

HUMANEVAL_OFFICIAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
_PY_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S | re.I)
_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*\n(.*?)```", re.S | re.I)
_SELECT_FALLBACK_RE = re.compile(r"((?:WITH|SELECT)\b.*)", re.S | re.I)


async def _single_turn_ollama(model_name: str, system_prompt: str, user_prompt: str) -> str:
    llm = OllamaAdkLlm(model=model_name, default_temperature=0.0, num_predict=1536)
    req = LlmRequest(
        model=model_name,
        contents=[types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])],
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
        ),
    )
    chunks: list[str] = []
    async for resp in llm.generate_content_async(req):
        if resp.content and resp.content.parts:
            for p in resp.content.parts:
                if p.text and not getattr(p, "thought", False):
                    chunks.append(p.text)
    return "\n".join(chunks).strip()


# ======================================================================
# BENCHMARK 1: Official OpenAI HumanEval
# ======================================================================
def ensure_humaneval_cached(cache_dir: Path) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    jsonl_file = cache_dir / "HumanEval.jsonl"
    if not jsonl_file.exists():
        tls_ctx = ssl.create_default_context()
        with httpx.Client(follow_redirects=True, timeout=60.0, verify=tls_ctx) as client:
            resp = client.get(HUMANEVAL_OFFICIAL_URL)
            resp.raise_for_status()
            decompressed = gzip.decompress(resp.content).decode("utf-8")
            jsonl_file.write_text(decompressed, encoding="utf-8")
    return [
        json.loads(line)
        for line in jsonl_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def extract_python_solution(raw_reply: str, prompt_header: str, entry_point: str) -> str:
    if not raw_reply.strip():
        return ""
    fenced = _PY_FENCE_RE.findall(raw_reply)
    candidate = max(fenced, key=len).strip() if fenced else raw_reply.strip()
    if f"def {entry_point}" in candidate:
        # Ensure imports from prompt_header are preserved if model omitted them
        header_imports = "\n".join(
            ln
            for ln in prompt_header.splitlines()
            if ln.startswith(("from ", "import ")) and ln not in candidate
        )
        return (f"{header_imports}\n\n{candidate}\n" if header_imports else f"{candidate}\n")
    # Model returned indented body only -> append to prompt_header
    indented_lines = [
        (ln if ln.startswith((" ", "\t")) or not ln.strip() else f"    {ln}")
        for ln in candidate.splitlines()
    ]
    return prompt_header.rstrip() + "\n" + "\n".join(indented_lines) + "\n"


def build_public_docstring_pytest(prompt_header: str, entry_point: str) -> str:
    """
    Builds a self-test pytest file strictly from public doctest (`>>>`) and inline
    `entry_point(...) == ...` / `entry_point(...) -> ...` examples inside `prompt_header`
    (ZERO access to hidden ground-truth `test`).
    """
    examples = doctest.DocTestParser().get_examples(prompt_header)
    lines = [
        "import solution",
        f"from solution import {entry_point}",
        "",
        "def test_public_docstring_examples() -> None:",
        f"    assert callable({entry_point})",
    ]
    added = 0
    seen_pairs: set[tuple[str, str]] = set()
    for ex in examples:
        src = ex.source.strip()
        want = ex.want.strip()
        if not src or "\n" in src or not want or "\n" in want or "Traceback" in want:
            continue
        try:
            compile(src, "<doctest_src>", "eval")
            compile(want, "<doctest_want>", "eval")
        except SyntaxError:
            continue
        seen_pairs.add((src, want))
        lines.append(f"    assert ({src}) == ({want})")
        added += 1

    inline_pat = re.compile(
        rf"^\s*(?:For example[:,]?\s*)?({re.escape(entry_point)}\s*\(.+?\))\s*(?:==|->|=>)\s*(.+?)\s*$"
    )
    for raw_ln in prompt_header.splitlines():
        m = inline_pat.match(raw_ln)
        if not m:
            continue
        src = m.group(1).strip()
        want = m.group(2).strip().rstrip(".,;")
        if (src, want) in seen_pairs:
            continue
        try:
            compile(src, "<inline_src>", "eval")
            compile(want, "<inline_want>", "eval")
        except SyntaxError:
            continue
        seen_pairs.add((src, want))
        lines.append(f"    assert ({src}) == ({want})")
        added += 1

    if added == 0:
        lines.append("    pass")
    return "\n".join(lines) + "\n"


def evaluate_official_humaneval_subprocess(
    candidate_code: str, official_test_code: str, entry_point: str, timeout_s: float = 10.0
) -> tuple[int, str]:
    if not candidate_code.strip():
        return 0, "empty_output"
    harness_script = (
        f"{candidate_code}\n\n"
        f"{official_test_code}\n\n"
        f"if __name__ == '__main__':\n"
        f"    check({entry_point})\n"
    )
    with tempfile.TemporaryDirectory(prefix="heval_eval_") as tmp:
        script_path = Path(tmp) / "eval_official.py"
        script_path.write_text(harness_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                return 1, "passed"
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return 0, (err[-1][:240] if err else f"exit_{proc.returncode}")
        except subprocess.TimeoutExpired:
            return 0, "timeout"


async def run_humaneval_paired_benchmark(
    *,
    model_name: str,
    limit: int,
    cache_dir: Path,
    results_dir: Path,
    resume: bool = False,
) -> dict[str, Any]:
    problems = ensure_humaneval_cached(cache_dir)[:limit]
    sys_prompt = (
        "You are an expert Python software engineer. Complete the requested Python function "
        "cleanly inside a single ```python ... ``` block including all required imports and helper functions."
    )
    op_principal = HarnessPrincipal(
        subject="bench-operator",
        tenant_id="bench_tenant",
        roles=frozenset({HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER}),
    )

    item_ids: list[str] = []
    raw_scores: list[int] = []
    harness_scores: list[int] = []
    raw_latencies: list[float] = []
    harness_latencies: list[float] = []
    repaired_count = 0

    jsonl_out = results_dir / "humaneval_paired.jsonl"
    jsonl_out.parent.mkdir(parents=True, exist_ok=True)
    completed_by_id: dict[str, dict[str, Any]] = {}
    if resume and jsonl_out.exists():
        for ln in jsonl_out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                completed_by_id[str(obj["task_id"])] = obj
    elif jsonl_out.exists():
        jsonl_out.unlink()

    for idx, item in enumerate(problems, start=1):
        task_id_str = str(item["task_id"])
        if task_id_str in completed_by_id:
            prev = completed_by_id[task_id_str]
            item_ids.append(task_id_str)
            raw_scores.append(int(prev["raw_score"]))
            harness_scores.append(int(prev["harness_score"]))
            raw_latencies.append(float(prev["raw_latency_s"]))
            harness_latencies.append(float(prev["harness_latency_s"]))
            repaired_count += max(0, int(prev.get("harness_shifts", 1)) - 1)
            continue
        prompt_hdr = str(item["prompt"])
        entry_pt = str(item["entry_point"])
        official_test = str(item["test"])

        # Arm 1: Raw Single-Turn Baseline
        t0 = time.perf_counter()
        raw_reply = await _single_turn_ollama(
            model_name,
            sys_prompt,
            f"Complete the following Python function `{entry_pt}`:\n\n```python\n{prompt_hdr}\n```",
        )
        raw_code = extract_python_solution(raw_reply, prompt_hdr, entry_pt)
        raw_lat = round(time.perf_counter() - t0, 2)
        raw_score, raw_reason = evaluate_official_humaneval_subprocess(
            raw_code, official_test, entry_pt
        )

        # Arm 2: PersistentAgentHarness (Jailed Sandbox + Public-Docstring Independent Pytest Verifier + Shift Self-Repair)
        t1 = time.perf_counter()
        tmp_dir = Path(tempfile.mkdtemp(prefix="heval_harness_"))
        shifts_used = 1
        try:
            ws_dir = tmp_dir / "ws"
            db_dir = tmp_dir / "db"
            harness = PersistentAgentHarness.create_sqlite(
                db_dir=db_dir,
                app_name="humaneval_coding_harness",
                model=OllamaAdkLlm(model=model_name, default_temperature=0.0, num_predict=1536),
                security_config=HarnessSecurityConfig(require_auth=False, local_dev_tenant_id="bench_tenant"),
                workspace_root=ws_dir,
                permission_policy=ExecutionPermissionPolicy.autonomous_local_dev(),
                base_retry_delay_sec=0.0,
                skill_roots=[],
            )
            await harness.start(start_daemons=False)
            try:
                driver = harness.require_sandbox_driver()
                pub_pytest = build_public_docstring_pytest(prompt_hdr, entry_pt)
                await driver.write_file("test_public_docstring.py", pub_pytest, overwrite=True)

                with principal_context(op_principal):
                    goal = await harness.ops.create_goal(
                        app_name=harness.app_name,
                        title=f"Solve {task_id_str}",
                        objective=f"Implement {entry_pt}",
                        acceptance_criteria=["public_pytest_green"],
                    )
                    ptask = await harness.ops.create_task(
                        app_name=harness.app_name,
                        title=f"Implement {entry_pt}",
                        instruction=prompt_hdr,
                        goal_id=goal.goal_id,
                        acceptance_criteria=["public_pytest_green"],
                        max_attempts=3,
                    )

                    # Shift 1 independent generation inside Arm 2 wall-clock budget (T=0.0)
                    shift1_reply = await _single_turn_ollama(
                        model_name,
                        sys_prompt,
                        f"Complete the following Python function `{entry_pt}`:\n\n```python\n{prompt_hdr}\n```",
                    )
                    cand_code = extract_python_solution(shift1_reply, prompt_hdr, entry_pt)
                    for shift in range(1, 4):
                        shifts_used = shift
                        if shift > 1:
                            repaired_count += 1
                            t_rec = await harness.ops.get_task(ptask.task_id)
                            last_hint = (t_rec.checkpoint.get("remediation_history") or [{}])[-1].get("hint", "")
                            repair_reply = await _single_turn_ollama(
                                model_name,
                                sys_prompt,
                                (
                                    f"Your previous implementation of `{entry_pt}` failed the sandbox verification check.\n"
                                    f"Specification:\n```python\n{prompt_hdr}\n```\n\n"
                                    f"Previous implementation:\n```python\n{cand_code}\n```\n\n"
                                    f"Sandbox pytest failure traceback:\n{last_hint}\n\n"
                                    f"Carefully fix all edge cases, types, and off-by-one logic and return the complete "
                                    f"corrected Python module inside ```python ... ```."
                                ),
                            )
                            cand_code = extract_python_solution(repair_reply, prompt_hdr, entry_pt)

                        await driver.write_file("solution.py", cand_code or "# empty\n", overwrite=True)
                        claimed = await harness.ops.claim_next_task(
                            app_name=harness.app_name, worker_id="worker_subagent"
                        )
                        if claimed is None:
                            # Reset ready state if needed
                            break
                        await harness.ops.submit_task_output(
                            task_id=ptask.task_id,
                            worker_id="worker_subagent",
                            output_payload={"shift": shift},
                        )
                        ver = await harness.verify_task_with_sandbox_command(
                            task_id=ptask.task_id,
                            command_argv=[sys.executable, "-m", "pytest", "test_public_docstring.py", "-q"],
                            expected_exit_code=0,
                        )
                        if ver["passed"]:
                            break
            finally:
                await harness.stop()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        harness_lat = round(time.perf_counter() - t1, 2)
        harness_score, harness_reason = evaluate_official_humaneval_subprocess(
            cand_code, official_test, entry_pt
        )

        item_ids.append(task_id_str)
        raw_scores.append(raw_score)
        harness_scores.append(harness_score)
        raw_latencies.append(raw_lat)
        harness_latencies.append(harness_lat)

        row = {
            "task_id": task_id_str,
            "raw_score": raw_score,
            "raw_reason": raw_reason,
            "raw_latency_s": raw_lat,
            "harness_score": harness_score,
            "harness_reason": harness_reason,
            "harness_shifts": shifts_used,
            "harness_latency_s": harness_lat,
        }
        with jsonl_out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            f"[HumanEval {idx}/{len(problems)}] {task_id_str}: raw={raw_score} ({raw_reason}) | "
            f"harness={harness_score} ({harness_reason}, shifts={shifts_used})",
            flush=True,
        )

    paired = summarize_paired_arms(
        arm_a_name="raw_zero_shot",
        arm_b_name="persistent_harness_sandbox_shift",
        item_ids=item_ids,
        scores_a=raw_scores,
        scores_b=harness_scores,
    )
    paired["model"] = model_name
    paired["mean_raw_latency_s"] = round(sum(raw_latencies) / max(1, len(raw_latencies)), 2)
    paired["mean_harness_latency_s"] = round(sum(harness_latencies) / max(1, len(harness_latencies)), 2)
    paired["total_shift_repairs_triggered"] = repaired_count
    return paired


# ======================================================================
# BENCHMARK 2: Official BIRD-SQL Mini-Dev (Domain KB MCP + Read-Only DB MCP)
# ======================================================================
def extract_sql_query(text: str) -> str:
    if not text.strip():
        return ""
    fenced = _SQL_FENCE_RE.findall(text)
    for block in reversed(fenced):
        cleaned = block.strip().rstrip(";").strip()
        if cleaned.upper().startswith(("SELECT", "WITH")):
            return cleaned
    m = _SELECT_FALLBACK_RE.search(text)
    if m:
        raw = m.group(1).split("```")[0].strip().rstrip(";").strip()
        return raw
    return ""


def get_db_ddl_summary(db_file: Path) -> str:
    uri = f"file:{db_file.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return "\n\n".join(str(r[0]) for r in rows if r[0])
    finally:
        conn.close()


def evaluate_official_bird_ex(
    db_file: Path, pred_sql: str, gold_sql: str, timeout_s: float = 15.0
) -> tuple[int, str]:
    """
    Official BIRD Execution Accuracy (EX) reference evaluator (`set(pred_rows) == set(gold_rows)`).
    Per GEMINI.md Rule 3: failed, timed-out, or empty outputs score `0` even when ground truth is empty.
    """
    if not pred_sql.strip():
        return 0, "empty_sql"
    uri = f"file:{db_file.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON;")
    try:
        t_gold = time.perf_counter() + timeout_s
        conn.set_progress_handler(lambda: 1 if time.perf_counter() > t_gold else 0, 20000)
        gold_rows = set(conn.execute(gold_sql).fetchall())

        t_pred = time.perf_counter() + timeout_s
        conn.set_progress_handler(lambda: 1 if time.perf_counter() > t_pred else 0, 20000)
        pred_rows = set(conn.execute(pred_sql).fetchall())

        if pred_rows == gold_rows:
            return 1, "exact_match"
        return 0, f"mismatch(pred={len(pred_rows)},gold={len(gold_rows)})"
    except Exception as exc:
        return 0, f"sql_error:{str(exc)[:180]}"
    finally:
        conn.close()


def select_stratified_bird_items(
    jsonl_path: Path, db_root: Path, per_db: int
) -> list[dict[str, Any]]:
    """
    Selects the first `per_db` unmodified items per SQLite database in original corpus order
    (zero filtering on `evidence` or difficulty).
    """
    by_db: dict[str, list[dict[str, Any]]] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        db_id = str(item["db_id"])
        if (db_root / db_id / f"{db_id}.sqlite").exists():
            by_db.setdefault(db_id, []).append(item)

    selected: list[dict[str, Any]] = []
    for db_id in sorted(by_db):
        selected.extend(by_db[db_id][:per_db])
    return selected


def _probe_result_is_ok(probe_check: dict[str, Any]) -> tuple[bool, str]:
    txt = "\n".join(probe_check.get("text_blocks") or []).strip()
    if probe_check.get("is_error"):
        return False, txt or "mcp_tool_error"
    structured = probe_check.get("structured_content")
    if isinstance(structured, dict) and "ok" in structured:
        return bool(structured["ok"]), txt
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict) and "ok" in parsed:
            return bool(parsed["ok"]), txt
    except json.JSONDecodeError:
        pass
    return False, txt or "invalid_probe_payload"


async def run_bird_minidev_paired_benchmark(
    *,
    model_name: str,
    bird_jsonl: Path,
    bird_db_root: Path,
    per_db: int,
    results_dir: Path,
    resume: bool = False,
) -> dict[str, Any]:
    items = select_stratified_bird_items(bird_jsonl, bird_db_root, per_db=per_db)
    mcp_server_script = Path(__file__).resolve().parent / "bird_mcp_servers.py"
    op_principal = HarnessPrincipal(
        subject="bird-bench-operator",
        tenant_id="bench_bird",
        roles=frozenset({HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER}),
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="bird_harness_"))
    item_ids: list[str] = []
    raw_scores: list[int] = []
    equal_kb_scores: list[int] = []
    harness_scores: list[int] = []
    raw_latencies: list[float] = []
    equal_kb_latencies: list[float] = []
    harness_latencies: list[float] = []

    jsonl_out = results_dir / "bird_minidev_paired.jsonl"
    jsonl_out.parent.mkdir(parents=True, exist_ok=True)
    completed_bird: dict[str, dict[str, Any]] = {}
    if resume and jsonl_out.exists():
        for ln in jsonl_out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                completed_bird[str(obj["id"])] = obj
    elif jsonl_out.exists():
        jsonl_out.unlink()

    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_dir / "db",
        app_name="bird_kb_orchestrator",
        model=OllamaAdkLlm(model=model_name, default_temperature=0.0, num_predict=1536, num_ctx=12288),
        security_config=HarnessSecurityConfig(require_auth=False, local_dev_tenant_id="bench_bird"),
        skill_roots=[],
    )
    await harness.start(start_daemons=False)
    try:
        with principal_context(op_principal):
            await harness.ops.register_mcp_server(
                app_name=harness.app_name,
                server_name="domain_kb",
                description="Domain Business Glossary & Metric Formula Knowledge Base MCP",
                transport=McpTransportKind.STDIO,
                command=sys.executable,
                args=[str(mcp_server_script), "--mode", "kb", "--jsonl-path", str(bird_jsonl)],
                timeout_seconds=30.0,
            )
            await harness.ops.register_mcp_server(
                app_name=harness.app_name,
                server_name="warehouse_db",
                description="Read-Only SQLite Database Schema & SQL Probe MCP",
                transport=McpTransportKind.STDIO,
                command=sys.executable,
                args=[str(mcp_server_script), "--mode", "db", "--db-root", str(bird_db_root)],
                timeout_seconds=30.0,
            )

        ddl_cache: dict[str, str] = {}
        raw_sys = (
            "You are an expert SQLite data analyst. Given the database DDL and question, "
            "output a single valid SQLite SELECT query inside ```sql ... ```."
        )

        for idx, item in enumerate(items, start=1):
            qid = f"Q{item['question_id']}_{item['db_id']}"
            if qid in completed_bird:
                prev = completed_bird[qid]
                item_ids.append(qid)
                raw_scores.append(int(prev["raw_score"]))
                equal_kb_scores.append(int(prev["equal_kb_score"]))
                harness_scores.append(int(prev["harness_score"]))
                raw_latencies.append(float(prev["raw_latency_s"]))
                equal_kb_latencies.append(float(prev["equal_kb_latency_s"]))
                harness_latencies.append(float(prev["harness_latency_s"]))
                continue
            db_id = str(item["db_id"])
            question = str(item["question"])
            gold_sql = str(item["SQL"])
            db_file = bird_db_root / db_id / f"{db_id}.sqlite"
            if db_id not in ddl_cache:
                ddl_cache[db_id] = get_db_ddl_summary(db_file)
            ddl = ddl_cache[db_id]

            # Arm 1: Raw Single-Turn DDL-Only Baseline (No MCP KB, No DB Probe, No Harness Repair)
            t0 = time.perf_counter()
            raw_reply = await _single_turn_ollama(
                model_name,
                raw_sys,
                f"Database `{db_id}` Schema:\n```sql\n{ddl}\n```\n\nQuestion: {question}\n\nReturn ONLY ```sql ... ```.",
            )
            raw_sql = extract_sql_query(raw_reply)
            raw_lat = round(time.perf_counter() - t0, 2)
            raw_score, raw_reason = evaluate_official_bird_ex(db_file, raw_sql, gold_sql)

            # Arm 2 (Equal-Information Baseline): Single-Turn DDL + Same Unlabelled Okapi BM25 KB Top-6 Hits (No Harness Loop / No DB Probe)
            t_eq = time.perf_counter()
            with principal_context(op_principal):
                bm25_hits = await harness.mcp_toolset.invoke_federated_tool(
                    tenant_id="bench_bird",
                    server_name="domain_kb",
                    tool_name="search_domain_glossary_kb",
                    arguments={"query": question, "db_id": db_id, "limit": 6},
                )
            bm25_ctx = "\n".join(bm25_hits.get("text_blocks") or [])
            eq_reply = await _single_turn_ollama(
                model_name,
                raw_sys,
                (
                    f"Database `{db_id}` Schema:\n```sql\n{ddl}\n```\n\n"
                    f"Retrieved Domain Glossary Entries (BM25):\n{bm25_ctx}\n\n"
                    f"Question: {question}\n\nReturn ONLY ```sql ... ```."
                ),
            )
            eq_sql = extract_sql_query(eq_reply)
            eq_lat = round(time.perf_counter() - t_eq, 2)
            eq_score, eq_reason = evaluate_official_bird_ex(db_file, eq_sql, gold_sql)

            # Arm 3: PersistentAgentHarness (Domain Glossary KB MCP + Read-Only DB Probe MCP + Execution Verifier Repair)
            t1 = time.perf_counter()
            harness_sql = ""
            invoked_tools_list: list[str] = []
            try:
                with principal_context(op_principal):
                    agent_prompt = (
                        f"Solve this analytical question on database `{db_id}`:\n"
                        f"Question: {question}\n\n"
                        f"Database `{db_id}` DDL:\n```sql\n{ddl}\n```\n\n"
                        "Required Workflow:\n"
                        f"1. Call `domain_kb__search_domain_glossary_kb` with key terms from the question and `db_id='{db_id}'` "
                        "to retrieve exact domain metric formulas and code values.\n"
                        f"2. Call `warehouse_db__probe_readonly_sql` at most 3 times with `db_id='{db_id}'` to test your candidate SQLite query "
                        "against the live database and fix any SQL errors, NULL division, or wrong column values.\n"
                        "3. Output ONLY your final verified SQLite query inside ```sql ... ```."
                    )
                    turn_res = await asyncio.wait_for(
                        harness.run_turn(
                            user_message=agent_prompt,
                            session_id=f"bird_sess_{item['question_id']}",
                        ),
                        timeout=90.0,
                    )
                    invoked_tools_list = list(turn_res.invoked_tools)
                    harness_sql = extract_sql_query(turn_res.final_text)

                    # Independent Harness SQL Execution Verifier Gate: if agent didn't emit valid executable SQL, run 1 repair shift
                    probe_ok = False
                    probe_json_str = "empty_sql"
                    if harness_sql:
                        probe_check = await harness.mcp_toolset.invoke_federated_tool(
                            tenant_id="bench_bird",
                            server_name="warehouse_db",
                            tool_name="probe_readonly_sql",
                            arguments={"db_id": db_id, "sql": harness_sql},
                        )
                        probe_ok, probe_json_str = _probe_result_is_ok(probe_check)
                    if not harness_sql or not probe_ok:
                        repair_turn = await asyncio.wait_for(
                            harness.run_turn(
                                user_message=(
                                    f"Verifier rejected your SQL (`{harness_sql}`): {probe_json_str}. "
                                    f"Call `warehouse_db__probe_readonly_sql` once on `{db_id}` to verify a corrected SQLite query, "
                                    "then output ONLY the final ```sql ... ``` block."
                                ),
                                session_id=f"bird_sess_{item['question_id']}",
                            ),
                            timeout=60.0,
                        )
                        invoked_tools_list.extend(repair_turn.invoked_tools)
                        repaired_sql = extract_sql_query(repair_turn.final_text)
                        if repaired_sql:
                            harness_sql = repaired_sql
            except (asyncio.TimeoutError, RuntimeError) as exc:
                invoked_tools_list.append(f"error:{type(exc).__name__}")

            harness_lat = round(time.perf_counter() - t1, 2)
            harness_score, harness_reason = evaluate_official_bird_ex(db_file, harness_sql, gold_sql)

            item_ids.append(qid)
            raw_scores.append(raw_score)
            equal_kb_scores.append(eq_score)
            harness_scores.append(harness_score)
            raw_latencies.append(raw_lat)
            equal_kb_latencies.append(eq_lat)
            harness_latencies.append(harness_lat)

            row = {
                "id": qid,
                "db_id": db_id,
                "question": question,
                "raw_score": raw_score,
                "raw_reason": raw_reason,
                "raw_sql": raw_sql,
                "raw_latency_s": raw_lat,
                "equal_kb_score": eq_score,
                "equal_kb_reason": eq_reason,
                "equal_kb_sql": eq_sql,
                "equal_kb_latency_s": eq_lat,
                "harness_score": harness_score,
                "harness_reason": harness_reason,
                "harness_sql": harness_sql,
                "harness_tools": invoked_tools_list,
                "harness_latency_s": harness_lat,
            }
            with jsonl_out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(
                f"[BIRD Mini-Dev {idx}/{len(items)}] {qid}: raw={raw_score} | raw+bm25={eq_score} | "
                f"harness={harness_score} ({harness_reason}, tools={len(invoked_tools_list)})",
                flush=True,
            )
    finally:
        await harness.stop()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    paired_vs_raw = summarize_paired_arms(
        arm_a_name="raw_single_turn_ddl_only",
        arm_b_name="persistent_harness_mcp_kb_and_probe",
        item_ids=item_ids,
        scores_a=raw_scores,
        scores_b=harness_scores,
    )
    paired_vs_equal_kb = summarize_paired_arms(
        arm_a_name="raw_single_turn_ddl_plus_bm25_kb",
        arm_b_name="persistent_harness_mcp_kb_and_probe",
        item_ids=item_ids,
        scores_a=equal_kb_scores,
        scores_b=harness_scores,
    )
    paired_vs_raw["paired_vs_equal_info_bm25_kb"] = paired_vs_equal_kb
    paired_vs_raw["model"] = model_name
    paired_vs_raw["databases_evaluated"] = 8
    paired_vs_raw["items_per_database"] = per_db
    paired_vs_raw["mean_raw_latency_s"] = round(sum(raw_latencies) / max(1, len(raw_latencies)), 2)
    paired_vs_raw["mean_equal_kb_latency_s"] = round(
        sum(equal_kb_latencies) / max(1, len(equal_kb_latencies)), 2
    )
    paired_vs_raw["mean_harness_latency_s"] = round(
        sum(harness_latencies) / max(1, len(harness_latencies)), 2
    )
    return paired_vs_raw


async def run_all_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    results_dir = Path(__file__).resolve().parent / "results"
    cache_dir = Path(__file__).resolve().parent / ".cache"
    frozen_src = compute_frozen_src_sha256(repo_root / "src" / "adk_persistent_harness")

    report: dict[str, Any] = {
        "timestamp_epoch": time.time(),
        "frozen_src": frozen_src,
        "benchmarks": {},
    }

    if args.suite in ("all", "humaneval"):
        report["benchmarks"]["openai_humaneval"] = await run_humaneval_paired_benchmark(
            model_name=args.coder_model,
            limit=args.humaneval_limit,
            cache_dir=cache_dir,
            results_dir=results_dir,
            resume=args.resume,
        )

    if args.suite in ("all", "bird"):
        bird_cache = Path(args.bird_cache_dir)
        report["benchmarks"]["bird_minidev_sqlite"] = await run_bird_minidev_paired_benchmark(
            model_name=args.reasoning_model,
            bird_jsonl=bird_cache / "mini_dev_sqlite.jsonl",
            bird_db_root=bird_cache / "dev_databases",
            per_db=args.bird_per_db,
            results_dir=results_dir,
            resume=args.resume,
        )

    out_json = results_dir / "public_benchmarks_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    default_bird = (
        Path(__file__).resolve().parent.parent.parent
        / "adk-auto-ontology-nl2sql"
        / "benchmarks"
        / ".cache"
        / "bird_minidev_2026"
    )
    parser = argparse.ArgumentParser(description="Run Unmodified Public Harness Efficacy Benchmarks on Ollama")
    parser.add_argument("--suite", choices=("all", "humaneval", "bird"), default="all")
    parser.add_argument("--coder-model", default="ollama/qwen2.5-coder:7b")
    parser.add_argument("--reasoning-model", default="ollama/qwen3:8b")
    parser.add_argument("--humaneval-limit", type=int, default=40)
    parser.add_argument("--bird-per-db", type=int, default=4)
    parser.add_argument("--bird-cache-dir", default=str(default_bird))
    parser.add_argument("--resume", action="store_true", help="Resume from existing paired JSONL checkpoints")
    args = parser.parse_args()

    rep = asyncio.run(run_all_benchmarks(args))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
