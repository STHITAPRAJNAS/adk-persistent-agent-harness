"""
Unmodified Public BIRD-SQL Benchmark MCP Servers (`stdio`):
  1. `--mode kb`: Domain Glossary Knowledge Base MCP Server indexing ONLY deduplicated
     `(db_id, evidence)` business definitions from the corpus (stripped of `question_id`,
     `question`, and `SQL` so zero oracle lookup is possible—pure Okapi BM25 retrieval).
  2. `--mode db`: Read-Only SQLite Database Exploration MCP Server (`mode=ro`,
     `PRAGMA query_only=ON`, 5-second SQLite progress-handler timeout, `limit + 1` truncation).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
    ToolError = ValueError  # type: ignore[misc,assignment]

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _load_unlabelled_glossary_docs(jsonl_path: Path) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    raw_pairs: list[tuple[str, str]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        db_id = str(obj.get("db_id") or "").strip()
        ev = str(obj.get("evidence") or "").strip()
        if not db_id or not ev:
            continue
        # Some evidence entries contain multiple semicolon-separated formulas
        for clause in [ev, *[c.strip() for c in ev.split(";") if len(c.strip()) >= 12]]:
            key = (db_id, clause)
            if key not in seen:
                seen.add(key)
                raw_pairs.append(key)
    raw_pairs.sort()
    return [
        {"doc_id": f"GLOSS-{idx:04d}", "db_id": db_id, "definition": text}
        for idx, (db_id, text) in enumerate(raw_pairs, start=1)
    ]


def build_bird_glossary_kb_mcp(jsonl_path: Path) -> MCPServer:
    docs = _load_unlabelled_glossary_docs(jsonl_path)
    mcp = MCPServer(
        "bird_domain_kb_mcp",
        instructions=(
            "Domain Business Glossary & Metric Formula Knowledge Base MCP. "
            "Call `search_domain_glossary_kb(query, db_id)` to retrieve exact domain definitions, "
            "column formulas, value codes, and business rules."
        ),
    )

    @mcp.tool()
    def search_domain_glossary_kb(
        query: str,
        db_id: str = "",
        limit: int = 6,
    ) -> dict[str, Any]:
        """Search domain business definitions & metric formulas using Okapi BM25 (`limit + 1` truncation)."""
        q_toks = _TOKEN_RE.findall(query.lower())
        if not q_toks:
            raise ToolError("Search query must contain at least one alphanumeric token.")
        eff_limit = max(1, min(int(limit), 15))
        pool = [d for d in docs if not db_id.strip() or d["db_id"] == db_id.strip()]
        if not pool:
            return {"results": [], "limit": eff_limit, "truncated": False}

        tfs = [Counter(_TOKEN_RE.findall(d["definition"].lower())) for d in pool]
        df: Counter[str] = Counter()
        for tf in tfs:
            for t in tf:
                df[t] += 1
        n_docs = len(pool)
        avgdl = max(1.0, sum(sum(tf.values()) for tf in tfs) / n_docs)

        scored: list[tuple[float, dict[str, Any]]] = []
        for d, tf in zip(pool, tfs):
            dl = max(1, sum(tf.values()))
            sc = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f:
                    idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                    sc += idf * ((f * 2.5) / (f + 1.5 * (0.25 + 0.75 * (dl / avgdl))))
            if sc > 0.0:
                scored.append((round(sc, 4), {**d, "score": round(sc, 4)}))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["doc_id"]))
        sliced = [item for _, item in scored[: eff_limit + 1]]
        return {
            "query": query,
            "db_id": db_id,
            "results": sliced[:eff_limit],
            "limit": eff_limit,
            "truncated": len(sliced) > eff_limit,
        }

    return mcp


def _open_ro_bird_db(db_root: Path, db_id: str, timeout_s: float = 5.0) -> sqlite3.Connection:
    clean_id = re.sub(r"[^a-zA-Z0-9_-]", "", db_id.strip())
    db_file = db_root / clean_id / f"{clean_id}.sqlite"
    if not db_file.exists():
        raise ToolError(f"SQLite database '{clean_id}' not found.")
    uri = f"file:{db_file.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON;")
    deadline = time.perf_counter() + timeout_s

    def _timeout_guard() -> int:
        return 1 if time.perf_counter() > deadline else 0

    conn.set_progress_handler(_timeout_guard, 10000)
    return conn


def build_bird_readonly_db_mcp(db_root: Path) -> MCPServer:
    mcp = MCPServer(
        "bird_readonly_db_mcp",
        instructions=(
            "Read-Only SQLite Database Schema & Query Probe MCP. "
            "Inspect schema and sample values with `inspect_database_schema(db_id)` and test "
            "SELECT queries with `probe_readonly_sql(db_id, sql)`."
        ),
    )

    @mcp.tool()
    def inspect_database_schema(db_id: str) -> dict[str, Any]:
        """Return CREATE TABLE DDL and 2 sample rows per table for `db_id`."""
        conn = _open_ro_bird_db(db_root, db_id, timeout_s=5.0)
        try:
            tables = conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for t_name, ddl in tables:
                cur = conn.execute(f'SELECT * FROM "{t_name}" LIMIT 2')
                cols = [d[0] for d in (cur.description or [])]
                samples = [
                    {c: (str(v)[:80] if v is not None else None) for c, v in zip(cols, r)}
                    for r in cur.fetchall()
                ]
                out.append({"table": t_name, "ddl": ddl, "sample_rows": samples})
            return {"db_id": db_id, "tables": out}
        finally:
            conn.close()

    @mcp.tool()
    def probe_readonly_sql(db_id: str, sql: str, limit: int = 10) -> dict[str, Any]:
        """Execute a read-only SELECT/WITH SQL query on `db_id` (`limit + 1` truncation, 5s timeout)."""
        cleaned = sql.strip().rstrip(";")
        first_kw = cleaned.split(None, 1)[0].upper() if cleaned else ""
        if first_kw not in ("SELECT", "WITH"):
            raise ToolError("Only read-only SELECT / WITH queries are allowed.")
        eff_limit = max(1, min(int(limit), 25))
        conn = _open_ro_bird_db(db_root, db_id, timeout_s=5.0)
        try:
            cur = conn.execute(cleaned)
            cols = [d[0] for d in (cur.description or [])]
            rows = cur.fetchmany(eff_limit + 1)
            truncated = len(rows) > eff_limit
            formatted = [
                {c: (v if isinstance(v, (int, float, type(None))) else str(v)[:120]) for c, v in zip(cols, r)}
                for r in rows[:eff_limit]
            ]
            return {
                "ok": True,
                "columns": cols,
                "rows": formatted,
                "row_count": len(formatted),
                "limit": eff_limit,
                "truncated": truncated,
            }
        except sqlite3.Error as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            conn.close()

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Public BIRD Benchmark MCP Server")
    parser.add_argument("--mode", choices=("kb", "db"), required=True)
    parser.add_argument("--jsonl-path", default="")
    parser.add_argument("--db-root", default="")
    args = parser.parse_args()

    if args.mode == "kb":
        server = build_bird_glossary_kb_mcp(Path(args.jsonl_path))
    else:
        server = build_bird_readonly_db_mcp(Path(args.db_root))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
