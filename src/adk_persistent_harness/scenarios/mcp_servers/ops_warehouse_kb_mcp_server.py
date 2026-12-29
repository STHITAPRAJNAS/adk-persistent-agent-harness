"""
Operational Incident Postmortem KB & Read-Only Multi-Table Telemetry Warehouse MCP Server (`stdio` + Streamable-HTTP `/mcp/`).

Combines:
  1. Historical Incident Postmortem & Service Topology Knowledge Base (BM25 searchable)
  2. Auto-seeded Multi-Table Read-Only Operational SQLite Warehouse (`merchants`, `fx_corridor_settlements`,
     `webhook_replay_events`, `corridor_slo_metrics`) opened strictly in `mode=ro` + `PRAGMA query_only=ON`
     with `limit + 1` pagination (`truncated: bool`).
"""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_EVEN
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

import uvicorn

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
    ToolError = ValueError  # type: ignore[misc,assignment]

_TOKEN_RE = re.compile(r"[a-z0-9_.-]+")

INCIDENT_POSTMORTEM_KB: tuple[dict[str, Any], ...] = (
    {
        "incident_id": "INC-2025-1104",
        "title": "Postmortem: EUR->USD Float Rounding & Missing Tiered Reserve Drift",
        "service": "fx-settlement-engine",
        "root_cause": (
            "Legacy settlement worker multiplied `float(amount) * float(fx_rate)` without "
            "deducting corridor bps fee or holding back `risk_tier` liquidity reserves (`8.5%` HIGH vs `2.5%` STANDARD)."
        ),
        "resolution": (
            "Replaced IEEE-754 float math with `Decimal` (`ROUND_HALF_EVEN`) and enforced `POL-FIN-2026-V2` "
            "corridor fee + merchant risk-tier reserve holdback."
        ),
    },
    {
        "incident_id": "INC-2026-0218",
        "title": "Postmortem: Webhook Replay Burst Bypassing Strict `>` 3600s Boundary",
        "service": "payment-webhook-gateway",
        "root_cause": (
            "Attacker replayed captured `(merchant_id, nonce)` payloads 195 seconds after issuance "
            "and scheduled burst transfers at exactly `now_epoch - 3600`, bypassing `ts > cutoff`."
        ),
        "resolution": (
            "Enforced 180s skew limit, `(merchant_id, nonce)` replay set, `hmac.compare_digest`, "
            "and inclusive `ts >= now_epoch - 3600` velocity window."
        ),
    },
    {
        "incident_id": "TOPOLOGY-PAY-2026",
        "title": "Payment Mesh Service Dependency Topology & Blast-Radius Map",
        "service": "payment-platform-mesh",
        "root_cause": "Architecture reference document.",
        "resolution": (
            "Upstream `api-edge-gw` -> `payment-webhook-gateway` -> `fx-settlement-engine` -> "
            "`treasury-payout-ledger`. Circuit breaker key for EUR/GBP/JPY corridors: `cb:fx-settlement-corridor`."
        ),
    },
)


def _q2(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)


def seed_operational_warehouse_sqlite(db_path: Path) -> dict[str, Any]:
    """
    Seeds a deterministic, multi-table operational telemetry warehouse if not already present.
    Computes exact `POL-FIN-2026-V2` expected `net_usd`, `reserve_usd`, and `payout_usd` alongside
    buggy legacy float payouts so SQL queries discover real quantitative discrepancies.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS merchants (
                merchant_id TEXT PRIMARY KEY,
                merchant_name TEXT NOT NULL,
                risk_tier TEXT NOT NULL,
                home_corridor TEXT NOT NULL,
                active INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fx_corridor_settlements (
                tx_id TEXT PRIMARY KEY,
                merchant_id TEXT NOT NULL,
                corridor TEXT NOT NULL,
                source_amount TEXT NOT NULL,
                fx_rate TEXT NOT NULL,
                legacy_recorded_payout_usd REAL NOT NULL,
                v2_expected_net_usd REAL NOT NULL,
                v2_expected_reserve_usd REAL NOT NULL,
                v2_expected_payout_usd REAL NOT NULL,
                payout_overpayment_drift_usd REAL NOT NULL,
                settled_epoch INTEGER NOT NULL,
                FOREIGN KEY (merchant_id) REFERENCES merchants(merchant_id)
            );
            CREATE TABLE IF NOT EXISTS webhook_replay_events (
                event_id TEXT PRIMARY KEY,
                merchant_id TEXT NOT NULL,
                nonce TEXT NOT NULL,
                skew_seconds INTEGER NOT NULL,
                replayed_count INTEGER NOT NULL,
                blocked_by_legacy INTEGER NOT NULL,
                observed_epoch INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS corridor_slo_metrics (
                corridor TEXT PRIMARY KEY,
                error_count INTEGER NOT NULL,
                error_budget INTEGER NOT NULL,
                burn_rate REAL NOT NULL,
                p99_latency_ms REAL NOT NULL
            );
            DELETE FROM fx_corridor_settlements;
            DELETE FROM webhook_replay_events;
            DELETE FROM corridor_slo_metrics;
            DELETE FROM merchants;
            """
        )

        merchants = [
            ("M-101", "NordicFreight AB", "HIGH", "EUR->USD", 1),
            ("M-202", "ThamesCloud Ltd", "STANDARD", "GBP->USD", 1),
            ("M-303", "TokyoRobotics KK", "HIGH", "JPY->USD", 1),
            ("M-404", "AustinSaaS Inc", "STANDARD", "USD->USD", 1),
        ]
        conn.executemany(
            "INSERT INTO merchants VALUES (?, ?, ?, ?, ?)",
            merchants,
        )

        fee_bps = {
            "EUR->USD": Decimal("0.0035"),
            "GBP->USD": Decimal("0.0028"),
            "JPY->USD": Decimal("0.0042"),
            "USD->USD": Decimal("0.0000"),
        }
        tier_map = {m[0]: m[2] for m in merchants}

        raw_txs = [
            ("TX-9001", "M-101", "EUR->USD", "12500.55", "1.0845", 1775000100),
            ("TX-9002", "M-101", "EUR->USD", "8400.20", "1.0845", 1775000400),
            ("TX-9003", "M-202", "GBP->USD", "15000.00", "1.2650", 1775000700),
            ("TX-9004", "M-303", "JPY->USD", "2500000", "0.0067", 1775001000),
            ("TX-9005", "M-404", "USD->USD", "5000.00", "1.0000", 1775001200),
        ]

        tx_rows = []
        total_drift = Decimal("0.00")
        for tx_id, m_id, corr, amt_s, rate_s, ts in raw_txs:
            # Legacy buggy engine paid gross float without corridor fee or reserve holdback!
            legacy_payout = round(float(amt_s) * float(rate_s), 2)
            gross_dec = Decimal(amt_s) * Decimal(rate_s)
            net_dec = _q2(gross_dec * (Decimal("1") - fee_bps[corr]))
            res_rate = Decimal("0.085") if tier_map[m_id] == "HIGH" else Decimal("0.025")
            res_dec = _q2(net_dec * res_rate)
            payout_dec = _q2(net_dec - res_dec)
            drift_dec = _q2(Decimal(f"{legacy_payout:.2f}") - payout_dec)
            total_drift += drift_dec
            tx_rows.append(
                (
                    tx_id,
                    m_id,
                    corr,
                    amt_s,
                    rate_s,
                    legacy_payout,
                    float(net_dec),
                    float(res_dec),
                    float(payout_dec),
                    float(drift_dec),
                    ts,
                )
            )

        conn.executemany(
            "INSERT INTO fx_corridor_settlements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            tx_rows,
        )

        replays = [
            ("EV-701", "M-101", "nonce_alpha_99", 245, 4, 0, 1775001300),
            ("EV-702", "M-303", "nonce_tokyo_12", 195, 3, 0, 1775001400),
            ("EV-703", "M-202", "nonce_valid_01", 12, 1, 0, 1775001500),
        ]
        conn.executemany(
            "INSERT INTO webhook_replay_events VALUES (?, ?, ?, ?, ?, ?, ?)",
            replays,
        )

        slos = [
            ("EUR->USD", 260, 100, 2.60, 412.5),
            ("GBP->USD", 95, 100, 0.95, 145.0),
            ("JPY->USD", 225, 100, 2.25, 388.0),
            ("USD->USD", 12, 100, 0.12, 64.0),
        ]
        conn.executemany(
            "INSERT INTO corridor_slo_metrics VALUES (?, ?, ?, ?, ?)",
            slos,
        )
        conn.commit()
        return {"db_path": str(db_path), "total_overpayment_drift_usd": str(total_drift)}
    finally:
        conn.close()


def _open_ro_conn(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        seed_operational_warehouse_sqlite(db_path)
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def build_ops_warehouse_kb_mcp_server(db_path: Path) -> MCPServer:
    seed_operational_warehouse_sqlite(db_path)
    mcp = MCPServer(
        "ops_warehouse_kb_mcp",
        instructions=(
            "Operational Incident Postmortem KB & Read-Only Multi-Table Telemetry Warehouse MCP. "
            "Search postmortems & topology with `search_incident_kb`, inspect SQLite tables with "
            "`inspect_warehouse_schema`, and run read-only SQL analytics with `query_readonly_warehouse_sql`."
        ),
    )

    @mcp.tool()
    def search_incident_kb(query: str, limit: int = 5) -> dict[str, Any]:
        """Search historical incident postmortems and service dependency maps via Okapi BM25."""
        q_toks = _TOKEN_RE.findall(query.lower())
        if not q_toks:
            raise ToolError("Query must contain at least one alphanumeric token.")
        eff_limit = max(1, min(int(limit), 10))
        docs = list(INCIDENT_POSTMORTEM_KB)
        tfs = [
            Counter(
                _TOKEN_RE.findall(
                    f"{d['incident_id']} {d['title']} {d['service']} {d['root_cause']} {d['resolution']}".lower()
                )
            )
            for d in docs
        ]
        df: Counter[str] = Counter()
        for tf in tfs:
            for t in tf:
                df[t] += 1
        avgdl = max(1.0, sum(sum(tf.values()) for tf in tfs) / len(docs))
        scored = []
        for doc, tf in zip(docs, tfs):
            dl = sum(tf.values())
            sc = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f:
                    idf = math.log(1.0 + (len(docs) - df[qt] + 0.5) / (df[qt] + 0.5))
                    sc += idf * ((f * 2.5) / (f + 1.5 * (0.25 + 0.75 * (dl / avgdl))))
            if sc > 0:
                scored.append((round(sc, 4), {**doc, "score": round(sc, 4)}))
        scored.sort(key=lambda x: -x[0])
        items = [x[1] for x in scored[: eff_limit + 1]]
        return {
            "query": query,
            "results": items[:eff_limit],
            "limit": eff_limit,
            "truncated": len(items) > eff_limit,
        }

    @mcp.tool()
    def inspect_warehouse_schema() -> dict[str, Any]:
        """Return all table names, column schemas, and row counts in the read-only operational warehouse."""
        conn = _open_ro_conn(db_path)
        try:
            tables = [
                r["name"]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                ).fetchall()
            ]
            schema_out: dict[str, Any] = {}
            for tbl in tables:
                cols = [
                    {"name": c["name"], "type": c["type"], "pk": bool(c["pk"])}
                    for c in conn.execute(f"PRAGMA table_info('{tbl}')").fetchall()
                ]
                cnt = conn.execute(f"SELECT COUNT(*) AS c FROM \"{tbl}\"").fetchone()["c"]
                schema_out[tbl] = {"columns": cols, "row_count": int(cnt)}
            return {"tables": schema_out}
        finally:
            conn.close()

    @mcp.tool()
    def query_readonly_warehouse_sql(sql: str, limit: int = 50) -> dict[str, Any]:
        """Execute a read-only SELECT/WITH SQL query against the operational warehouse (`limit + 1` truncation)."""
        cleaned = sql.strip().rstrip(";")
        first_kw = cleaned.split(None, 1)[0].upper() if cleaned else ""
        if first_kw not in ("SELECT", "WITH", "PRAGMA"):
            raise ToolError("Only read-only SELECT / WITH queries are permitted on the operational warehouse.")
        eff_limit = max(1, min(int(limit), 200))
        conn = _open_ro_conn(db_path)
        try:
            cur = conn.execute(cleaned)
            rows = cur.fetchmany(eff_limit + 1)
            truncated = len(rows) > eff_limit
            records = [dict(r) for r in rows[:eff_limit]]
            return {
                "rows": records,
                "row_count": len(records),
                "limit": eff_limit,
                "truncated": truncated,
            }
        except sqlite3.Error as exc:
            raise ToolError(f"SQLite read-only execution error: {exc}") from exc
        finally:
            conn.close()

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Operational Incident KB & Read-Only Warehouse MCP Server")
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9102)
    parser.add_argument(
        "--db-path",
        default=os.environ.get("WAREHOUSE_DB_PATH", "/tmp/ops_warehouse.sqlite3"),
    )
    args = parser.parse_args()

    server = build_ops_warehouse_kb_mcp_server(Path(args.db_path))
    if args.transport == "http":
        app = server.streamable_http_app(
            streamable_http_path="/mcp",
            stateless_http=True,
            json_response=True,
            host=args.host,
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
