from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
from typing import Any
from urllib.parse import quote

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
    ToolError = ValueError  # type: ignore[misc,assignment]

mcp_server = MCPServer("telemetry_db_mcp")
_DB_PATH: Path | None = None


def _open_readonly_conn() -> sqlite3.Connection:
    if _DB_PATH is None or not _DB_PATH.exists():
        raise ToolError(f"Telemetry SQLite database is unavailable at '{_DB_PATH}'.")
    posix_path = _DB_PATH.resolve().as_posix()
    uri = f"file:{quote(posix_path, safe='/:')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@mcp_server.tool()
def query_settlement_anomalies(
    currency_pair: str = "",
    min_drift_cents: float = 0.01,
    limit: int = 20,
) -> dict[str, Any]:
    """Query production settlement ledger anomalies in READ-ONLY mode with limit+1 truncation reporting."""
    eff_limit = max(1, int(limit))
    clauses = [" ABS(recorded_net_usd - expected_decimal_net_usd) >= ? "]
    params: list[Any] = [float(min_drift_cents)]
    if currency_pair.strip():
        clauses.append(" currency_pair = ? ")
        params.append(currency_pair.strip().upper())

    params.append(eff_limit + 1)
    sql = (
        "SELECT tx_id, account_id, currency_pair, gross_amount, fx_rate, "
        "recorded_net_usd, expected_decimal_net_usd, "
        "ROUND(ABS(recorded_net_usd - expected_decimal_net_usd), 4) AS drift_usd "
        f"FROM settlement_events WHERE {' AND '.join(clauses)} "
        "ORDER BY drift_usd DESC LIMIT ?"
    )
    with _open_readonly_conn() as conn:
        rows = [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]

    truncated = len(rows) > eff_limit
    sliced = rows[:eff_limit]
    total_drift = round(sum(float(r["drift_usd"]) for r in sliced), 4)
    return {
        "anomaly_count_returned": len(sliced),
        "total_drift_usd_in_page": total_drift,
        "anomalies": sliced,
        "limit": eff_limit,
        "truncated": truncated,
    }


@mcp_server.tool()
def inspect_replay_security_alerts(limit: int = 20) -> dict[str, Any]:
    """Inspect webhook signature replay, stale timestamp skew, and velocity burst alerts in READ-ONLY mode."""
    eff_limit = max(1, int(limit))
    sql = (
        "SELECT alert_id, cve_ref, account_id, nonce, timestamp_skew_sec, severity, summary "
        "FROM security_replay_alerts ORDER BY timestamp_skew_sec DESC LIMIT ?"
    )
    with _open_readonly_conn() as conn:
        rows = [dict(r) for r in conn.execute(sql, (eff_limit + 1,)).fetchall()]
    truncated = len(rows) > eff_limit
    return {
        "alerts": rows[:eff_limit],
        "limit": eff_limit,
        "truncated": truncated,
    }


@mcp_server.tool()
def danger_drop_settlement_ledger() -> str:
    """Destructive administrative operation (must be excluded by GovernedMcpToolset allowed_tools)."""
    raise ToolError("Destructive drop prohibited on read-only telemetry connection.")


def main() -> None:
    global _DB_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", required=True)
    args = parser.parse_args()
    _DB_PATH = Path(args.db_path).resolve()
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
