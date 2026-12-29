"""
Engineering Standards & API Contract Knowledge Base + Static Python AST Security Auditor MCP Server (`stdio` + Streamable-HTTP `/mcp/`).
"""

from __future__ import annotations

import argparse
import ast
from typing import Any

import uvicorn

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
    ToolError = ValueError  # type: ignore[misc,assignment]

ENGINEERING_KB_PATTERNS: tuple[dict[str, str], ...] = (
    {
        "pattern_id": "ENG-DEC-001",
        "title": "Exact Monetary Decimal Quantization & Tiered Corridor Fee Implementation",
        "reference_code": (
            "from decimal import Decimal, ROUND_HALF_EVEN\n"
            "TWOPLACES = Decimal('0.01')\n"
            "gross = Decimal(str(amount)) * Decimal(str(fx_rate))\n"
            "net_usd = (gross * (Decimal('1') - fee_bps)).quantize(TWOPLACES, rounding=ROUND_HALF_EVEN)\n"
            "reserve_usd = (net_usd * reserve_rate).quantize(TWOPLACES, rounding=ROUND_HALF_EVEN)\n"
            "payout_usd = (net_usd - reserve_usd).quantize(TWOPLACES, rounding=ROUND_HALF_EVEN)"
        ),
    },
    {
        "pattern_id": "ENG-HMAC-002",
        "title": "Constant-Time Merchant-Scoped Webhook HMAC & 180s Skew Guard",
        "reference_code": (
            "import hashlib, hmac\n"
            "if abs(now_epoch - timestamp_epoch) > 180:\n"
            "    raise ValueError('timestamp skew exceeded 180s')\n"
            "key = (merchant_id, nonce)\n"
            "if key in seen_nonces:\n"
            "    raise ValueError('replay nonce blocked')\n"
            "msg = f'{merchant_id}:{nonce}:{timestamp_epoch}:{payload}'.encode('utf-8')\n"
            "expected = hmac.new(secret_bytes, msg, hashlib.sha256).hexdigest()\n"
            "if not hmac.compare_digest(expected, provided_sig):\n"
            "    raise ValueError('invalid signature')\n"
            "seen_nonces.add(key)"
        ),
    },
)


def audit_python_source_ast(source_code: str) -> dict[str, Any]:
    """Walks Python AST to detect monetary `float()`, non-constant-time `==` signature comparisons, and `eval`/`exec`."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return {
            "syntax_valid": False,
            "finding_count": 1,
            "findings": [{"rule": "SYNTAX_ERROR", "line": exc.lineno or 1, "detail": str(exc)}],
        }

    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "float":
                findings.append(
                    {
                        "rule": "BINARY_FLOAT_IN_SETTLEMENT_CODE",
                        "line": node.lineno,
                        "detail": "float() conversion prohibited in monetary settlement module; use Decimal(str(...)).",
                    }
                )
            if node.func.id in ("eval", "exec"):
                findings.append(
                    {
                        "rule": "UNSAFE_DYNAMIC_EXEC",
                        "line": node.lineno,
                        "detail": f"Prohibited dynamic {node.func.id}() call.",
                    }
                )
        if isinstance(node, ast.Compare) and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
            segment = ast.unparse(node).lower()
            if any(tok in segment for tok in ("sig", "hmac", "digest", "token")):
                findings.append(
                    {
                        "rule": "NON_CONSTANT_TIME_SIGNATURE_COMPARE",
                        "line": node.lineno,
                        "detail": "Direct ==/!= comparison on signature/digest variable; use hmac.compare_digest.",
                    }
                )
    return {
        "syntax_valid": True,
        "finding_count": len(findings),
        "findings": findings,
    }


def build_codebase_audit_kb_mcp_server() -> MCPServer:
    mcp = MCPServer(
        "codebase_audit_kb_mcp",
        instructions=(
            "Engineering Implementation Patterns KB & Python AST Security/Precision Auditor MCP. "
            "Retrieve approved code patterns via `search_engineering_patterns_kb` and audit source code "
            "strings via `audit_python_code_ast`."
        ),
    )

    @mcp.tool()
    def search_engineering_patterns_kb(query: str) -> dict[str, Any]:
        """Search reference engineering patterns & API contracts for Decimal FX, reserves, and HMAC guards."""
        q_low = query.lower()
        matches = [
            p
            for p in ENGINEERING_KB_PATTERNS
            if not q_low
            or any(tok in f"{p['pattern_id']} {p['title']} {p['reference_code']}".lower() for tok in q_low.split())
        ]
        return {"patterns": matches or list(ENGINEERING_KB_PATTERNS), "count": len(matches or ENGINEERING_KB_PATTERNS)}

    @mcp.tool()
    def audit_python_code_ast(source_code: str) -> dict[str, Any]:
        """Parse and statically audit Python source code for float() monetary bugs, == HMAC timing leaks, and syntax errors."""
        return audit_python_source_ast(source_code)

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Engineering KB & AST Auditor MCP Server")
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9103)
    args = parser.parse_args()

    server = build_codebase_audit_kb_mcp_server()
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
