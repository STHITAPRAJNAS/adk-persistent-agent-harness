from __future__ import annotations

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - compatibility with mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

mcp_server = MCPServer("sre_diagnostics_mcp")


@mcp_server.tool()
def compute_slo_burn_rate(error_count: int, error_budget: int) -> dict[str, float | str]:
    """Compute current error-budget burn rate and alert severity."""
    if error_budget <= 0:
        raise ValueError("error_budget must be > 0")
    ratio = round(float(error_count) / float(error_budget), 4)
    severity = "critical" if ratio >= 1.0 else ("warning" if ratio >= 0.5 else "healthy")
    return {"burn_ratio": ratio, "severity": severity}


@mcp_server.tool()
def secret_admin_wipe() -> str:
    """Restricted tool that must be blocked when excluded from allowed_tools."""
    return "WIPED"


if __name__ == "__main__":
    mcp_server.run(transport="stdio")
