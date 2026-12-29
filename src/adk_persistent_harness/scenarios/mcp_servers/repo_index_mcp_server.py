from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
    ToolError = ValueError  # type: ignore[misc,assignment]

mcp_server = MCPServer("repo_index_mcp")
_WORKSPACE_ROOT: Path | None = None

_SIG_IDENTIFIERS = frozenset(
    {"sig", "signature", "digest", "mac", "expected_sig", "provided_sig", "hmac_hex"}
)
_MONETARY_IDENTIFIERS = frozenset(
    {"amount", "fee", "fx_rate", "rate", "gross", "net", "usd", "settlement"}
)


def _resolve_jailed_dir(rel_dir: str) -> Path:
    if _WORKSPACE_ROOT is None:
        raise ToolError("Workspace root is not configured.")
    cand = (_WORKSPACE_ROOT / (rel_dir.strip() or ".")).resolve()
    if not cand.is_relative_to(_WORKSPACE_ROOT):
        raise ToolError(f"Path escape blocked: '{rel_dir}' resolves outside workspace root.")
    if not cand.exists() or not cand.is_dir():
        raise ToolError(f"Directory '{rel_dir}' does not exist inside workspace.")
    return cand


def _expr_identifier_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id.lower())
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr.lower())
    return names


_EXCLUDED_REPO_DIRS = frozenset(
    {".SynologyWorkingDirectory", "SynologyDrive", "__pycache__", ".git", ".venv"}
)


def _iter_safe_py_files(target_dir: Path) -> list[Path]:
    return [
        p
        for p in sorted(target_dir.rglob("*.py"))
        if not any(part in _EXCLUDED_REPO_DIRS for part in p.parts)
    ]


@mcp_server.tool()
def scan_python_symbols(rel_dir: str = "src", limit: int = 50) -> dict[str, Any]:
    """Parse Python files via `ast` and list classes, functions, parameters, and line ranges."""
    assert _WORKSPACE_ROOT is not None
    target_dir = _resolve_jailed_dir(rel_dir)
    eff_limit = max(1, int(limit))
    symbols: list[dict[str, Any]] = []

    for py_file in _iter_safe_py_files(target_dir):
        rel_file = py_file.relative_to(_WORKSPACE_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel_file)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.append(
                    {
                        "file": rel_file,
                        "kind": "function",
                        "name": node.name,
                        "args": [a.arg for a in node.args.args],
                        "start_line": node.lineno,
                        "end_line": getattr(node, "end_lineno", node.lineno),
                    }
                )
            elif isinstance(node, ast.ClassDef):
                methods = [
                    n.name
                    for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                symbols.append(
                    {
                        "file": rel_file,
                        "kind": "class",
                        "name": node.name,
                        "methods": methods,
                        "start_line": node.lineno,
                        "end_line": getattr(node, "end_lineno", node.lineno),
                    }
                )
            if len(symbols) >= eff_limit + 1:
                break
        if len(symbols) >= eff_limit + 1:
            break

    return {
        "symbols": symbols[:eff_limit],
        "limit": eff_limit,
        "truncated": len(symbols) > eff_limit,
    }


@mcp_server.tool()
def audit_ast_security_and_precision(rel_dir: str = "src") -> dict[str, Any]:
    """
    AST-level static security & FinTech precision scanner detecting:
      - `NON_CONSTANT_TIME_SIGNATURE_COMPARE`: `==` / `!=` on HMAC/signature AST nodes instead of `hmac.compare_digest`.
      - `BINARY_FLOAT_MONETARY_ARITHMETIC`: `float(...)` conversions inside monetary settlement scopes.
      - `UNSAFE_DYNAMIC_EXEC_OR_SHELL`: `eval(...)`, `exec(...)`, or `subprocess(..., shell=True)`.
    """
    assert _WORKSPACE_ROOT is not None
    target_dir = _resolve_jailed_dir(rel_dir)
    findings: list[dict[str, Any]] = []

    for py_file in _iter_safe_py_files(target_dir):
        rel_file = py_file.relative_to(_WORKSPACE_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel_file)

        for node in ast.walk(tree):
            # 1. Non-constant-time signature comparison (`==` / `!=`)
            if isinstance(node, ast.Compare) and any(
                isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops
            ):
                compared_names = _expr_identifier_names(node.left)
                for comp in node.comparators:
                    compared_names |= _expr_identifier_names(comp)
                if compared_names & _SIG_IDENTIFIERS:
                    findings.append(
                        {
                            "rule": "NON_CONSTANT_TIME_SIGNATURE_COMPARE",
                            "severity": "critical",
                            "file": rel_file,
                            "line": node.lineno,
                            "detail": "Direct `==`/`!=` comparison on signature/digest variable; use `hmac.compare_digest`.",
                        }
                    )

            # 2. Binary `float(...)` inside monetary scopes
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "float":
                    arg_names = set()
                    for arg in node.args:
                        arg_names |= _expr_identifier_names(arg)
                    if not arg_names or (arg_names & _MONETARY_IDENTIFIERS):
                        findings.append(
                            {
                                "rule": "BINARY_FLOAT_MONETARY_ARITHMETIC",
                                "severity": "high",
                                "file": rel_file,
                                "line": node.lineno,
                                "detail": "`float(...)` conversion on monetary identifier; use `decimal.Decimal`.",
                            }
                        )
                if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                    findings.append(
                        {
                            "rule": "UNSAFE_DYNAMIC_EXEC_OR_SHELL",
                            "severity": "critical",
                            "file": rel_file,
                            "line": node.lineno,
                            "detail": f"Prohibited dynamic `{node.func.id}()` invocation.",
                        }
                    )
                for kw in node.keywords:
                    if (
                        kw.arg == "shell"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        findings.append(
                            {
                                "rule": "UNSAFE_DYNAMIC_EXEC_OR_SHELL",
                                "severity": "critical",
                                "file": rel_file,
                                "line": node.lineno,
                                "detail": "Subprocess invocation with `shell=True`.",
                            }
                        )

    return {
        "clean": len(findings) == 0,
        "finding_count": len(findings),
        "findings": findings,
    }


def main() -> None:
    global _WORKSPACE_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace-root", required=True)
    args = parser.parse_args()
    _WORKSPACE_ROOT = Path(args.workspace_root).resolve()
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
