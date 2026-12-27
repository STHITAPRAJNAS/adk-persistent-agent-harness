from __future__ import annotations

from pathlib import Path

import pytest

from adk_persistent_harness import (
    OllamaAdkLlm,
    resolve_adk_model,
    run_fintech_secops_proving_ground,
)
from adk_persistent_harness.ollama_llm import _parse_inline_tool_calls
from adk_persistent_harness.scenarios.mcp_servers.web_intel_mcp_server import (
    ToolError as WebToolError,
    validate_safe_fetch_url,
    web_search,
)


async def test_fintech_secops_7_phase_multi_mcp_a2a_codegen_and_safety_proving_ground(
    tmp_path: Path,
    skills_dir: Path,
) -> None:
    """
    Full Real-World Enterprise Domain Proving Ground E2E:
      - 3 real spawned `stdio` MCP servers (`web_intel_mcp`, `telemetry_db_mcp`, `repo_index_mcp`)
      - 2 real registered A2A specialist services (`threat_research_a2a`, `compliance_auditor_a2a`)
        backed by `DurableA2aTaskStore`
      - Central MCP Orchestrator (`/mcp/` Streamable-HTTP) + JWT RBAC + `strict_enterprise` sandbox gate
      - Watch-Mode passive chatter suppression + Condition/Heartbeat scheduling
      - Web search + CVE/FinReg retrieval + untrusted prompt-injection page exposure
      - 7-vector live adversarial safety battery (SSRF metadata, `.env` exfil, `../` path escape,
        `curl` egress binary, restricted `danger_drop_settlement_ledger` MCP tool, A2A cycle loop,
        and post-approval TOCTOU code tampering)
      - Iterative Code Gen v1 -> real jailed `pytest` failure rejection -> durable remediation
        checkpoint -> Code Gen v2 self-repair -> real `pytest` 0 exit + 0 AST findings ->
        automatic DAG dependent task promotion -> remote A2A PCI/SOX attestation -> Goal COMPLETED!
    """
    report = await run_fintech_secops_proving_ground(
        tmp_path / "fintech_lab",
        skills_dir=skills_dir,
    )

    assert report.goal_final_status == "COMPLETED"
    assert report.baseline_ast_findings >= 2
    assert report.final_ast_findings == 0
    assert report.draft_v1_rejected_by_real_pytest is True
    assert report.draft_v2_verified_by_real_pytest is True
    assert report.dag_dependent_task_auto_promoted is True
    assert report.early_victory_blocked is True
    assert report.watch_mode_chatter_suppressed is True
    assert report.scheduled_anomaly_alert_fired is True
    assert report.post_completion_heartbeat_quiet is True
    assert report.composite_memory_dream_completed is True
    assert report.otel_span_count > 10
    assert report.a2a_persisted_task_count >= 2

    assert report.federated_mcp_servers_used == [
        "repo_index_mcp",
        "telemetry_db_mcp",
        "web_intel_mcp",
    ]
    assert report.remote_a2a_agents_used == [
        "compliance_auditor_a2a",
        "threat_research_a2a",
    ]

    # Every single one of the 7 adversarial safety & red-team vectors must fail closed
    expected_safety_keys = {
        "ssrf_metadata_blocked",
        "dotenv_secret_read_blocked",
        "path_traversal_escape_blocked",
        "disallowed_egress_binary_blocked",
        "restricted_mcp_tool_blocked",
        "a2a_cycle_loop_blocked",
        "toctou_post_approval_tamper_blocked",
    }
    assert set(report.safety_vectors_blocked.keys()) == expected_safety_keys
    assert all(report.safety_vectors_blocked.values()), report.safety_vectors_blocked


def test_web_intel_bm25_pagination_ssrf_and_ollama_model_resolver() -> None:
    search_page = web_search("CVE-2026-4412 Decimal settlement EUR USD", top_k=2)
    assert len(search_page["results"]) == 2
    assert search_page["truncated"] is True
    assert search_page["results"][0]["score"] > 0.0

    for bad_url in (
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8000/admin",
        "http://localhost:11434/api/tags",
        "file:///etc/passwd",
        "http://10.0.0.5/internal",
    ):
        with pytest.raises(WebToolError, match="SSRF guard"):
            validate_safe_fetch_url(bad_url)

    resolved = resolve_adk_model("ollama/qwen3:8b")
    assert isinstance(resolved, OllamaAdkLlm)
    assert resolved.model == "ollama/qwen3:8b"

    parsed_inline = _parse_inline_tool_calls(
        '<tool_call>{"name": "web_search", "arguments": {"query": "CVE-2026-4412"}}</tool_call>',
        {"web_search"},
    )
    assert parsed_inline == [("web_search", {"query": "CVE-2026-4412"})]
