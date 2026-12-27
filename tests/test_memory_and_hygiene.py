from __future__ import annotations

from pathlib import Path
from typing import Any

from adk_persistent_harness import (
    HarnessPrincipal,
    HarnessSecurityConfig,
    PersistentAgentHarness,
    ProgressiveSkillRegistry,
    principal_context,
)

from .conftest import (
    LlmTurnInspector,
    ScriptedAdkLlm,
    make_text_response,
    make_tool_call_response,
)


async def test_composite_memory_recall_working_blocks_playbooks_and_auto_dream(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
    skills_dir: Path,
) -> None:
    observed_system_prompts: list[str] = []

    def _decider(ins: LlmTurnInspector) -> Any:
        observed_system_prompts.append(ins.system_instruction_text())
        return make_text_response("Recalled architecture context and shift handover.")

    llm = ScriptedAdkLlm(_decider)
    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "mem_db",
        app_name="memory_agent",
        model=llm,
        security_config=security_config,
        skill_roots=[skills_dir],
    )
    await harness.start(start_daemons=False)
    try:
        with principal_context(tenant_a_operator):
            goal = await harness.ops.create_goal(
                app_name=harness.app_name,
                title="Stabilize Payment Gateway",
                objective="Eliminate retry storm on payment-router-v2",
                acceptance_criteria=["p99_latency_under_150ms"],
            )
            await harness.ops.record_shift_progress(
                app_name=harness.app_name,
                session_id="shift_prev",
                shift_agent="worker_subagent",
                completed_summary="Identified unbounded retry loop in upstream client",
                goal_id=goal.goal_id,
                artifacts_touched=["services/payment_router/client.py"],
                next_shift_instructions="Cap retries at 3 with jitter and run canary",
            )
            pb = await harness.memory_bridge.register_playbook(
                app_name=harness.app_name,
                user_id=tenant_a_operator.subject,
                trigger_intent="payment gateway retry storm mitigation",
                workflow_steps=[
                    "Enable circuit breaker on payment-router-v2",
                    "Cap client retries to 3 with exponential backoff",
                ],
                resolution_summary="Mitigates cascading retry amplification",
            )
            assert pb

            run_res = await harness.run_turn(
                user_message="What is our payment gateway retry storm status and next shift work?",
                session_id="shift_current",
            )
            assert run_res.status == "completed"
            assert observed_system_prompts
            combined_sys = "\n".join(observed_system_prompts)
            # Both CompositeMemoryAdkPlugin working blocks/playbooks AND ContextHygieneAdkPlugin orientation injected
            assert "Stabilize Payment Gateway" in combined_sys
            assert "Cap retries at 3 with jitter" in combined_sys
            assert "incident_triage" in combined_sys

            dream_report = await harness.memory_bridge.run_dream_consolidation(
                app_name=harness.app_name,
                tenant_id=tenant_a_operator.tenant_id,
                wait=True,
            )
            assert isinstance(dream_report, dict)
            assert (
                harness.telemetry.metrics.get_counter(
                    "adk_harness_auto_dream_runs_total",
                    labels={"app_name": harness.app_name},
                )
                >= 1.0
            )
    finally:
        await harness.stop()


async def test_context_hygiene_clears_stale_bulky_tool_results_without_corrupting_session(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    call_counter = 0

    def fetch_large_log_chunk(chunk_index: int) -> dict[str, Any]:
        """Synthetic diagnostic tool returning a bulky 1,600-character log payload."""
        return {
            "chunk_index": chunk_index,
            "raw_log": f"LOG_CHUNK_{chunk_index}:" + ("X" * 1500),
        }

    def _decider(ins: LlmTurnInspector) -> Any:
        nonlocal call_counter
        seen = ins.count_responses_for("fetch_large_log_chunk")
        if seen < 3:
            call_counter += 1
            return make_tool_call_response("fetch_large_log_chunk", chunk_index=seen + 1)
        return make_text_response(f"Analyzed {seen} log chunks cleanly.")

    llm = ScriptedAdkLlm(_decider)
    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "hygiene_db",
        app_name="hygiene_agent",
        model=llm,
        security_config=security_config,
        preserve_recent_tool_results=1,
        max_historical_tool_chars=250,
        extra_tools=[fetch_large_log_chunk],
    )
    await harness.start(start_daemons=False)
    try:
        with principal_context(tenant_a_operator):
            res = await harness.run_turn(
                user_message="Inspect the 3 diagnostic log chunks",
                session_id="sess_hygiene",
            )
            assert res.status == "completed"
            assert call_counter == 3

            # Inspect the final LlmRequest sent to the model after 3 tool results accumulated
            final_req = llm.captured_requests[-1]
            final_inspector = LlmTurnInspector(final_req)
            frs = final_inspector.function_responses()
            assert len(frs) == 3

            # Older 2 bulky tool results were cleared into lightweight placeholders
            assert frs[0].response.get("_cleared_by_context_hygiene") is True
            assert frs[1].response.get("_cleared_by_context_hygiene") is True
            # Most recent tool result (preserve_recent_tool_results=1) kept verbatim
            assert frs[2].response.get("chunk_index") == 3
            assert len(str(frs[2].response.get("raw_log", ""))) > 1500

            assert (
                harness.telemetry.metrics.get_counter(
                    "adk_harness_context_hygiene_cleared_results_total",
                    labels={"app_name": harness.app_name},
                )
                >= 2.0
            )
    finally:
        await harness.stop()


def test_progressive_skill_registry_ignores_nas_metadata_dirs(tmp_path: Path) -> None:
    good_skill = tmp_path / "skills" / "db_failover" / "SKILL.md"
    good_skill.parent.mkdir(parents=True)
    good_skill.write_text(
        "---\nname: db_failover\ndescription: Primary failover runbook\ntags: [db, ha]\n---\nStep 1: Fence old primary.",
        encoding="utf-8",
    )

    nas_ghost = tmp_path / "skills" / ".SynologyWorkingDirectory" / "ghost" / "SKILL.md"
    nas_ghost.parent.mkdir(parents=True)
    nas_ghost.write_text("---\nname: ghost_skill\n---\nShould be ignored", encoding="utf-8")

    reg = ProgressiveSkillRegistry(skill_roots=[tmp_path / "skills"])
    listed = reg.list_skills()
    assert [s["skill_name"] for s in listed] == ["db_failover"]
    loaded = reg.load_skill("db_failover")
    assert "Fence old primary" in loaded.body_markdown
