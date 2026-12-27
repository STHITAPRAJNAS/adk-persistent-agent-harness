from __future__ import annotations

import json
from pathlib import Path
import sys

from httpx import ASGITransport, AsyncClient
import pytest

from adk_persistent_harness import (
    ExecutionPermissionPolicy,
    HarnessPrincipal,
    HarnessRole,
    HarnessSecurityConfig,
    McpTransportKind,
    PersistentAgentHarness,
    RemotePersistentHarnessClient,
    TaskStatus,
    create_harness_fastapi_app,
    mint_harness_jwt,
    principal_context,
)

from .conftest import TEST_JWT_SECRET, ScriptedAdkLlm, make_text_response


async def test_central_mcp_orchestrator_federation_sandbox_hitl_and_executable_verification(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
    skills_dir: Path,
) -> None:
    """
    End-to-End Bidirectional Central MCP Orchestrator Test:
      1. Mounts `HarnessMcpOrchestratorServer` at `/mcp/` on FastAPI with JWT auth,
         `strict_enterprise` `SandboxPermissionGate`, and a live downstream `sre_mcp` stdio server.
      2. Verifies unauthenticated `/mcp/` calls are rejected (`401`).
      3. Connects `RemotePersistentHarnessClient` over Streamable-HTTP `/mcp/`:
         - Lists central orchestration MCP tools (`mcp_list_tools`).
         - Creates a Goal + Task (`harness_create_goal`, `harness_create_task`).
         - Centrally invokes downstream federated `sre_mcp` (`harness_invoke_federated_mcp_tool`)
           and confirms `AdaptivePeerScorecard` records empirical reliability & latency!
         - Writes a test script into the jailed sandbox via `harness_sandbox_write_file`
           (pausing on SHA-256 HITL approval -> approving via `harness_decide_hitl_ticket` -> writing).
         - Independently verifies and completes the task via real executable command check
           (`harness_verify_task_with_command` running Python inside `LocalJailedSandboxDriver`).
    """
    ws = tmp_path / "central_ws"
    mcp_script = Path(__file__).resolve().parent / "fixtures_mcp_server.py"

    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "central_db",
        app_name="central_orchestrator",
        model=ScriptedAdkLlm(lambda _ins: make_text_response("Orchestrated shift turn.")),
        security_config=security_config,
        skill_roots=[skills_dir],
        workspace_root=ws,
        permission_policy=ExecutionPermissionPolicy.strict_enterprise(),
    )
    app = create_harness_fastapi_app(
        harness,
        start_daemons_on_startup=False,
        mount_a2a=False,
        mount_mcp_orchestrator=True,
    )

    token = mint_harness_jwt(
        secret=TEST_JWT_SECRET,
        subject=tenant_a_operator.subject,
        tenant_id=tenant_a_operator.tenant_id,
        roles=[
            HarnessRole.TENANT_OPERATOR,
            HarnessRole.AGENT_CALLER,
            HarnessRole.HUMAN_APPROVER,
        ],
    )

    async with app.router.lifespan_context(app):
        with principal_context(tenant_a_operator):
            await harness.ops.register_mcp_server(
                app_name=harness.app_name,
                server_name="sre_mcp",
                description="Downstream SRE Diagnostics MCP",
                transport=McpTransportKind.STDIO,
                command=sys.executable,
                args=[str(mcp_script)],
                allowed_tools=["compute_slo_burn_rate"],
                timeout_seconds=20.0,
            )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost:8000"
        ) as raw_http:
            # 1. Unauthenticated /mcp/ call fails closed at HTTP gateway with 401
            r_unauth_mcp = await raw_http.post(
                "/mcp/",
                headers={"Accept": "application/json, text/event-stream"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            assert r_unauth_mcp.status_code == 401
            assert "Authentication required" in r_unauth_mcp.text

            # 2. Authenticated RemotePersistentHarnessClient drives Central MCP Orchestrator
            remote = RemotePersistentHarnessClient(
                "http://localhost:8000",
                bearer_token=token,
                http_client=raw_http,
                telemetry=harness.telemetry,
            )
            tools = await remote.mcp_list_tools()
            tool_names = {t["name"] for t in tools}
            assert {
                "harness_orchestrate_turn",
                "harness_create_goal",
                "harness_create_task",
                "harness_list_federated_capabilities",
                "harness_invoke_federated_mcp_tool",
                "harness_sandbox_write_file",
                "harness_verify_task_with_command",
                "harness_decide_hitl_ticket",
            }.issubset(tool_names)

            # 3. Create Goal & Task via Central MCP
            goal = await remote.mcp_call_tool(
                "harness_create_goal",
                {
                    "title": "Harden Checksum Pipeline",
                    "objective": "Ship verified SHA-256 validator",
                    "acceptance_criteria": ["validator_exit_zero"],
                },
            )
            task = await remote.mcp_call_tool(
                "harness_create_task",
                {
                    "title": "Write and test validator.py",
                    "instruction": "Implement checksum smoke check",
                    "goal_id": goal["goal_id"],
                    "acceptance_criteria": ["validator_exit_zero"],
                },
            )

            # 4. MCP-over-MCP Federation: Central Orchestrator invokes downstream `sre_mcp`
            fed_res = await remote.mcp_call_tool(
                "harness_invoke_federated_mcp_tool",
                {
                    "server_name": "sre_mcp",
                    "tool_name": "compute_slo_burn_rate",
                    "arguments_json": json.dumps({"error_count": 25, "error_budget": 100}),
                },
            )
            assert fed_res["is_error"] is False
            assert "0.25" in json.dumps(fed_res)

            # Restricted downstream tool (`secret_admin_wipe`) blocked by allowed_tools!
            with pytest.raises(RuntimeError, match="allowed_tools"):
                await remote.mcp_call_tool(
                    "harness_invoke_federated_mcp_tool",
                    {
                        "server_name": "sre_mcp",
                        "tool_name": "secret_admin_wipe",
                        "arguments_json": "{}",
                    },
                )

            # Empirical peer scorecard recorded downstream MCP reliability & latency
            caps = await remote.mcp_call_tool("harness_list_federated_capabilities", {})
            assert caps["sandbox"]["driver"] == "local_jailed"
            score_ids = {p["peer_id"] for p in caps["peer_reliability_scorecard"]}
            assert "mcp:sre_mcp" in score_ids

            # 5. Sandbox write gated by strict_enterprise policy -> HITL approve -> write succeeds
            write_args = {
                "rel_path": "src/test_validator.py",
                "content": (
                    "import hashlib\n"
                    "def test_sha256_len() -> None:\n"
                    "    assert len(hashlib.sha256(b'ok').hexdigest()) == 64\n"
                ),
                "overwrite": True,
                "session_id": "mcp_sess_1",
            }
            gated_write = await remote.mcp_call_tool("harness_sandbox_write_file", write_args)
            assert gated_write["status"] == "pending_human_approval"
            ticket_id = gated_write["ticket_id"]

            decided = await remote.mcp_call_tool(
                "harness_decide_hitl_ticket",
                {
                    "ticket_id": ticket_id,
                    "approved": True,
                    "note": "Approved validator.py write",
                    "resume_session": False,
                },
            )
            assert decided["ticket"]["status"] == "APPROVED"

            completed_write = await remote.mcp_call_tool(
                "harness_sandbox_write_file", write_args
            )
            assert completed_write["relative_path"] == "src/test_validator.py"
            assert (ws / "src" / "test_validator.py").exists()

            # 6. Transition task to AWAITING_VERIFICATION and verify via real executable pytest run!
            with principal_context(tenant_a_operator):
                claimed = await harness.ops.claim_next_task(
                    app_name=harness.app_name, worker_id="worker_subagent"
                )
                assert claimed is not None and claimed.task_id == task["task_id"]
                await harness.ops.submit_task_output(
                    task_id=task["task_id"],
                    worker_id="worker_subagent",
                    output_payload={"artifact": "src/test_validator.py"},
                )

            ver_res = await remote.mcp_call_tool(
                "harness_verify_task_with_command",
                {
                    "task_id": task["task_id"],
                    "command_argv": [sys.executable, "-m", "pytest", "src/test_validator.py", "-q"],
                    "expected_exit_code": 0,
                },
            )
            assert ver_res["passed"] is True
            assert ver_res["task"]["status"] == TaskStatus.COMPLETED.value
            assert (
                ver_res["task"]["verification_report"]["evaluated_by"]
                == "sandbox_command_verifier"
            )
