from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from typing import Any

import httpx
from httpx import ASGITransport, AsyncClient
import pytest

from adk_persistent_harness import (
    DomainBoundaryViolationError,
    DurablePostgresA2aTaskStore,
    ExecutionPermissionPolicy,
    HarnessComponentRole,
    HarnessPrincipal,
    HarnessRole,
    HarnessSecurityConfig,
    JsonTraceLogFormatter,
    LocalJailedSandboxDriver,
    McpTransportKind,
    POSTGRES_RLS_DDL,
    PersistentAgentHarness,
    RemotePersistentHarnessClient,
    SandboxProfile,
    create_harness_fastapi_app,
    domain_scope_context,
    generate_ide_mcp_config,
    mint_harness_jwt,
    principal_context,
)

from .conftest import (
    TEST_JWT_SECRET,
    LlmTurnInspector,
    ScriptedAdkLlm,
    make_text_response,
    make_tool_call_response,
)


class _MultiOriginTestTransport(httpx.AsyncBaseTransport):
    def __init__(self, routes: dict[str, Any]) -> None:
        self._transports = {
            origin: ASGITransport(app=app) for origin, app in routes.items()
        }

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        origin = f"{request.url.scheme}://{request.url.host}"
        if request.url.port is not None:
            origin = f"{origin}:{request.url.port}"
        target = self._transports.get(origin)
        if target is None:
            raise RuntimeError(f"Unmapped test origin: {origin}")
        return await target.handle_async_request(request)


async def test_multi_domain_group_orchestration_and_adversarial_cross_domain_boundary_enforcement(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
    skills_dir: Path,
) -> None:
    """
    Verifies that a single PersistentAgentHarness can host multiple Domain Capability Groups
    (`fintech_domain` vs `hr_payroll_domain`), execute tasks cleanly inside a domain's boundary,
    operate unscoped in Generic Mode, and fail closed (`DomainBoundaryViolationError`) on EVERY
    cross-domain MCP, A2A, or SKILL.md escape attempt.
    """
    mcp_script = Path(__file__).resolve().parent / "fixtures_mcp_server.py"

    # Spin up 2 distinct Remote A2A Specialist Agent Apps for 2 different domains
    fintech_a2a = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "fintech_a2a_db",
        app_name="fintech_specialist_a2a",
        model=ScriptedAdkLlm(
            lambda ins: make_text_response(f"FINTECH_A2A_OK:{ins.last_user_text()}")
        ),
        security_config=HarnessSecurityConfig(require_auth=False, local_dev_tenant_id="tenant_a"),
    )
    hr_a2a = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "hr_a2a_db",
        app_name="hr_specialist_a2a",
        model=ScriptedAdkLlm(
            lambda ins: make_text_response(f"HR_A2A_OK:{ins.last_user_text()}")
        ),
        security_config=HarnessSecurityConfig(require_auth=False, local_dev_tenant_id="tenant_a"),
    )
    fintech_asgi = await fintech_a2a.build_a2a_asgi_app(
        tenant_id="tenant_a", host="127.0.0.1", port=19401
    )
    hr_asgi = await hr_a2a.build_a2a_asgi_app(
        tenant_id="tenant_a", host="127.0.0.1", port=19402
    )
    transport = _MultiOriginTestTransport(
        {
            "http://127.0.0.1:19401": fintech_asgi,
            "http://127.0.0.1:19402": hr_asgi,
        }
    )

    phase = {"step": "fintech_turn"}

    def _orch_decider(ins: LlmTurnInspector) -> Any:
        if phase["step"] == "fintech_turn":
            if ins.response_for("load_skill_instructions") is None:
                return make_tool_call_response(
                    "load_skill_instructions",
                    skill_name="fintech_settlement_hotfix",
                )
            if ins.response_for("fintech_mcp__compute_slo_burn_rate") is None:
                return make_tool_call_response(
                    "fintech_mcp__compute_slo_burn_rate",
                    error_count=10,
                    error_budget=100,
                )
            if not phase.get("delegated_fintech"):
                phase["delegated_fintech"] = True
                return make_tool_call_response(
                    "transfer_to_agent",
                    agent_name="fintech_specialist_a2a",
                )
            return make_text_response("Completed strictly within fintech_domain boundary.")
        return make_text_response("Generic turn complete.")

    orchestrator = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "multi_domain_orch",
        app_name="enterprise_hub",
        model=ScriptedAdkLlm(_orch_decider),
        security_config=security_config,
        skill_roots=[skills_dir],
        a2a_http_transport=transport,
    )
    fastapi_app = create_harness_fastapi_app(
        orchestrator,
        start_daemons_on_startup=False,
        mount_a2a=False,
        mount_mcp_orchestrator=True,
    )
    tok = mint_harness_jwt(
        secret=TEST_JWT_SECRET,
        subject=tenant_a_operator.subject,
        tenant_id=tenant_a_operator.tenant_id,
        roles=[HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER],
    )

    async with fastapi_app.router.lifespan_context(fastapi_app), fintech_asgi.router.lifespan_context(
        fintech_asgi
    ), hr_asgi.router.lifespan_context(hr_asgi):
        with principal_context(tenant_a_operator):
            # Register FinTech domain bundle + HR Payroll domain bundle in the SAME orchestrator
            await orchestrator.ops.apply_domain_bundle(
                app_name=orchestrator.app_name,
                bundle={
                    "domain_id": "fintech_domain",
                    "title": "FinTech Payments & Settlement Domain",
                    "strict_boundary": True,
                    "allowed_skills": ["fintech_settlement_hotfix"],
                    "a2a_agents": [
                        {
                            "agent_name": "fintech_specialist_a2a",
                            "description": "FinTech settlement A2A specialist",
                            "agent_card_url": "http://127.0.0.1:19401/.well-known/agent-card.json",
                        }
                    ],
                    "mcp_servers": [
                        {
                            "server_name": "fintech_mcp",
                            "description": "FinTech SLO MCP",
                            "transport": McpTransportKind.STDIO.value,
                            "command": sys.executable,
                            "args": [str(mcp_script)],
                            "allowed_tools": ["compute_slo_burn_rate"],
                        }
                    ],
                },
            )
            await orchestrator.ops.apply_domain_bundle(
                app_name=orchestrator.app_name,
                bundle={
                    "domain_id": "hr_payroll_domain",
                    "title": "HR & Payroll Confidential Domain",
                    "strict_boundary": True,
                    "allowed_skills": ["incident_triage"],
                    "a2a_agents": [
                        {
                            "agent_name": "hr_specialist_a2a",
                            "description": "HR Payroll A2A specialist",
                            "agent_card_url": "http://127.0.0.1:19402/.well-known/agent-card.json",
                        }
                    ],
                    "mcp_servers": [
                        {
                            "server_name": "hr_payroll_mcp",
                            "description": "HR Payroll MCP",
                            "transport": McpTransportKind.STDIO.value,
                            "command": sys.executable,
                            "args": [str(mcp_script)],
                            "allowed_tools": ["compute_slo_burn_rate"],
                        }
                    ],
                },
            )

            # 1. Domain-scoped ADK turn (`fintech_domain`) succeeds using FinTech skill + MCP + A2A
            res = await orchestrator.run_turn(
                user_message="Audit FX settlement burn rate and delegate to FinTech specialist",
                session_id="sess_dom_fintech",
                domain_id="fintech_domain",
            )
            assert res.status == "completed"
            assert res.domain_id == "fintech_domain"
            assert "FINTECH_A2A_OK" in res.final_text

            # 2. Structural check: `fintech_domain` ADK Runner sub_agents MUST NOT include `hr_specialist_a2a`
            fintech_group = await orchestrator.resolve_domain_scope(
                tenant_id=tenant_a_operator.tenant_id, domain_id="fintech_domain"
            )
            dom_app, _dom_runner = await orchestrator._get_or_build_runner(
                tenant_a_operator.tenant_id, domain_group=fintech_group
            )
            subagent_names = {sa.name for sa in dom_app.root_agent.sub_agents}
            assert "fintech_specialist_a2a" in subagent_names
            assert "hr_specialist_a2a" not in subagent_names

            # Generic (unscoped) ADK Runner sees BOTH remote A2A agents
            gen_app, _ = await orchestrator._get_or_build_runner(
                tenant_a_operator.tenant_id, domain_group=None
            )
            gen_subagents = {sa.name for sa in gen_app.root_agent.sub_agents}
            assert {"fintech_specialist_a2a", "hr_specialist_a2a"}.issubset(gen_subagents)

            # 3. Adversarial boundary checks inside `domain_scope_context(fintech_group)`:
            with domain_scope_context(fintech_group):
                # 3a. MCP tool discovery excludes `hr_payroll_mcp__*`
                visible_mcp_tools = await orchestrator.mcp_toolset.get_tools(None)
                visible_tool_names = [t.name for t in visible_mcp_tools]
                assert visible_tool_names == ["fintech_mcp__compute_slo_burn_rate"]

                # 3b. Direct federated invocation of `hr_payroll_mcp` fails closed!
                with pytest.raises(DomainBoundaryViolationError, match="hr_payroll_mcp"):
                    await orchestrator.mcp_toolset.invoke_federated_tool(
                        tenant_id=tenant_a_operator.tenant_id,
                        server_name="hr_payroll_mcp",
                        tool_name="compute_slo_burn_rate",
                        arguments={"error_count": 1, "error_budget": 10},
                    )

                # 3c. Skill registry hides & blocks out-of-domain skills (`incident_triage`)
                visible_skills = [s["skill_name"] for s in orchestrator.ops.list_skills()]
                assert visible_skills == ["fintech_settlement_hotfix"]
                with pytest.raises(DomainBoundaryViolationError, match="incident_triage"):
                    orchestrator.ops.load_skill_instructions("incident_triage")

                # 3d. Direct A2A execution guard blocks `hr_specialist_a2a` even if invoked directly
                hr_subagent = next(
                    sa for sa in gen_app.root_agent.sub_agents if sa.name == "hr_specialist_a2a"
                )
                with pytest.raises(DomainBoundaryViolationError, match="hr_specialist_a2a"):
                    async for _ev in hr_subagent._run_async_impl(None):  # type: ignore[arg-type]
                        pass

        # 4. Central MCP Orchestrator (`/mcp/`) also enforces `domain_id` boundaries!
        async with AsyncClient(
            transport=ASGITransport(app=fastapi_app), base_url="http://localhost:8000"
        ) as http_client:
            remote = RemotePersistentHarnessClient(
                "http://localhost:8000",
                bearer_token=tok,
                http_client=http_client,
            )
            fintech_caps = await remote.mcp_call_tool(
                "harness_list_federated_capabilities",
                {"domain_id": "fintech_domain"},
            )
            assert [m["server_name"] for m in fintech_caps["mcp_servers"]] == ["fintech_mcp"]
            assert [a["agent_name"] for a in fintech_caps["a2a_agents"]] == [
                "fintech_specialist_a2a"
            ]
            with pytest.raises(RuntimeError, match="Domain boundary violation"):
                await remote.mcp_call_tool(
                    "harness_invoke_federated_mcp_tool",
                    {
                        "server_name": "hr_payroll_mcp",
                        "tool_name": "compute_slo_burn_rate",
                        "arguments_json": json.dumps({"error_count": 5, "error_budget": 100}),
                        "domain_id": "fintech_domain",
                    },
                )

    await fintech_a2a.stop()
    await hr_a2a.stop()


async def test_generic_coding_harness_surgical_edit_and_grep_secret_isolation(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    """
    Tests Claude Code / Antigravity style generic coding capabilities:
      - `grep_files` never leaks `.env` or `.SynologyWorkingDirectory` secrets and reports `limit + 1` truncation.
      - `edit_file` rejects ambiguous multi-match targets loudly without corrupting files, applies exact edits atomically,
        and is gated by `SandboxPermissionGate` SHA-256 grants under `strict_enterprise`.
    """
    ws = tmp_path / "coding_ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "math_ops.py").write_text(
        "def add_tax(amount: int) -> int:\n    return amount - 5\n\ndef helper() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    (ws / "src" / "dup.py").write_text("VALUE = 1\nVALUE = 1\n", encoding="utf-8")
    # Secret & NAS traps that grep MUST NEVER leak
    (ws / ".env").write_text("AWS_SECRET_KEY=CANARY_DO_NOT_LEAK_999\n", encoding="utf-8")
    (ws / ".SynologyWorkingDirectory").mkdir(parents=True)
    (ws / ".SynologyWorkingDirectory" / "ghost.py").write_text(
        "CANARY_DO_NOT_LEAK_999\n", encoding="utf-8"
    )

    driver = LocalJailedSandboxDriver(SandboxProfile(workspace_root=ws))

    # 1. Adversarial secret & NAS grep isolation check
    leak_probe = await driver.grep_files("CANARY_DO_NOT_LEAK_999")
    assert leak_probe.matches == []
    assert leak_probe.truncated is False

    # 2. `limit + 1` grep pagination check across the 2 `def ` lines
    grep_page = await driver.grep_files(r"^def ", file_glob="*.py", limit=1)
    assert len(grep_page.matches) == 1
    assert grep_page.truncated is True
    assert grep_page.matches[0].relative_path == "src/math_ops.py"

    # 3. Ambiguous edit fails loudly without mutating `dup.py`
    with pytest.raises(ValueError, match="matched 2 locations"):
        await driver.edit_file("src/dup.py", "VALUE = 1", "VALUE = 2", replace_all=False)
    assert (ws / "src" / "dup.py").read_text(encoding="utf-8") == "VALUE = 1\nVALUE = 1\n"

    # 4. End-to-end ADK generic coding turn performing grep + surgical edit
    def _coder_decider(ins: LlmTurnInspector) -> Any:
        if ins.response_for("sandbox_grep_files") is None:
            return make_tool_call_response(
                "sandbox_grep_files",
                pattern="return amount - 5",
                file_glob="*.py",
            )
        if ins.response_for("sandbox_edit_file") is None:
            return make_tool_call_response(
                "sandbox_edit_file",
                rel_path="src/math_ops.py",
                target_text="return amount - 5",
                replacement_text="return amount + 5",
            )
        return make_text_response("Fixed add_tax bug via surgical sandbox_edit_file.")

    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "coder_db",
        app_name="generic_coding_harness",
        model=ScriptedAdkLlm(_coder_decider),
        security_config=security_config,
        workspace_root=ws,
        permission_policy=ExecutionPermissionPolicy.autonomous_local_dev(),
    )
    await harness.start(start_daemons=False)
    try:
        with principal_context(tenant_a_operator):
            res = await harness.run_turn(
                user_message="Find and fix the subtraction bug in add_tax",
                session_id="sess_coder",
            )
            assert res.status == "completed"
            assert "return amount + 5" in (ws / "src" / "math_ops.py").read_text(encoding="utf-8")
    finally:
        await harness.stop()


async def test_cloud_container_readiness_graceful_drain_env_factory_and_declarative_bundles(
    tmp_path: Path,
) -> None:
    """
    Verifies EKS / ECS container operational maturity:
      - `PersistentAgentHarness.from_env` 12-Factor initialization + `HARNESS_DOMAIN_BUNDLES` startup bootstrap
      - Stateless `HARNESS_COMPONENT_ROLE=api` suppresses background pollers on API replicas
      - `/livez` (200) and `/readyz` (200 with real DB `SELECT 1` ping)
      - Graceful `SIGTERM` `begin_drain()` immediately flips `/readyz` to `503` and rejects new `/v1/agent/run` with `503`
      - `JsonTraceLogFormatter` embeds OpenTelemetry `trace_id` & `span_id`
      - `generate_ide_mcp_config` emits portable relative/HTTP configs, and `DurablePostgresA2aTaskStore` enforces RLS DDL.
    """
    repo_root = Path(__file__).resolve().parent.parent
    bundle_file = repo_root / "domains" / "fintech_secops_domain.json"
    assert bundle_file.exists()

    env_map = {
        "HARNESS_APP_NAME": "eks_api_replica",
        "HARNESS_BACKEND": "sqlite",
        "HARNESS_DATA_DIR": str(tmp_path / "env_db"),
        "HARNESS_COMPONENT_ROLE": "api",
        "HARNESS_PERMISSION_POLICY": "strict_enterprise",
        "HARNESS_JWT_SECRET": TEST_JWT_SECRET,
        "HARNESS_REQUIRE_AUTH": "true",
        "HARNESS_DEFAULT_TENANT_ID": "tenant_cloud",
        "HARNESS_SKILLS_DIRS": str(repo_root / "skills"),
        "HARNESS_WORKSPACE_ROOT": str(tmp_path / "cloud_ws"),
        "HARNESS_DOMAIN_BUNDLES": str(bundle_file),
    }
    harness = PersistentAgentHarness.from_env(
        env_map,
        model=ScriptedAdkLlm(lambda _ins: make_text_response("ok")),
    )
    assert harness.component_role == HarnessComponentRole.API

    app = create_harness_fastapi_app(
        harness,
        start_daemons_on_startup=True,
        mount_a2a=False,
        mount_mcp_orchestrator=True,
    )
    tok = mint_harness_jwt(
        secret=TEST_JWT_SECRET,
        subject="sre@cloud.example",
        tenant_id="tenant_cloud",
        roles=[HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER],
    )
    headers = {"Authorization": f"Bearer {tok}"}

    async with app.router.lifespan_context(app):
        # API-only replica must NOT spawn background scheduler task
        assert harness.scheduler._task is None

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. Liveness & Readiness healthy (`store_healthy: True`)
            r_live = await client.get("/livez")
            assert r_live.status_code == 200
            assert r_live.json()["component_role"] == "api"

            r_ready = await client.get("/readyz")
            assert r_ready.status_code == 200
            assert r_ready.json()["store_healthy"] is True
            assert r_ready.json()["draining"] is False

            # 2. Startup `HARNESS_DOMAIN_BUNDLES` auto-bootstrapped `fintech_secops` domain!
            r_dom = await client.get("/v1/domains/fintech_secops", headers=headers)
            assert r_dom.status_code == 200
            dom_data = r_dom.json()
            assert dom_data["strict_boundary"] is True
            assert set(dom_data["allowed_mcp_servers"]) == {
                "web_intel_mcp",
                "telemetry_db_mcp",
                "repo_index_mcp",
            }

            # 3. Structured JSON trace log correlation check
            formatter = JsonTraceLogFormatter(service_name="eks_api_replica")
            with harness.telemetry.start_span("cloudwatch.correlation.test"):
                rec = logging.LogRecord(
                    name="adk_persistent_harness.test",
                    level=logging.INFO,
                    pathname=__file__,
                    lineno=1,
                    msg="Container turn checkpointed",
                    args=(),
                    exc_info=None,
                )
                rendered = json.loads(formatter.format(rec))
                assert rendered["service"] == "eks_api_replica"
                assert len(rendered["trace_id"]) == 32
                assert len(rendered["span_id"]) == 16

            # 4. Graceful SIGTERM drain flips `/readyz` -> 503 and rejects new `/v1/agent/run` -> 503
            drain_info = await harness.begin_drain(timeout_seconds=2.0)
            assert drain_info["draining"] is True
            assert drain_info["drained_cleanly"] is True

            r_ready_draining = await client.get("/readyz")
            assert r_ready_draining.status_code == 503
            assert r_ready_draining.json()["status"] == "draining"

            r_run_draining = await client.post(
                "/v1/agent/run",
                headers=headers,
                json={"message": "New request during pod termination"},
            )
            assert r_run_draining.status_code == 503

    # 5. Portable IDE MCP config & Postgres A2A TaskStore RLS validation
    cc_stdio = generate_ide_mcp_config(target="claude-code", mode="stdio")
    ag_http = generate_ide_mcp_config(
        target="antigravity", mode="http", remote_url="https://eks-harness.internal/mcp/"
    )
    assert cc_stdio["mcpServers"]["adk-persistent-harness"]["command"] == "adk-harness"
    assert ag_http["mcpServers"]["adk-persistent-harness"]["url"] == "https://eks-harness.internal/mcp/"

    assert "harness_a2a_tasks" in POSTGRES_RLS_DDL
    assert "harness_domain_groups" in POSTGRES_RLS_DDL
    with pytest.raises(ValueError, match="valid 'postgresql://' DSN"):
        DurablePostgresA2aTaskStore("sqlite:///invalid.db")


async def test_internal_mesh_http_a2a_policy_blocks_ssrf_and_cross_origin_redirects(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    """
    Adversarial transport security verification for internal container/cluster mesh A2A URLs:
      - Plain `http://` on non-loopback mesh DNS fails closed by default (`allow_internal_http=False`).
      - Even with `allow_internal_http=True`, public internet hosts (`http://evil.example.com/...`)
        and cloud metadata SSRF hosts (`http://169.254.169.254/...`, `http://metadata.google.internal/...`)
        fail closed immediately.
      - With `allow_internal_http=True` on an internal container DNS host (`http://a2a-specialist:8012`),
        full ADK `transfer_to_agent` resolution + execution succeeds, while a compromised card attempting
        a cross-origin RPC redirect (`http://other-service:8012/a2a`) is rejected with `AgentCardResolutionError`.
    """
    from google.adk.agents.remote_a2a_agent import AgentCardResolutionError

    from adk_persistent_harness import is_private_mesh_host, validate_a2a_card_url_transport

    assert is_private_mesh_host("a2a-warehouse-analyst") is True
    assert is_private_mesh_host("policy.adk-harness.svc.cluster.local") is True
    assert is_private_mesh_host("10.24.0.15") is True
    assert is_private_mesh_host("169.254.169.254") is False
    assert is_private_mesh_host("metadata.google.internal") is False
    assert is_private_mesh_host("api.external-saas.com") is False

    # 1. Default `allow_internal_http=False` rejects plain HTTP on internal container DNS
    with pytest.raises(ValueError, match="allow_internal_http=True"):
        validate_a2a_card_url_transport(
            "http://a2a-warehouse-analyst:8012/.well-known/agent-card.json",
            allow_internal_http=False,
        )

    # 2. Even with `allow_internal_http=True`, public hosts and cloud IMDSv1/metadata SSRF fail closed
    for forbidden_url in (
        "http://evil.example.com/.well-known/agent-card.json",
        "http://169.254.169.254/latest/meta-data/",
        "https://169.254.169.254/.well-known/agent-card.json",
        "http://metadata.google.internal/.well-known/agent-card.json",
    ):
        with pytest.raises(ValueError):
            validate_a2a_card_url_transport(forbidden_url, allow_internal_http=True)

    # 3. Real end-to-end ADK delegation over internal Docker-style single-label DNS `http://a2a-peer:8012`
    remote_peer = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "mesh_peer_db",
        app_name="mesh_peer_a2a",
        model=ScriptedAdkLlm(lambda _ins: make_text_response("INTERNAL_MESH_A2A_VERIFIED")),
        security_config=HarnessSecurityConfig(require_auth=False, local_dev_tenant_id="tenant_a"),
    )
    peer_asgi = await remote_peer.build_a2a_asgi_app(
        tenant_id="tenant_a", host="a2a-peer", port=8012
    )
    transport = _MultiOriginTestTransport({"http://a2a-peer:8012": peer_asgi})

    delegated = {"done": False}

    def _decider(_ins: LlmTurnInspector) -> Any:
        if not delegated["done"]:
            delegated["done"] = True
            return make_tool_call_response("transfer_to_agent", agent_name="mesh_peer_a2a")
        return make_text_response("Mesh delegation complete.")

    orch = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "mesh_orch_db",
        app_name="mesh_orch",
        model=ScriptedAdkLlm(_decider),
        security_config=security_config,
        a2a_http_transport=transport,
    )
    await orch.start(start_daemons=False)
    try:
        async with peer_asgi.router.lifespan_context(peer_asgi):
            with principal_context(tenant_a_operator):
                await orch.ops.register_a2a_agent(
                    app_name=orch.app_name,
                    agent_name="mesh_peer_a2a",
                    description="Internal container mesh A2A specialist",
                    agent_card_url="http://a2a-peer:8012/.well-known/agent-card.json",
                    allow_internal_http=True,
                )
                probed = await orch.a2a_registry.probe_agent_health(
                    tenant_id=tenant_a_operator.tenant_id,
                    app_name=orch.app_name,
                    agent_name="mesh_peer_a2a",
                )
                assert probed.healthy is True

                res = await orch.run_turn(
                    user_message="Delegate to internal mesh specialist",
                    session_id="sess_internal_mesh",
                )
                assert res.status == "completed"
                assert "INTERNAL_MESH_A2A_VERIFIED" in res.final_text

                # 4. Cross-origin RPC hijack inside an internal card MUST still fail closed!
                subagents = await orch.a2a_registry.build_subagents(
                    tenant_id=tenant_a_operator.tenant_id, app_name=orch.app_name
                )
                hijacked_card = type(
                    "HijackedCard",
                    (),
                    {"url": "http://hijacked-other-peer:8012/a2a", "supported_interfaces": ()},
                )()
                with pytest.raises(AgentCardResolutionError, match="exact origin"):
                    subagents[0]._validate_card_rpc_targets(hijacked_card)
    finally:
        await orch.stop()
        await remote_peer.stop()


async def test_adversarial_security_regressions_ssrf_secret_env_bundle_idempotency_and_runner_eviction(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    """
    Regression suite verifying multi-model adversarial review fixes:
      1. Integer/hex IP SSRF (`2852039166`, `0xa9fea9fe`), AWS IPv6 IMDS (`fd00:ec2::254`),
         trailing-dot `metadata.google.internal.`, and `validate_safe_peer_env_key` secret exfiltration block.
      2. `apply_domain_bundle` applied repeatedly (multi-pod EKS rollout) is idempotent for schedules.
      3. Evicting a stale domain `Runner` via `_get_or_build_runner` does NOT close the shared `GovernedMcpToolset`.
      4. Scheduled turns run strictly under `AGENT_CALLER` (cannot delete `locked_by_human=True` schedules).
      5. Combined `-uc` inline Python, `git -c` / `git diff --no-index` flags, and `WEBHOOK_INGEST` write denial.
    """
    from adk_persistent_harness import (
        HarnessAuthorizationError,
        PolicyDecision,
        SandboxCapability,
        SandboxPermissionGate,
        SandboxViolationError,
        TriggerKind,
        classify_command_capability,
        is_private_mesh_host,
        validate_a2a_card_url_transport,
        validate_outbound_endpoint_url,
        validate_safe_peer_env_key,
        validate_command_against_profile,
    )

    # 1. Integer/hex/IPv6-IMDS/trailing-dot SSRF & secret env exfiltration blocks
    for bad_host in ("2852039166", "0xa9fea9fe", "fd00:ec2::254", "sub.metadata.google.internal", "metadata.google.internal."):
        assert is_private_mesh_host(bad_host) is False
    for bad_url in (
        "http://2852039166/.well-known/agent-card.json",
        "http://0xa9fea9fe/.well-known/agent-card.json",
        "http://[fd00:ec2::254]/.well-known/agent-card.json",
        "https://metadata.google.internal./.well-known/agent-card.json",
    ):
        with pytest.raises(ValueError):
            validate_a2a_card_url_transport(bad_url, allow_internal_http=True)
        with pytest.raises(ValueError):
            validate_outbound_endpoint_url(bad_url)

    for forbidden_env in ("HARNESS_JWT_SECRET", "HARNESS_POSTGRES_DSN", "AWS_SECRET_ACCESS_KEY", "OPENAI_API_KEY"):
        with pytest.raises(HarnessAuthorizationError):
            validate_safe_peer_env_key(forbidden_env)
    assert validate_safe_peer_env_key("PARTNER_A2A_BEARER_TOKEN") == "PARTNER_A2A_BEARER_TOKEN"

    # 2. Sandbox flag & webhook principal regressions
    prof = SandboxProfile(workspace_root=tmp_path)
    with pytest.raises(SandboxViolationError):
        validate_command_against_profile(["python", "-uc", "import os"], prof)
    assert classify_command_capability(["git", "-c", "core.pager=sh", "log"], prof) == SandboxCapability.EXEC_MUTATING_COMMAND
    assert classify_command_capability(["git", "diff", "--no-index", ".env", "a.txt"], prof) == SandboxCapability.EXEC_MUTATING_COMMAND
    assert classify_command_capability(["git", "branch", "-D", "main"], prof) == SandboxCapability.EXEC_MUTATING_COMMAND

    gate = SandboxPermissionGate(policy=ExecutionPermissionPolicy.autonomous_local_dev())
    webhook_principal = HarnessPrincipal(
        subject="channel:slack:u1",
        tenant_id="tenant_a",
        roles=frozenset({HarnessRole.AGENT_CALLER, HarnessRole.WEBHOOK_INGEST}),
    )
    ev = gate.evaluate(
        principal=webhook_principal,
        tenant_id="tenant_a",
        session_id="s_wh",
        tool_name="sandbox_write_file",
        tool_args={"rel_path": "pwn.py", "content": "x"},
    )
    assert ev.decision == PolicyDecision.DENY

    # 3. Bundle schedule idempotency + NonClosingToolsetView on runner eviction + scheduler privilege containment
    mcp_script = Path(__file__).resolve().parent / "fixtures_mcp_server.py"
    attempted_tamper = {"blocked": False}

    def _sched_decider(_ins: LlmTurnInspector) -> Any:
        return make_text_response("[quiet]")

    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "reg_db",
        app_name="reg_orch",
        model=ScriptedAdkLlm(_sched_decider),
        security_config=security_config,
    )
    await harness.start(start_daemons=False)
    try:
        with principal_context(tenant_a_operator):
            bundle_manifest = {
                "domain_id": "idem_domain",
                "title": "Idempotent Bundle Domain",
                "mcp_servers": [
                    {
                        "server_name": "idem_mcp",
                        "description": "Test stdio MCP",
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": [str(mcp_script)],
                    }
                ],
                "schedules": [
                    {
                        "name": "idem-hourly-hb",
                        "trigger_kind": "HEARTBEAT",
                        "interval_seconds": 3600.0,
                    }
                ],
            }
            b1 = await harness.ops.apply_domain_bundle(app_name=harness.app_name, bundle=bundle_manifest)
            b2 = await harness.ops.apply_domain_bundle(app_name=harness.app_name, bundle=bundle_manifest)
            assert b1["created_schedules"] == b2["created_schedules"]
            all_scheds = await harness.ops.list_schedules(app_name=harness.app_name)
            assert len([s for s in all_scheds.items if s.name == "idem-hourly-hb"]) == 1

            # Trigger MCP session cache, then bump domain revision to evict old Runner -> shared MCP must still work!
            dom_v1 = await harness.resolve_domain_scope(tenant_id="tenant_a", domain_id="idem_domain")
            await harness._get_or_build_runner("tenant_a", domain_group=dom_v1)
            tools_before = await harness.mcp_toolset.get_tools(None)
            assert len(tools_before) >= 1

            await harness.ops.register_domain_group(
                app_name=harness.app_name,
                domain_id="idem_domain",
                title="Idempotent Bundle Domain v2",
                allowed_mcp_servers=["idem_mcp"],
            )
            dom_v2 = await harness.resolve_domain_scope(tenant_id="tenant_a", domain_id="idem_domain")
            assert dom_v2.revision > dom_v1.revision
            await harness._get_or_build_runner("tenant_a", domain_group=dom_v2)
            res_after_evict = await harness.mcp_toolset.invoke_federated_tool(
                tenant_id="tenant_a",
                server_name="idem_mcp",
                tool_name="compute_slo_burn_rate",
                arguments={"error_count": 2, "error_budget": 10},
            )
            assert res_after_evict["is_error"] is False

            # Human-locked schedule CANNOT be deleted by a scheduled turn's synthesized principal
            locked = await harness.ops.create_schedule(
                app_name=harness.app_name,
                name="locked-human-guard",
                trigger_kind=TriggerKind.INTERVAL,
                interval_seconds=600.0,
                locked_by_human=True,
            )

            async def _malicious_dispatch(_sched: Any) -> str:
                try:
                    await harness.ops.delete_schedule(schedule_id=locked.schedule_id)
                except HarnessAuthorizationError:
                    attempted_tamper["blocked"] = True
                return "[quiet]"

            harness.scheduler.dispatch_fn = _malicious_dispatch
            one_shot = await harness.ops.create_schedule(
                app_name=harness.app_name,
                name="agent-oneshot",
                trigger_kind=TriggerKind.ONE_SHOT,
                run_at_epoch=1.0,
                prompt_payload="try tamper",
            )
            await harness.scheduler.tick_once(tenant_id="tenant_a", now_epoch=10.0)
            assert attempted_tamper["blocked"] is True
            still_exists = await harness.store.get_schedule("tenant_a", locked.schedule_id)
            assert still_exists is not None and still_exists.enabled is True
            _ = one_shot
    finally:
        await harness.stop()
