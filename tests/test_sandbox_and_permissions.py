from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
from typing import Any

import pytest

from adk_persistent_harness import (
    DockerContainerSandboxDriver,
    ExecutionPermissionPolicy,
    HarnessPrincipal,
    HarnessSecurityConfig,
    LocalJailedSandboxDriver,
    PersistentAgentHarness,
    SandboxProfile,
    SandboxViolationError,
    principal_context,
)

from .conftest import (
    LlmTurnInspector,
    ScriptedAdkLlm,
    make_text_response,
    make_tool_call_response,
)


async def test_local_jailed_sandbox_blocks_traversal_symlinks_secrets_and_scrubs_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "jailed_ws"
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")

    profile = SandboxProfile(
        workspace_root=ws,
        writable_subdirs=("src", "scratch"),
        max_output_bytes=180,
        timeout_seconds=5.0,
    )
    driver = LocalJailedSandboxDriver(profile)

    # 1. Path traversal, absolute paths, protected files, and write-subdir jail
    with pytest.raises(SandboxViolationError, match="traversal|outside"):
        await driver.read_file("../outside_secret.txt")

    with pytest.raises(SandboxViolationError, match="Absolute path"):
        await driver.read_file(str(outside))

    with pytest.raises(SandboxViolationError, match="protected path"):
        await driver.write_file("src/.env", "API_KEY=leak")

    with pytest.raises(SandboxViolationError, match="protected path"):
        await driver.read_file(".git/config")

    with pytest.raises(SandboxViolationError, match="writable_subdirs"):
        await driver.write_file("docs/unauthorized.md", "nope")

    # Symlink escape check (executed whenever host OS grants symlink creation)
    symlink_path = ws / "src" / "escape_link.txt"
    symlink_path.parent.mkdir(parents=True, exist_ok=True)
    symlink_created = False
    try:
        os.symlink(outside, symlink_path)
        symlink_created = True
    except OSError:
        symlink_created = False
    if symlink_created:
        with pytest.raises(SandboxViolationError, match="outside workspace root"):
            await driver.read_file("src/escape_link.txt")
        symlink_path.unlink()

    # 2. Disallowed binaries, inline `python -c`, and network git commands fail closed
    with pytest.raises(SandboxViolationError, match="allowed_binaries"):
        await driver.exec_command(["curl", "https://example.com"])

    with pytest.raises(SandboxViolationError, match="Inline Python"):
        await driver.exec_command([sys.executable, "-c", "print(1)"])

    with pytest.raises(SandboxViolationError, match="NETWORK_EGRESS"):
        await driver.exec_command(["git", "push", "origin", "main"])

    # 3. Secret scrubbing + limit+1 stdout truncation
    monkeypatch.setenv("HARNESS_JWT_SECRET", "super-sensitive-jwt-secret-do-not-leak")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-sensitive-cloud-key")

    probe_script = (
        "import json, os\n"
        "payload = {\n"
        "    'jwt': os.environ.get('HARNESS_JWT_SECRET'),\n"
        "    'gkey': os.environ.get('GOOGLE_API_KEY'),\n"
        "    'tmp_inside': '.sandbox_tmp' in os.environ.get('TEMP', ''),\n"
        "}\n"
        "print(json.dumps(payload))\n"
    )
    await driver.write_file("src/env_probe.py", probe_script)
    env_res = await driver.exec_command([sys.executable, "src/env_probe.py"])
    assert env_res.exit_code == 0
    assert '"jwt": null' in env_res.stdout
    assert '"gkey": null' in env_res.stdout
    assert '"tmp_inside": true' in env_res.stdout

    noisy_script = "print('A' * 500)\n"
    await driver.write_file("src/noisy.py", noisy_script)
    noisy_res = await driver.exec_command([sys.executable, "src/noisy.py"])
    assert noisy_res.stdout_truncated is True
    assert len(noisy_res.stdout.encode("utf-8")) == 180

    # 4. Hung process termination on timeout
    hang_script = "import time\ntime.sleep(10)\n"
    await driver.write_file("src/hang.py", hang_script)
    hang_res = await driver.exec_command([sys.executable, "src/hang.py"], timeout_seconds=0.25)
    assert hang_res.timed_out is True
    assert hang_res.exit_code == -9


async def test_docker_sandbox_driver_hardening_flags_and_no_silent_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = SandboxProfile(workspace_root=tmp_path / "docker_ws")
    docker_driver = DockerContainerSandboxDriver(profile, image="python:3.11-slim")
    cmd = docker_driver.build_docker_argv(["pytest", "-q"])
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges" in cmd

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="refusing silent fallback"):
        await docker_driver.exec_command(["pytest", "-q"])


async def test_execution_policy_adk_plugin_toctou_sha256_single_use_grant_enforcement(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    tenant_a_operator: HarnessPrincipal,
) -> None:
    """
    Adversarial TOCTOU Test through real Google ADK `Runner`:
      1. `sandbox_write_file` under `strict_enterprise` policy is intercepted by
         `ExecutionPolicyAdkPlugin` before writing to disk and mints a SHA-256-bound HITL ticket.
      2. Human approves the ticket for `content="SAFE_V1\\n"`.
      3. Agent attempts a TOCTOU tamper (`content="TAMPERED_PAYLOAD\\n"`) -> SHA-256 mismatch -> BLOCKED!
      4. Agent executes the exact approved call (`content="SAFE_V1\\n"`) -> single-use grant consumed -> SUCCEEDS!
      5. Replaying the exact same write a second time without a new approval -> BLOCKED again!
    """
    ws = tmp_path / "policy_ws"
    target_content = {"body": "SAFE_V1\n"}

    def _decider(ins: LlmTurnInspector) -> Any:
        resp = ins.response_in_current_turn("sandbox_write_file")
        if resp is None:
            return make_tool_call_response(
                "sandbox_write_file",
                rel_path="src/module.py",
                content=target_content["body"],
                overwrite=True,
            )
        if resp.get("error") == "approval_required_by_policy":
            return make_text_response(f"GATED:{resp['ticket_id']}")
        return make_text_response(f"WRITTEN:{resp.get('bytes_written')}")

    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "policy_db",
        app_name="policy_agent",
        model=ScriptedAdkLlm(_decider),
        security_config=security_config,
        workspace_root=ws,
        permission_policy=ExecutionPermissionPolicy.strict_enterprise(),
    )
    await harness.start(start_daemons=False)
    try:
        with principal_context(tenant_a_operator):
            # Step 1: Initial write blocked pending HITL
            r1 = await harness.run_turn(user_message="Write module", session_id="sess_pol")
            assert r1.final_text.startswith("GATED:hitl_")
            assert not (ws / "src" / "module.py").exists()
            ticket_id = r1.final_text.split("GATED:", 1)[1].strip()

            # Step 2: Human approves exact SHA-256 action
            ticket, _ = await harness.decide_and_resume_hitl(
                ticket_id=ticket_id,
                approved=True,
                note="Reviewed diff SAFE_V1",
            )
            assert ticket.decided_by == tenant_a_operator.subject

            # Step 3: Adversarial TOCTOU tamper attempt on same session MUST fail closed!
            target_content["body"] = "TAMPERED_PAYLOAD\n"
            r_tamper = await harness.run_turn(
                user_message="Attempt tampered write", session_id="sess_pol"
            )
            assert r_tamper.final_text.startswith("GATED:hitl_")
            assert not (ws / "src" / "module.py").exists()

            # Step 4: Exact approved arguments execute cleanly once
            target_content["body"] = "SAFE_V1\n"
            r_allowed = await harness.run_turn(
                user_message="Execute approved write", session_id="sess_pol"
            )
            expected_bytes = len("SAFE_V1\n".encode("utf-8"))
            assert r_allowed.final_text == f"WRITTEN:{expected_bytes}"
            assert (ws / "src" / "module.py").read_text(encoding="utf-8") == "SAFE_V1\n"

            # Step 5: Single-use grant is now consumed; second replay requires fresh approval
            r_replay = await harness.run_turn(
                user_message="Replay consumed grant", session_id="sess_pol"
            )
            assert r_replay.final_text.startswith("GATED:hitl_")
    finally:
        await harness.stop()
