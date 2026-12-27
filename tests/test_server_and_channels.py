from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
import time
from typing import Any

import httpx
from httpx import ASGITransport, AsyncClient

from adk_persistent_harness import (
    HarnessRole,
    HarnessSecurityConfig,
    PersistentAgentHarness,
    create_harness_fastapi_app,
    mint_harness_jwt,
)

from .conftest import (
    TEST_JWT_SECRET,
    LlmTurnInspector,
    ScriptedAdkLlm,
    make_text_response,
)


async def test_fastapi_watch_mode_webhooks_outbound_traceparent_and_prometheus_metrics(
    tmp_path: Path,
    security_config: HarnessSecurityConfig,
    skills_dir: Path,
) -> None:
    delivered_webhooks: list[httpx.Request] = []

    def _mock_outbound_handler(request: httpx.Request) -> httpx.Response:
        delivered_webhooks.append(request)
        return httpx.Response(200, json={"ok": True})

    outbound_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_outbound_handler))

    def _decider(ins: LlmTurnInspector) -> Any:
        txt = ins.last_user_text()
        if "coffee" in txt.lower():
            return make_text_response("[quiet]")
        return make_text_response("Detected SEV-1 database lock contention; opening incident playbook.")

    webhook_secret = "slack-signing-secret-xyz-2026"
    secrets_map = {"SLACK_SIGNING_SECRET": webhook_secret}

    harness = PersistentAgentHarness.create_sqlite(
        db_dir=tmp_path / "server_db",
        app_name="watch_orchestrator",
        model=ScriptedAdkLlm(_decider),
        security_config=security_config,
        skill_roots=[skills_dir],
        secret_resolver=secrets_map.get,
        outbound_http_client=outbound_client,
    )
    app = create_harness_fastapi_app(harness, start_daemons_on_startup=False, mount_a2a=False)

    operator_token = mint_harness_jwt(
        secret=TEST_JWT_SECRET,
        subject="ops-lead@acme.io",
        tenant_id="tenant_a",
        roles=[
            HarnessRole.TENANT_OPERATOR,
            HarnessRole.AGENT_CALLER,
            HarnessRole.HUMAN_APPROVER,
        ],
    )
    auth_headers = {"Authorization": f"Bearer {operator_token}"}

    await harness.start(start_daemons=False)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # Health & Skills endpoints
            r_health = await client.get("/healthz")
            assert r_health.status_code == 200
            r_skills = await client.get("/v1/skills", headers=auth_headers)
            assert r_skills.status_code == 200
            skill_names = {s["skill_name"] for s in r_skills.json()["skills"]}
            assert {"incident_triage", "release_governance"}.issubset(skill_names)

            # Register a Watch-All Slack channel with HMAC verification + outbound webhook
            r_chan = await client.post(
                "/v1/channels",
                headers=auth_headers,
                json={
                    "surface": "slack",
                    "external_channel_ref": "#prod-war-room",
                    "watch_mode": "watch_all",
                    "webhook_url": "https://hooks.slack.example/reply",
                    "signing_secret_env": "SLACK_SIGNING_SECRET",
                },
            )
            assert r_chan.status_code == 200
            channel_id = r_chan.json()["channel_id"]

            def _sign(body_dict: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
                raw = json.dumps(body_dict).encode("utf-8")
                ts = str(int(time.time()))
                sig = "v0=" + hmac.new(
                    webhook_secret.encode("utf-8"),
                    f"v0:{ts}:".encode("utf-8") + raw,
                    hashlib.sha256,
                ).hexdigest()
                return raw, {
                    "Content-Type": "application/json",
                    "X-Webhook-Timestamp": ts,
                    "X-Webhook-Signature": sig,
                }

            # 1. Off-topic thread chatter in Watch Mode -> agent replies `[quiet]` -> 0 outbound deliveries
            raw_chatter, hdr_chatter = _sign(
                {
                    "event_id": "ev_chatter_1",
                    "sender_id": "u_dev1",
                    "message_text": "Anyone grabbing coffee?",
                    "is_direct_mention": False,
                    "thread_ref": "th_100",
                }
            )
            r_w1 = await client.post(
                f"/v1/channels/tenant_a/{channel_id}/webhook",
                content=raw_chatter,
                headers=hdr_chatter,
            )
            assert r_w1.status_code == 200
            assert r_w1.json()["status"] == "watch_quiet"
            assert r_w1.json()["suppressed_quiet"] is True

            # Duplicate replay of same event_id is idempotently ignored
            r_dup = await client.post(
                f"/v1/channels/tenant_a/{channel_id}/webhook",
                content=raw_chatter,
                headers=hdr_chatter,
            )
            assert r_dup.status_code == 200
            assert r_dup.json()["status"] == "duplicate_ignored"

            # 2. High-signal incident message in Watch Mode -> proactive reply + outbound delivery with W3C traceparent!
            raw_inc, hdr_inc = _sign(
                {
                    "event_id": "ev_incident_2",
                    "sender_id": "u_oncall",
                    "message_text": "Seeing severe Postgres lock waits on checkout_orders!",
                    "is_direct_mention": False,
                    "thread_ref": "th_200",
                }
            )
            r_w2 = await client.post(
                f"/v1/channels/tenant_a/{channel_id}/webhook",
                content=raw_inc,
                headers=hdr_inc,
            )
            assert r_w2.status_code == 200
            assert r_w2.json()["status"] == "replied"
            assert r_w2.json()["suppressed_quiet"] is False

            r_flush = await client.post("/v1/channels/outbound/flush", headers=auth_headers)
            assert r_flush.status_code == 200
            assert r_flush.json()["delivered"] == 1
            assert len(delivered_webhooks) == 1
            assert "traceparent" in delivered_webhooks[0].headers

            # 3. Verify Prometheus `/metrics` exposition and `/v1/telemetry/snapshot`
            r_prom = await client.get("/metrics")
            assert r_prom.status_code == 200
            prom_text = r_prom.text
            assert "# TYPE adk_harness_runs_completed_total counter" in prom_text
            assert "# TYPE adk_harness_llm_tokens_total counter" in prom_text
            assert "# TYPE adk_harness_run_duration_seconds histogram" in prom_text
            assert "adk_harness_channel_events_total" in prom_text

            r_snap = await client.get("/v1/telemetry/snapshot", headers=auth_headers)
            assert r_snap.status_code == 200
            snap = r_snap.json()
            assert snap["otel_finished_spans"] > 0
    finally:
        await outbound_client.aclose()
        await harness.stop()
