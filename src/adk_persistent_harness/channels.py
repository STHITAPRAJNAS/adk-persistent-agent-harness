from __future__ import annotations

import os
import time
from typing import Any, Awaitable, Callable

import httpx

from .models import (
    ChannelSubscriptionRecord,
    ChannelWatchMode,
    DeliveryStatus,
    HarnessRole,
    InboundChannelEventRecord,
    OutboundDeliveryRecord,
)
from .registries import validate_outbound_endpoint_url
from .scheduler import QUIET_TOKEN, is_quiet_response
from .security import (
    HarnessAuthorizationError,
    HarnessPrincipal,
    get_current_harness_principal,
    principal_context,
    verify_webhook_hmac_sha256,
)
from .store import ControlPlaneStorePort
from .telemetry import HarnessTelemetry

ChannelAgentDispatchFn = Callable[[ChannelSubscriptionRecord, InboundChannelEventRecord, str], Awaitable[str]]


class ExternalChannelGateway:
    """
    Multi-Surface External Connector Gateway (Slack, GitHub, Teams, Generic Webhooks):
      - Enforces HMAC-SHA256 webhook signature verification + replay window when configured.
      - Enforces atomic `(tenant_id, channel_id, event_id)` idempotency deduplication.
      - Implements **Watch Mode** (`mentions_only` vs `watch_all` with `[quiet]` suppression).
      - Flushes the durable Outbound Delivery Outbox with W3C `traceparent` headers and exponential retries.
    """

    def __init__(
        self,
        *,
        store: ControlPlaneStorePort,
        agent_dispatch_fn: ChannelAgentDispatchFn,
        require_auth: bool = False,
        telemetry: HarnessTelemetry | None = None,
        secret_resolver: Callable[[str], str | None] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.store = store
        self.agent_dispatch_fn = agent_dispatch_fn
        self.require_auth = require_auth
        self.telemetry = telemetry
        self.secret_resolver = secret_resolver or os.environ.get
        self._external_http_client = http_client

    async def ingest_webhook_event(
        self,
        *,
        tenant_id: str,
        channel_id: str,
        event_id: str,
        sender_id: str,
        message_text: str,
        is_direct_mention: bool = False,
        thread_ref: str | None = None,
        raw_body: bytes | None = None,
        timestamp_header: str | None = None,
        signature_header: str | None = None,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        channel = await self.store.get_channel(tenant_id, channel_id)
        if channel is None or not channel.enabled:
            raise KeyError(f"Enabled channel '{channel_id}' not found for tenant '{tenant_id}'.")

        if channel.signing_secret_env:
            secret = self.secret_resolver(channel.signing_secret_env)
            if not secret:
                raise HarnessAuthorizationError(
                    f"Channel '{channel_id}' requires signing secret env '{channel.signing_secret_env}', which is unset."
                )
            verify_webhook_hmac_sha256(
                secret=secret,
                raw_body=raw_body if raw_body is not None else message_text.encode("utf-8"),
                timestamp_header=timestamp_header or "",
                signature_header=signature_header or "",
                now_epoch=now_epoch,
            )
        elif self.require_auth:
            caller = get_current_harness_principal()
            if caller is None:
                raise HarnessAuthorizationError(
                    f"Channel '{channel_id}' has no HMAC signing_secret_env; authenticated Bearer JWT is required."
                )
            caller.assert_roles((HarnessRole.WEBHOOK_INGEST, HarnessRole.TENANT_OPERATOR))
            caller.assert_tenant_and_app(
                app_name=channel.app_name, requested_tenant_id=channel.tenant_id
            )

        inbound = InboundChannelEventRecord(
            event_id=event_id,
            channel_id=channel_id,
            tenant_id=channel.tenant_id,
            app_name=channel.app_name,
            sender_id=sender_id,
            thread_ref=thread_ref,
            message_text=message_text,
            is_direct_mention=is_direct_mention,
        )
        is_new = await self.store.record_inbound_event_if_new(inbound)
        if not is_new:
            return {
                "event_id": event_id,
                "status": "duplicate_ignored",
                "suppressed_quiet": True,
            }

        if channel.watch_mode == ChannelWatchMode.MENTIONS_ONLY and not is_direct_mention:
            await self.store.update_inbound_event_outcome(
                tenant_id=channel.tenant_id,
                channel_id=channel_id,
                event_id=event_id,
                suppressed_quiet=True,
                agent_reply=None,
            )
            if self.telemetry is not None:
                self.telemetry.metrics.inc_counter(
                    "adk_harness_channel_events_total",
                    labels={"surface": channel.surface, "outcome": "ignored_unmentioned"},
                    help_text="Total inbound external channel events processed",
                )
            return {
                "event_id": event_id,
                "status": "ignored_unmentioned",
                "suppressed_quiet": True,
            }

        effective_prompt = message_text
        if channel.watch_mode == ChannelWatchMode.WATCH_ALL and not is_direct_mention:
            effective_prompt = (
                f"[WATCH_MODE_PASSIVE_OBSERVATION surface={channel.surface} sender={sender_id}]\n"
                f"Respond strictly with `{QUIET_TOKEN}` unless you have high-confidence, actionable "
                "information relevant to an active goal, blocker, or factual question in this thread.\n\n"
                f"Channel message:\n{message_text}"
            )

        channel_principal = HarnessPrincipal(
            subject=f"channel:{channel.surface}:{sender_id}",
            tenant_id=channel.tenant_id,
            roles=frozenset({HarnessRole.AGENT_CALLER, HarnessRole.WEBHOOK_INGEST}),
            allowed_apps=frozenset({channel.app_name}),
        )
        with principal_context(channel_principal):
            reply = await self.agent_dispatch_fn(channel, inbound, effective_prompt)

        quiet = (not is_direct_mention) and is_quiet_response(reply)
        await self.store.update_inbound_event_outcome(
            tenant_id=channel.tenant_id,
            channel_id=channel_id,
            event_id=event_id,
            suppressed_quiet=quiet,
            agent_reply=None if quiet else reply,
        )

        delivery_id: str | None = None
        if not quiet and channel.webhook_url:
            out_rec = await self.store.enqueue_outbound_delivery(
                OutboundDeliveryRecord(
                    tenant_id=channel.tenant_id,
                    app_name=channel.app_name,
                    channel_id=channel.channel_id,
                    webhook_url=channel.webhook_url,
                    thread_ref=thread_ref,
                    payload={
                        "channel_ref": channel.external_channel_ref,
                        "thread_ref": thread_ref,
                        "in_reply_to": event_id,
                        "text": reply,
                    },
                )
            )
            delivery_id = out_rec.delivery_id

        if self.telemetry is not None:
            self.telemetry.metrics.inc_counter(
                "adk_harness_channel_events_total",
                labels={
                    "surface": channel.surface,
                    "outcome": "watch_quiet" if quiet else "replied",
                },
                help_text="Total inbound external channel events processed",
            )
        return {
            "event_id": event_id,
            "status": "watch_quiet" if quiet else "replied",
            "suppressed_quiet": quiet,
            "reply": None if quiet else reply,
            "outbound_delivery_id": delivery_id,
        }

    async def flush_outbound_deliveries(
        self, *, tenant_id: str = "*", now_epoch: float | None = None, limit: int = 25
    ) -> dict[str, Any]:
        now = float(now_epoch if now_epoch is not None else time.time())
        due_page = await self.store.list_due_outbound_deliveries(
            tenant_id=tenant_id, now_epoch=now, limit=limit
        )
        delivered = 0
        failed = 0
        dead_lettered = 0

        async def _deliver_with_client(client: httpx.AsyncClient) -> None:
            nonlocal delivered, failed, dead_lettered
            for item in due_page.items:
                headers = {"Content-Type": "application/json"}
                if self.telemetry is not None:
                    headers = self.telemetry.inject_trace_headers(headers)
                attempt = item.attempt_count + 1
                try:
                    validate_outbound_endpoint_url(
                        item.webhook_url, field_name="webhook_url"
                    )
                    resp = await client.post(
                        item.webhook_url, json=item.payload, headers=headers
                    )
                    resp.raise_for_status()
                    await self.store.update_outbound_delivery(
                        item.model_copy(
                            deep=True,
                            update={
                                "status": DeliveryStatus.DELIVERED,
                                "attempt_count": attempt,
                                "delivered_at_epoch": now,
                                "last_error": None,
                            },
                        )
                    )
                    delivered += 1
                except Exception as exc:
                    is_dead = attempt >= item.max_attempts
                    next_status = DeliveryStatus.DEAD_LETTER if is_dead else DeliveryStatus.FAILED
                    await self.store.update_outbound_delivery(
                        item.model_copy(
                            deep=True,
                            update={
                                "status": next_status,
                                "attempt_count": attempt,
                                "next_attempt_epoch": now + (2.0 ** attempt),
                                "last_error": f"{type(exc).__name__}: {exc}",
                            },
                        )
                    )
                    if is_dead:
                        dead_lettered += 1
                    else:
                        failed += 1

        if self._external_http_client is not None:
            await _deliver_with_client(self._external_http_client)
        else:
            async with httpx.AsyncClient(timeout=10.0) as client:
                await _deliver_with_client(client)

        return {
            "delivered": delivered,
            "failed": failed,
            "dead_lettered": dead_lettered,
            "truncated": due_page.truncated,
        }
