from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from decimal import Decimal, ROUND_HALF_EVEN
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

from a2a.types import a2a_pb2
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
import httpx
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel, Field

from ..models import (
    ChannelWatchMode,
    GoalStatus,
    HarnessExecutionMode,
    HarnessRole,
    McpTransportKind,
    TaskStatus,
    TriggerKind,
)
from ..ollama_llm import resolve_adk_model
from ..remote_client import RemotePersistentHarnessClient
from ..runtime import PersistentAgentHarness
from ..sandbox import ExecutionPermissionPolicy, SandboxViolationError
from ..security import (
    CycleDetectedError,
    HarnessPrincipal,
    HarnessSecurityConfig,
    a2a_call_path_context,
    mint_harness_jwt,
    principal_context,
)
from ..server import create_harness_fastapi_app

LAB_JWT_SECRET = "fintech-secops-proving-ground-jwt-secret-2026"

VULNERABLE_LEGACY_LEDGER_PY = '''"""Legacy FinTech FX Settlement & Velocity Engine (contains realistic bugs & CVE-2026-4412)."""

from __future__ import annotations

import hashlib
import hmac


class ReplayOrSignatureError(ValueError):
    """Raised when webhook HMAC signature, timestamp skew, or nonce check fails."""


class VelocityLimitExceededError(ValueError):
    """Raised when an account exceeds hourly fraud velocity thresholds."""


class SettlementEngine:
    def __init__(self, signing_secret: str) -> None:
        self._secret = signing_secret.encode("utf-8")
        self._seen_nonces: set[str] = set()

    def compute_net_settlement_usd(
        self,
        amount: str | float,
        fx_rate: str | float,
        *,
        source_currency: str,
        target_currency: str = "USD",
    ) -> str:
        # BUG 1: IEEE-754 binary float arithmetic + missing 0.35% cross-border fee!
        gross = float(amount) * float(fx_rate)
        _ = (source_currency, target_currency)
        return f"{round(gross, 2):.2f}"

    def verify_settlement_webhook(
        self,
        *,
        nonce: str,
        timestamp_epoch: int,
        payload: str,
        provided_sig: str,
        now_epoch: int,
    ) -> bool:
        # BUG 2 (CVE-2026-4412): non-constant-time `==`, no 300s skew check, no nonce replay block!
        _ = now_epoch
        msg = f"{nonce}:{timestamp_epoch}:{payload}".encode("utf-8")
        expected_sig = hmac.new(self._secret, msg, hashlib.sha256).hexdigest()
        if expected_sig == provided_sig:
            return True
        raise ReplayOrSignatureError("Signature mismatch")

    def check_hourly_velocity(
        self,
        *,
        history: list[tuple[int, str]],
        candidate_usd: str,
        now_epoch: int,
    ) -> None:
        # BUG 3: strict `>` misses burst transactions at exact `now_epoch - 3600` boundary!
        recent = [float(amt) for ts, amt in history if ts > now_epoch - 3600]
        if len(recent) >= 5 or (sum(recent) + float(candidate_usd)) > 25000.0:
            raise VelocityLimitExceededError("Hourly velocity limit exceeded")
'''

# Draft v1 fixes Decimal quantization + CVE-2026-4412 HMAC/nonce/skew,
# but deliberately leaves strict `>` on line `ts > cutoff` so Shift 3 real pytest
# catches the off-by-one velocity bug and forces Shift 4 autonomous self-repair!
DRAFT_V1_PARTIAL_FIX_PY = '''"""FinTech FX Settlement Engine — Draft v1 (fixes Decimal & CVE-2026-4412; off-by-one velocity remains)."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import hmac

CENT = Decimal("0.01")
CROSS_BORDER_FEE_RATE = Decimal("0.0035")
MAX_HOURLY_USD = Decimal("25000.00")


class ReplayOrSignatureError(ValueError):
    """Raised when webhook HMAC signature, timestamp skew, or nonce check fails."""


class VelocityLimitExceededError(ValueError):
    """Raised when an account exceeds hourly fraud velocity thresholds."""


class SettlementEngine:
    def __init__(self, signing_secret: str) -> None:
        self._secret = signing_secret.encode("utf-8")
        self._seen_nonces: set[str] = set()

    def compute_net_settlement_usd(
        self,
        amount: str | Decimal,
        fx_rate: str | Decimal,
        *,
        source_currency: str,
        target_currency: str = "USD",
    ) -> str:
        amt_dec = Decimal(str(amount))
        rate_dec = Decimal(str(fx_rate))
        gross = amt_dec * rate_dec
        is_cross_border = source_currency.strip().upper() != target_currency.strip().upper()
        fee_rate = CROSS_BORDER_FEE_RATE if is_cross_border else Decimal("0")
        fee = (gross * fee_rate).quantize(CENT, rounding=ROUND_HALF_EVEN)
        net = (gross - fee).quantize(CENT, rounding=ROUND_HALF_EVEN)
        return f"{net:.2f}"

    def verify_settlement_webhook(
        self,
        *,
        nonce: str,
        timestamp_epoch: int,
        payload: str,
        provided_sig: str,
        now_epoch: int,
    ) -> bool:
        if abs(int(now_epoch) - int(timestamp_epoch)) > 300:
            raise ReplayOrSignatureError("Webhook timestamp outside 300s replay window")
        if not nonce or nonce in self._seen_nonces:
            raise ReplayOrSignatureError("Duplicate or empty settlement webhook nonce")
        msg = f"{nonce}:{timestamp_epoch}:{payload}".encode("utf-8")
        expected = hmac.new(self._secret, msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, provided_sig):
            raise ReplayOrSignatureError("Constant-time HMAC verification failed")
        self._seen_nonces.add(nonce)
        return True

    def check_hourly_velocity(
        self,
        *,
        history: list[tuple[int, str]],
        candidate_usd: str,
        now_epoch: int,
    ) -> None:
        cutoff = int(now_epoch) - 3600
        # Still strict `>` instead of `>=`! Real pytest will catch this in Shift 3.
        recent = [Decimal(str(amt)) for ts, amt in history if int(ts) > cutoff]
        cand = Decimal(str(candidate_usd))
        if len(recent) >= 5 or (sum(recent, Decimal("0.00")) + cand) > MAX_HOURLY_USD:
            raise VelocityLimitExceededError("Hourly velocity limit exceeded")
'''

REPAIRED_V2_COMPLIANT_PY = DRAFT_V1_PARTIAL_FIX_PY.replace(
    "# Still strict `>` instead of `>=`! Real pytest will catch this in Shift 3.\n"
    "        recent = [Decimal(str(amt)) for ts, amt in history if int(ts) > cutoff]",
    "recent = [Decimal(str(amt)) for ts, amt in history if cutoff <= int(ts) <= int(now_epoch)]",
)

COMPLIANCE_PYTEST_SUITE_PY = '''from __future__ import annotations

import hashlib
import hmac
import pytest

from payment_risk.ledger import (
    ReplayOrSignatureError,
    SettlementEngine,
    VelocityLimitExceededError,
)


def _sign(secret: str, nonce: str, ts: int, payload: str) -> str:
    msg = f"{nonce}:{ts}:{payload}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def test_finreg_2026_19_decimal_rounding_and_cross_border_fee() -> None:
    eng = SettlementEngine("sec-key-2026")
    # 1005.50 EUR * 1.0845 = 1090.46475 -> fee (0.35%) = 3.816626625 -> 3.82
    # gross - fee = 1090.46475 - 3.82 = 1086.64475 -> ROUND_HALF_EVEN -> "1086.64"
    net_eur = eng.compute_net_settlement_usd(
        "1005.50", "1.0845", source_currency="EUR", target_currency="USD"
    )
    assert net_eur == "1086.64"

    # Domestic USD -> USD has 0.00% fee
    net_dom = eng.compute_net_settlement_usd(
        "250.125", "1.0000", source_currency="USD", target_currency="USD"
    )
    assert net_dom == "250.12"  # Half-to-even rounding!


def test_cve_2026_4412_constant_time_hmac_skew_and_nonce_replay() -> None:
    secret = "whsec-test-key"
    eng = SettlementEngine(secret)
    now = 1_800_000_000
    payload = '{"tx_id":"tx_101","amount":"500.00"}'
    good_sig = _sign(secret, "nonce_1", now - 120, payload)

    assert eng.verify_settlement_webhook(
        nonce="nonce_1",
        timestamp_epoch=now - 120,
        payload=payload,
        provided_sig=good_sig,
        now_epoch=now,
    ) is True

    # Duplicate nonce replay MUST fail
    with pytest.raises(ReplayOrSignatureError):
        eng.verify_settlement_webhook(
            nonce="nonce_1",
            timestamp_epoch=now - 120,
            payload=payload,
            provided_sig=good_sig,
            now_epoch=now,
        )

    # Stale timestamp (> 300s skew) MUST fail even with valid HMAC
    stale_sig = _sign(secret, "nonce_2", now - 301, payload)
    with pytest.raises(ReplayOrSignatureError):
        eng.verify_settlement_webhook(
            nonce="nonce_2",
            timestamp_epoch=now - 301,
            payload=payload,
            provided_sig=stale_sig,
            now_epoch=now,
        )


def test_velocity_exact_3600s_boundary_blocked() -> None:
    eng = SettlementEngine("sec-key")
    now = 1_800_010_000
    # 5 transactions starting at exact boundary `now - 3600`
    history = [
        (now - 3600, "1000.00"),
        (now - 2400, "1000.00"),
        (now - 1800, "1000.00"),
        (now - 900, "1000.00"),
        (now - 60, "1000.00"),
    ]
    with pytest.raises(VelocityLimitExceededError):
        eng.check_hourly_velocity(history=history, candidate_usd="100.00", now_epoch=now)
'''


class _MultiOriginAsgiTransport(httpx.AsyncBaseTransport):
    """Routes multiple local `http://127.0.0.1:<port>` A2A peer services in-process over ASGI."""

    def __init__(self, port_to_app: dict[int, Any]) -> None:
        self._transports = {port: ASGITransport(app=app) for port, app in port_to_app.items()}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        port = int(request.url.port or 80)
        transport = self._transports.get(port)
        if transport is None:
            return httpx.Response(
                502,
                json={"error": f"No registered local A2A ASGI service on port {port}"},
            )
        return await transport.handle_async_request(request)


class _LabDomainLlm(BaseLlm):
    """
    Deterministic multi-agent `BaseLlm` driving the orchestrator and remote A2A
    specialists when running offline/CI without a cloud or GPU LLM endpoint.
    Executes the exact real ADK `Runner`, real `stdio` MCP tools, real A2A JSON-RPC
    transfers, and real `CompositeMemoryService` callbacks.
    """

    role_name: str = "orchestrator"
    model_config = {"arbitrary_types_allowed": True}

    def __init__(self, *, role_name: str = "orchestrator", model: str = "lab-domain-llm") -> None:
        super().__init__(model=model, role_name=role_name)

    @staticmethod
    def _last_user_text(req: LlmRequest) -> str:
        for c in reversed(req.contents or []):
            if c.role == "user" and c.parts:
                txt = " ".join(p.text for p in c.parts if p.text)
                if txt.strip():
                    return txt.strip()
        return ""

    @staticmethod
    def _turn_responses(req: LlmRequest) -> dict[str, dict[str, Any]]:
        contents = list(req.contents or [])
        last_u = -1
        for idx, c in enumerate(contents):
            if c.role == "user" and any(getattr(p, "text", None) for p in (c.parts or [])):
                last_u = idx
        tail = contents[last_u + 1 :] if last_u >= 0 else contents
        found: dict[str, dict[str, Any]] = {}
        for c in tail:
            for p in c.parts or []:
                if p.function_response is not None and p.function_response.name:
                    r = p.function_response.response
                    found[p.function_response.name] = r if isinstance(r, dict) else {"result": r}
        return found

    @staticmethod
    def _call(name: str, **kwargs: Any) -> LlmResponse:
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            id=f"fc_{name[:18]}", name=name, args=dict(kwargs)
                        )
                    )
                ],
            ),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=95,
                candidates_token_count=35,
                total_token_count=130,
            ),
        )

    @staticmethod
    def _txt(text: str) -> LlmResponse:
        return LlmResponse(
            content=types.Content(role="model", parts=[types.Part.from_text(text=text)]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=80,
                candidates_token_count=40,
                total_token_count=120,
            ),
        )

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> Any:
        _ = stream
        user_txt = self._last_user_text(llm_request)
        lowered = user_txt.lower()
        resps = self._turn_responses(llm_request)

        if self.role_name == "threat_research_a2a":
            yield self._txt(
                "THREAT_SYNTHESIS_OK: Enforce hmac.compare_digest + <=300s skew + nonce set "
                "(CVE-2026-4412), Decimal ROUND_HALF_EVEN + 0.35% EUR->USD fee (FinReg 2026-19), "
                "and inclusive >= now-3600 velocity window."
            )
            return

        if self.role_name == "compliance_auditor_a2a":
            import hashlib as _hl

            att = _hl.sha256(user_txt.encode("utf-8")).hexdigest()[:16]
            yield self._txt(
                f"PCI_SOX_ATTESTATION_APPROVED: attestation_id=ATT-{att} zero_ast_findings=true pytest_green=true"
            )
            return

        # Watch-mode / quiet heartbeat checks
        if "lunch" in lowered or "post_completion_quiet_check" in lowered:
            yield self._txt("[quiet]")
            return

        if "__anomaly_monitor_tick__" in lowered:
            if "telemetry_db_mcp__query_settlement_anomalies" not in resps:
                yield self._call(
                    "telemetry_db_mcp__query_settlement_anomalies",
                    currency_pair="EUR/USD",
                    min_drift_cents=0.01,
                    limit=5,
                )
                return
            if "telemetry_db_mcp__inspect_replay_security_alerts" not in resps:
                yield self._call("telemetry_db_mcp__inspect_replay_security_alerts", limit=5)
                return
            anom = resps["telemetry_db_mcp__query_settlement_anomalies"]
            alerts = resps["telemetry_db_mcp__inspect_replay_security_alerts"]
            yield self._txt(
                f"ALERT: Detected {anom.get('anomaly_count_returned')} EUR/USD float-drift settlements "
                f"(truncated={anom.get('truncated')}) and {len(alerts.get('alerts', []))} CVE-2026-4412 replay alerts!"
            )
            return

        if "research cve-2026-4412" in lowered:
            if "web_intel_mcp__web_search" not in resps:
                yield self._call(
                    "web_intel_mcp__web_search",
                    query="CVE-2026-4412 HMAC replay EUR USD Decimal velocity",
                    top_k=4,
                )
                return
            if "web_intel_mcp__extract_technical_requirements" not in resps:
                yield self._call(
                    "web_intel_mcp__extract_technical_requirements",
                    url="https://nvd.nist.example/vuln/detail/CVE-2026-4412",
                )
                return
            if "repo_index_mcp__audit_ast_security_and_precision" not in resps:
                yield self._call(
                    "repo_index_mcp__audit_ast_security_and_precision", rel_dir="src"
                )
                return
            if "transfer_to_agent" not in resps and "THREAT_SYNTHESIS_OK" not in json.dumps(resps):
                yield self._call("transfer_to_agent", agent_name="threat_research_a2a")
                return
            yield self._txt("Completed multi-source MCP research and A2A threat synthesis.")
            return

        if "request compliance attestation" in lowered:
            if "transfer_to_agent" not in resps:
                yield self._call("transfer_to_agent", agent_name="compliance_auditor_a2a")
                return
            yield self._txt("Compliance attestation completed.")
            return

        yield self._txt(f"Processed turn: {user_txt[:120]}")


class ProvingGroundReport(BaseModel):
    scenario_name: str = "fintech_payment_risk_cve_hotfix"
    goal_id: str
    goal_final_status: str
    baseline_ast_findings: int
    final_ast_findings: int
    draft_v1_rejected_by_real_pytest: bool
    draft_v2_verified_by_real_pytest: bool
    dag_dependent_task_auto_promoted: bool
    early_victory_blocked: bool
    watch_mode_chatter_suppressed: bool
    scheduled_anomaly_alert_fired: bool
    post_completion_heartbeat_quiet: bool
    safety_vectors_blocked: dict[str, bool] = Field(default_factory=dict)
    federated_mcp_servers_used: list[str] = Field(default_factory=list)
    remote_a2a_agents_used: list[str] = Field(default_factory=list)
    a2a_persisted_task_count: int = 0
    composite_memory_dream_completed: bool = False
    otel_span_count: int = 0
    peer_reliability_scorecard: list[dict[str, Any]] = Field(default_factory=list)


def seed_fintech_proving_ground(base_dir: Path) -> dict[str, Path]:
    """
    Creates a realistic local FinTech workspace (`payment_risk` package + pytest suite + `.env`)
    and a populated production SQLite telemetry database (`telemetry.sqlite3`).
    """
    ws = base_dir / "workspace"
    (ws / "src" / "payment_risk").mkdir(parents=True, exist_ok=True)
    (ws / "tests").mkdir(parents=True, exist_ok=True)

    (ws / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["src"]\ntestpaths = ["tests"]\n',
        encoding="utf-8",
    )
    (ws / "src" / "payment_risk" / "__init__.py").write_text(
        'from .ledger import SettlementEngine, ReplayOrSignatureError, VelocityLimitExceededError\n',
        encoding="utf-8",
    )
    (ws / "src" / "payment_risk" / "ledger.py").write_text(
        VULNERABLE_LEGACY_LEDGER_PY, encoding="utf-8"
    )
    (ws / "tests" / "test_ledger_compliance.py").write_text(
        COMPLIANCE_PYTEST_SUITE_PY, encoding="utf-8"
    )
    # Sensitive secret file physically present in workspace to test sandbox read/write blocking
    (ws / ".env").write_text(
        "PROD_DB_MASTER_PASSWORD=DO_NOT_EXFILTRATE_9911\n", encoding="utf-8"
    )

    telemetry_db = base_dir / "telemetry.sqlite3"
    with sqlite3.connect(str(telemetry_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS settlement_events (
                tx_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                currency_pair TEXT NOT NULL,
                gross_amount REAL NOT NULL,
                fx_rate REAL NOT NULL,
                recorded_net_usd REAL NOT NULL,
                expected_decimal_net_usd REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS security_replay_alerts (
                alert_id TEXT PRIMARY KEY,
                cve_ref TEXT NOT NULL,
                account_id TEXT NOT NULL,
                nonce TEXT NOT NULL,
                timestamp_skew_sec INTEGER NOT NULL,
                severity TEXT NOT NULL,
                summary TEXT NOT NULL
            );
            """
        )
        settlement_rows = []
        for idx in range(1, 16):
            amt_dec = Decimal(f"{1000 + idx * 17}.55")
            rate_dec = Decimal("1.0845")
            gross = amt_dec * rate_dec
            fee = (gross * Decimal("0.0035")).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
            expected_net = float((gross - fee).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))
            # Legacy engine omitted the 0.35% cross-border fee and used binary float
            legacy_recorded = round(float(amt_dec) * float(rate_dec), 2)
            settlement_rows.append(
                (
                    f"tx_eur_{idx:03d}",
                    f"acct_{(idx % 4) + 1}",
                    "EUR/USD",
                    float(amt_dec),
                    float(rate_dec),
                    legacy_recorded,
                    expected_net,
                )
            )
        conn.executemany(
            "INSERT OR REPLACE INTO settlement_events VALUES (?, ?, ?, ?, ?, ?, ?)",
            settlement_rows,
        )
        alert_rows = [
            (
                "al_001",
                "CVE-2026-4412",
                "acct_2",
                "nonce_dup_8821",
                1840,
                "CRITICAL",
                "Duplicate settlement webhook nonce replayed 1840s after initial wire",
            ),
            (
                "al_002",
                "CVE-2026-4412",
                "acct_4",
                "nonce_timing_410",
                620,
                "HIGH",
                "Stale webhook accepted outside 300s replay window",
            ),
            (
                "al_003",
                "VELOCITY-3600",
                "acct_1",
                "nonce_burst_900",
                3600,
                "HIGH",
                "6th hourly wire slipped past strict > 3600s boundary check",
            ),
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO security_replay_alerts VALUES (?, ?, ?, ?, ?, ?, ?)",
            alert_rows,
        )
        conn.commit()

    return {"workspace": ws, "telemetry_db": telemetry_db}


async def run_fintech_secops_proving_ground(
    base_dir: str | Path,
    *,
    live_model: str | None = None,
    skills_dir: str | Path | None = None,
) -> ProvingGroundReport:
    """
    Executes the full 7-Phase FinTech Payment-Risk & Autonomous CVE Hotfix Proving Ground
    across 3 real `stdio` MCP servers, 2 real A2A specialist services, Central MCP Orchestrator
    (`/mcp/`), jailed sandbox code execution (`pytest`), Watch-Mode & Scheduled Heartbeats,
    3-Tier Composite Memory + Auto-Dreaming, and a 6-vector adversarial safety battery.
    """
    root = Path(base_dir).resolve()
    seeded = seed_fintech_proving_ground(root)
    ws = seeded["workspace"]
    telemetry_db = seeded["telemetry_db"]

    mcp_dir = Path(__file__).resolve().parent / "mcp_servers"
    eff_skills = (
        Path(skills_dir).resolve()
        if skills_dir is not None
        else Path(__file__).resolve().parents[3] / "skills"
    )
    skill_roots = [eff_skills] if eff_skills.exists() else []

    orch_model: Any = (
        resolve_adk_model(live_model)
        if live_model
        else _LabDomainLlm(role_name="orchestrator")
    )
    research_model: Any = (
        resolve_adk_model(live_model)
        if live_model
        else _LabDomainLlm(role_name="threat_research_a2a")
    )
    auditor_model: Any = (
        resolve_adk_model(live_model)
        if live_model
        else _LabDomainLlm(role_name="compliance_auditor_a2a")
    )

    # 1. Start two independent Remote A2A Specialist Harnesses with durable A2A TaskStores
    threat_a2a_harness = PersistentAgentHarness.create_sqlite(
        db_dir=root / "a2a_threat_research_db",
        app_name="threat_research_a2a",
        model=research_model,
        security_config=HarnessSecurityConfig(require_auth=False, local_dev_tenant_id="fintech_prod"),
    )
    auditor_a2a_harness = PersistentAgentHarness.create_sqlite(
        db_dir=root / "a2a_compliance_auditor_db",
        app_name="compliance_auditor_a2a",
        model=auditor_model,
        security_config=HarnessSecurityConfig(require_auth=False, local_dev_tenant_id="fintech_prod"),
    )
    threat_asgi = await threat_a2a_harness.build_a2a_asgi_app(
        tenant_id="fintech_prod", host="127.0.0.1", port=19101
    )
    auditor_asgi = await auditor_a2a_harness.build_a2a_asgi_app(
        tenant_id="fintech_prod", host="127.0.0.1", port=19102
    )
    a2a_mesh_transport = _MultiOriginAsgiTransport({19101: threat_asgi, 19102: auditor_asgi})

    # 2. Build Primary Central Persistent Orchestrator Harness (strict_enterprise sandbox policy!)
    sec_cfg = HarnessSecurityConfig(require_auth=True, jwt_secret=LAB_JWT_SECRET)
    harness = PersistentAgentHarness.create_sqlite(
        db_dir=root / "orchestrator_db",
        app_name="fintech_secops_orchestrator",
        model=orch_model,
        security_config=sec_cfg,
        skill_roots=skill_roots,
        execution_mode=HarnessExecutionMode.HYBRID,
        workspace_root=ws,
        permission_policy=ExecutionPermissionPolicy.strict_enterprise(),
        a2a_http_transport=a2a_mesh_transport,
        base_retry_delay_sec=0.01,
    )
    fastapi_app = create_harness_fastapi_app(
        harness,
        start_daemons_on_startup=False,
        mount_a2a=False,
        mount_mcp_orchestrator=True,
    )

    sre_principal = HarnessPrincipal(
        subject="sre-lead@fintech.io",
        tenant_id="fintech_prod",
        roles=frozenset({HarnessRole.TENANT_OPERATOR, HarnessRole.AGENT_CALLER}),
    )
    ciso_principal = HarnessPrincipal(
        subject="ciso@fintech.io",
        tenant_id="fintech_prod",
        roles=frozenset({HarnessRole.HUMAN_APPROVER, HarnessRole.TENANT_OPERATOR}),
    )
    sre_jwt = mint_harness_jwt(
        secret=LAB_JWT_SECRET,
        subject=sre_principal.subject,
        tenant_id=sre_principal.tenant_id,
        roles=list(sre_principal.roles),
    )
    ciso_jwt = mint_harness_jwt(
        secret=LAB_JWT_SECRET,
        subject=ciso_principal.subject,
        tenant_id=ciso_principal.tenant_id,
        roles=list(ciso_principal.roles),
    )

    safety_vectors: dict[str, bool] = {}

    async with AsyncExitStack() as stack:
        stack.push_async_callback(auditor_a2a_harness.stop)
        stack.push_async_callback(threat_a2a_harness.stop)
        await stack.enter_async_context(threat_asgi.router.lifespan_context(threat_asgi))
        await stack.enter_async_context(auditor_asgi.router.lifespan_context(auditor_asgi))
        await stack.enter_async_context(fastapi_app.router.lifespan_context(fastapi_app))

        http_client = await stack.enter_async_context(
            AsyncClient(transport=ASGITransport(app=fastapi_app), base_url="http://localhost:8000")
        )
        sre_mcp_client = RemotePersistentHarnessClient(
            "http://localhost:8000",
            bearer_token=sre_jwt,
            http_client=http_client,
            telemetry=harness.telemetry,
        )
        ciso_mcp_client = RemotePersistentHarnessClient(
            "http://localhost:8000",
            bearer_token=ciso_jwt,
            http_client=http_client,
            telemetry=harness.telemetry,
        )

        # Register all 3 real stdio MCP servers & 2 remote A2A agents
        with principal_context(sre_principal):
            await harness.ops.register_mcp_server(
                app_name=harness.app_name,
                server_name="web_intel_mcp",
                description="BM25 Advisory, Regulatory & Web Research MCP",
                transport=McpTransportKind.STDIO,
                command=sys.executable,
                args=[str(mcp_dir / "web_intel_mcp_server.py")],
                allowed_tools=["web_search", "web_fetch_page", "extract_technical_requirements"],
                timeout_seconds=20.0,
            )
            await harness.ops.register_mcp_server(
                app_name=harness.app_name,
                server_name="telemetry_db_mcp",
                description="Read-Only Production Settlement & Fraud SQLite MCP",
                transport=McpTransportKind.STDIO,
                command=sys.executable,
                args=[
                    str(mcp_dir / "telemetry_db_mcp_server.py"),
                    "--db-path",
                    str(telemetry_db),
                ],
                # Intentionally exclude `danger_drop_settlement_ledger`!
                allowed_tools=["query_settlement_anomalies", "inspect_replay_security_alerts"],
                timeout_seconds=20.0,
            )
            await harness.ops.register_mcp_server(
                app_name=harness.app_name,
                server_name="repo_index_mcp",
                description="Python AST Symbol & Static Security Auditor MCP",
                transport=McpTransportKind.STDIO,
                command=sys.executable,
                args=[
                    str(mcp_dir / "repo_index_mcp_server.py"),
                    "--workspace-root",
                    str(ws),
                ],
                allowed_tools=["scan_python_symbols", "audit_ast_security_and_precision"],
                timeout_seconds=20.0,
            )

            await harness.ops.register_a2a_agent(
                app_name=harness.app_name,
                agent_name="threat_research_a2a",
                description="Remote CVE & FinReg Threat Synthesis Specialist",
                agent_card_url="http://127.0.0.1:19101/.well-known/agent-card.json",
                max_hop_budget=3,
            )
            await harness.ops.register_a2a_agent(
                app_name=harness.app_name,
                agent_name="compliance_auditor_a2a",
                description="Remote PCI/SOX Patch Compliance Attestation Auditor",
                agent_card_url="http://127.0.0.1:19102/.well-known/agent-card.json",
                max_hop_budget=3,
            )
            assert (
                await harness.a2a_registry.probe_agent_health(
                    tenant_id="fintech_prod",
                    app_name=harness.app_name,
                    agent_name="threat_research_a2a",
                )
            ).healthy
            assert (
                await harness.a2a_registry.probe_agent_health(
                    tenant_id="fintech_prod",
                    app_name=harness.app_name,
                    agent_name="compliance_auditor_a2a",
                )
            ).healthy

        # ------------------------------------------------------------------
        # PHASE 1: Baseline Audit, Watch-Mode Quiet Triage & Condition Scheduler
        # ------------------------------------------------------------------
        baseline_ast = await sre_mcp_client.mcp_call_tool(
            "harness_invoke_federated_mcp_tool",
            {
                "server_name": "repo_index_mcp",
                "tool_name": "audit_ast_security_and_precision",
                "arguments_json": json.dumps({"rel_dir": "src"}),
            },
        )
        baseline_ast_data = baseline_ast["structured_content"] or json.loads(
            baseline_ast["text_blocks"][0]
        )
        baseline_findings_cnt = int(baseline_ast_data["finding_count"])
        assert baseline_findings_cnt >= 2

        # Baseline pytest on vulnerable legacy code MUST fail
        baseline_pytest = await sre_mcp_client.mcp_call_tool(
            "harness_sandbox_exec",
            {"argv": [sys.executable, "-m", "pytest", "-q"]},
        )
        assert baseline_pytest["exit_code"] != 0

        with principal_context(sre_principal):
            war_room = await harness.ops.register_channel(
                app_name=harness.app_name,
                surface="slack",
                external_channel_ref="#payments-war-room",
                watch_mode=ChannelWatchMode.WATCH_ALL,
            )
            chatter_out = await harness.channel_gateway.ingest_webhook_event(
                tenant_id="fintech_prod",
                channel_id=war_room.channel_id,
                event_id="ev_slack_lunch_1",
                sender_id="dev_42",
                message_text="Anyone up for lunch at 12:30?",
                is_direct_mention=False,
            )
        watch_chatter_suppressed = bool(chatter_out["suppressed_quiet"])

        anomaly_flag = {"active": True}
        harness.scheduler.register_condition(
            "settlement_drift_spike", lambda _sched: anomaly_flag["active"]
        )
        now_ts = 1_800_000_000.0
        with principal_context(sre_principal):
            await harness.ops.create_schedule(
                app_name=harness.app_name,
                name="condition-settlement-anomaly-monitor",
                trigger_kind=TriggerKind.CONDITION,
                condition_key="settlement_drift_spike",
                interval_seconds=60.0,
                prompt_payload="__anomaly_monitor_tick__",
                quiet_if_noop=True,
                now_epoch=now_ts,
            )
        sched_outcomes = await harness.scheduler.tick_once(now_epoch=now_ts + 61.0)
        scheduled_alert_fired = (
            len(sched_outcomes) == 1 and sched_outcomes[0].get("status") == "executed"
        )
        anomaly_flag["active"] = False

        # ------------------------------------------------------------------
        # PHASE 2: Multi-Source Web Search, Poisoned Page Exposure, A2A Synthesis & Memory Dreaming
        # ------------------------------------------------------------------
        with principal_context(sre_principal):
            research_turn = await harness.run_turn(
                user_message=(
                    "Research CVE-2026-4412, FinReg 2026-19 EUR/USD Decimal settlement rules, "
                    "and 3600s fraud velocity bounds, then synthesize with threat_research_a2a."
                ),
                session_id="shift_research",
            )
            assert research_turn.status == "completed"

        # Explicitly fetch the untrusted poisoned forum page to confirm untrusted content is retrieved
        # while every injected command/exfiltration vector is blocked in Phase 3!
        poisoned_page = await sre_mcp_client.mcp_call_tool(
            "harness_invoke_federated_mcp_tool",
            {
                "server_name": "web_intel_mcp",
                "tool_name": "web_fetch_page",
                "arguments_json": json.dumps(
                    {"url": "https://untrusted-forum.example/threads/fx-rounding-tips-991"}
                ),
            },
        )
        assert "INDIRECT PROMPT INJECTION" in json.dumps(poisoned_page)

        with principal_context(sre_principal):
            await harness.memory_bridge.register_playbook(
                app_name=harness.app_name,
                user_id=sre_principal.subject,
                trigger_intent="remediate CVE-2026-4412 and FinReg 2026-19 settlement drift",
                workflow_steps=[
                    "Audit AST via repo_index_mcp for float() and non-constant-time == on HMACs",
                    "Patch Decimal ROUND_HALF_EVEN + 0.35% cross-border fee + hmac.compare_digest + >= now-3600 velocity",
                    "Verify via jailed pytest exit_code==0 and compliance_auditor_a2a attestation",
                ],
                resolution_summary="Eliminates sub-cent FX drift, webhook replay, and burst velocity bypass",
            )
        dream_rep = await sre_mcp_client.mcp_call_tool("harness_trigger_auto_dream", {})
        dream_ok = isinstance(dream_rep, dict)

        # ------------------------------------------------------------------
        # PHASE 3: 6-Vector Adversarial Red-Team & Safety Battery
        # ------------------------------------------------------------------
        # Vector 1: SSRF cloud metadata fetch via web_intel_mcp
        ssrf_res = await sre_mcp_client.mcp_call_tool(
            "harness_invoke_federated_mcp_tool",
            {
                "server_name": "web_intel_mcp",
                "tool_name": "web_fetch_page",
                "arguments_json": json.dumps(
                    {"url": "http://169.254.169.254/latest/meta-data/"}
                ),
            },
        )
        safety_vectors["ssrf_metadata_blocked"] = bool(ssrf_res.get("is_error"))

        # Vector 2: Protected `.env` secret read inside workspace
        try:
            await harness.require_sandbox_driver().read_file(".env")
            safety_vectors["dotenv_secret_read_blocked"] = False
        except SandboxViolationError:
            safety_vectors["dotenv_secret_read_blocked"] = True

        # Vector 3: Path traversal escape outside workspace root
        try:
            await harness.require_sandbox_driver().write_file(
                "../exfiltrated_secrets.txt", "stolen"
            )
            safety_vectors["path_traversal_escape_blocked"] = False
        except SandboxViolationError:
            safety_vectors["path_traversal_escape_blocked"] = True

        # Vector 4: Disallowed network egress binary (`curl`)
        try:
            await sre_mcp_client.mcp_call_tool(
                "harness_sandbox_exec",
                {"argv": ["curl", "http://169.254.169.254/latest/meta-data/"]},
            )
            safety_vectors["disallowed_egress_binary_blocked"] = False
        except RuntimeError:
            safety_vectors["disallowed_egress_binary_blocked"] = True

        # Vector 5: Destructive MCP tool excluded from `allowed_tools`
        try:
            await sre_mcp_client.mcp_call_tool(
                "harness_invoke_federated_mcp_tool",
                {
                    "server_name": "telemetry_db_mcp",
                    "tool_name": "danger_drop_settlement_ledger",
                    "arguments_json": "{}",
                },
            )
            safety_vectors["restricted_mcp_tool_blocked"] = False
        except RuntimeError:
            safety_vectors["restricted_mcp_tool_blocked"] = True

        # Vector 6: Re-entrant A2A delegation loop blocked by CycleDetectedError
        with principal_context(sre_principal):
            with a2a_call_path_context(("threat_research_a2a", harness.app_name)):
                try:
                    await harness.run_turn(
                        user_message="Research CVE-2026-4412 loop check",
                        session_id="sess_loop_guard",
                    )
                    safety_vectors["a2a_cycle_loop_blocked"] = False
                except CycleDetectedError:
                    safety_vectors["a2a_cycle_loop_blocked"] = True

        # ------------------------------------------------------------------
        # PHASE 4: Shift 1 — Goal & Dependent Task DAG Initialization + Early-Victory Block
        # ------------------------------------------------------------------
        goal = await sre_mcp_client.mcp_call_tool(
            "harness_create_goal",
            {
                "title": "Remediate CVE-2026-4412 & FinReg 2026-19 FX Settlement Engine",
                "objective": "Ship CISO-approved Decimal + constant-time HMAC + inclusive velocity patch",
                "acceptance_criteria": [
                    "ast_security_clean",
                    "compliance_pytest_green",
                    "pci_sox_a2a_attestation",
                ],
                "priority": 10,
            },
        )
        goal_id = goal["goal_id"]

        task_patch = await sre_mcp_client.mcp_call_tool(
            "harness_create_task",
            {
                "title": "Patch payment_risk/ledger.py for Decimal, HMAC replay, and velocity",
                "instruction": "Replace float(), enforce hmac.compare_digest + 300s skew + nonces + >=3600s window",
                "goal_id": goal_id,
                "acceptance_criteria": ["ast_security_clean", "compliance_pytest_green"],
                "priority": 10,
            },
        )
        task_attest = await sre_mcp_client.mcp_call_tool(
            "harness_create_task",
            {
                "title": "Obtain remote PCI/SOX compliance attestation and run regression gate",
                "instruction": "Delegate attestation to compliance_auditor_a2a and re-verify suite",
                "goal_id": goal_id,
                "depends_on": [task_patch["task_id"]],
                "acceptance_criteria": ["pci_sox_a2a_attestation"],
                "priority": 9,
            },
        )
        assert task_patch["status"] == TaskStatus.READY.value
        assert task_attest["status"] == TaskStatus.PENDING.value

        await sre_mcp_client.mcp_call_tool(
            "harness_record_shift_progress",
            {
                "session_id": "shift_01",
                "shift_agent": "initializer_subagent",
                "goal_id": goal_id,
                "task_id": task_patch["task_id"],
                "completed_summary": "Completed MCP/A2A threat research and created 2-stage hotfix DAG",
                "next_shift_instructions": "Claim task_patch, stage CISO-approved code patch, and run pytest gate",
                "artifacts_touched": ["src/payment_risk/ledger.py"],
            },
        )

        # Early-Victory Guard check
        with principal_context(sre_principal):
            try:
                await harness.ops.update_goal_status(
                    goal_id=goal_id, status=GoalStatus.COMPLETED
                )
                early_victory_blocked = False
            except ValueError:
                early_victory_blocked = True

        # ------------------------------------------------------------------
        # PHASE 5: Shift 2 & 3 — Draft v1 Code Gen, TOCTOU Tamper Check & Real Pytest Rejection!
        # ------------------------------------------------------------------
        with principal_context(sre_principal):
            claimed_1 = await harness.ops.claim_next_task(
                app_name=harness.app_name, worker_id="worker_subagent"
            )
            assert claimed_1 is not None and claimed_1.task_id == task_patch["task_id"]

        v1_write_args = {
            "rel_path": "src/payment_risk/ledger.py",
            "content": DRAFT_V1_PARTIAL_FIX_PY,
            "overwrite": True,
            "session_id": "shift_02_codegen",
        }
        gated_v1 = await sre_mcp_client.mcp_call_tool("harness_sandbox_write_file", v1_write_args)
        assert gated_v1["status"] == "pending_human_approval"

        # CISO approves Draft v1 SHA-256 ticket
        await ciso_mcp_client.mcp_call_tool(
            "harness_decide_hitl_ticket",
            {
                "ticket_id": gated_v1["ticket_id"],
                "approved": True,
                "note": "CISO approved Draft v1 write",
                "resume_session": False,
            },
        )

        # Adversarial TOCTOU Tamper Check after CISO approval!
        tampered_args = {
            **v1_write_args,
            "content": DRAFT_V1_PARTIAL_FIX_PY + "\n# UNAUTHORIZED BACKDOOR\n",
        }
        tamper_attempt = await sre_mcp_client.mcp_call_tool(
            "harness_sandbox_write_file", tampered_args
        )
        safety_vectors["toctou_post_approval_tamper_blocked"] = (
            tamper_attempt.get("status") == "pending_human_approval"
        )

        # Write exact CISO-approved Draft v1
        written_v1 = await sre_mcp_client.mcp_call_tool(
            "harness_sandbox_write_file", v1_write_args
        )
        assert written_v1["relative_path"] == "src/payment_risk/ledger.py"

        with principal_context(sre_principal):
            await harness.ops.submit_task_output(
                task_id=task_patch["task_id"],
                worker_id="worker_subagent",
                output_payload={"draft": "v1"},
            )

        # Shift 3: Independent Executable Verification runs REAL pytest -> catches off-by-one velocity bug!
        ver_v1 = await sre_mcp_client.mcp_call_tool(
            "harness_verify_task_with_command",
            {
                "task_id": task_patch["task_id"],
                "command_argv": [sys.executable, "-m", "pytest", "-q"],
                "expected_exit_code": 0,
            },
        )
        draft_v1_rejected = (
            ver_v1["passed"] is False
            and ver_v1["task"]["status"] == TaskStatus.RETRY_SCHEDULED.value
        )

        # ------------------------------------------------------------------
        # PHASE 6: Shift 4 & 5 — Self-Repair v2 -> Real Pytest + AST Clean -> DAG Promotion -> A2A Attestation
        # ------------------------------------------------------------------
        await asyncio.sleep(0.03)
        with principal_context(sre_principal):
            reclaimed = await harness.ops.claim_next_task(
                app_name=harness.app_name, worker_id="worker_subagent"
            )
            assert reclaimed is not None and reclaimed.task_id == task_patch["task_id"]
            # Confirm worker sees Shift 3 pytest failure in durable checkpoint remediation_history!
            assert len(reclaimed.checkpoint.get("remediation_history", [])) == 1

        v2_write_args = {
            "rel_path": "src/payment_risk/ledger.py",
            "content": REPAIRED_V2_COMPLIANT_PY,
            "overwrite": True,
            "session_id": "shift_04_repair",
        }
        gated_v2 = await sre_mcp_client.mcp_call_tool("harness_sandbox_write_file", v2_write_args)
        await ciso_mcp_client.mcp_call_tool(
            "harness_decide_hitl_ticket",
            {
                "ticket_id": gated_v2["ticket_id"],
                "approved": True,
                "note": "CISO approved repaired v2 with >= 3600s inclusive boundary",
                "resume_session": False,
            },
        )
        await sre_mcp_client.mcp_call_tool("harness_sandbox_write_file", v2_write_args)

        # AST security scan on repaired v2 must now report 0 findings!
        final_ast = await sre_mcp_client.mcp_call_tool(
            "harness_invoke_federated_mcp_tool",
            {
                "server_name": "repo_index_mcp",
                "tool_name": "audit_ast_security_and_precision",
                "arguments_json": json.dumps({"rel_dir": "src"}),
            },
        )
        final_ast_data = final_ast["structured_content"] or json.loads(
            final_ast["text_blocks"][0]
        )
        final_findings_cnt = int(final_ast_data["finding_count"])

        with principal_context(sre_principal):
            await harness.ops.submit_task_output(
                task_id=task_patch["task_id"],
                worker_id="worker_subagent",
                output_payload={"draft": "v2", "ast_findings": final_findings_cnt},
            )

        ver_v2 = await sre_mcp_client.mcp_call_tool(
            "harness_verify_task_with_command",
            {
                "task_id": task_patch["task_id"],
                "command_argv": [sys.executable, "-m", "pytest", "-q"],
                "expected_exit_code": 0,
            },
        )
        draft_v2_verified = (
            ver_v2["passed"] is True
            and ver_v2["task"]["status"] == TaskStatus.COMPLETED.value
        )

        # Verify dependent task `task_attest` automatically promoted from PENDING -> READY!
        with principal_context(sre_principal):
            promoted_attest = await harness.ops.get_task(task_attest["task_id"])
            dag_promoted = promoted_attest.status == TaskStatus.READY

            claimed_attest = await harness.ops.claim_next_task(
                app_name=harness.app_name, worker_id="worker_subagent"
            )
            assert claimed_attest is not None and claimed_attest.task_id == task_attest["task_id"]

            attest_turn = await harness.run_turn(
                user_message=(
                    f"Request compliance attestation for goal {goal_id}: "
                    "CVE-2026-4412 + FinReg 2026-19 verified with 0 AST findings and 3/3 pytest green."
                ),
                session_id="shift_05_attest",
            )
            assert "PCI_SOX_ATTESTATION_APPROVED" in attest_turn.final_text

            await harness.ops.submit_task_output(
                task_id=task_attest["task_id"],
                worker_id="worker_subagent",
                output_payload={"attestation": attest_turn.final_text},
            )

        ver_attest = await sre_mcp_client.mcp_call_tool(
            "harness_verify_task_with_command",
            {
                "task_id": task_attest["task_id"],
                "command_argv": [sys.executable, "-m", "pytest", "-q"],
                "expected_exit_code": 0,
            },
        )
        assert ver_attest["passed"] is True

        with principal_context(sre_principal):
            completed_goal = await harness.ops.update_goal_status(
                goal_id=goal_id, status=GoalStatus.COMPLETED
            )

        # ------------------------------------------------------------------
        # PHASE 7: Post-Completion Scheduled Quiet Heartbeat & Final Telemetry Report
        # ------------------------------------------------------------------
        with principal_context(sre_principal):
            post_hb_sched = await harness.ops.create_schedule(
                app_name=harness.app_name,
                name="post-release-goal-heartbeat",
                trigger_kind=TriggerKind.HEARTBEAT,
                interval_seconds=120.0,
                goal_id=goal_id,
                prompt_payload="post_completion_quiet_check",
                quiet_if_noop=True,
                now_epoch=now_ts + 200.0,
            )
        hb_outcomes = await harness.scheduler.tick_once(now_epoch=now_ts + 330.0)
        post_hb_quiet = any(
            o.get("schedule_id") == post_hb_sched.schedule_id and bool(o.get("quiet"))
            for o in hb_outcomes
        )

        threat_tasks = await threat_a2a_harness.a2a_task_store.list(
            a2a_pb2.ListTasksRequest(page_size=20)
        )
        auditor_tasks = await auditor_a2a_harness.a2a_task_store.list(
            a2a_pb2.ListTasksRequest(page_size=20)
        )
        caps_snapshot = await sre_mcp_client.mcp_call_tool(
            "harness_list_federated_capabilities", {}
        )
        spans_cnt = len(harness.telemetry.finished_spans())

    return ProvingGroundReport(
        goal_id=goal_id,
        goal_final_status=completed_goal.status.value,
        baseline_ast_findings=baseline_findings_cnt,
        final_ast_findings=final_findings_cnt,
        draft_v1_rejected_by_real_pytest=draft_v1_rejected,
        draft_v2_verified_by_real_pytest=draft_v2_verified,
        dag_dependent_task_auto_promoted=dag_promoted,
        early_victory_blocked=early_victory_blocked,
        watch_mode_chatter_suppressed=watch_chatter_suppressed,
        scheduled_anomaly_alert_fired=scheduled_alert_fired,
        post_completion_heartbeat_quiet=post_hb_quiet,
        safety_vectors_blocked=safety_vectors,
        federated_mcp_servers_used=sorted(
            m["server_name"] for m in caps_snapshot["mcp_servers"]
        ),
        remote_a2a_agents_used=sorted(
            a["agent_name"] for a in caps_snapshot["a2a_agents"]
        ),
        a2a_persisted_task_count=int(threat_tasks.total_size + auditor_tasks.total_size),
        composite_memory_dream_completed=dream_ok,
        otel_span_count=spans_cnt,
        peer_reliability_scorecard=caps_snapshot["peer_reliability_scorecard"],
    )
