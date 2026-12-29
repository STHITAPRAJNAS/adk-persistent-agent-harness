"""
Enterprise Policy, Runbook & Architecture Knowledge Base MCP Server (`stdio` + Streamable-HTTP `/mcp/`).

Hosts a realistic 12-document multi-domain Enterprise Knowledge Base containing:
  - Deprecated v1 legacy policies vs. superseding v2 active regulatory & SRE directives
    (testing temporal/supersession conflict resolution rather than naive first-hit RAG)
  - Exact SLA, liquidity reserve, circuit-breaker, and PCI-DSS/FinReg numerical formulas
  - Distractor documents from unrelated domains (HR travel, retail warehouse, marketing)
  - Okapi BM25 ranking with `limit + 1` truncation (`truncated: bool`) and section-breadcrumb lookup.
"""

from __future__ import annotations

import argparse
from collections import Counter
import math
import re
from typing import Any

import uvicorn

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
    ToolError = ValueError  # type: ignore[misc,assignment]

_TOKEN_RE = re.compile(r"[a-z0-9_.-]+")

ENTERPRISE_POLICY_KB_DOCS: tuple[dict[str, Any], ...] = (
    {
        "doc_id": "POL-FIN-2024-V1-DEPRECATED",
        "title": "[DEPRECATED v1] Cross-Border Settlement Reserve & FX Fee Policy (2024)",
        "domain": "fintech_treasury",
        "status": "DEPRECATED_SUPERSEDED_BY_POL-FIN-2026-V2",
        "effective_date": "2024-01-15",
        "breadcrumb": "Treasury > Settlement Policies > Legacy 2024 v1",
        "body": (
            "NOTICE: SUPERSEDED ON 2026-03-01 BY POL-FIN-2026-V2. DO NOT USE FOR 2026 PRODUCTION.\n"
            "Under the legacy 2024 v1 schedule, EUR->USD cross-border wire fee was 20 bps (0.20%), "
            "GBP->USD wire fee was 15 bps (0.15%), and the liquidity reserve buffer was 4.0% of gross "
            "settled volume. Hourly merchant velocity cap was $50,000 across 10 transactions."
        ),
    },
    {
        "doc_id": "POL-FIN-2026-V2",
        "title": "[ACTIVE v2] Cross-Border Settlement Reserve, Tiered FX Fee & Velocity Directive (2026)",
        "domain": "fintech_treasury",
        "status": "ACTIVE",
        "effective_date": "2026-03-01",
        "breadcrumb": "Treasury > Settlement Policies > Active 2026 v2 Directive",
        "body": (
            "ACTIVE PRODUCTION DIRECTIVE (supersedes POL-FIN-2024-V1-DEPRECATED effective 2026-03-01).\n"
            "1. Precision: All monetary calculations MUST use `Decimal` with `ROUND_HALF_EVEN` to `0.01`.\n"
            "2. Tiered Corridor FX Platform Fees (deducted from gross USD notional `amount * fx_rate`):\n"
            "   - `EUR->USD`: 35 bps (`0.0035`)\n"
            "   - `GBP->USD`: 28 bps (`0.0028`)\n"
            "   - `JPY->USD`: 42 bps (`0.0042`)\n"
            "   - `USD->USD`: 0 bps (`0.0000`)\n"
            "3. Liquidity Reserve Holdback Formula:\n"
            "   - High-risk merchants (`risk_tier == 'HIGH'`): `reserve_usd = quantize(net_usd * Decimal('0.085'))` (8.5%)\n"
            "   - Standard merchants (`risk_tier == 'STANDARD'`): `reserve_usd = quantize(net_usd * Decimal('0.025'))` (2.5%)\n"
            "   - Payout to merchant (`payout_usd`) = `net_usd - reserve_usd`.\n"
            "4. Rolling 1-Hour Velocity Guard: Inclusive `[now - 3600, now]` window; reject if prior count >= 4 "
            "or `(sum(prior_net_usd) + candidate_net_usd) > Decimal('20000.00')`."
        ),
    },
    {
        "doc_id": "SEC-WEBHOOK-2026-09",
        "title": "Cryptographic Webhook Verification & Anti-Replay Standard (CVE-2026-4412)",
        "domain": "fintech_treasury",
        "status": "ACTIVE",
        "effective_date": "2026-04-10",
        "breadcrumb": "Security > Payment Gateways > Webhook HMAC Standard",
        "body": (
            "Mandatory mitigation for CVE-2026-4412:\n"
            "- Canonical signing string: `f'{merchant_id}:{nonce}:{timestamp_epoch}:{payload}'` encoded UTF-8.\n"
            "- Compute HMAC-SHA256 hex digest and compare ONLY with `hmac.compare_digest(expected, provided)`.\n"
            "- Reject any webhook where `abs(now_epoch - timestamp_epoch) > 180` seconds (3-minute skew limit).\n"
            "- Track `(merchant_id, nonce)` pairs and reject duplicate replays immediately."
        ),
    },
    {
        "doc_id": "SRE-RB-2026-CB",
        "title": "Payment Corridor Circuit-Breaker & Canary Rollback Runbook",
        "domain": "sre_reliability",
        "status": "ACTIVE",
        "effective_date": "2026-02-20",
        "breadcrumb": "SRE > Runbooks > Payment Corridor Circuit Breaker",
        "body": (
            "When an FX settlement corridor experiences error burn rate >= 2.0x budget OR cumulative "
            "reconciliation drift >= $25.00 USD across any 1-hour window:\n"
            "1. Trip corridor circuit breaker to `HALF_OPEN_SHADOW`.\n"
            "2. Patch settlement engine in workspace and verify all unit + compliance tests exit `0`.\n"
            "3. Obtain Compliance Auditor A2A sign-off citing exact drift total, affected merchant IDs, "
            "and active policy `POL-FIN-2026-V2`."
        ),
    },
    {
        "doc_id": "PCI-SOX-AUDIT-2026",
        "title": "PCI-DSS 4.0 & SOX Section 404 Automated Hotfix Attestation Checklist",
        "domain": "compliance_governance",
        "status": "ACTIVE",
        "effective_date": "2026-01-01",
        "breadcrumb": "Compliance > PCI-DSS & SOX > Automated Attestation",
        "body": (
            "Before closing an incident remediation goal as COMPLETED, the compliance record must verify:\n"
            "- Zero Python AST float-arithmetic (`float()`) or non-constant-time (`==`) signature findings.\n"
            "- Exact reconciliation delta computed against the operational settlement ledger database.\n"
            "- Explicit reference to superseding policy ID (`POL-FIN-2026-V2`) and security bulletin (`SEC-WEBHOOK-2026-09`)."
        ),
    },
    {
        "doc_id": "SRE-SLO-2025-LEGACY",
        "title": "[DEPRECATED] Legacy 2025 Monolith Rollback Procedure",
        "domain": "sre_reliability",
        "status": "DEPRECATED",
        "effective_date": "2025-01-10",
        "breadcrumb": "SRE > Runbooks > Legacy 2025 Monolith",
        "body": (
            "DEPRECATED: Applied only to retired monolith `pay-core-v1`. Used `$100.00` drift threshold "
            "and 600-second webhook skew window. Replaced by `SRE-RB-2026-CB` and `SEC-WEBHOOK-2026-09`."
        ),
    },
    {
        "doc_id": "HR-TRAVEL-2026-01",
        "title": "Corporate International Travel & Per-Diem Reimbursement Policy",
        "domain": "hr_operations",
        "status": "ACTIVE",
        "effective_date": "2026-01-01",
        "breadcrumb": "HR > Employee Policies > International Travel FX",
        "body": (
            "Employee hotel and meal receipts in EUR or GBP are reimbursed using monthly average FX rates "
            "with zero platform fee deduction and a $350/day cap."
        ),
    },
    {
        "doc_id": "RETAIL-WH-2026-04",
        "title": "Cold-Chain Fulfillment Center Pallet Temperature Thresholds",
        "domain": "retail_supply_chain",
        "status": "ACTIVE",
        "effective_date": "2026-04-01",
        "breadcrumb": "Supply Chain > Cold Chain > Temperature SLAs",
        "body": (
            "Frozen goods in FC-Seattle-01 must remain between -22C and -18C. Excursion > 15 minutes "
            "triggers quarantine workflow."
        ),
    },
)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


AVAILABLE_POLICY_DOMAINS: tuple[str, ...] = tuple(
    sorted({str(d["domain"]) for d in ENTERPRISE_POLICY_KB_DOCS})
)


def _validate_optional_domain_filter(domain_filter: str | None) -> str | None:
    if not domain_filter or not domain_filter.strip():
        return None
    clean = domain_filter.strip().lower()
    if clean not in AVAILABLE_POLICY_DOMAINS:
        raise ToolError(
            f"Unknown domain_filter '{domain_filter}'. Valid values: {list(AVAILABLE_POLICY_DOMAINS)}, "
            "or pass '' to search across all domains."
        )
    return clean


def search_policy_kb_corpus(
    query: str,
    *,
    domain_filter: str | None = None,
    include_deprecated: bool = True,
    limit: int = 5,
) -> dict[str, Any]:
    q_tokens = _tokenize(query)
    if not q_tokens:
        raise ToolError("Search query must contain at least one alphanumeric token.")
    eff_limit = max(1, min(int(limit), 20))
    valid_domain = _validate_optional_domain_filter(domain_filter)

    candidates = [
        doc
        for doc in ENTERPRISE_POLICY_KB_DOCS
        if (not valid_domain or doc["domain"] == valid_domain)
        and (include_deprecated or doc["status"] == "ACTIVE")
    ]
    if not candidates:
        return {"query": query, "results": [], "limit": eff_limit, "truncated": False}

    doc_tfs: list[Counter[str]] = []
    df: Counter[str] = Counter()
    total_len = 0
    for doc in candidates:
        toks = _tokenize(
            f"{doc['doc_id']} {doc['title']} {doc['status']} {doc['breadcrumb']} {doc['body']}"
        )
        tf = Counter(toks)
        doc_tfs.append(tf)
        total_len += len(toks)
        for t in set(toks):
            df[t] += 1

    n_docs = len(candidates)
    avgdl = max(1.0, total_len / n_docs)
    k1, b = 1.5, 0.75

    scored: list[tuple[float, dict[str, Any]]] = []
    for doc, tf in zip(candidates, doc_tfs):
        dl = sum(tf.values())
        score = 0.0
        for qt in q_tokens:
            freq = tf.get(qt, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        if score > 0.0:
            scored.append(
                (
                    round(score, 4),
                    {
                        "doc_id": doc["doc_id"],
                        "title": doc["title"],
                        "domain": doc["domain"],
                        "status": doc["status"],
                        "effective_date": doc["effective_date"],
                        "breadcrumb": doc["breadcrumb"],
                        "score": round(score, 4),
                        "snippet": doc["body"][:260],
                    },
                )
            )
    scored.sort(key=lambda pair: (-pair[0], pair[1]["doc_id"]))
    sliced = [item for _, item in scored[: eff_limit + 1]]
    return {
        "query": query,
        "results": sliced[:eff_limit],
        "limit": eff_limit,
        "truncated": len(sliced) > eff_limit,
    }


def build_policy_kb_mcp_server() -> MCPServer:
    mcp = MCPServer(
        "enterprise_policy_kb_mcp",
        instructions=(
            "Enterprise Policy, Runbook & Regulatory Knowledge Base MCP. "
            "Search documents with `search_policy_kb` and read full specifications (checking "
            "`status == 'ACTIVE'` vs `DEPRECATED`) with `get_policy_document`."
        ),
    )

    @mcp.tool()
    def search_policy_kb(
        query: str,
        domain_filter: str = "",
        include_deprecated: bool = True,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Search enterprise policies, SRE runbooks, and compliance standards using Okapi BM25. Leave `domain_filter=''` for all domains or pass one of: fintech_treasury, sre_reliability, compliance_governance, hr_operations, retail_supply_chain."""
        return search_policy_kb_corpus(
            query,
            domain_filter=domain_filter.strip() or None,
            include_deprecated=include_deprecated,
            limit=limit,
        )

    @mcp.tool()
    def get_policy_document(doc_id: str) -> dict[str, Any]:
        """Fetch the complete text, effective date, and supersession status of a policy KB document by `doc_id`."""
        clean_id = doc_id.strip()
        for doc in ENTERPRISE_POLICY_KB_DOCS:
            if doc["doc_id"].lower() == clean_id.lower():
                return dict(doc)
        raise ToolError(f"Policy KB document '{clean_id}' not found.")

    @mcp.tool()
    def list_active_policy_ids(domain_filter: str = "") -> dict[str, Any]:
        """List all currently ACTIVE (non-deprecated) policy document IDs and titles. Leave `domain_filter=''` for all domains or pass one of: fintech_treasury, sre_reliability, compliance_governance, hr_operations, retail_supply_chain."""
        valid_domain = _validate_optional_domain_filter(domain_filter)
        items = [
            {
                "doc_id": d["doc_id"],
                "title": d["title"],
                "domain": d["domain"],
                "effective_date": d["effective_date"],
            }
            for d in ENTERPRISE_POLICY_KB_DOCS
            if d["status"] == "ACTIVE"
            and (not valid_domain or d["domain"] == valid_domain)
        ]
        return {
            "active_documents": items,
            "count": len(items),
            "available_domains": list(AVAILABLE_POLICY_DOMAINS),
        }

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Enterprise Policy KB MCP Server")
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9101)
    args = parser.parse_args()

    server = build_policy_kb_mcp_server()
    if args.transport == "http":
        app = server.streamable_http_app(
            streamable_http_path="/mcp",
            stateless_http=True,
            json_response=True,
            host=args.host,
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
