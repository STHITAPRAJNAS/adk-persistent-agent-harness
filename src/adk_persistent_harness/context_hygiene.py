from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from .models import GoalStatus, SkillDescriptor
from .security import (
    DomainBoundaryViolationError,
    get_current_domain_scope,
    get_current_harness_principal,
)
from .telemetry import HarnessTelemetry

if TYPE_CHECKING:
    from .remote_client import AdaptivePeerScorecard
    from .store import ControlPlaneStorePort

_EXCLUDED_NAS_DIRS = frozenset({".SynologyWorkingDirectory", "SynologyDrive", "__pycache__", ".git"})


class ProgressiveSkillRegistry:
    """
    Discovers modular `SKILL.md` files from workspace-relative skill directories and
    exposes a lightweight index up front while loading full instructions progressively on demand.
    """

    def __init__(self, skill_roots: Sequence[str | Path] = ()) -> None:
        self._roots = [Path(p) for p in skill_roots]
        self._skills: dict[str, SkillDescriptor] = {}
        self.reload()

    @staticmethod
    def _parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
        stripped = raw_text.lstrip()
        if not stripped.startswith("---"):
            return {}, raw_text
        lines = stripped.splitlines()
        end_idx = None
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                end_idx = idx
                break
        if end_idx is None:
            return {}, raw_text
        meta: dict[str, Any] = {}
        for line in lines[1:end_idx]:
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            key = k.strip().lower()
            val = v.strip().strip("'\"")
            if key == "tags":
                cleaned = val.strip("[]")
                meta["tags"] = [
                    item.strip().strip("'\"")
                    for item in cleaned.split(",")
                    if item.strip()
                ]
            else:
                meta[key] = val
        body = "\n".join(lines[end_idx + 1 :]).strip()
        return meta, body

    def reload(self) -> int:
        discovered: dict[str, SkillDescriptor] = {}
        for root in self._roots:
            if not root.exists():
                continue
            for skill_file in sorted(root.rglob("SKILL.md")):
                if any(part in _EXCLUDED_NAS_DIRS for part in skill_file.parts):
                    continue
                raw = skill_file.read_text(encoding="utf-8")
                meta, body = self._parse_frontmatter(raw)
                name = str(meta.get("name") or skill_file.parent.name).strip()
                desc = str(
                    meta.get("description")
                    or (body.splitlines()[0].lstrip("# ").strip() if body else name)
                )
                try:
                    rel_path = skill_file.relative_to(root).as_posix()
                except ValueError:
                    rel_path = skill_file.name
                discovered[name] = SkillDescriptor(
                    skill_name=name,
                    description=desc,
                    relative_path=rel_path,
                    tags=list(meta.get("tags") or []),
                    body_markdown=body,
                )
        self._skills = discovered
        return len(self._skills)

    def list_skills(
        self, *, allowed_skills: Sequence[str] | None = None
    ) -> list[dict[str, Any]]:
        allowed_set = set(allowed_skills) if allowed_skills is not None else None
        return [
            {
                "skill_name": s.skill_name,
                "description": s.description,
                "tags": s.tags,
                "relative_path": s.relative_path,
            }
            for s in sorted(self._skills.values(), key=lambda x: x.skill_name)
            if allowed_set is None or s.skill_name in allowed_set
        ]

    def load_skill(
        self,
        skill_name: str,
        *,
        allowed_skills: Sequence[str] | None = None,
        domain_id: str | None = None,
    ) -> SkillDescriptor:
        if allowed_skills is not None and skill_name not in set(allowed_skills):
            raise DomainBoundaryViolationError(
                f"Domain boundary violation: skill '{skill_name}' is not permitted "
                f"in strict domain '{domain_id or 'active'}' (allowed={list(allowed_skills)})."
            )
        desc = self._skills.get(skill_name)
        if desc is None:
            available = ", ".join(sorted(self._skills)) or "none"
            raise KeyError(
                f"Skill '{skill_name}' not found in registry. Available skills: [{available}]"
            )
        return desc


class ContextHygieneAdkPlugin(BasePlugin):
    """
    Anthropic-inspired Context Engineering Google ADK `BasePlugin`:
      1. **Tool-Result Clearing**: Replaces bulky historical `function_response` payloads older
         than `preserve_recent_tool_results` with lightweight structural placeholders on the
         in-flight `LlmRequest` while preserving every `function_call` record and leaving the
         durable session event log untouched.
      2. **Shift Handover & Active Goal Orientation**: Injects concise active Goal status,
         latest Shift Progress Ledger handover instructions, and available `SKILL.md` catalog
         metadata so every multi-session shift starts oriented without context bloat.
    """

    def __init__(
        self,
        *,
        store: "ControlPlaneStorePort | None" = None,
        skill_registry: ProgressiveSkillRegistry | None = None,
        peer_scorecard: "AdaptivePeerScorecard | None" = None,
        telemetry: HarnessTelemetry | None = None,
        default_tenant_id: str = "local",
        preserve_recent_tool_results: int = 4,
        max_historical_tool_chars: int = 400,
        preview_chars: int = 160,
        inject_shift_orientation: bool = True,
        name: str = "context_hygiene_plugin",
    ) -> None:
        super().__init__(name=name)
        self.store = store
        self.skill_registry = skill_registry
        self.peer_scorecard = peer_scorecard
        self.telemetry = telemetry
        self.default_tenant_id = default_tenant_id
        self.preserve_recent_tool_results = max(0, int(preserve_recent_tool_results))
        self.max_historical_tool_chars = max(80, int(max_historical_tool_chars))
        self.preview_chars = max(40, int(preview_chars))
        self.inject_shift_orientation = inject_shift_orientation
        self._oriented_invocations: set[str] = set()

    def _clear_stale_tool_results(self, contents: list[types.Content], app_name: str) -> list[types.Content]:
        fr_locations: list[tuple[int, int]] = []
        for c_idx, content in enumerate(contents):
            for p_idx, part in enumerate(content.parts or []):
                if part.function_response is not None:
                    fr_locations.append((c_idx, p_idx))

        if len(fr_locations) <= self.preserve_recent_tool_results:
            return contents

        cutoff = (
            len(fr_locations) - self.preserve_recent_tool_results
            if self.preserve_recent_tool_results > 0
            else len(fr_locations)
        )
        candidate_set = set(fr_locations[:cutoff])
        cleared_results = 0
        cleared_chars = 0
        rewritten_contents: list[types.Content] = []

        for c_idx, content in enumerate(contents):
            parts = list(content.parts or [])
            mutated = False
            new_parts: list[types.Part] = []
            for p_idx, part in enumerate(parts):
                if (c_idx, p_idx) not in candidate_set or part.function_response is None:
                    new_parts.append(part)
                    continue
                fr = part.function_response
                serialized = json.dumps(fr.response or {}, default=str)
                orig_len = len(serialized)
                if orig_len <= self.max_historical_tool_chars:
                    new_parts.append(part)
                    continue

                mutated = True
                cleared_results += 1
                placeholder_resp = {
                    "_cleared_by_context_hygiene": True,
                    "tool": fr.name,
                    "original_chars": orig_len,
                    "preview": serialized[: self.preview_chars] + "...",
                    "hint": "Historical tool payload cleared to preserve attention budget; re-run tool or recall memory if needed.",
                }
                new_len = len(json.dumps(placeholder_resp))
                cleared_chars += max(0, orig_len - new_len)
                new_fr = types.FunctionResponse(
                    id=fr.id,
                    name=fr.name,
                    response=placeholder_resp,
                )
                new_parts.append(types.Part(function_response=new_fr))

            if mutated:
                rewritten_contents.append(types.Content(role=content.role, parts=new_parts))
            else:
                rewritten_contents.append(content)

        if cleared_results > 0 and self.telemetry is not None:
            self.telemetry.metrics.inc_counter(
                "adk_harness_context_hygiene_cleared_results_total",
                float(cleared_results),
                labels={"app_name": app_name},
                help_text="Total historical tool_result blocks cleared by ContextHygieneAdkPlugin",
            )
            self.telemetry.metrics.inc_counter(
                "adk_harness_context_hygiene_cleared_chars_total",
                float(cleared_chars),
                labels={"app_name": app_name},
                help_text="Total characters saved by clearing historical tool_result payloads",
            )
        return rewritten_contents

    async def before_model_callback(self, *, callback_context: Any, llm_request: Any) -> Any:
        session = getattr(callback_context, "session", None)
        app_name = str(
            getattr(session, "app_name", None)
            or getattr(callback_context, "agent_name", None)
            or "adk_app"
        )
        user_id = str(getattr(session, "user_id", None) or "system")
        inv_id = str(getattr(callback_context, "invocation_id", None) or id(callback_context))

        raw_contents = list(getattr(llm_request, "contents", None) or [])
        if raw_contents:
            llm_request.contents = self._clear_stale_tool_results(raw_contents, app_name=app_name)

        if not self.inject_shift_orientation or inv_id in self._oriented_invocations:
            return None
        self._oriented_invocations.add(inv_id)
        if len(self._oriented_invocations) > 2048:
            self._oriented_invocations.clear()
            self._oriented_invocations.add(inv_id)

        sections: list[str] = []
        active_domain = get_current_domain_scope()
        if active_domain is not None:
            boundary_lines = [
                f"Domain: {active_domain.domain_id} ({active_domain.title})",
                f"Strict Boundary: {active_domain.strict_boundary}",
                f"Permitted A2A Agents: {active_domain.allowed_a2a_agents or ['none']}",
                f"Permitted MCP Servers: {active_domain.allowed_mcp_servers or ['none']}",
            ]
            if active_domain.domain_instructions.strip():
                boundary_lines.append(f"Domain Directives: {active_domain.domain_instructions.strip()}")
            sections.append(
                "Active Registered Domain Boundary (stay strictly within these capabilities):\n"
                + "\n".join(f"- {ln}" for ln in boundary_lines)
            )

        if self.store is not None:
            principal = get_current_harness_principal()
            eff_tenant = principal.tenant_id if principal is not None else self.default_tenant_id
            if eff_tenant != "*":
                goals_page = await self.store.list_goals(
                    tenant_id=eff_tenant,
                    app_name=app_name,
                    user_id=user_id,
                    status=GoalStatus.ACTIVE,
                    limit=5,
                )
                visible_goals = [
                    g
                    for g in goals_page.items
                    if active_domain is None
                    or g.domain_id is None
                    or g.domain_id == active_domain.domain_id
                ]
                if visible_goals:
                    goal_lines = [
                        f"- [{g.goal_id}] (p={g.priority}) {g.title}: {g.objective}"
                        for g in visible_goals
                    ]
                    if goals_page.truncated:
                        goal_lines.append("- (additional active goals exist; call list_goals to inspect all)")
                    sections.append("Active Long-Horizon Goals:\n" + "\n".join(goal_lines))

                ledger_page = await self.store.list_progress_entries(
                    tenant_id=eff_tenant,
                    app_name=app_name,
                    limit=3,
                )
                if ledger_page.items:
                    shift_lines = [
                        f"- [{e.shift_agent}] completed='{e.completed_summary}' | next='{e.next_shift_instructions}'"
                        for e in ledger_page.items
                    ]
                    sections.append("Recent Shift Handover Notes:\n" + "\n".join(shift_lines))

        if self.skill_registry is not None:
            skill_filter = (
                active_domain.allowed_skills
                if active_domain is not None and active_domain.strict_boundary
                else None
            )
            skills = self.skill_registry.list_skills(allowed_skills=skill_filter)
            if skills:
                s_lines = [f"- {s['skill_name']}: {s['description']}" for s in skills]
                sections.append(
                    "Available Progressive Skills (call `load_skill_instructions` when needed):\n"
                    + "\n".join(s_lines)
                )

        if self.peer_scorecard is not None:
            ranked = self.peer_scorecard.ranked_peers()
            if ranked:
                p_lines = [
                    f"- {p['peer_id']} ({p['kind']}): reliability={p['reliability_score']}, latency_ms={p['ewma_latency_ms']}"
                    for p in ranked[:8]
                ]
                sections.append(
                    "Empirical Peer Reliability & Latency Scorecard (prefer highest reliability):\n"
                    + "\n".join(p_lines)
                )

        if sections and hasattr(llm_request, "append_instructions"):
            llm_request.append_instructions(
                ["[PERSISTENT HARNESS ORIENTATION]\n" + "\n\n".join(sections)]
            )
        return None
