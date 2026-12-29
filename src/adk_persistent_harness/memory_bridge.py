from __future__ import annotations

from typing import Any

from agentic_composite_memory import (
    AppMemoryManifest,
    AutoDreamConfig,
    CompositeAdkSessionService,
    CompositeMemoryAdkPlugin,
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    DomainPackSpec,
    ExtractionMode,
    GovernanceTier,
    InMemorySessionStoreAdapter,
    InMemoryUnifiedAdapter,
    PlatformOntologyRegistrar,
    RelationRule,
    RemoteCompositeMemoryService,
    RuleBasedMockExtractorAdapter,
    UpperConceptType,
    get_adk_memory_tools,
)

from .models import GoalRecord, ProgressLedgerEntry
from .telemetry import HarnessTelemetry


DEFAULT_HARNESS_DOMAIN_PACK = DomainPackSpec(
    pack_id="persistent_agent_ops@1.0.0",
    domain_name="persistent_agent_ops",
    version="1.0.0",
    certified=True,
    certified_by="platform-engineering",
    classes={
        "Goal": UpperConceptType.GOAL.value,
        "Task": UpperConceptType.EVENT.value,
        "Service": UpperConceptType.OBJECT.value,
        "Agent": UpperConceptType.ACTOR.value,
        "Operator": UpperConceptType.ACTOR.value,
        "Runbook": UpperConceptType.GUARDRAIL.value,
        "Incident": UpperConceptType.EVENT.value,
    },
    relations={
        "ASSIGNED_TO": RelationRule(
            predicate="ASSIGNED_TO",
            domain_class="Task",
            range_class="Agent",
            is_functional=True,
            description="Active agent or operator owning a persistent task or goal",
        ),
        "DEPENDS_ON": RelationRule(
            predicate="DEPENDS_ON",
            domain_class="Task",
            range_class="Task",
            is_transitive=True,
            description="Task or service DAG dependency relationship",
        ),
        "GOVERNED_BY": RelationRule(
            predicate="GOVERNED_BY",
            domain_class="Service",
            range_class="Runbook",
            description="Operational runbook or guardrail governing a service or goal",
        ),
    },
)


class CompositeMemoryHarnessBridge:
    """
    First-class integration layer binding the Persistent Agent Harness to
    `agentic-composite-memory` (`CompositeMemoryService` or `RemoteCompositeMemoryService`,
    `CompositeAdkSessionService`, `CompositeMemoryAdkPlugin`, Core Working Memory blocks,
    Procedural Playbooks, and 7-Stage Auto-Dreaming consolidation).
    """

    def __init__(
        self,
        memory_service: CompositeMemoryService | RemoteCompositeMemoryService,
        *,
        telemetry: HarnessTelemetry | None = None,
        session_ttl_seconds: int | None = None,
        max_verbatim_events: int = 16,
        max_window_tokens: int = 3200,
        auto_consolidate_every_n: int = 6,
        consolidate_in_background: bool = False,
        retrieval_strategy: str = "harmonic_rrf",
        background_commit: bool = False,
    ) -> None:
        self.memory_service = memory_service
        self.telemetry = telemetry
        self.retrieval_strategy = retrieval_strategy
        self.background_commit = background_commit
        self.session_service = CompositeAdkSessionService(
            memory_service,
            ttl_seconds=session_ttl_seconds,
            max_verbatim_events=max_verbatim_events,
            max_window_tokens=max_window_tokens,
            auto_consolidate_every_n=auto_consolidate_every_n,
            consolidate_in_background=consolidate_in_background,
            consolidate_on_delete=True,
            inject_rolling_summary_event=True,
        )

    @classmethod
    def create_local(
        cls,
        *,
        default_tenant_id: str = "local",
        telemetry: HarnessTelemetry | None = None,
        auto_dream_interval_sec: float = 3600.0,
        auto_dream_enabled: bool = False,
        max_verbatim_events: int = 16,
        max_window_tokens: int = 3200,
        background_commit: bool = False,
    ) -> "CompositeMemoryHarnessBridge":
        unified = InMemoryUnifiedAdapter()
        session_store = InMemorySessionStoreAdapter()
        embedder = DeterministicHashEmbeddingAdapter(dim=64)
        extractor = RuleBasedMockExtractorAdapter()
        service = CompositeMemoryService(
            registry_adapter=unified,
            seed_store_adapter=unified,
            graph_adapter=unified,
            playbook_adapter=unified,
            session_adapter=session_store,
            embedding_adapter=embedder,
            extractor_adapter=extractor,
            default_tenant_id=default_tenant_id,
            default_extraction_mode=ExtractionMode.HOT,
            auto_dream_config=AutoDreamConfig(
                enabled=auto_dream_enabled,
                interval_sec=auto_dream_interval_sec,
            ),
        )
        return cls(
            service,
            telemetry=telemetry,
            max_verbatim_events=max_verbatim_events,
            max_window_tokens=max_window_tokens,
            background_commit=background_commit,
        )

    async def bootstrap_app_ontology(
        self,
        *,
        tenant_id: str,
        app_name: str,
        domain_pack: DomainPackSpec = DEFAULT_HARNESS_DOMAIN_PACK,
    ) -> None:
        manifest = AppMemoryManifest(
            tenant_id=tenant_id,
            app_name=app_name,
            governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
            subscribed_domain_packs=[domain_pack.pack_id],
        )
        if isinstance(self.memory_service, RemoteCompositeMemoryService):
            await self.memory_service.register_domain_pack(domain_pack)
            await self.memory_service.register_manifest(manifest)
            return

        registrar = PlatformOntologyRegistrar(self.memory_service.registry)
        registrar.register_domain_pack(domain_pack)
        read_ns, write_ns, tbox = registrar.compile_manifest(manifest)
        await self.memory_service.registry.register_app(
            tenant_id=tenant_id,
            app_name=app_name,
            read_namespaces=read_ns,
            write_namespace=write_ns,
            tbox=tbox,
        )

    def build_adk_plugin(
        self,
        *,
        app_name: str,
        default_user_id: str = "system",
        drain_on_close: bool = False,
    ) -> CompositeMemoryAdkPlugin:
        return CompositeMemoryAdkPlugin(
            self.memory_service,
            name="composite_memory_plugin",
            default_app_name=app_name,
            default_user_id=default_user_id,
            auto_recall=True,
            auto_commit=True,
            auto_record_tool_traces=True,
            background_commit=self.background_commit,
            retrieval_strategy=self.retrieval_strategy,
            drain_on_close=drain_on_close,
        )

    def build_memory_tools(
        self,
        *,
        app_name: str,
        default_user_id: str = "system",
    ) -> list[Any]:
        return get_adk_memory_tools(
            self.memory_service,
            default_app_name=app_name,
            default_user_id=default_user_id,
        )

    async def pin_goal_to_working_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        goal: GoalRecord,
    ) -> dict[str, Any]:
        criteria_lines = "\n".join(f"  - {c}" for c in goal.acceptance_criteria) or "  - (none specified)"
        block_text = (
            f"Goal [{goal.goal_id}] ({goal.status.value}, priority={goal.priority}): {goal.title}\n"
            f"Objective: {goal.objective}\n"
            f"Acceptance Criteria:\n{criteria_lines}"
        )
        if goal.blocker_summary:
            block_text += f"\nBlocker: {goal.blocker_summary}"
        return await self._upsert_working_block(
            app_name=app_name,
            user_id=user_id,
            label=f"goal:{goal.goal_id}",
            value=block_text,
        )

    async def pin_shift_handover_to_working_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        entry: ProgressLedgerEntry,
    ) -> dict[str, Any]:
        artifacts = ", ".join(entry.artifacts_touched) if entry.artifacts_touched else "none"
        blockers = "; ".join(entry.blockers) if entry.blockers else "none"
        block_text = (
            f"Last Shift ({entry.shift_agent} in session {entry.session_id}):\n"
            f"Completed: {entry.completed_summary}\n"
            f"Verification: {entry.verification_summary or 'pending'}\n"
            f"Artifacts: {artifacts}\n"
            f"Blockers: {blockers}\n"
            f"Next Shift Instructions: {entry.next_shift_instructions or 'continue next ready task'}"
        )
        label = f"shift_handover:{entry.goal_id or 'global'}"
        return await self._upsert_working_block(
            app_name=app_name,
            user_id=user_id,
            label=label,
            value=block_text,
        )

    async def _upsert_working_block(
        self,
        *,
        app_name: str,
        user_id: str,
        label: str,
        value: str,
    ) -> dict[str, Any]:
        if hasattr(self.memory_service, "async_upsert_working_memory_block"):
            blk = await getattr(self.memory_service, "async_upsert_working_memory_block")(
                app_name=app_name,
                user_id=user_id,
                label=label,
                value=value,
                mode="replace",
            )
            res = blk.model_dump() if hasattr(blk, "model_dump") else dict(blk)
        elif hasattr(self.memory_service, "upsert_working_memory_block"):
            blk = getattr(self.memory_service, "upsert_working_memory_block")(
                app_name=app_name,
                user_id=user_id,
                label=label,
                value=value,
                mode="replace",
            )
            if hasattr(blk, "__await__"):
                blk = await blk
            res = blk.model_dump() if hasattr(blk, "model_dump") else dict(blk)
        else:
            raise RuntimeError(
                f"Configured memory_service {type(self.memory_service).__name__} does not support working memory blocks."
            )
        if self.telemetry is not None:
            self.telemetry.metrics.inc_counter(
                "adk_harness_working_memory_updates_total",
                labels={"app_name": app_name},
                help_text="Total working memory block updates committed by harness",
            )
        return res

    async def register_playbook(
        self,
        *,
        app_name: str,
        user_id: str,
        trigger_intent: str,
        workflow_steps: list[str],
        resolution_summary: str,
        share_in_domain: bool = True,
    ) -> dict[str, Any]:
        res = await self.memory_service.register_playbook(
            app_name=app_name,
            user_id=user_id,
            trigger_intent=trigger_intent,
            workflow_steps=workflow_steps,
            resolution_summary=resolution_summary,
            share_in_domain=share_in_domain,
        )
        if self.telemetry is not None:
            self.telemetry.metrics.inc_counter(
                "adk_harness_playbooks_registered_total",
                labels={"app_name": app_name},
                help_text="Total procedural playbooks registered in composite memory",
            )
        return res.model_dump() if hasattr(res, "model_dump") else dict(res)

    async def run_dream_consolidation(
        self,
        *,
        app_name: str | None = None,
        tenant_id: str | None = None,
        wait: bool = True,
    ) -> dict[str, Any]:
        if isinstance(self.memory_service, RemoteCompositeMemoryService):
            out = await self.memory_service.trigger_auto_dream(
                app_name=app_name, tenant_id=tenant_id, wait=wait
            )
        elif wait:
            if hasattr(self.memory_service, "background_tasks"):
                rep = await self.memory_service.background_tasks.run_dream_with_distributed_lock(
                    triggered_by="persistent_harness_dream_job",
                    tenant_id=tenant_id,
                    app_name=app_name,
                )
            else:
                rep = await self.memory_service.run_auto_dream_cycle(
                    triggered_by="persistent_harness_dream_job",
                    tenant_id=tenant_id,
                    app_name=app_name,
                )
            out = rep.model_dump() if hasattr(rep, "model_dump") else dict(rep)
        else:
            rec = await self.memory_service.enqueue_auto_dream(
                app_name=app_name,
                triggered_by="persistent_harness_dream_job",
            )
            out = rec.model_dump() if hasattr(rec, "model_dump") else dict(rec)

        if self.telemetry is not None:
            self.telemetry.metrics.inc_counter(
                "adk_harness_auto_dream_runs_total",
                labels={"app_name": app_name or "*"},
                help_text="Total Auto-Dreaming memory consolidation runs triggered",
            )
        return out

    async def start(self) -> None:
        if hasattr(self.memory_service, "start_background_workers"):
            await getattr(self.memory_service, "start_background_workers")()

    async def close(self) -> None:
        if hasattr(self.memory_service, "stop_background_workers"):
            await getattr(self.memory_service, "stop_background_workers")(drain=True)
        elif hasattr(self.memory_service, "drain_background_tasks"):
            await getattr(self.memory_service, "drain_background_tasks")(timeout_sec=10.0)
