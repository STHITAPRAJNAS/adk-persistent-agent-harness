from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import os
import sys
import threading
import time
from typing import Any, Iterator, Mapping

from google.adk.plugins.base_plugin import BasePlugin
from opentelemetry import context as otel_context, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

logger = logging.getLogger("adk_persistent_harness.telemetry")

DEFAULT_LATENCY_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)


def _normalize_labels(labels: Mapping[str, str] | None) -> tuple[tuple[str, str], ...]:
    if not labels:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in labels.items()))


def _format_prom_labels(label_items: tuple[tuple[str, str], ...]) -> str:
    if not label_items:
        return ""
    parts = []
    for k, v in label_items:
        escaped = v.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
        parts.append(f'{k}="{escaped}"')
    return "{" + ",".join(parts) + "}"


@dataclass
class _HistogramState:
    buckets: tuple[float, ...]
    bucket_counts: list[int] = field(init=False)
    count: int = 0
    total: float = 0.0

    def __post_init__(self) -> None:
        self.bucket_counts = [0 for _ in self.buckets]

    def observe(self, value: float) -> None:
        self.count += 1
        self.total += value
        for idx, bound in enumerate(self.buckets):
            if value <= bound:
                self.bucket_counts[idx] += 1


class HarnessMetricsRegistry:
    """
    Thread-safe Prometheus 0.0.4 + JSON metrics registry for the Persistent Agent Harness.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
        self._gauges: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
        self._histograms: dict[str, dict[tuple[tuple[str, str], ...], _HistogramState]] = {}
        self._help: dict[str, str] = {}

    def inc_counter(
        self,
        name: str,
        amount: float = 1.0,
        *,
        labels: Mapping[str, str] | None = None,
        help_text: str = "",
    ) -> None:
        if amount < 0:
            raise ValueError(f"Counter '{name}' cannot decrease by {amount}.")
        key = _normalize_labels(labels)
        with self._lock:
            if help_text and name not in self._help:
                self._help[name] = help_text
            series = self._counters.setdefault(name, {})
            series[key] = series.get(key, 0.0) + float(amount)

    def set_gauge(
        self,
        name: str,
        value: float,
        *,
        labels: Mapping[str, str] | None = None,
        help_text: str = "",
    ) -> None:
        key = _normalize_labels(labels)
        with self._lock:
            if help_text and name not in self._help:
                self._help[name] = help_text
            series = self._gauges.setdefault(name, {})
            series[key] = float(value)

    def observe_histogram(
        self,
        name: str,
        value: float,
        *,
        labels: Mapping[str, str] | None = None,
        buckets: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS,
        help_text: str = "",
    ) -> None:
        key = _normalize_labels(labels)
        with self._lock:
            if help_text and name not in self._help:
                self._help[name] = help_text
            series = self._histograms.setdefault(name, {})
            state = series.get(key)
            if state is None:
                state = _HistogramState(buckets=buckets)
                series[key] = state
            state.observe(float(value))

    def get_counter(self, name: str, *, labels: Mapping[str, str] | None = None) -> float:
        key = _normalize_labels(labels)
        with self._lock:
            return float(self._counters.get(name, {}).get(key, 0.0))

    def get_gauge(self, name: str, *, labels: Mapping[str, str] | None = None) -> float:
        key = _normalize_labels(labels)
        with self._lock:
            return float(self._gauges.get(name, {}).get(key, 0.0))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters_out = {
                name: {dict(lbls).__repr__() if lbls else "default": val for lbls, val in series.items()}
                for name, series in self._counters.items()
            }
            gauges_out = {
                name: {dict(lbls).__repr__() if lbls else "default": val for lbls, val in series.items()}
                for name, series in self._gauges.items()
            }
            hist_out: dict[str, Any] = {}
            for name, series in self._histograms.items():
                hist_out[name] = {}
                for lbls, st in series.items():
                    s_key = dict(lbls).__repr__() if lbls else "default"
                    hist_out[name][s_key] = {
                        "count": st.count,
                        "sum": round(st.total, 6),
                        "avg": round(st.total / st.count, 6) if st.count > 0 else 0.0,
                    }
            return {
                "counters": counters_out,
                "gauges": gauges_out,
                "histograms": hist_out,
            }

    def render_prometheus_text(self) -> str:
        lines: list[str] = []
        with self._lock:
            for name in sorted(self._counters):
                lines.append(f"# HELP {name} {self._help.get(name, name)}")
                lines.append(f"# TYPE {name} counter")
                for lbls, val in sorted(self._counters[name].items()):
                    lines.append(f"{name}{_format_prom_labels(lbls)} {val}")

            for name in sorted(self._gauges):
                lines.append(f"# HELP {name} {self._help.get(name, name)}")
                lines.append(f"# TYPE {name} gauge")
                for lbls, val in sorted(self._gauges[name].items()):
                    lines.append(f"{name}{_format_prom_labels(lbls)} {val}")

            for name in sorted(self._histograms):
                lines.append(f"# HELP {name} {self._help.get(name, name)}")
                lines.append(f"# TYPE {name} histogram")
                for lbls, st in sorted(self._histograms[name].items()):
                    for bound, b_cnt in zip(st.buckets, st.bucket_counts):
                        b_lbls = tuple(sorted((*lbls, ("le", str(bound)))))
                        lines.append(f"{name}_bucket{_format_prom_labels(b_lbls)} {b_cnt}")
                    inf_lbls = tuple(sorted((*lbls, ("le", "+Inf"))))
                    lines.append(f"{name}_bucket{_format_prom_labels(inf_lbls)} {st.count}")
                    lines.append(
                        f"{name}_sum{_format_prom_labels(lbls)} "
                        f"{0.0 if math.isnan(st.total) else st.total}"
                    )
                    lines.append(f"{name}_count{_format_prom_labels(lbls)} {st.count}")
        return "\n".join(lines) + ("\n" if lines else "")


class HarnessTelemetry:
    """
    Unified OpenTelemetry Tracing + Prometheus Metrics + Structured Audit Event Log.
    """

    def __init__(
        self,
        *,
        service_name: str = "adk-persistent-agent-harness",
        extra_span_exporters: list[SpanExporter] | None = None,
        max_audit_events: int = 1000,
    ) -> None:
        self.service_name = service_name
        self.metrics = HarnessMetricsRegistry()
        self.memory_span_exporter = InMemorySpanExporter()
        self._provider = TracerProvider(
            resource=Resource.create({"service.name": service_name})
        )
        self._provider.add_span_processor(SimpleSpanProcessor(self.memory_span_exporter))
        for exporter in extra_span_exporters or []:
            self._provider.add_span_processor(SimpleSpanProcessor(exporter))
        self.tracer = self._provider.get_tracer(service_name)
        self._propagator = TraceContextTextMapPropagator()
        self._audit_lock = threading.Lock()
        self._audit_events: deque[dict[str, Any]] = deque(maxlen=max(50, max_audit_events))

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        attributes: Mapping[str, Any] | None = None,
        parent_context: otel_context.Context | None = None,
    ) -> Iterator[trace.Span]:
        with self.tracer.start_as_current_span(name, context=parent_context) as span:
            for k, v in (attributes or {}).items():
                if v is not None:
                    span.set_attribute(str(k), v if isinstance(v, (bool, int, float, str)) else str(v))
            try:
                yield span
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise

    def inject_trace_headers(self, headers: dict[str, str] | None = None) -> dict[str, str]:
        carrier = dict(headers or {})
        self._propagator.inject(carrier)
        return carrier

    def extract_trace_context(self, headers: Mapping[str, str] | None) -> otel_context.Context | None:
        if not headers:
            return None
        normalized = {str(k).lower(): str(v) for k, v in headers.items()}
        if "traceparent" not in normalized:
            return None
        return self._propagator.extract(normalized)

    def record_audit_event(
        self,
        event_type: str,
        *,
        tenant_id: str,
        app_name: str,
        actor: str,
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span else None
        trace_id = (
            format(span_ctx.trace_id, "032x")
            if span_ctx is not None and span_ctx.is_valid
            else None
        )
        entry = {
            "timestamp_epoch": time.time(),
            "event_type": event_type,
            "tenant_id": tenant_id,
            "app_name": app_name,
            "actor": actor,
            "trace_id": trace_id,
            "details": dict(details or {}),
        }
        with self._audit_lock:
            self._audit_events.append(entry)
        logger.info("AUDIT %s", json.dumps(entry, default=str))
        return entry

    def recent_audit_events(
        self, *, tenant_id: str | None = None, limit: int = 50
    ) -> tuple[list[dict[str, Any]], bool]:
        with self._audit_lock:
            filtered = [
                ev
                for ev in reversed(self._audit_events)
                if tenant_id is None or tenant_id == "*" or ev["tenant_id"] == tenant_id
            ]
        sliced = filtered[: limit + 1]
        return sliced[:limit], len(sliced) > limit

    def finished_spans(self) -> tuple[ReadableSpan, ...]:
        return self.memory_span_exporter.get_finished_spans()


class JsonTraceLogFormatter(logging.Formatter):
    """
    Cloud-native structured JSON log formatter (AWS CloudWatch / EKS FluentBit / Datadog)
    automatically correlating every log line with the active OpenTelemetry `trace_id` & `span_id`.
    """

    def __init__(self, *, service_name: str = "adk-persistent-agent-harness") -> None:
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span else None
        trace_id = (
            format(span_ctx.trace_id, "032x")
            if span_ctx is not None and span_ctx.is_valid
            else None
        )
        span_id = (
            format(span_ctx.span_id, "016x")
            if span_ctx is not None and span_ctx.is_valid
            else None
        )
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "service": self.service_name,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": trace_id,
            "span_id": span_id,
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_structured_logging(
    *,
    service_name: str = "adk-persistent-agent-harness",
    json_format: bool = True,
    level: str = "INFO",
) -> logging.Handler:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    if json_format:
        handler.setFormatter(JsonTraceLogFormatter(service_name=service_name))
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
    root.handlers = [handler]
    return handler


def build_otlp_span_exporter_from_env() -> SpanExporter | None:
    """
    Constructs an OpenTelemetry OTLP HTTP `SpanExporter` when `HARNESS_OTLP_HTTP_ENDPOINT`
    (or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`) is configured. Fails loudly if requested
    without `opentelemetry-exporter-otlp-proto-http` installed—never silently drops traces.
    """
    endpoint = (
        os.environ.get("HARNESS_OTLP_HTTP_ENDPOINT")
        or os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        or ""
    ).strip()
    if not endpoint:
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError as exc:
        raise RuntimeError(
            f"OTLP endpoint '{endpoint}' is configured, but 'opentelemetry-exporter-otlp-proto-http' "
            "is not installed. Install `adk-persistent-agent-harness[otlp]`."
        ) from exc
    return OTLPSpanExporter(endpoint=endpoint)


class TelemetryAdkPlugin(BasePlugin):
    """
    Native Google ADK `BasePlugin` providing full OpenTelemetry span instrumentation
    and Prometheus counters/histograms across runs, agents, model turns, and tools.
    """

    def __init__(self, telemetry: HarnessTelemetry, *, name: str = "harness_telemetry_plugin") -> None:
        super().__init__(name=name)
        self.telemetry = telemetry
        self._run_timers: dict[str, float] = {}
        self._model_timers: dict[str, float] = {}
        self._tool_timers: dict[str, float] = {}
        self._run_spans: dict[str, Any] = {}

    @staticmethod
    def _ctx_ids(ctx: Any) -> tuple[str, str, str]:
        session = getattr(ctx, "session", None)
        app_name = str(getattr(session, "app_name", None) or getattr(ctx, "app_name", None) or "adk_app")
        agent_name = str(getattr(ctx, "agent_name", None) or "root")
        inv_id = str(getattr(ctx, "invocation_id", None) or id(ctx))
        return app_name, agent_name, inv_id

    async def before_run_callback(self, *, invocation_context: Any) -> Any:
        app_name, agent_name, inv_id = self._ctx_ids(invocation_context)
        self._run_timers[inv_id] = time.perf_counter()
        span = self.telemetry.tracer.start_span(
            "adk.run",
            attributes={
                "adk.app_name": app_name,
                "adk.agent_name": agent_name,
                "adk.invocation_id": inv_id,
            },
        )
        self._run_spans[inv_id] = span
        self.telemetry.metrics.inc_counter(
            "adk_harness_runs_started_total",
            labels={"app_name": app_name},
            help_text="Total ADK runner invocations started",
        )
        return None

    async def after_run_callback(self, *, invocation_context: Any) -> None:
        app_name, _agent_name, inv_id = self._ctx_ids(invocation_context)
        t0 = self._run_timers.pop(inv_id, None)
        if t0 is not None:
            self.telemetry.metrics.observe_histogram(
                "adk_harness_run_duration_seconds",
                time.perf_counter() - t0,
                labels={"app_name": app_name},
                help_text="Duration of ADK runner invocations in seconds",
            )
        span = self._run_spans.pop(inv_id, None)
        if span is not None:
            span.end()
        self.telemetry.metrics.inc_counter(
            "adk_harness_runs_completed_total",
            labels={"app_name": app_name},
            help_text="Total ADK runner invocations completed",
        )
        return None

    async def on_run_error_callback(self, *, invocation_context: Any, error: Exception) -> Any:
        app_name, _agent_name, inv_id = self._ctx_ids(invocation_context)
        self._run_timers.pop(inv_id, None)
        span = self._run_spans.pop(inv_id, None)
        if span is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
            span.end()
        self.telemetry.metrics.inc_counter(
            "adk_harness_run_errors_total",
            labels={"app_name": app_name, "error_type": type(error).__name__},
            help_text="Total ADK runner errors",
        )
        return None

    async def before_model_callback(self, *, callback_context: Any, llm_request: Any) -> Any:
        app_name, agent_name, inv_id = self._ctx_ids(callback_context)
        key = f"{inv_id}:{agent_name}"
        self._model_timers[key] = time.perf_counter()
        model_name = str(getattr(llm_request, "model", None) or "default")
        self.telemetry.metrics.inc_counter(
            "adk_harness_llm_requests_total",
            labels={"app_name": app_name, "agent_name": agent_name, "model": model_name},
            help_text="Total LLM generation requests issued by ADK agents",
        )
        return None

    async def after_model_callback(self, *, callback_context: Any, llm_response: Any) -> Any:
        app_name, agent_name, inv_id = self._ctx_ids(callback_context)
        key = f"{inv_id}:{agent_name}"
        t0 = self._model_timers.pop(key, None)
        elapsed = (time.perf_counter() - t0) if t0 is not None else 0.0
        self.telemetry.metrics.observe_histogram(
            "adk_harness_llm_duration_seconds",
            elapsed,
            labels={"app_name": app_name, "agent_name": agent_name},
            help_text="Duration of LLM generation turns in seconds",
        )
        usage = getattr(llm_response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
        cand_tokens = int(getattr(usage, "candidates_token_count", 0) or 0) if usage else 0
        if prompt_tokens > 0:
            self.telemetry.metrics.inc_counter(
                "adk_harness_llm_tokens_total",
                float(prompt_tokens),
                labels={"app_name": app_name, "agent_name": agent_name, "direction": "prompt"},
                help_text="Total LLM tokens consumed/generated",
            )
        if cand_tokens > 0:
            self.telemetry.metrics.inc_counter(
                "adk_harness_llm_tokens_total",
                float(cand_tokens),
                labels={"app_name": app_name, "agent_name": agent_name, "direction": "completion"},
                help_text="Total LLM tokens consumed/generated",
            )
        with self.telemetry.start_span(
            "adk.llm_turn",
            attributes={
                "adk.app_name": app_name,
                "adk.agent_name": agent_name,
                "adk.invocation_id": inv_id,
                "adk.prompt_tokens": prompt_tokens,
                "adk.completion_tokens": cand_tokens,
                "adk.duration_sec": round(elapsed, 6),
            },
        ):
            pass
        return None

    async def on_model_error_callback(
        self, *, callback_context: Any, llm_request: Any, error: Exception
    ) -> Any:
        _ = llm_request
        app_name, agent_name, inv_id = self._ctx_ids(callback_context)
        self._model_timers.pop(f"{inv_id}:{agent_name}", None)
        self.telemetry.metrics.inc_counter(
            "adk_harness_llm_errors_total",
            labels={
                "app_name": app_name,
                "agent_name": agent_name,
                "error_type": type(error).__name__,
            },
            help_text="Total LLM generation errors",
        )
        return None

    async def before_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any
    ) -> Any:
        _ = tool_args
        app_name, agent_name, inv_id = self._ctx_ids(tool_context)
        tool_name = str(getattr(tool, "name", None) or getattr(tool, "__name__", None) or "tool")
        self._tool_timers[f"{inv_id}:{tool_name}"] = time.perf_counter()
        self.telemetry.metrics.inc_counter(
            "adk_harness_tool_calls_total",
            labels={"app_name": app_name, "agent_name": agent_name, "tool_name": tool_name},
            help_text="Total ADK tool invocations",
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        result: Any,
    ) -> Any:
        _ = (tool_args, result)
        app_name, agent_name, inv_id = self._ctx_ids(tool_context)
        tool_name = str(getattr(tool, "name", None) or getattr(tool, "__name__", None) or "tool")
        t0 = self._tool_timers.pop(f"{inv_id}:{tool_name}", None)
        elapsed = (time.perf_counter() - t0) if t0 is not None else 0.0
        self.telemetry.metrics.observe_histogram(
            "adk_harness_tool_duration_seconds",
            elapsed,
            labels={"app_name": app_name, "tool_name": tool_name},
            help_text="Duration of ADK tool executions in seconds",
        )
        with self.telemetry.start_span(
            f"adk.tool.{tool_name}",
            attributes={
                "adk.app_name": app_name,
                "adk.agent_name": agent_name,
                "adk.tool_name": tool_name,
                "adk.duration_sec": round(elapsed, 6),
            },
        ):
            pass
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        error: Exception,
    ) -> Any:
        _ = tool_args
        app_name, _agent_name, inv_id = self._ctx_ids(tool_context)
        tool_name = str(getattr(tool, "name", None) or getattr(tool, "__name__", None) or "tool")
        self._tool_timers.pop(f"{inv_id}:{tool_name}", None)
        self.telemetry.metrics.inc_counter(
            "adk_harness_tool_errors_total",
            labels={
                "app_name": app_name,
                "tool_name": tool_name,
                "error_type": type(error).__name__,
            },
            help_text="Total ADK tool execution errors",
        )
        return None
