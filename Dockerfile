# syntax=docker/dockerfile:1.7
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install ".[postgres,redis,otlp]"

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    TMPDIR="/tmp" \
    HARNESS_HOST="0.0.0.0" \
    HARNESS_PORT="8000" \
    HARNESS_LOG_FORMAT="json" \
    HARNESS_SKILLS_DIRS="/app/skills" \
    HARNESS_WORKSPACE_ROOT="/workspace"

RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 harness \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin harness \
    && mkdir -p /app /workspace \
    && chown -R 10001:10001 /app /workspace

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=10001:10001 skills ./skills
COPY --chown=10001:10001 domains ./domains

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/livez', timeout=3).read()"]

ENTRYPOINT ["adk-harness"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000", "--json-logs"]
