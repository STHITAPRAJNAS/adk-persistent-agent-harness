from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
import hashlib
import hmac
import re
import time
from typing import TYPE_CHECKING, Any, Iterator, Sequence
import uuid

import jwt
from agentic_composite_memory import (
    AuthPrincipal as CompositeMemoryPrincipal,
    MemoryRole,
    reset_current_principal as reset_cm_principal,
    set_current_principal as set_cm_principal,
)

from .models import HarnessRole

if TYPE_CHECKING:
    from .models import DomainGroupRecord


class HarnessAuthorizationError(PermissionError):
    """Raised when authentication fails or RBAC / tenant scope denies an operation."""


class DomainBoundaryViolationError(HarnessAuthorizationError):
    """Raised when an operation attempts to access an A2A agent, MCP server, or skill outside the active DomainGroupRecord."""


class StaleControlRevisionError(RuntimeError):
    """Raised when an optimistic CAS update detects a stale revision."""

    def __init__(self, entity: str, entity_id: str, expected: int, actual: int | None):
        self.entity = entity
        self.entity_id = entity_id
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"Stale {entity} revision for '{entity_id}': expected {expected}, actual {actual}"
        )


class CycleDetectedError(RuntimeError):
    """Raised when an outbound A2A call violates hop budget or re-enters an agent on the active call path."""


@dataclass(frozen=True)
class HarnessPrincipal:
    subject: str
    tenant_id: str
    roles: frozenset[HarnessRole] = field(default_factory=frozenset)
    allowed_apps: frozenset[str] | None = None
    token_id: str | None = None

    @property
    def is_global_admin(self) -> bool:
        return HarnessRole.PLATFORM_ADMIN in self.roles and self.tenant_id == "*"

    def has_any_role(self, required: Sequence[HarnessRole]) -> bool:
        if HarnessRole.PLATFORM_ADMIN in self.roles:
            return True
        return any(r in self.roles for r in required)

    def assert_tenant_and_app(
        self,
        *,
        app_name: str | None = None,
        requested_tenant_id: str | None = None,
    ) -> str:
        if self.is_global_admin:
            effective_tenant = requested_tenant_id or "*"
        else:
            if requested_tenant_id is not None and requested_tenant_id != self.tenant_id:
                raise HarnessAuthorizationError(
                    f"Tenant isolation violation: principal '{self.subject}' (tenant='{self.tenant_id}') "
                    f"cannot operate on tenant '{requested_tenant_id}'."
                )
            effective_tenant = self.tenant_id

        if (
            app_name is not None
            and not self.is_global_admin
            and self.allowed_apps is not None
            and app_name not in self.allowed_apps
        ):
            raise HarnessAuthorizationError(
                f"App scope violation: principal '{self.subject}' is not authorized for app '{app_name}'."
            )
        return effective_tenant

    def assert_roles(self, required: Sequence[HarnessRole]) -> None:
        if not self.has_any_role(required):
            req_str = ", ".join(r.value for r in required)
            have_str = ", ".join(sorted(r.value for r in self.roles)) or "none"
            raise HarnessAuthorizationError(
                f"RBAC denial for '{self.subject}': requires one of [{req_str}], principal has [{have_str}]."
            )

    def to_composite_memory_principal(self) -> CompositeMemoryPrincipal:
        cm_roles: set[MemoryRole] = set()
        if HarnessRole.PLATFORM_ADMIN in self.roles:
            cm_roles.add(MemoryRole.PLATFORM_ADMIN)
        if HarnessRole.TENANT_OPERATOR in self.roles:
            cm_roles.update(
                {
                    MemoryRole.AGENT,
                    MemoryRole.ONTOLOGY_STEWARD,
                    MemoryRole.COMPLIANCE_ADMIN,
                    MemoryRole.READER,
                }
            )
        if HarnessRole.AGENT_CALLER in self.roles or HarnessRole.HUMAN_APPROVER in self.roles:
            cm_roles.update({MemoryRole.AGENT, MemoryRole.READER})
        if HarnessRole.WEBHOOK_INGEST in self.roles:
            cm_roles.update({MemoryRole.AGENT, MemoryRole.READER})
        return CompositeMemoryPrincipal(
            subject=self.subject,
            tenant_id=self.tenant_id,
            roles=sorted(cm_roles, key=lambda r: r.value),
            allowed_apps=sorted(self.allowed_apps) if self.allowed_apps is not None else None,
        )


_SAFE_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,127}$")
_FORBIDDEN_SERVER_SECRET_ENV_EXACT = frozenset(
    {
        "HARNESS_JWT_SECRET",
        "HARNESS_POSTGRES_DSN",
        "HARNESS_STDIO_JWT",
        "DATABASE_URL",
        "PGPASSWORD",
        "POSTGRES_PASSWORD",
        "REDIS_URL",
        "REDIS_PASSWORD",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "FIREBASE_TOKEN",
    }
)
_FORBIDDEN_SERVER_SECRET_ENV_PREFIXES = (
    "HARNESS_JWT_",
    "HARNESS_POSTGRES_",
    "POSTGRES_",
    "AWS_SECRET_",
)


def validate_safe_peer_env_key(env_key: str) -> str:
    """
    Validates environment variable names referenced by tenant-registered peers
    (`auth_header_env`, `env_keys`, `signing_secret_env`) so internal control-plane
    secrets (`HARNESS_JWT_SECRET`, `HARNESS_POSTGRES_DSN`, cloud IAM keys) can never
    be exfiltrated to downstream MCP processes or A2A endpoints.
    """
    clean = env_key.strip()
    if not _SAFE_ENV_NAME_RE.match(clean):
        raise ValueError(
            f"Invalid environment variable key '{env_key}': must match uppercase [A-Z][A-Z0-9_]*."
        )
    if clean in _FORBIDDEN_SERVER_SECRET_ENV_EXACT or any(
        clean.startswith(pref) for pref in _FORBIDDEN_SERVER_SECRET_ENV_PREFIXES
    ):
        raise HarnessAuthorizationError(
            f"Environment variable '{clean}' is a protected control-plane/cloud secret and cannot be bound to peer configs."
        )
    return clean


@dataclass(frozen=True)
class HarnessSecurityConfig:
    require_auth: bool = True
    jwt_secret: str | None = None
    jwt_issuer: str = "adk-persistent-harness"
    jwt_audience: str = "adk-persistent-harness"
    local_dev_tenant_id: str = "local"
    local_dev_subject: str = "local-dev-operator"
    allow_stdio_mcp_registration: bool = True

    def validate_startup(self) -> None:
        if self.require_auth and (not self.jwt_secret or len(self.jwt_secret) < 16):
            raise ValueError(
                "HarnessSecurityConfig(require_auth=True) requires a `jwt_secret` of at least 16 characters."
            )


_CURRENT_PRINCIPAL: ContextVar[HarnessPrincipal | None] = ContextVar(
    "adk_persistent_harness_principal", default=None
)
_CURRENT_CALL_PATH: ContextVar[tuple[str, ...]] = ContextVar(
    "adk_persistent_harness_call_path", default=()
)
_CURRENT_DOMAIN_SCOPE: ContextVar["DomainGroupRecord | None"] = ContextVar(
    "adk_persistent_harness_domain_scope", default=None
)


def get_current_harness_principal() -> HarnessPrincipal | None:
    return _CURRENT_PRINCIPAL.get()


def set_current_harness_principal(
    principal: HarnessPrincipal | None,
) -> tuple[Token[HarnessPrincipal | None], Token[Any]]:
    tok_h = _CURRENT_PRINCIPAL.set(principal)
    tok_cm = set_cm_principal(
        principal.to_composite_memory_principal() if principal is not None else None
    )
    return tok_h, tok_cm


def reset_current_harness_principal(
    tokens: tuple[Token[HarnessPrincipal | None], Token[Any]],
) -> None:
    tok_h, tok_cm = tokens
    _CURRENT_PRINCIPAL.reset(tok_h)
    reset_cm_principal(tok_cm)


@contextmanager
def principal_context(principal: HarnessPrincipal | None) -> Iterator[HarnessPrincipal | None]:
    tokens = set_current_harness_principal(principal)
    try:
        yield principal
    finally:
        reset_current_harness_principal(tokens)


def get_current_a2a_call_path() -> tuple[str, ...]:
    return _CURRENT_CALL_PATH.get()


@contextmanager
def a2a_call_path_context(path: Sequence[str]) -> Iterator[tuple[str, ...]]:
    tok = _CURRENT_CALL_PATH.set(tuple(path))
    try:
        yield _CURRENT_CALL_PATH.get()
    finally:
        _CURRENT_CALL_PATH.reset(tok)


def get_current_domain_scope() -> "DomainGroupRecord | None":
    return _CURRENT_DOMAIN_SCOPE.get()


@contextmanager
def domain_scope_context(
    domain_group: "DomainGroupRecord | None",
) -> Iterator["DomainGroupRecord | None"]:
    tok = _CURRENT_DOMAIN_SCOPE.set(domain_group)
    try:
        yield _CURRENT_DOMAIN_SCOPE.get()
    finally:
        _CURRENT_DOMAIN_SCOPE.reset(tok)


def mint_harness_jwt(
    *,
    secret: str,
    subject: str,
    tenant_id: str,
    roles: Sequence[HarnessRole | str],
    allowed_apps: Sequence[str] | None = None,
    ttl_seconds: int = 3600,
    issuer: str = "adk-persistent-harness",
    audience: str = "adk-persistent-harness",
) -> str:
    if len(secret) < 16:
        raise ValueError("JWT signing secret must be at least 16 characters.")
    now = int(time.time())
    normalized_roles = [r.value if isinstance(r, HarnessRole) else str(r) for r in roles]
    payload: dict[str, Any] = {
        "sub": subject,
        "tenant_id": tenant_id,
        "roles": normalized_roles,
        "iss": issuer,
        "aud": audience,
        "iat": now,
        "exp": now + max(1, int(ttl_seconds)),
        "jti": uuid.uuid4().hex,
    }
    if allowed_apps is not None:
        payload["allowed_apps"] = list(allowed_apps)
    return jwt.encode(payload, secret, algorithm="HS256")


def verify_harness_jwt(
    token: str,
    *,
    secret: str,
    issuer: str = "adk-persistent-harness",
    audience: str = "adk-persistent-harness",
) -> HarnessPrincipal:
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            issuer=issuer,
            audience=audience,
            options={"require": ["sub", "tenant_id", "exp", "iat"]},
        )
    except jwt.PyJWTError as exc:
        raise HarnessAuthorizationError(f"Invalid bearer token: {exc}") from exc

    subject = str(claims.get("sub") or "").strip()
    tenant_id = str(claims.get("tenant_id") or "").strip()
    if not subject or not tenant_id:
        raise HarnessAuthorizationError("Token claims 'sub' and 'tenant_id' must be non-empty.")

    raw_roles = claims.get("roles") or []
    parsed_roles: set[HarnessRole] = set()
    for r in raw_roles:
        try:
            parsed_roles.add(HarnessRole(str(r)))
        except ValueError as exc:
            raise HarnessAuthorizationError(f"Unknown HarnessRole '{r}' in JWT claims.") from exc

    raw_apps = claims.get("allowed_apps")
    allowed_apps = frozenset(str(a) for a in raw_apps) if isinstance(raw_apps, list) else None
    return HarnessPrincipal(
        subject=subject,
        tenant_id=tenant_id,
        roles=frozenset(parsed_roles),
        allowed_apps=allowed_apps,
        token_id=str(claims.get("jti")) if claims.get("jti") else None,
    )


def verify_webhook_hmac_sha256(
    *,
    secret: str,
    raw_body: bytes,
    timestamp_header: str,
    signature_header: str,
    max_skew_seconds: int = 300,
    now_epoch: float | None = None,
) -> None:
    """
    Verifies signed external webhooks (`v0=<hex>` or `sha256=<hex>`) with timestamp replay protection.
    """
    if not secret:
        raise HarnessAuthorizationError("Webhook signing secret is empty.")
    try:
        ts = int(timestamp_header.strip())
    except (TypeError, ValueError) as exc:
        raise HarnessAuthorizationError("Invalid or missing webhook timestamp header.") from exc

    now = int(now_epoch if now_epoch is not None else time.time())
    if abs(now - ts) > max_skew_seconds:
        raise HarnessAuthorizationError(
            f"Webhook timestamp outside replay window (skew={abs(now - ts)}s > {max_skew_seconds}s)."
        )

    sig_clean = signature_header.strip()
    prefix = "v0"
    if "=" in sig_clean:
        prefix, provided_hex = sig_clean.split("=", 1)
    else:
        provided_hex = sig_clean

    basestring = f"{prefix}:{ts}:".encode("utf-8") + raw_body
    expected_hex = hmac.new(secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_hex, provided_hex):
        raise HarnessAuthorizationError("Webhook HMAC-SHA256 signature mismatch.")
