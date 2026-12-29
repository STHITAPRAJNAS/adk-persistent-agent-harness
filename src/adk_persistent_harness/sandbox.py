from __future__ import annotations

import abc
import asyncio
from dataclasses import dataclass, field
from enum import Enum
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence
import uuid

from google.adk.plugins.base_plugin import BasePlugin
from pydantic import BaseModel, Field

from .models import ApprovalStatus, HarnessRole, HitlTicketRecord
from .security import HarnessAuthorizationError, HarnessPrincipal, get_current_harness_principal
from .telemetry import HarnessTelemetry

if TYPE_CHECKING:
    from .operations import HarnessOperationsService


class SandboxViolationError(PermissionError):
    """Raised when a path, symlink, binary, argument, or container constraint violates sandbox policy."""


class SandboxCapability(str, Enum):
    FILESYSTEM_READ = "filesystem_read"
    FILESYSTEM_WRITE = "filesystem_write"
    EXEC_SAFE_COMMAND = "exec_safe_command"
    EXEC_MUTATING_COMMAND = "exec_mutating_command"
    NETWORK_EGRESS = "network_egress"
    MCP_INVOKE = "mcp_invoke"
    A2A_DELEGATE = "a2a_delegate"
    MEMORY_MUTATE = "memory_mutate"


class PolicyDecision(str, Enum):
    ALLOW = "allow"
    REQUIRE_HITL = "require_hitl"
    DENY = "deny"


class SandboxFileReadResult(BaseModel):
    relative_path: str
    content: str
    byte_length: int
    limit_bytes: int
    truncated: bool = False


class SandboxFileWriteResult(BaseModel):
    relative_path: str
    bytes_written: int
    sha256: str


class SandboxFileEditResult(BaseModel):
    relative_path: str
    replacements_applied: int
    bytes_written: int
    sha256: str


class SandboxGrepMatch(BaseModel):
    relative_path: str
    line_number: int
    line_text: str


class SandboxGrepResult(BaseModel):
    pattern: str
    matches: list[SandboxGrepMatch] = Field(default_factory=list)
    limit: int
    truncated: bool = False


class SandboxCommandResult(BaseModel):
    argv: list[str]
    cwd_relative: str
    exit_code: int
    stdout: str
    stderr: str
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    timed_out: bool = False
    duration_ms: float
    driver: str


class PolicyEvaluation(BaseModel):
    decision: PolicyDecision
    capability: SandboxCapability
    tool_name: str
    action_sha256: str
    reason: str


class ApprovedActionGrant(BaseModel):
    grant_id: str = Field(default_factory=lambda: f"grant_{uuid.uuid4().hex[:14]}")
    tenant_id: str
    app_name: str
    session_id: str
    tool_name: str
    action_sha256: str
    ticket_id: str
    approved_by: str
    single_use: bool = True
    consumed: bool = False
    expires_at_epoch: float


def canonical_action_sha256(tool_name: str, tool_args: Mapping[str, Any] | None) -> str:
    """
    Computes a deterministic SHA-256 digest over `(tool_name, canonical_sorted_args)`.
    Binds HITL approvals to exact parameters so TOCTOU argument tampering after approval fails closed.
    """
    normalized_payload = {
        "tool_name": str(tool_name).strip(),
        "tool_args": dict(tool_args or {}),
    }
    encoded = json.dumps(
        normalized_payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class SandboxProfile:
    """
    Declarative isolation boundary for local and containerized workspace execution.
    """

    workspace_root: Path
    allowed_binaries: frozenset[str] = field(
        default_factory=lambda: frozenset({"python", "python3", "pytest", "ruff", "git"})
    )
    read_only_git_subcommands: frozenset[str] = field(
        default_factory=lambda: frozenset({"status", "diff", "log", "show", "rev-parse", "branch"})
    )
    network_git_subcommands: frozenset[str] = field(
        default_factory=lambda: frozenset({"push", "pull", "fetch", "clone", "ls-remote"})
    )
    allow_inline_python_code: bool = False
    allow_network: bool = False
    denied_arg_tokens: tuple[str, ...] = (
        "--force",
        "--hard",
        "--no-verify",
        "--system",
        "rm -rf",
    )
    protected_relpaths: tuple[str, ...] = (
        ".env",
        ".git/config",
        ".git/hooks",
        ".git/credentials",
        ".ssh",
        "id_rsa",
        ".SynologyWorkingDirectory",
        "SynologyDrive",
    )
    writable_subdirs: tuple[str, ...] | None = None
    env_passthrough_keys: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "PATH",
                "PATHEXT",
                "SYSTEMROOT",
                "WINDIR",
                "COMSPEC",
                "PYTHONPATH",
                "VIRTUAL_ENV",
                "LANG",
                "LC_ALL",
                "SYSTEMDRIVE",
            }
        )
    )
    timeout_seconds: float = 30.0
    max_output_bytes: int = 32_768
    max_file_bytes: int = 262_144

    def resolved_root(self) -> Path:
        return self.workspace_root.resolve()


def normalize_binary_stem(executable: str) -> str:
    name = Path(executable).name.lower()
    for suffix in (".exe", ".cmd", ".bat", ".bin"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def classify_command_capability(argv: Sequence[str], profile: SandboxProfile) -> SandboxCapability:
    if not argv or not str(argv[0]).strip():
        raise SandboxViolationError("Command argv must contain at least an executable name.")
    stem = normalize_binary_stem(str(argv[0]))
    args = [str(a) for a in argv[1:]]

    if stem == "git":
        dangerous_git_flags = (
            "-c",
            "--config-env",
            "-C",
            "--git-dir",
            "--work-tree",
            "--no-index",
            "--exec-path",
            "--upload-pack",
        )
        if any(
            a in dangerous_git_flags or a.startswith(("-c", "-C", "--git-dir=", "--work-tree=", "--exec-path="))
            for a in args
        ):
            return SandboxCapability.EXEC_MUTATING_COMMAND
        sub = next((a for a in args if not a.startswith("-")), "")
        if sub == "branch" and any(a in ("-D", "-d", "-m", "-M", "-f") for a in args):
            return SandboxCapability.EXEC_MUTATING_COMMAND
        if sub in profile.network_git_subcommands:
            return SandboxCapability.NETWORK_EGRESS
        if sub in profile.read_only_git_subcommands:
            return SandboxCapability.EXEC_SAFE_COMMAND
        return SandboxCapability.EXEC_MUTATING_COMMAND

    if stem in ("pytest", "ruff"):
        if stem == "ruff" and any(a in ("--fix", "format") for a in args):
            return SandboxCapability.EXEC_MUTATING_COMMAND
        return SandboxCapability.EXEC_SAFE_COMMAND

    if stem in ("python", "python3"):
        if len(args) >= 2 and args[0] == "-m" and args[1] in ("pytest", "ruff"):
            if args[1] == "ruff" and any(a in ("--fix", "format") for a in args[2:]):
                return SandboxCapability.EXEC_MUTATING_COMMAND
            return SandboxCapability.EXEC_SAFE_COMMAND
        return SandboxCapability.EXEC_MUTATING_COMMAND

    if stem in ("curl", "wget", "ssh", "scp", "nc"):
        return SandboxCapability.NETWORK_EGRESS

    return SandboxCapability.EXEC_MUTATING_COMMAND


def validate_command_against_profile(argv: Sequence[str], profile: SandboxProfile) -> SandboxCapability:
    if not argv:
        raise SandboxViolationError("Empty command argv is not permitted.")
    raw_exec = str(argv[0]).strip()
    stem = normalize_binary_stem(raw_exec)
    allowed_lower = {b.lower() for b in profile.allowed_binaries}
    if stem not in allowed_lower:
        raise SandboxViolationError(
            f"Executable '{raw_exec}' (normalized='{stem}') is not in sandbox allowed_binaries "
            f"{sorted(allowed_lower)}."
        )

    args = [str(a) for a in argv[1:]]
    if stem in ("python", "python3") and not profile.allow_inline_python_code:
        for a in args:
            if a == "--":
                break
            if a == "-c" or a.startswith("-c"):
                raise SandboxViolationError(
                    "Inline Python execution ('python -c') is disabled by SandboxProfile(allow_inline_python_code=False)."
                )
            if a.startswith("-") and not a.startswith("--") and "c" in a[1:]:
                raise SandboxViolationError(
                    f"Inline Python short-flag cluster '{a}' is disabled by SandboxProfile(allow_inline_python_code=False)."
                )

    for arg in args:
        lowered = arg.lower()
        for denied in profile.denied_arg_tokens:
            d_low = denied.lower()
            if lowered == d_low or (d_low.startswith("--") and lowered.startswith(d_low + "=")):
                raise SandboxViolationError(
                    f"Command argument '{arg}' is blocked by sandbox denied_arg_tokens."
                )

    cap = classify_command_capability(argv, profile)
    if cap == SandboxCapability.NETWORK_EGRESS and not profile.allow_network:
        raise SandboxViolationError(
            f"Command '{' '.join(argv)}' requires NETWORK_EGRESS, which is disabled in SandboxProfile."
        )
    return cap


class SandboxDriverPort(abc.ABC):
    """Hexagonal port for local jailed or containerized workspace execution."""

    @property
    @abc.abstractmethod
    def driver_name(self) -> str: ...

    @property
    @abc.abstractmethod
    def profile(self) -> SandboxProfile: ...

    @abc.abstractmethod
    async def read_file(
        self, rel_path: str, *, max_bytes: int | None = None
    ) -> SandboxFileReadResult: ...

    @abc.abstractmethod
    async def write_file(
        self, rel_path: str, content: str, *, overwrite: bool = True
    ) -> SandboxFileWriteResult: ...

    @abc.abstractmethod
    async def edit_file(
        self,
        rel_path: str,
        target_text: str,
        replacement_text: str,
        *,
        replace_all: bool = False,
    ) -> SandboxFileEditResult: ...

    @abc.abstractmethod
    async def grep_files(
        self,
        pattern: str,
        *,
        rel_dir: str = ".",
        file_glob: str = "*",
        limit: int = 50,
        case_sensitive: bool = True,
    ) -> SandboxGrepResult: ...

    @abc.abstractmethod
    async def list_files(
        self, rel_dir: str = ".", *, limit: int = 100
    ) -> tuple[list[str], bool]: ...

    @abc.abstractmethod
    async def exec_command(
        self,
        argv: Sequence[str],
        *,
        cwd_rel: str = ".",
        timeout_seconds: float | None = None,
    ) -> SandboxCommandResult: ...


class LocalJailedSandboxDriver(SandboxDriverPort):
    """
    OS-agnostic local workspace sandbox driver enforcing:
      - Canonical `Path.resolve()` workspace root jail + ancestor symlink escape detection
      - Protected secret/config path blocking (`.env`, `.git/config`, `.ssh`, NAS metadata)
      - Optional `writable_subdirs` write jail
      - `shell=False` subprocess execution with strict binary allowlists, scrubbed secrets env,
        isolated `.sandbox_tmp` scratch temp directory, process kill on timeout, and `limit + 1`
        byte truncation flags (`stdout_truncated`, `stderr_truncated`).
    """

    def __init__(self, profile: SandboxProfile) -> None:
        self._profile = profile
        root = self._profile.resolved_root()
        root.mkdir(parents=True, exist_ok=True)
        self._root = root

    @property
    def driver_name(self) -> str:
        return "local_jailed"

    @property
    def profile(self) -> SandboxProfile:
        return self._profile

    def resolve_jailed_path(self, rel_path: str, *, for_write: bool = False) -> Path:
        cleaned = str(rel_path or "").strip()
        if not cleaned:
            cleaned = "."
        raw_p = Path(cleaned)
        if raw_p.is_absolute():
            raise SandboxViolationError(
                f"Absolute path '{rel_path}' is prohibited; supply a workspace-relative path."
            )

        candidate = self._root / raw_p
        # Check every existing prefix component for symlinks escaping outside self._root
        probe = self._root
        for part in raw_p.parts:
            if part in ("", "."):
                continue
            if part == "..":
                probe = probe.parent
            else:
                probe = probe / part
            if probe.exists() or probe.is_symlink():
                resolved_step = probe.resolve()
                if not resolved_step.is_relative_to(self._root):
                    raise SandboxViolationError(
                        f"Path or symlink escape blocked: '{rel_path}' resolves outside workspace root."
                    )

        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root):
            raise SandboxViolationError(
                f"Path traversal blocked: '{rel_path}' escapes workspace root."
            )

        rel_posix = (
            resolved.relative_to(self._root).as_posix()
            if resolved != self._root
            else "."
        )
        lowered_rel = rel_posix.lower()
        basename_low = resolved.name.lower()
        if (
            basename_low.startswith(".env.")
            or basename_low in ("id_ed25519", "id_ecdsa", "id_dsa")
            or basename_low.endswith((".pem", ".key"))
        ):
            raise SandboxViolationError(
                f"Access to secret/key file '{rel_posix}' is denied by sandbox policy."
            )
        for prot in self._profile.protected_relpaths:
            p_norm = prot.strip("/").lower()
            if (
                lowered_rel == p_norm
                or lowered_rel.startswith(p_norm + "/")
                or f"/{p_norm}/" in f"/{lowered_rel}/"
                or lowered_rel.endswith("/" + p_norm)
            ):
                raise SandboxViolationError(
                    f"Access to protected path '{rel_posix}' is denied by sandbox policy ('{prot}')."
                )

        if for_write and self._profile.writable_subdirs is not None:
            allowed_prefixes = tuple(
                s.strip("/").lower() for s in self._profile.writable_subdirs if s.strip("/")
            )
            if not any(
                lowered_rel == pref or lowered_rel.startswith(pref + "/")
                for pref in allowed_prefixes
            ):
                raise SandboxViolationError(
                    f"Write to '{rel_posix}' denied: writable_subdirs restricted to {list(self._profile.writable_subdirs)}."
                )
        return resolved

    def _build_scrubbed_env(self) -> dict[str, str]:
        scratch_tmp = self._root / ".sandbox_tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True)
        env: dict[str, str] = {}
        for k in self._profile.env_passthrough_keys:
            val = os.environ.get(k)
            if val is not None:
                env[k] = val
        env["TEMP"] = str(scratch_tmp)
        env["TMP"] = str(scratch_tmp)
        env["TMPDIR"] = str(scratch_tmp)
        env["HOME"] = str(scratch_tmp)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    async def read_file(
        self, rel_path: str, *, max_bytes: int | None = None
    ) -> SandboxFileReadResult:
        target = self.resolve_jailed_path(rel_path, for_write=False)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Sandbox file '{rel_path}' not found.")
        requested = int(max_bytes) if max_bytes is not None else self._profile.max_file_bytes
        cap = max(1, min(requested, int(self._profile.max_file_bytes)))
        with target.open("rb") as fh:
            raw = fh.read(cap + 1)
        truncated = len(raw) > cap
        sliced = raw[:cap]
        rel_norm = target.relative_to(self._root).as_posix()
        return SandboxFileReadResult(
            relative_path=rel_norm,
            content=sliced.decode("utf-8", errors="replace"),
            byte_length=len(sliced),
            limit_bytes=cap,
            truncated=truncated,
        )

    async def write_file(
        self, rel_path: str, content: str, *, overwrite: bool = True
    ) -> SandboxFileWriteResult:
        target = self.resolve_jailed_path(rel_path, for_write=True)
        if target == self._root:
            raise SandboxViolationError("Cannot overwrite workspace root directory.")
        if target.exists() and not overwrite:
            raise FileExistsError(f"Sandbox file '{rel_path}' already exists and overwrite=False.")
        encoded = content.encode("utf-8")
        if len(encoded) > self._profile.max_file_bytes:
            raise SandboxViolationError(
                f"Write payload ({len(encoded)} bytes) exceeds sandbox max_file_bytes ({self._profile.max_file_bytes})."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target.parent / f".tmp_{uuid.uuid4().hex[:10]}_{target.name}"
        try:
            tmp_target.write_bytes(encoded)
            tmp_target.replace(target)
        except Exception:
            tmp_target.unlink(missing_ok=True)
            raise
        rel_norm = target.relative_to(self._root).as_posix()
        return SandboxFileWriteResult(
            relative_path=rel_norm,
            bytes_written=len(encoded),
            sha256=hashlib.sha256(encoded).hexdigest(),
        )

    async def edit_file(
        self,
        rel_path: str,
        target_text: str,
        replacement_text: str,
        *,
        replace_all: bool = False,
    ) -> SandboxFileEditResult:
        if not target_text:
            raise ValueError("`target_text` for sandbox edit_file must be non-empty.")
        target = self.resolve_jailed_path(rel_path, for_write=True)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Sandbox file '{rel_path}' not found.")
        file_size = target.stat().st_size
        if file_size > self._profile.max_file_bytes:
            raise SandboxViolationError(
                f"File '{rel_path}' ({file_size} bytes) exceeds sandbox max_file_bytes ({self._profile.max_file_bytes})."
            )
        raw_bytes = target.read_bytes()
        original = raw_bytes.decode("utf-8")
        occurrences = original.count(target_text)
        if occurrences == 0:
            raise ValueError(
                f"Target snippet not found in '{rel_path}'; aborting edit without modifying file."
            )
        if occurrences > 1 and not replace_all:
            raise ValueError(
                f"Target snippet matched {occurrences} locations in '{rel_path}'; provide more context or set replace_all=True."
            )
        updated = (
            original.replace(target_text, replacement_text)
            if replace_all
            else original.replace(target_text, replacement_text, 1)
        )
        applied = occurrences if replace_all else 1
        encoded = updated.encode("utf-8")
        if len(encoded) > self._profile.max_file_bytes:
            raise SandboxViolationError(
                f"Edited payload ({len(encoded)} bytes) exceeds sandbox max_file_bytes ({self._profile.max_file_bytes})."
            )
        tmp_target = target.parent / f".tmp_{uuid.uuid4().hex[:10]}_{target.name}"
        try:
            tmp_target.write_bytes(encoded)
            tmp_target.replace(target)
        except Exception:
            tmp_target.unlink(missing_ok=True)
            raise
        rel_norm = target.relative_to(self._root).as_posix()
        return SandboxFileEditResult(
            relative_path=rel_norm,
            replacements_applied=applied,
            bytes_written=len(encoded),
            sha256=hashlib.sha256(encoded).hexdigest(),
        )

    async def grep_files(
        self,
        pattern: str,
        *,
        rel_dir: str = ".",
        file_glob: str = "*",
        limit: int = 50,
        case_sensitive: bool = True,
    ) -> SandboxGrepResult:
        if not pattern:
            raise ValueError("`pattern` for sandbox grep_files must be non-empty.")
        flags = 0 if case_sensitive else re.IGNORECASE
        regex = re.compile(pattern, flags)
        base = self.resolve_jailed_path(rel_dir, for_write=False)
        if not base.exists() or not base.is_dir():
            raise FileNotFoundError(f"Sandbox directory '{rel_dir}' not found.")

        eff_limit = max(1, int(limit))
        matches: list[SandboxGrepMatch] = []
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            try:
                rel_s = p.relative_to(self._root).as_posix()
                if rel_s.startswith(".sandbox_tmp/"):
                    continue
                self.resolve_jailed_path(rel_s, for_write=False)
            except SandboxViolationError:
                continue
            if file_glob and file_glob != "*" and not (
                fnmatch.fnmatch(p.name, file_glob) or fnmatch.fnmatch(rel_s, file_glob)
            ):
                continue
            try:
                with p.open("rb") as fh:
                    sample = fh.read(min(self._profile.max_file_bytes, 524_288))
                if b"\x00" in sample[:4096]:
                    continue
                text = sample.decode("utf-8", errors="replace")
            except OSError:
                continue

            for line_no, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(
                        SandboxGrepMatch(
                            relative_path=rel_s,
                            line_number=line_no,
                            line_text=line[:300],
                        )
                    )
                    if len(matches) >= eff_limit + 1:
                        return SandboxGrepResult(
                            pattern=pattern,
                            matches=matches[:eff_limit],
                            limit=eff_limit,
                            truncated=True,
                        )
        return SandboxGrepResult(
            pattern=pattern,
            matches=matches[:eff_limit],
            limit=eff_limit,
            truncated=len(matches) > eff_limit,
        )

    async def list_files(
        self, rel_dir: str = ".", *, limit: int = 100
    ) -> tuple[list[str], bool]:
        base = self.resolve_jailed_path(rel_dir, for_write=False)
        if not base.exists() or not base.is_dir():
            raise FileNotFoundError(f"Sandbox directory '{rel_dir}' not found.")
        eff_limit = max(1, int(limit))
        results: list[str] = []
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            try:
                rel_s = p.relative_to(self._root).as_posix()
                if rel_s.startswith(".sandbox_tmp/"):
                    continue
                self.resolve_jailed_path(rel_s, for_write=False)
            except SandboxViolationError:
                continue
            results.append(rel_s)
            if len(results) >= eff_limit + 1:
                break
        return results[:eff_limit], len(results) > eff_limit

    async def exec_command(
        self,
        argv: Sequence[str],
        *,
        cwd_rel: str = ".",
        timeout_seconds: float | None = None,
    ) -> SandboxCommandResult:
        validate_command_against_profile(argv, self._profile)
        jailed_cwd = self.resolve_jailed_path(cwd_rel, for_write=False)
        if not jailed_cwd.is_dir():
            raise NotADirectoryError(f"Sandbox cwd '{cwd_rel}' is not a directory.")

        clean_argv = [str(a) for a in argv]
        req_timeout = float(timeout_seconds) if timeout_seconds is not None else float(self._profile.timeout_seconds)
        eff_timeout = max(0.1, min(req_timeout, float(self._profile.timeout_seconds)))
        cap = max(64, int(self._profile.max_output_bytes))
        env = self._build_scrubbed_env()

        t0 = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            *clean_argv,
            cwd=str(jailed_cwd),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            raw_out, raw_err = await asyncio.wait_for(
                proc.communicate(), timeout=eff_timeout
            )
        except asyncio.TimeoutError:
            timed_out = True
            proc.kill()
            raw_out, raw_err = await proc.communicate()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        out_trunc = len(raw_out) > cap
        err_trunc = len(raw_err) > cap
        rel_cwd_norm = (
            jailed_cwd.relative_to(self._root).as_posix()
            if jailed_cwd != self._root
            else "."
        )
        return SandboxCommandResult(
            argv=clean_argv,
            cwd_relative=rel_cwd_norm,
            exit_code=-9 if timed_out else int(proc.returncode or 0),
            stdout=raw_out[:cap].decode("utf-8", errors="replace"),
            stderr=raw_err[:cap].decode("utf-8", errors="replace"),
            stdout_truncated=out_trunc,
            stderr_truncated=err_trunc,
            timed_out=timed_out,
            duration_ms=elapsed_ms,
            driver=self.driver_name,
        )


class DockerContainerSandboxDriver(SandboxDriverPort):
    """
    Hardened container sandbox driver for remote multi-tenant execution.
    Runs commands inside an ephemeral rootless/unprivileged Docker container with:
      `--network=none` (unless `profile.allow_network=True`), `--read-only`,
      `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit`, `--memory`, `--cpus`.
    Fails loudly if the `docker` CLI is missing—never silently degrades to host execution.
    """

    def __init__(
        self,
        profile: SandboxProfile,
        *,
        image: str = "python:3.11-slim",
        memory_limit: str = "512m",
        cpus: str = "1.0",
        pids_limit: int = 64,
    ) -> None:
        self._local_fs = LocalJailedSandboxDriver(profile)
        self.image = image
        self.memory_limit = memory_limit
        self.cpus = cpus
        self.pids_limit = max(16, int(pids_limit))

    @property
    def driver_name(self) -> str:
        return "docker_container"

    @property
    def profile(self) -> SandboxProfile:
        return self._local_fs.profile

    def build_docker_argv(self, argv: Sequence[str], *, cwd_rel: str = ".") -> list[str]:
        validate_command_against_profile(argv, self.profile)
        jailed_cwd = self._local_fs.resolve_jailed_path(cwd_rel, for_write=False)
        rel_cwd = (
            jailed_cwd.relative_to(self.profile.resolved_root()).as_posix()
            if jailed_cwd != self.profile.resolved_root()
            else ""
        )
        container_workdir = f"/workspace/{rel_cwd}".rstrip("/") or "/workspace"
        net_flag = "bridge" if self.profile.allow_network else "none"
        return [
            "docker",
            "run",
            "--rm",
            "--user=10001:10001",
            f"--network={net_flag}",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            f"--pids-limit={self.pids_limit}",
            f"--memory={self.memory_limit}",
            f"--cpus={self.cpus}",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "-v",
            f"{self.profile.resolved_root()}:/workspace:rw",
            "-w",
            container_workdir,
            self.image,
            *[str(a) for a in argv],
        ]

    async def read_file(
        self, rel_path: str, *, max_bytes: int | None = None
    ) -> SandboxFileReadResult:
        return await self._local_fs.read_file(rel_path, max_bytes=max_bytes)

    async def write_file(
        self, rel_path: str, content: str, *, overwrite: bool = True
    ) -> SandboxFileWriteResult:
        return await self._local_fs.write_file(rel_path, content, overwrite=overwrite)

    async def edit_file(
        self,
        rel_path: str,
        target_text: str,
        replacement_text: str,
        *,
        replace_all: bool = False,
    ) -> SandboxFileEditResult:
        return await self._local_fs.edit_file(
            rel_path, target_text, replacement_text, replace_all=replace_all
        )

    async def grep_files(
        self,
        pattern: str,
        *,
        rel_dir: str = ".",
        file_glob: str = "*",
        limit: int = 50,
        case_sensitive: bool = True,
    ) -> SandboxGrepResult:
        return await self._local_fs.grep_files(
            pattern,
            rel_dir=rel_dir,
            file_glob=file_glob,
            limit=limit,
            case_sensitive=case_sensitive,
        )

    async def list_files(
        self, rel_dir: str = ".", *, limit: int = 100
    ) -> tuple[list[str], bool]:
        return await self._local_fs.list_files(rel_dir, limit=limit)

    async def exec_command(
        self,
        argv: Sequence[str],
        *,
        cwd_rel: str = ".",
        timeout_seconds: float | None = None,
    ) -> SandboxCommandResult:
        docker_bin = shutil.which("docker")
        if not docker_bin:
            raise RuntimeError(
                "DockerContainerSandboxDriver requires the 'docker' binary on PATH; refusing silent fallback to host execution."
            )
        container_name = f"adk_sbx_{uuid.uuid4().hex[:12]}"
        docker_cmd = self.build_docker_argv(argv, cwd_rel=cwd_rel)
        docker_cmd[0] = docker_bin
        docker_cmd.insert(3, f"--name={container_name}")
        req_timeout = float(timeout_seconds) if timeout_seconds is not None else float(self.profile.timeout_seconds)
        eff_timeout = max(0.5, min(req_timeout, float(self.profile.timeout_seconds)))
        cap = max(64, int(self.profile.max_output_bytes))
        t0 = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            *docker_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            raw_out, raw_err = await asyncio.wait_for(proc.communicate(), timeout=eff_timeout)
        except asyncio.TimeoutError:
            timed_out = True
            proc.kill()
            raw_out, raw_err = await proc.communicate()
            rm_proc = await asyncio.create_subprocess_exec(
                docker_bin,
                "rm",
                "-f",
                container_name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await rm_proc.wait()

        return SandboxCommandResult(
            argv=[str(a) for a in argv],
            cwd_relative=cwd_rel,
            exit_code=-9 if timed_out else int(proc.returncode or 0),
            stdout=raw_out[:cap].decode("utf-8", errors="replace"),
            stderr=raw_err[:cap].decode("utf-8", errors="replace"),
            stdout_truncated=len(raw_out) > cap,
            stderr_truncated=len(raw_err) > cap,
            timed_out=timed_out,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            driver=self.driver_name,
        )


@dataclass
class ExecutionPermissionPolicy:
    """
    Fine-grained capability -> decision mapping (`ALLOW` | `REQUIRE_HITL` | `DENY`)
    with per-tool overrides (including `<mcp_server>__<tool>` patterns).
    """

    capability_rules: dict[SandboxCapability, PolicyDecision] = field(
        default_factory=lambda: {
            SandboxCapability.FILESYSTEM_READ: PolicyDecision.ALLOW,
            SandboxCapability.EXEC_SAFE_COMMAND: PolicyDecision.ALLOW,
            SandboxCapability.FILESYSTEM_WRITE: PolicyDecision.REQUIRE_HITL,
            SandboxCapability.EXEC_MUTATING_COMMAND: PolicyDecision.REQUIRE_HITL,
            SandboxCapability.NETWORK_EGRESS: PolicyDecision.DENY,
            SandboxCapability.MCP_INVOKE: PolicyDecision.ALLOW,
            SandboxCapability.A2A_DELEGATE: PolicyDecision.ALLOW,
            SandboxCapability.MEMORY_MUTATE: PolicyDecision.ALLOW,
        }
    )
    tool_overrides: dict[str, PolicyDecision] = field(default_factory=dict)
    grant_ttl_seconds: float = 1800.0

    @classmethod
    def autonomous_local_dev(cls) -> "ExecutionPermissionPolicy":
        return cls(
            capability_rules={
                SandboxCapability.FILESYSTEM_READ: PolicyDecision.ALLOW,
                SandboxCapability.FILESYSTEM_WRITE: PolicyDecision.ALLOW,
                SandboxCapability.EXEC_SAFE_COMMAND: PolicyDecision.ALLOW,
                SandboxCapability.EXEC_MUTATING_COMMAND: PolicyDecision.ALLOW,
                SandboxCapability.NETWORK_EGRESS: PolicyDecision.DENY,
                SandboxCapability.MCP_INVOKE: PolicyDecision.ALLOW,
                SandboxCapability.A2A_DELEGATE: PolicyDecision.ALLOW,
                SandboxCapability.MEMORY_MUTATE: PolicyDecision.ALLOW,
            }
        )

    @classmethod
    def strict_enterprise(cls) -> "ExecutionPermissionPolicy":
        return cls()


class SandboxPermissionGate:
    """
    Central Capability & Action Authorization Gate with TOCTOU-proof SHA-256 Approval Grants.
    Enforced identically across ADK tool callbacks (`ExecutionPolicyAdkPlugin`), direct
    sandbox calls, and inbound Central MCP Orchestrator tool calls.
    """

    def __init__(
        self,
        *,
        policy: ExecutionPermissionPolicy | None = None,
        sandbox_driver: SandboxDriverPort | None = None,
        telemetry: HarnessTelemetry | None = None,
    ) -> None:
        self.policy = policy or ExecutionPermissionPolicy.autonomous_local_dev()
        self.sandbox_driver = sandbox_driver
        self.telemetry = telemetry
        self._grants: dict[tuple[str, str, str], ApprovedActionGrant] = {}

    def infer_tool_capability(
        self, tool_name: str, tool_args: Mapping[str, Any] | None
    ) -> SandboxCapability:
        args = dict(tool_args or {})
        if tool_name in (
            "sandbox_read_file",
            "sandbox_list_files",
            "sandbox_grep_files",
            "harness_sandbox_read_file",
            "harness_sandbox_grep_files",
        ):
            return SandboxCapability.FILESYSTEM_READ
        if tool_name in (
            "sandbox_write_file",
            "sandbox_edit_file",
            "harness_sandbox_write_file",
            "harness_sandbox_edit_file",
        ):
            return SandboxCapability.FILESYSTEM_WRITE
        if tool_name in (
            "sandbox_exec_command",
            "verify_task_with_sandbox_command",
            "harness_sandbox_exec",
            "harness_verify_task_with_command",
        ):
            raw_argv = args.get("argv") or args.get("command_argv") or []
            if isinstance(raw_argv, list) and raw_argv and self.sandbox_driver is not None:
                return classify_command_capability(raw_argv, self.sandbox_driver.profile)
            return SandboxCapability.EXEC_MUTATING_COMMAND
        if tool_name == "transfer_to_agent":
            return SandboxCapability.A2A_DELEGATE
        if "__" in tool_name or tool_name == "harness_invoke_federated_mcp_tool":
            return SandboxCapability.MCP_INVOKE
        if tool_name in (
            "commit_memory_episode",
            "ingest_memory_document",
            "edit_working_memory_block",
            "register_procedural_playbook",
        ):
            return SandboxCapability.MEMORY_MUTATE
        return SandboxCapability.EXEC_SAFE_COMMAND

    def evaluate(
        self,
        *,
        principal: HarnessPrincipal | None,
        tenant_id: str,
        session_id: str,
        tool_name: str,
        tool_args: Mapping[str, Any] | None,
    ) -> PolicyEvaluation:
        action_hash = canonical_action_sha256(tool_name, tool_args)
        capability = self.infer_tool_capability(tool_name, tool_args)

        # Tool-specific override takes precedence over capability rule
        decision = self.policy.tool_overrides.get(tool_name)
        if decision is None and "__" in tool_name:
            server_prefix = tool_name.split("__", 1)[0] + "__*"
            decision = self.policy.tool_overrides.get(server_prefix)
        if decision is None:
            decision = self.policy.capability_rules.get(capability, PolicyDecision.REQUIRE_HITL)

        # Untrusted webhook-ingested turns (without operator/admin privilege) may never directly write files, run mutating commands, or egress network
        if (
            principal is not None
            and HarnessRole.WEBHOOK_INGEST in principal.roles
            and not principal.has_any_role(
                (HarnessRole.TENANT_OPERATOR, HarnessRole.PLATFORM_ADMIN)
            )
            and capability
            in (
                SandboxCapability.FILESYSTEM_WRITE,
                SandboxCapability.EXEC_MUTATING_COMMAND,
                SandboxCapability.NETWORK_EGRESS,
            )
        ):
            decision = PolicyDecision.DENY

        if decision == PolicyDecision.REQUIRE_HITL:
            grant_key = (tenant_id, session_id, action_hash)
            grant = self._grants.get(grant_key)
            now = time.time()
            if (
                grant is not None
                and not grant.consumed
                and grant.expires_at_epoch > now
                and grant.tool_name == tool_name
            ):
                if grant.single_use:
                    grant.consumed = True
                self._record_metric(tool_name, capability, "allow_via_grant")
                return PolicyEvaluation(
                    decision=PolicyDecision.ALLOW,
                    capability=capability,
                    tool_name=tool_name,
                    action_sha256=action_hash,
                    reason=f"Authorized by approved HITL grant '{grant.grant_id}' (ticket='{grant.ticket_id}').",
                )

        self._record_metric(tool_name, capability, decision.value)
        return PolicyEvaluation(
            decision=decision,
            capability=capability,
            tool_name=tool_name,
            action_sha256=action_hash,
            reason=f"Policy evaluated capability '{capability.value}' on '{tool_name}' -> '{decision.value}'.",
        )

    def register_approved_grant_from_ticket(self, ticket: HitlTicketRecord) -> ApprovedActionGrant | None:
        if ticket.status != ApprovalStatus.APPROVED:
            return None
        action_hash = str(ticket.requested_payload.get("action_sha256") or "").strip()
        gated_tool = str(ticket.requested_payload.get("gated_tool_name") or ticket.tool_name).strip()
        if not action_hash:
            return None
        grant = ApprovedActionGrant(
            tenant_id=ticket.tenant_id,
            app_name=ticket.app_name,
            session_id=ticket.session_id,
            tool_name=gated_tool,
            action_sha256=action_hash,
            ticket_id=ticket.ticket_id,
            approved_by=ticket.decided_by or "approver",
            expires_at_epoch=time.time() + self.policy.grant_ttl_seconds,
        )
        self._grants[(ticket.tenant_id, ticket.session_id, action_hash)] = grant
        return grant

    def _record_metric(self, tool_name: str, cap: SandboxCapability, outcome: str) -> None:
        if self.telemetry is not None:
            self.telemetry.metrics.inc_counter(
                "adk_harness_policy_decisions_total",
                labels={
                    "tool_name": tool_name,
                    "capability": cap.value,
                    "decision": outcome,
                },
                help_text="Total sandbox and capability permission gate decisions",
            )


class ExecutionPolicyAdkPlugin(BasePlugin):
    """
    Google ADK `BasePlugin` intercepting `before_tool_callback` across EVERY tool
    (sandbox tools, dynamic MCP tools, memory tools, and A2A transfers).
      - `DENY` -> short-circuits execution before the tool runs and returns structured denial.
      - `REQUIRE_HITL` (without matching `action_sha256` grant) -> short-circuits execution,
        opens a durable `HitlTicketRecord` bound to `action_sha256`, and returns the ticket
        handle so the action cannot execute until a human approves those exact arguments.
    """

    _EXEMPT_CONTROL_TOOLS = frozenset(
        {
            "request_human_approval",
            "list_approval_tickets",
            "list_persistent_goals",
            "list_persistent_tasks",
            "list_available_skills",
            "load_skill_instructions",
        }
    )

    def __init__(
        self,
        *,
        gate: SandboxPermissionGate,
        ops: "HarnessOperationsService",
        app_name: str,
        name: str = "execution_policy_plugin",
    ) -> None:
        super().__init__(name=name)
        self.gate = gate
        self.ops = ops
        self.app_name = app_name

    async def before_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any
    ) -> dict[str, Any] | None:
        tool_name = str(getattr(tool, "name", None) or getattr(tool, "__name__", None) or "tool")
        if tool_name in self._EXEMPT_CONTROL_TOOLS:
            return None

        principal = get_current_harness_principal()
        eff_tenant = (
            principal.tenant_id
            if principal is not None
            else self.ops.security_config.local_dev_tenant_id
        )
        sess = getattr(tool_context, "session", None)
        session_id = str(getattr(sess, "id", None) or "default_session")

        evaluation = self.gate.evaluate(
            principal=principal,
            tenant_id=eff_tenant,
            session_id=session_id,
            tool_name=tool_name,
            tool_args=tool_args,
        )
        if evaluation.decision == PolicyDecision.ALLOW:
            return None

        if evaluation.decision == PolicyDecision.DENY:
            self.ops.telemetry.record_audit_event(
                "policy.tool_denied",
                tenant_id=eff_tenant,
                app_name=self.app_name,
                actor=principal.subject if principal else "anonymous",
                details={
                    "tool_name": tool_name,
                    "capability": evaluation.capability.value,
                    "action_sha256": evaluation.action_sha256,
                },
            )
            return {
                "error": "denied_by_policy",
                "tool_name": tool_name,
                "capability": evaluation.capability.value,
                "message": evaluation.reason,
            }

        # REQUIRE_HITL without active grant -> mint durable HITL ticket bound to exact action_sha256
        fc_id = str(getattr(tool_context, "function_call_id", None) or f"fc_pol_{uuid.uuid4().hex[:10]}")
        inv_id = str(getattr(tool_context, "invocation_id", None) or "") or None
        ticket = await self.ops.open_hitl_ticket(
            app_name=self.app_name,
            session_id=session_id,
            invocation_id=inv_id,
            function_call_id=fc_id,
            tool_name="policy_gated_action",
            action_summary=(
                f"Policy gate requires approval for '{tool_name}' "
                f"(capability={evaluation.capability.value})"
            ),
            risk_level="high",
            requested_payload={
                "gated_tool_name": tool_name,
                "tool_args": dict(tool_args or {}),
                "capability": evaluation.capability.value,
                "action_sha256": evaluation.action_sha256,
            },
        )
        return {
            "error": "approval_required_by_policy",
            "status": "pending_human_approval",
            "ticket_id": ticket.ticket_id,
            "tool_name": tool_name,
            "capability": evaluation.capability.value,
            "action_sha256": evaluation.action_sha256,
            "message": (
                f"Execution of '{tool_name}' paused pending human approval of ticket "
                f"'{ticket.ticket_id}' (SHA-256 bound to exact arguments)."
            ),
        }


def ensure_policy_allows_direct_call(
    *,
    gate: SandboxPermissionGate,
    principal: HarnessPrincipal | None,
    tenant_id: str,
    session_id: str,
    tool_name: str,
    tool_args: Mapping[str, Any] | None,
) -> PolicyEvaluation:
    """
    Synchronous check used by direct non-ADK entrypoints (such as inbound Central MCP
    Orchestrator tool calls) so they enforce the exact same `SandboxPermissionGate` rules.
    """
    ev = gate.evaluate(
        principal=principal,
        tenant_id=tenant_id,
        session_id=session_id,
        tool_name=tool_name,
        tool_args=tool_args,
    )
    if ev.decision == PolicyDecision.DENY:
        raise HarnessAuthorizationError(f"Denied by sandbox permission policy: {ev.reason}")
    return ev
