from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlsplit

import httpx
from pydantic import Field
from websockets import connect as ws_connect

from ....sandbox.errors import (
    ConfigurationError,
    ErrorCode,
    ExecTimeoutError,
    ExecTransportError,
    ExposedPortUnavailableError,
    WorkspaceArchiveReadError,
    WorkspaceArchiveWriteError,
    WorkspaceReadNotFoundError,
    WorkspaceWriteTypeError,
)
from ....sandbox.manifest import Manifest
from ....sandbox.session import SandboxSession, SandboxSessionState
from ....sandbox.session.base_sandbox_session import BaseSandboxSession
from ....sandbox.session.dependencies import Dependencies
from ....sandbox.session.manager import Instrumentation
from ....sandbox.session.pty_types import (
    PTY_PROCESSES_MAX,
    PTY_PROCESSES_WARNING,
    PtyExecUpdate,
    allocate_pty_process_id,
    clamp_pty_yield_time_ms,
    process_id_to_prune_from_meta,
    resolve_pty_write_yield_time_ms,
    truncate_text_by_tokens,
)
from ....sandbox.session.runtime_helpers import RESOLVE_WORKSPACE_PATH_HELPER, RuntimeHelperScript
from ....sandbox.session.sandbox_client import BaseSandboxClient, BaseSandboxClientOptions
from ....sandbox.snapshot import SnapshotBase, SnapshotSpec, resolve_snapshot
from ....sandbox.types import ExecResult, ExposedPortEndpoint, User
from ....sandbox.util.tar_utils import UnsafeTarMemberError, validate_tar_bytes
from .lifecycle import AgentSandboxLifecycle
from .protocol import (
    AgentSandboxExecRequest,
    AgentSandboxExecResponse,
    AgentSandboxMkdirRequest,
    AgentSandboxPtyErrorEvent,
    AgentSandboxPtyExitEvent,
    AgentSandboxPtyKillRequest,
    AgentSandboxPtyOutputEvent,
    AgentSandboxPtyStartedEvent,
    AgentSandboxPtyStartRequest,
    AgentSandboxPtyWriteRequest,
    AgentSandboxWriteFileRequest,
)
from .transport import AgentSandboxHttpTransport, http_url_to_ws

DEFAULT_AGENT_SANDBOX_WORKSPACE_ROOT = "/app"
logger = logging.getLogger(__name__)


@dataclass
class _AgentSandboxPtySessionEntry:
    websocket: Any
    output_chunks: deque[bytes] = field(default_factory=deque)
    output_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    output_notify: asyncio.Event = field(default_factory=asyncio.Event)
    reader_task: asyncio.Task[None] | None = None
    done: bool = False
    exit_code: int | None = None
    last_used: float = field(default_factory=time.monotonic)


class AgentSandboxClientOptions(BaseSandboxClientOptions):
    type: Literal["agent_sandbox"] = "agent_sandbox"
    namespace: str
    template: str
    workspace_root: str = DEFAULT_AGENT_SANDBOX_WORKSPACE_ROOT
    api_url: str | None = None
    sandbox_name_prefix: str | None = None
    worker_port: int = 8888
    startup_command: list[str] | None = None
    env_vars: dict[str, str] | None = None
    labels: dict[str, str] | None = None
    annotations: dict[str, str] | None = None
    reuse_existing: bool = True
    create_timeout_s: int = 60
    ready_timeout_s: int = 180
    interactive: bool = True
    # Optional TTL for the SandboxClaim. When set, the controller
    # constructs a `lifecycle.shutdownAt` of ``now + shutdown_after_seconds``
    # so a stranded claim eventually self-destructs even if our cleanup
    # path is missed. Bounds blast radius for autonomous flows.
    shutdown_after_seconds: int | None = None


class AgentSandboxSessionState(SandboxSessionState):
    type: Literal["agent_sandbox"] = "agent_sandbox"
    sandbox_name: str
    claim_name: str
    namespace: str
    template: str
    worker_url: str | None = None
    worker_port: int = 8888
    workspace_root: str = DEFAULT_AGENT_SANDBOX_WORKSPACE_ROOT
    interactive: bool = True
    base_env_vars: dict[str, str] = Field(default_factory=dict)
    labels: dict[str, str] = Field(default_factory=dict)
    annotations: dict[str, str] = Field(default_factory=dict)
    create_timeout_s: int = 60
    ready_timeout_s: int = 180


class AgentSandboxSession(BaseSandboxSession):
    state: AgentSandboxSessionState
    _http: AgentSandboxHttpTransport | None
    _pty_lock: asyncio.Lock
    _pty_sessions: dict[int, _AgentSandboxPtySessionEntry]
    _reserved_pty_process_ids: set[int]

    def __init__(
        self,
        *,
        state: AgentSandboxSessionState,
        http_transport: AgentSandboxHttpTransport | None = None,
    ) -> None:
        self.state = state
        self._http = http_transport
        self._pty_lock = asyncio.Lock()
        self._pty_sessions = {}
        self._reserved_pty_process_ids = set()

    @classmethod
    def from_state(
        cls,
        state: AgentSandboxSessionState,
        *,
        http_transport: AgentSandboxHttpTransport | None = None,
    ) -> AgentSandboxSession:
        return cls(state=state, http_transport=http_transport)

    def supports_pty(self) -> bool:
        return self.state.interactive

    def _reject_user_arg(
        self,
        *,
        op: Literal["exec", "read", "write", "mkdir"],
        user: str | User,
    ) -> None:
        user_name = user.name if isinstance(user, User) else user
        raise ConfigurationError(
            message=(
                "AgentSandboxSession does not support sandbox-local users; "
                f"`{op}` must be called without `user`"
            ),
            error_code=ErrorCode.SANDBOX_CONFIG_INVALID,
            op=op,
            context={"backend": "agent_sandbox", "user": user_name},
        )

    async def _ensure_http(self) -> AgentSandboxHttpTransport:
        if self._http is not None:
            return self._http
        worker_url = self.state.worker_url
        if not worker_url:
            raise ExecTransportError(
                command=("connect",),
                context={"backend": "agent_sandbox", "reason": "missing_worker_url"},
            )
        self._http = AgentSandboxHttpTransport(base_url=worker_url)
        return self._http

    async def _resolved_envs(self) -> dict[str, str]:
        manifest_envs = await self.state.manifest.environment.resolve()
        return {**self.state.base_env_vars, **manifest_envs}

    async def _validate_path_access(self, path: Path | str, *, for_write: bool = False) -> Path:
        return await self._validate_remote_path_access(path, for_write=for_write)

    def _runtime_helpers(self) -> tuple[RuntimeHelperScript, ...]:
        return (RESOLVE_WORKSPACE_PATH_HELPER,)

    async def _shutdown_backend(self) -> None:
        await self.pty_terminate_all()
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _exec_internal(
        self,
        *command: str | Path,
        timeout: float | None = None,
    ) -> ExecResult:
        transport = await self._ensure_http()
        request = AgentSandboxExecRequest(
            command=[str(part) for part in command],
            cwd=self.state.manifest.root,
            env=await self._resolved_envs(),
            shell=False,
        )
        try:
            response = await transport.post_json("/execute", request, timeout=timeout)
            response.raise_for_status()
            payload = AgentSandboxExecResponse.model_validate(response.json())
            return ExecResult(
                stdout=payload.stdout.encode("utf-8"),
                stderr=payload.stderr.encode("utf-8"),
                exit_code=payload.exit_code,
            )
        except TimeoutError as exc:
            raise ExecTimeoutError(command=command, timeout_s=timeout, cause=exc) from exc
        except httpx.HTTPError as exc:
            raise ExecTransportError(command=command, cause=exc) from exc

    async def read(self, path: Path, *, user: str | User | None = None) -> io.IOBase:
        if user is not None:
            self._reject_user_arg(op="read", user=user)
        normalized = await self._validate_path_access(path)
        transport = await self._ensure_http()
        encoded_path = quote(normalized.as_posix(), safe="")
        try:
            response = await transport.get(f"/download/{encoded_path}")
            if response.status_code == 404:
                raise WorkspaceReadNotFoundError(path=normalized)
            response.raise_for_status()
            return io.BytesIO(response.content)
        except WorkspaceReadNotFoundError:
            raise
        except httpx.HTTPError as exc:
            raise WorkspaceArchiveReadError(path=normalized, cause=exc) from exc

    async def write(
        self,
        path: Path,
        data: io.IOBase,
        *,
        user: str | User | None = None,
    ) -> None:
        if user is not None:
            self._reject_user_arg(op="write", user=user)
        normalized = await self._validate_path_access(path, for_write=True)
        raw = data.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if not isinstance(raw, bytes | bytearray):
            raise WorkspaceWriteTypeError(path=normalized, actual_type=type(raw).__name__)
        transport = await self._ensure_http()
        payload = AgentSandboxWriteFileRequest.from_bytes(path=str(normalized), content=bytes(raw))
        try:
            response = await transport.post_json("/fs/write", payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise WorkspaceArchiveWriteError(path=normalized, cause=exc) from exc

    async def mkdir(
        self,
        path: Path | str,
        *,
        parents: bool = False,
        user: str | User | None = None,
    ) -> None:
        if user is not None:
            self._reject_user_arg(op="mkdir", user=user)
        normalized = await self._validate_path_access(path, for_write=True)
        transport = await self._ensure_http()
        try:
            response = await transport.post_json(
                "/fs/mkdir",
                AgentSandboxMkdirRequest(path=str(normalized), parents=parents),
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise WorkspaceArchiveWriteError(path=normalized, cause=exc) from exc

    async def running(self) -> bool:
        try:
            transport = await self._ensure_http()
            response = await transport.get("/healthz")
            return response.is_success
        except Exception:
            return False

    async def persist_workspace(self) -> io.IOBase:
        root = Path(self.state.manifest.root)
        transport = await self._ensure_http()
        excludes = [
            ("exclude", rel.as_posix()) for rel in sorted(self._persist_workspace_skip_relpaths())
        ]
        try:
            response = await transport.get("/workspace/pack", params=excludes)
            response.raise_for_status()
            return io.BytesIO(response.content)
        except httpx.HTTPError as exc:
            raise WorkspaceArchiveReadError(path=root, cause=exc) from exc

    async def hydrate_workspace(self, data: io.IOBase) -> None:
        root = Path(self.state.manifest.root)
        raw = data.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if not isinstance(raw, bytes | bytearray):
            raise WorkspaceWriteTypeError(path=root, actual_type=type(raw).__name__)
        try:
            validate_tar_bytes(bytes(raw))
        except UnsafeTarMemberError as exc:
            raise WorkspaceArchiveWriteError(
                path=root,
                context={"reason": "unsafe_or_invalid_tar", "member": exc.member},
                cause=exc,
            ) from exc
        transport = await self._ensure_http()
        try:
            response = await transport.post(
                "/workspace/unpack",
                content=bytes(raw),
                headers={"content-type": "application/octet-stream"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise WorkspaceArchiveWriteError(path=root, cause=exc) from exc

    async def _pty_reader(self, entry: _AgentSandboxPtySessionEntry) -> None:
        try:
            async for raw in entry.websocket:
                payload = json.loads(raw)
                event = payload.get("event")
                if event == "output":
                    output = AgentSandboxPtyOutputEvent.model_validate(payload)
                    async with entry.output_lock:
                        entry.output_chunks.append(output.decoded_bytes())
                    entry.output_notify.set()
                elif event == "exit":
                    exit_event = AgentSandboxPtyExitEvent.model_validate(payload)
                    entry.exit_code = exit_event.exit_code
                    entry.done = True
                    entry.output_notify.set()
                    break
                elif event == "error":
                    err = AgentSandboxPtyErrorEvent.model_validate(payload)
                    logger.debug("PTY stream reported error: %s", err.message)
        except Exception as exc:
            logger.debug("PTY stream terminated with error: %s", exc)
        finally:
            entry.done = True
            entry.output_notify.set()

    async def pty_exec_start(
        self,
        *command: str | Path,
        timeout: float | None = None,
        shell: bool | list[str] = True,
        user: str | User | None = None,
        tty: bool = False,
        yield_time_s: float | None = None,
        max_output_tokens: int | None = None,
    ) -> PtyExecUpdate:
        _ = tty
        if user is not None:
            self._reject_user_arg(op="exec", user=user)
        if not self.supports_pty():
            raise NotImplementedError("PTY execution is not supported by this sandbox session")

        sanitized = self._prepare_exec_command(*command, shell=shell, user=None)
        worker_url = self.state.worker_url
        if not worker_url:
            raise ExecTransportError(command=command, context={"reason": "missing_worker_url"})

        entry = _AgentSandboxPtySessionEntry(websocket=None)
        registered = False
        pruned: _AgentSandboxPtySessionEntry | None = None
        process_count = 0
        try:
            websocket = await ws_connect(
                http_url_to_ws(worker_url, "/pty"),
                open_timeout=timeout or 30.0,
            )
            await websocket.send(
                AgentSandboxPtyStartRequest(
                    command=sanitized,
                    cwd=self.state.manifest.root,
                    env=await self._resolved_envs(),
                ).model_dump_json()
            )
            started = AgentSandboxPtyStartedEvent.model_validate(json.loads(await websocket.recv()))
            _ = started
            entry.websocket = websocket
            entry.reader_task = asyncio.create_task(self._pty_reader(entry))
            async with self._pty_lock:
                process_id = allocate_pty_process_id(self._reserved_pty_process_ids)
                self._reserved_pty_process_ids.add(process_id)
                pruned = self._prune_pty_sessions_if_needed()
                self._pty_sessions[process_id] = entry
                process_count = len(self._pty_sessions)
                registered = True
        except TimeoutError as exc:
            if not registered:
                await self._terminate_pty_entry(entry)
            raise ExecTimeoutError(command=command, timeout_s=timeout, cause=exc) from exc
        except Exception as exc:
            if not registered:
                await self._terminate_pty_entry(entry)
            raise ExecTransportError(command=command, cause=exc) from exc

        if pruned is not None:
            await self._terminate_pty_entry(pruned)

        if process_count >= PTY_PROCESSES_WARNING:
            logger.warning(
                "PTY process count reached warning threshold: %s active sessions",
                process_count,
            )

        yield_time_ms = 10_000 if yield_time_s is None else int(yield_time_s * 1000)
        output, original_token_count = await self._collect_pty_output(
            entry=entry,
            yield_time_ms=clamp_pty_yield_time_ms(yield_time_ms),
            max_output_tokens=max_output_tokens,
        )
        return await self._finalize_pty_update(
            process_id=process_id,
            entry=entry,
            output=output,
            original_token_count=original_token_count,
        )

    async def pty_write_stdin(
        self,
        *,
        session_id: int,
        chars: str,
        yield_time_s: float | None = None,
        max_output_tokens: int | None = None,
    ) -> PtyExecUpdate:
        async with self._pty_lock:
            entry = self._resolve_pty_session_entry(
                pty_processes=self._pty_sessions,
                session_id=session_id,
            )

        try:
            if chars:
                await entry.websocket.send(
                    AgentSandboxPtyWriteRequest.from_text(chars).model_dump_json()
                )
        except Exception as exc:
            raise ExecTransportError(command=("pty_write_stdin",), cause=exc) from exc

        yield_time_ms = 250 if yield_time_s is None else int(yield_time_s * 1000)
        output, original_token_count = await self._collect_pty_output(
            entry=entry,
            yield_time_ms=resolve_pty_write_yield_time_ms(
                yield_time_ms=yield_time_ms,
                input_empty=chars == "",
            ),
            max_output_tokens=max_output_tokens,
        )
        entry.last_used = time.monotonic()
        return await self._finalize_pty_update(
            process_id=session_id,
            entry=entry,
            output=output,
            original_token_count=original_token_count,
        )

    async def pty_terminate_all(self) -> None:
        async with self._pty_lock:
            entries = list(self._pty_sessions.values())
            self._pty_sessions.clear()
            self._reserved_pty_process_ids.clear()
        for entry in entries:
            await self._terminate_pty_entry(entry)

    async def _collect_pty_output(
        self,
        *,
        entry: _AgentSandboxPtySessionEntry,
        yield_time_ms: int,
        max_output_tokens: int | None,
    ) -> tuple[bytes, int | None]:
        deadline = time.monotonic() + (yield_time_ms / 1000)
        output = bytearray()
        while True:
            async with entry.output_lock:
                while entry.output_chunks:
                    output.extend(entry.output_chunks.popleft())
            if time.monotonic() >= deadline:
                break
            if entry.done:
                async with entry.output_lock:
                    while entry.output_chunks:
                        output.extend(entry.output_chunks.popleft())
                break
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                break
            try:
                await asyncio.wait_for(entry.output_notify.wait(), timeout=remaining_s)
            except asyncio.TimeoutError:
                break
            entry.output_notify.clear()

        text = output.decode("utf-8", errors="replace")
        truncated, original_token_count = truncate_text_by_tokens(text, max_output_tokens)
        return truncated.encode("utf-8", errors="replace"), original_token_count

    async def _finalize_pty_update(
        self,
        *,
        process_id: int,
        entry: _AgentSandboxPtySessionEntry,
        output: bytes,
        original_token_count: int | None,
    ) -> PtyExecUpdate:
        exit_code = entry.exit_code if entry.done else None
        live_process_id: int | None = process_id
        if entry.done:
            async with self._pty_lock:
                removed = self._pty_sessions.pop(process_id, None)
                self._reserved_pty_process_ids.discard(process_id)
            if removed is not None:
                await self._terminate_pty_entry(removed)
            live_process_id = None
        return PtyExecUpdate(
            process_id=live_process_id,
            output=output,
            exit_code=exit_code,
            original_token_count=original_token_count,
        )

    def _prune_pty_sessions_if_needed(self) -> _AgentSandboxPtySessionEntry | None:
        if len(self._pty_sessions) < PTY_PROCESSES_MAX:
            return None
        meta = [(pid, entry.last_used, entry.done) for pid, entry in self._pty_sessions.items()]
        pid = process_id_to_prune_from_meta(meta)
        if pid is None:
            return None
        self._reserved_pty_process_ids.discard(pid)
        return self._pty_sessions.pop(pid, None)

    async def _terminate_pty_entry(self, entry: _AgentSandboxPtySessionEntry) -> None:
        if entry.websocket is None:
            return
        try:
            if entry.reader_task is not None and not entry.reader_task.done():
                entry.reader_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await entry.reader_task
            await entry.websocket.send(AgentSandboxPtyKillRequest().model_dump_json())
        except Exception:
            pass
        try:
            await entry.websocket.close()
        except Exception:
            pass

    async def _resolve_exposed_port(self, port: int) -> ExposedPortEndpoint:
        worker_url = self.state.worker_url
        if not worker_url:
            raise ExposedPortUnavailableError(
                port=port,
                exposed_ports=self.state.exposed_ports,
                reason="backend_unavailable",
                context={"backend": "agent_sandbox", "reason": "missing_worker_url"},
            )
        parsed = urlsplit(worker_url)
        host = parsed.hostname
        if not host:
            raise ExposedPortUnavailableError(
                port=port,
                exposed_ports=self.state.exposed_ports,
                reason="backend_unavailable",
                context={"backend": "agent_sandbox", "worker_url": worker_url},
            )
        return ExposedPortEndpoint(host=host, port=port, tls=parsed.scheme == "https")


class AgentSandboxClient(BaseSandboxClient[AgentSandboxClientOptions]):
    backend_id = "agent_sandbox"

    def __init__(
        self,
        *,
        instrumentation: Instrumentation | None = None,
        dependencies: Dependencies | None = None,
    ) -> None:
        self._instrumentation = instrumentation or Instrumentation()
        self._dependencies = dependencies
        self._lifecycle = AgentSandboxLifecycle()

    async def create(
        self,
        *,
        snapshot: SnapshotSpec | SnapshotBase | None = None,
        manifest: Manifest | None = None,
        options: AgentSandboxClientOptions,
    ) -> SandboxSession:
        if manifest is None:
            manifest = Manifest(root=options.workspace_root)
        session_id = uuid.uuid4()
        record = await self._lifecycle.create(
            namespace=options.namespace,
            template=options.template,
            worker_port=options.worker_port,
            ready_timeout_s=options.ready_timeout_s,
            labels=options.labels,
            annotations=options.annotations,
            claim_name_prefix=options.sandbox_name_prefix,
            shutdown_after_seconds=options.shutdown_after_seconds,
        )
        state = AgentSandboxSessionState(
            session_id=session_id,
            manifest=manifest,
            snapshot=resolve_snapshot(snapshot, str(session_id)),
            sandbox_name=record.sandbox_name,
            claim_name=record.claim_name,
            namespace=options.namespace,
            template=options.template,
            worker_url=options.api_url or record.worker_url,
            worker_port=options.worker_port,
            workspace_root=manifest.root,
            interactive=options.interactive,
            base_env_vars=dict(options.env_vars or {}),
            labels=dict(options.labels or {}),
            annotations=dict(options.annotations or {}),
            create_timeout_s=options.create_timeout_s,
            ready_timeout_s=options.ready_timeout_s,
        )
        inner = AgentSandboxSession.from_state(state)
        return self._wrap_session(inner, instrumentation=self._instrumentation)

    async def delete(self, session: SandboxSession) -> SandboxSession:
        inner = session._inner
        if not isinstance(inner, AgentSandboxSession):
            raise TypeError("AgentSandboxClient.delete expects an AgentSandboxSession")
        try:
            await inner.shutdown()
        finally:
            await self._lifecycle.delete(
                claim_name=inner.state.claim_name,
                namespace=inner.state.namespace,
            )
        return session

    async def resume(self, state: SandboxSessionState) -> SandboxSession:
        if not isinstance(state, AgentSandboxSessionState):
            raise TypeError("AgentSandboxClient.resume expects an AgentSandboxSessionState")
        record = await self._lifecycle.reconnect(
            claim_name=state.claim_name,
            sandbox_name=state.sandbox_name,
            namespace=state.namespace,
            worker_port=state.worker_port,
        )
        reconnected = record is not None
        if not reconnected:
            recreated = await self._lifecycle.create(
                namespace=state.namespace,
                template=state.template,
                worker_port=state.worker_port,
                ready_timeout_s=state.ready_timeout_s,
                labels=state.labels,
                annotations=state.annotations,
                claim_name_prefix=state.claim_name,
            )
            state.claim_name = recreated.claim_name
            state.sandbox_name = recreated.sandbox_name
            state.worker_url = recreated.worker_url
            state.workspace_root_ready = False
        elif record is not None and record.worker_url is not None:
            state.worker_url = record.worker_url

        inner = AgentSandboxSession.from_state(state)
        inner._set_start_state_preserved(reconnected, system=reconnected)
        return self._wrap_session(inner, instrumentation=self._instrumentation)

    def deserialize_session_state(self, payload: dict[str, object]) -> SandboxSessionState:
        return AgentSandboxSessionState.model_validate(payload)

    async def close(self) -> None:
        await self._lifecycle.aclose()

    async def __aenter__(self) -> AgentSandboxClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()


__all__ = [
    "DEFAULT_AGENT_SANDBOX_WORKSPACE_ROOT",
    "AgentSandboxClient",
    "AgentSandboxClientOptions",
    "AgentSandboxSession",
    "AgentSandboxSessionState",
]
