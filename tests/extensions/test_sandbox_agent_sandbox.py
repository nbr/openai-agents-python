from __future__ import annotations

import asyncio
import io
import json
import tarfile
import types
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx
import pytest

from agents.sandbox import Manifest
from agents.sandbox.snapshot import NoopSnapshot


def _load_agent_sandbox_module() -> Any:
    import agents.extensions.sandbox.agent_sandbox.sandbox as module

    return module


def _tar_bytes() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        payload = b"hello"
        info = tarfile.TarInfo("hello.txt")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


class _FakeResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        json_data: object | None = None,
        content: bytes = b"",
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.content = content

    @property
    def is_success(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> object:
        return self._json_data

    def raise_for_status(self) -> None:
        if not self.is_success:
            raise httpx.HTTPStatusError(
                "boom",
                request=httpx.Request("GET", "http://sandbox"),
                response=httpx.Response(self.status_code),
            )


class _FakeTransport:
    def __init__(self) -> None:
        self.closed = False
        self.downloads: dict[str, bytes] = {"/app/hello.txt": b"hello world"}
        self.writes: list[dict[str, object]] = []
        self.mkdirs: list[dict[str, object]] = []
        self.exec_payloads: list[dict[str, object]] = []
        self.workspace_bytes = _tar_bytes()

    async def get(self, path: str, **kwargs: object) -> _FakeResponse:
        if path == "/healthz":
            return _FakeResponse(json_data={"status": "ok"})
        if path.startswith("/download/"):
            key = unquote(path.removeprefix("/download/"))
            if not key.startswith("/"):
                key = f"/{key}"
            if key not in self.downloads:
                return _FakeResponse(status_code=404)
            return _FakeResponse(content=self.downloads[key])
        if path == "/workspace/pack":
            return _FakeResponse(content=self.workspace_bytes)
        raise AssertionError(f"unexpected GET path: {path}")

    async def post(self, path: str, **kwargs: object) -> _FakeResponse:
        if path == "/workspace/unpack":
            content = kwargs["content"]
            assert isinstance(content, bytes)
            self.workspace_bytes = content
            return _FakeResponse()
        raise AssertionError(f"unexpected POST path: {path}")

    async def post_json(self, path: str, payload: Any, **kwargs: object) -> _FakeResponse:
        body = json.loads(payload.model_dump_json())
        if path == "/execute":
            self.exec_payloads.append(body)
            return _FakeResponse(json_data={"stdout": "ok\n", "stderr": "", "exit_code": 0})
        if path == "/fs/write":
            self.writes.append(body)
            return _FakeResponse(json_data={"message": "ok"})
        if path == "/fs/mkdir":
            self.mkdirs.append(body)
            return _FakeResponse(json_data={"message": "ok"})
        raise AssertionError(f"unexpected JSON POST path: {path}")

    async def aclose(self) -> None:
        self.closed = True


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self._recv_values = [json.dumps({"event": "started"})]
        self._iter_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.closed = False

    async def send(self, message: str) -> None:
        self.sent.append(message)

    async def recv(self) -> str:
        return self._recv_values.pop(0)

    def feed(self, payload: dict[str, object]) -> None:
        self._iter_queue.put_nowait(json.dumps(payload))

    def finish(self) -> None:
        self._iter_queue.put_nowait(None)

    def __aiter__(self) -> _FakeWebSocket:
        return self

    async def __anext__(self) -> str:
        item = await self._iter_queue.get()
        if item is None:
            raise StopAsyncIteration
        return item

    async def close(self) -> None:
        self.closed = True
        self.finish()


class _FakeLifecycle:
    def __init__(self) -> None:
        self.created: list[dict[str, object]] = []
        self.deleted: list[dict[str, object]] = []
        self.reconnect_result: object | None = None

    async def create(self, **kwargs: object) -> object:
        self.created.append(kwargs)
        idx = len(self.created)
        return types.SimpleNamespace(
            claim_name=f"claim-{idx}",
            sandbox_name=f"sandbox-{idx}",
            worker_url=f"http://sandbox-{idx}.default.svc.cluster.local:8888",
        )

    async def reconnect(self, **kwargs: object) -> object | None:
        return self.reconnect_result

    async def delete(self, **kwargs: object) -> None:
        self.deleted.append(kwargs)

    async def aclose(self) -> None:
        return None


def _state(module: Any, *, interactive: bool = True) -> Any:
    return module.AgentSandboxSessionState(
        session_id="00000000-0000-0000-0000-000000000301",
        manifest=Manifest(root="/app"),
        snapshot=NoopSnapshot(id="snapshot"),
        sandbox_name="sandbox-1",
        claim_name="claim-1",
        namespace="default",
        template="python-sandbox-template",
        worker_url="http://sandbox.default.svc.cluster.local:8888",
        interactive=interactive,
    )


def test_agent_sandbox_exports_registered() -> None:
    module = _load_agent_sandbox_module()
    restored = module.AgentSandboxClientOptions.parse(
        {
            "type": "agent_sandbox",
            "namespace": "default",
            "template": "python-sandbox-template",
        }
    )
    assert isinstance(restored, module.AgentSandboxClientOptions)


@pytest.mark.asyncio
async def test_agent_sandbox_session_exec_read_write_and_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_agent_sandbox_module()
    transport = _FakeTransport()
    session = module.AgentSandboxSession.from_state(_state(module), http_transport=transport)
    tar_data = _tar_bytes()
    transport.workspace_bytes = tar_data

    result = await session.exec("echo", "hi", shell=False)
    assert result.stdout == b"ok\n"
    assert transport.exec_payloads[0]["command"] == ["echo", "hi"]

    read_back = await session.read(Path("hello.txt"))
    assert read_back.read() == b"hello world"

    await session.write(Path("nested/file.txt"), io.BytesIO(b"payload"))
    assert transport.writes[0]["path"] == "/app/nested/file.txt"

    await session.mkdir(Path("nested/dir"), parents=True)
    assert transport.mkdirs[0]["parents"] is True

    archive = await session.persist_workspace()
    assert archive.read() == transport.workspace_bytes

    await session.hydrate_workspace(io.BytesIO(tar_data))
    assert transport.workspace_bytes == tar_data

    assert await session.running() is True
    await session.shutdown()
    assert transport.closed is True


@pytest.mark.asyncio
async def test_agent_sandbox_read_preserves_absolute_paths() -> None:
    module = _load_agent_sandbox_module()
    transport = _FakeTransport()
    transport.downloads["/app/absolute.txt"] = b"absolute"
    session = module.AgentSandboxSession.from_state(_state(module), http_transport=transport)

    read_back = await session.read(Path("/app/absolute.txt"))

    assert read_back.read() == b"absolute"


@pytest.mark.asyncio
async def test_agent_sandbox_validate_remote_path_access_uses_manifest_root() -> None:
    module = _load_agent_sandbox_module()
    session = module.AgentSandboxSession.from_state(_state(module), http_transport=_FakeTransport())

    normalized = await session._validate_path_access("nested/file.txt")  # noqa: SLF001

    assert normalized == Path("/app/nested/file.txt")


@pytest.mark.asyncio
async def test_agent_sandbox_pty_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_agent_sandbox_module()
    transport = _FakeTransport()
    websocket = _FakeWebSocket()
    session = module.AgentSandboxSession.from_state(_state(module), http_transport=transport)

    async def _fake_ws_connect(*args: object, **kwargs: object) -> _FakeWebSocket:
        return websocket

    monkeypatch.setattr(module, "ws_connect", _fake_ws_connect)

    started = await session.pty_exec_start("python", "-i", shell=False, yield_time_s=0.01)
    assert started.process_id is not None

    websocket.feed({"event": "output", "data_base64": "aGVsbG8K"})
    websocket.feed({"event": "exit", "exit_code": 0})
    websocket.finish()

    update = await session.pty_write_stdin(
        session_id=started.process_id,
        chars="print('x')\n",
        yield_time_s=0.01,
    )
    assert update.output == b"hello\n"
    assert update.exit_code == 0
    assert update.process_id is None
    assert any("cHJpbnQoJ3gnKQo=" in message for message in websocket.sent)


@pytest.mark.asyncio
async def test_agent_sandbox_pty_terminate_all_closes_websockets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_agent_sandbox_module()
    session = module.AgentSandboxSession.from_state(_state(module), http_transport=_FakeTransport())
    websocket = _FakeWebSocket()

    async def _fake_ws_connect(*args: object, **kwargs: object) -> _FakeWebSocket:
        return websocket

    monkeypatch.setattr(module, "ws_connect", _fake_ws_connect)

    started = await session.pty_exec_start("python", "-i", shell=False, yield_time_s=0.01)
    assert started.process_id is not None

    await session.pty_terminate_all()

    assert websocket.closed is True
    assert any('"op":"kill"' in message for message in websocket.sent)
    assert session._pty_sessions == {}  # noqa: SLF001


@pytest.mark.asyncio
async def test_agent_sandbox_client_create_resume_and_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_agent_sandbox_module()
    lifecycle = _FakeLifecycle()
    monkeypatch.setattr(module, "AgentSandboxLifecycle", lambda: lifecycle)

    client = module.AgentSandboxClient()
    created = await client.create(
        manifest=Manifest(root="/app"),
        options=module.AgentSandboxClientOptions(
            namespace="default",
            template="python-sandbox-template",
        ),
    )
    assert isinstance(created.state, module.AgentSandboxSessionState)

    lifecycle.reconnect_result = types.SimpleNamespace(
        claim_name="claim-1",
        sandbox_name="sandbox-1",
        worker_url="http://sandbox.default.svc.cluster.local:8888",
    )
    resumed = await client.resume(created.state)
    assert resumed.state.worker_url == "http://sandbox.default.svc.cluster.local:8888"

    await client.delete(created)
    assert lifecycle.deleted == [{"claim_name": "claim-1", "namespace": "default"}]


@pytest.mark.asyncio
async def test_agent_sandbox_client_forwards_shutdown_after_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AgentSandboxClientOptions.shutdown_after_seconds must reach
    AgentSandboxLifecycle.create. The k8s helper translates that into a
    SandboxClaim lifecycle.shutdownAt; without this plumbing, autonomous
    flows would have no TTL safety-net."""
    module = _load_agent_sandbox_module()
    lifecycle = _FakeLifecycle()
    monkeypatch.setattr(module, "AgentSandboxLifecycle", lambda: lifecycle)

    client = module.AgentSandboxClient()
    await client.create(
        manifest=Manifest(root="/app"),
        options=module.AgentSandboxClientOptions(
            namespace="default",
            template="python-sandbox-template",
            shutdown_after_seconds=8 * 60 * 60,  # 8h
        ),
    )

    assert lifecycle.created, "expected at least one create call"
    assert lifecycle.created[-1].get("shutdown_after_seconds") == 8 * 60 * 60


@pytest.mark.asyncio
async def test_agent_sandbox_client_default_shutdown_after_seconds_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default behavior must NOT pass a TTL — bare options should not
    create claims that auto-shutdown."""
    module = _load_agent_sandbox_module()
    lifecycle = _FakeLifecycle()
    monkeypatch.setattr(module, "AgentSandboxLifecycle", lambda: lifecycle)

    client = module.AgentSandboxClient()
    await client.create(
        manifest=Manifest(root="/app"),
        options=module.AgentSandboxClientOptions(
            namespace="default",
            template="python-sandbox-template",
        ),
    )

    assert lifecycle.created, "expected at least one create call"
    assert lifecycle.created[-1].get("shutdown_after_seconds") is None


@pytest.mark.asyncio
async def test_agent_sandbox_resume_recreates_and_marks_workspace_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_agent_sandbox_module()
    lifecycle = _FakeLifecycle()
    monkeypatch.setattr(module, "AgentSandboxLifecycle", lambda: lifecycle)

    client = module.AgentSandboxClient()
    created = await client.create(
        manifest=Manifest(root="/app"),
        options=module.AgentSandboxClientOptions(
            namespace="default",
            template="python-sandbox-template",
        ),
    )
    created.state.workspace_root_ready = True
    lifecycle.reconnect_result = None

    resumed = await client.resume(created.state)

    assert resumed.state.claim_name == "claim-2"
    assert resumed.state.sandbox_name == "sandbox-2"
    assert resumed.state.worker_url == "http://sandbox-2.default.svc.cluster.local:8888"
    assert resumed.state.workspace_root_ready is False
