#!/usr/bin/env python3
"""Smoke checks for the agent_sandbox backend."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import socket
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from agents.extensions.sandbox import (
    AgentSandboxClient,
    AgentSandboxClientOptions,
    AgentSandboxSession,
    AgentSandboxSessionState,
)
from agents.sandbox import Manifest
from agents.sandbox.snapshot import NoopSnapshot

DEFAULT_WORKSPACE_ROOT = "/app"


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


async def _exercise_session(session: AgentSandboxSession, *, marker: str) -> None:
    result = await session.exec("python", "-c", f"print({marker!r})", shell=False)
    _assert(result.stdout.decode("utf-8") == f"{marker}\n", "Unexpected exec stdout.")
    _assert(result.exit_code == 0, "Exec returned a non-zero exit code.")

    await session.mkdir(Path("smoke/nested"), parents=True)
    await session.write(Path("smoke/nested/check.txt"), io.BytesIO(b"agent sandbox smoke\n"))
    read_back = await session.read(Path("smoke/nested/check.txt"))
    _assert(read_back.read() == b"agent sandbox smoke\n", "File read did not match the write.")

    await session.write(Path("smoke/archive.txt"), io.BytesIO(b"workspace before hydrate\n"))
    archive = await session.persist_workspace()
    archive_bytes = archive.read()
    await session.write(Path("smoke/archive.txt"), io.BytesIO(b"workspace after hydrate\n"))
    await session.hydrate_workspace(io.BytesIO(archive_bytes))
    restored = await session.read(Path("smoke/archive.txt"))
    _assert(
        restored.read() == b"workspace before hydrate\n",
        "Workspace hydrate did not restore archived contents.",
    )

    _assert(session.supports_pty(), "Session should report PTY support.")
    started = await session.pty_exec_start("sh", shell=False, yield_time_s=0.25)
    _assert(started.process_id is not None, "PTY process exited before stdin could be written.")

    update = await session.pty_write_stdin(
        session_id=started.process_id,
        chars=(
            f"export AGENT_SANDBOX_PTY_CHECK={_shell_quote(marker)}\n"
            'printf "%s\\n" "$AGENT_SANDBOX_PTY_CHECK"\n'
            "exit\n"
        ),
        yield_time_s=0.5,
    )
    output_text = update.output.decode("utf-8", errors="replace")
    _assert(update.exit_code == 0, f"PTY exited with a non-zero code: {update.exit_code}")
    _assert(marker in output_text, "PTY output did not preserve shell state across writes.")


class PortForward:
    """Manage a temporary kubectl port-forward process."""

    def __init__(
        self,
        *,
        namespace: str,
        resource: str,
        local_port: int,
        remote_port: int,
    ) -> None:
        self.namespace = namespace
        self.resource = resource
        self.local_port = local_port
        self.remote_port = remote_port
        self.process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        self.process = subprocess.Popen(
            [
                "kubectl",
                "port-forward",
                "-n",
                self.namespace,
                self.resource,
                f"{self.local_port}:{self.remote_port}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                stdout = self.process.stdout.read().decode("utf-8", errors="replace")
                stderr = self.process.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"kubectl port-forward exited early for {self.resource}.\n"
                    f"stdout:\n{stdout}\n"
                    f"stderr:\n{stderr}"
                )
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.25)
                if sock.connect_ex(("127.0.0.1", self.local_port)) == 0:
                    return
            time.sleep(0.25)
        raise TimeoutError(f"Timed out waiting for kubectl port-forward on {self.resource}.")

    def stop(self) -> None:
        if self.process is None:
            return
        self.process.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(timeout=5)
        if self.process.poll() is None:
            self.process.kill()


def _pod_resource_for_sandbox(sandbox_name: str) -> str:
    return f"pod/{sandbox_name}"


async def _run_direct_worker(worker_url: str) -> None:
    state = AgentSandboxSessionState(
        session_id=str(uuid4()),
        manifest=Manifest(root=DEFAULT_WORKSPACE_ROOT),
        snapshot=NoopSnapshot(id="direct-worker-smoke"),
        sandbox_name="direct-worker",
        claim_name="direct-worker",
        namespace="local",
        template="direct-worker",
        worker_url=worker_url,
        interactive=True,
    )
    session = AgentSandboxSession.from_state(state)
    try:
        await _exercise_session(session, marker="agent sandbox direct smoke")
    finally:
        await session.shutdown()


async def _run_cluster(
    *,
    namespace: str,
    template: str,
    worker_port: int,
    local_port: int,
    port_forward: bool,
) -> None:
    forwarder: PortForward | None = None
    local_url = f"http://127.0.0.1:{local_port}"

    async with AgentSandboxClient() as client:
        created = await client.create(
            manifest=Manifest(root=DEFAULT_WORKSPACE_ROOT),
            options=AgentSandboxClientOptions(
                namespace=namespace,
                template=template,
                worker_port=worker_port,
            ),
        )
        delete_target = created
        try:
            if port_forward:
                forwarder = PortForward(
                    namespace=namespace,
                    resource=_pod_resource_for_sandbox(created.state.sandbox_name),
                    local_port=local_port,
                    remote_port=worker_port,
                )
                forwarder.start()
                created.state.worker_url = local_url

            await _exercise_session(created, marker="agent sandbox cluster smoke")

            resume_state = AgentSandboxSessionState.model_validate(created.state.model_dump())
            resumed = await client.resume(resume_state)
            delete_target = resumed
            if port_forward:
                resumed.state.worker_url = local_url

            resumed_file = await resumed.read(Path("smoke/nested/check.txt"))
            _assert(
                resumed_file.read() == b"agent sandbox smoke\n",
                "Resume did not preserve workspace contents.",
            )
            resumed_exec = await resumed.exec("python", "-c", "print('resume ok')", shell=False)
            _assert(
                resumed_exec.stdout.decode("utf-8") == "resume ok\n",
                "Resume exec check failed.",
            )
        finally:
            if forwarder is not None:
                forwarder.stop()
            await client.delete(delete_target)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-check the agent_sandbox backend.")
    parser.add_argument("--worker-url", default=None, help="Direct worker URL for localhost smoke.")
    parser.add_argument(
        "--namespace", default="default", help="Namespace for cluster-backed smoke."
    )
    parser.add_argument(
        "--template",
        default="python-runtime-sandbox-template",
        help="SandboxTemplate name for cluster-backed smoke.",
    )
    parser.add_argument("--worker-port", type=int, default=8888, help="Remote worker port.")
    parser.add_argument(
        "--local-port",
        type=int,
        default=18888,
        help="Local port for kubectl port-forward in cluster-backed smoke.",
    )
    parser.add_argument(
        "--port-forward",
        action="store_true",
        default=False,
        help="Use kubectl port-forward so the host can reach a cluster-local worker service.",
    )
    args = parser.parse_args()

    if args.worker_url:
        print(f"Running direct agent_sandbox smoke against {args.worker_url}")
        await _run_direct_worker(args.worker_url)
        print("Direct agent_sandbox smoke passed.")
        return

    print(
        "Running cluster-backed agent_sandbox smoke "
        f"(namespace={args.namespace}, template={args.template}, port_forward={args.port_forward})"
    )
    await _run_cluster(
        namespace=args.namespace,
        template=args.template,
        worker_port=args.worker_port,
        local_port=args.local_port,
        port_forward=args.port_forward,
    )
    print("Cluster-backed agent_sandbox smoke passed.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:  # pragma: no cover - smoke script exits on first failure
        print(f"agent_sandbox smoke failed: {exc}", file=sys.stderr)
        raise
