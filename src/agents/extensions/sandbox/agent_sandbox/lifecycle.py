from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4


def _incluster_worker_url(*, sandbox_name: str, namespace: str, port: int) -> str:
    return f"http://{sandbox_name}.{namespace}.svc.cluster.local:{port}"


def _import_async_k8s_helper() -> Any:
    try:
        from k8s_agent_sandbox.async_k8s_helper import AsyncK8sHelper

        return AsyncK8sHelper
    except ImportError as exc:
        raise ImportError(
            "AgentSandboxClient requires the optional `k8s-agent-sandbox[async]` dependency."
        ) from exc


def _import_construct_lifecycle_spec() -> Any:
    try:
        from k8s_agent_sandbox.utils import construct_sandbox_claim_lifecycle_spec

        return construct_sandbox_claim_lifecycle_spec
    except ImportError as exc:
        raise ImportError(
            "AgentSandboxClient requires the optional `k8s-agent-sandbox[async]` dependency."
        ) from exc


@dataclass
class AgentSandboxLifecycleRecord:
    claim_name: str
    sandbox_name: str
    worker_url: str | None


class AgentSandboxLifecycle:
    def __init__(self) -> None:
        AsyncK8sHelper = _import_async_k8s_helper()
        self._helper = AsyncK8sHelper()

    async def create(
        self,
        *,
        namespace: str,
        template: str,
        worker_port: int,
        ready_timeout_s: int,
        labels: dict[str, str] | None = None,
        annotations: dict[str, str] | None = None,
        claim_name_prefix: str | None = None,
        shutdown_after_seconds: int | None = None,
    ) -> AgentSandboxLifecycleRecord:
        claim_name = f"{claim_name_prefix or 'sandbox-claim'}-{uuid4().hex[:8]}"
        lifecycle: dict[str, str] | None = None
        if shutdown_after_seconds is not None:
            construct = _import_construct_lifecycle_spec()
            lifecycle = construct(shutdown_after_seconds)
        await self._helper.create_sandbox_claim(
            claim_name,
            template,
            namespace,
            labels=labels,
            annotations=annotations,
            lifecycle=lifecycle,
        )
        sandbox_name = await self._helper.resolve_sandbox_name(
            claim_name,
            namespace,
            timeout=ready_timeout_s,
        )
        await self._helper.wait_for_sandbox_ready(sandbox_name, namespace, ready_timeout_s)
        worker_url = _incluster_worker_url(
            sandbox_name=sandbox_name,
            namespace=namespace,
            port=worker_port,
        )
        return AgentSandboxLifecycleRecord(
            claim_name=claim_name,
            sandbox_name=sandbox_name,
            worker_url=worker_url,
        )

    async def reconnect(
        self,
        *,
        claim_name: str,
        sandbox_name: str,
        namespace: str,
        worker_port: int,
    ) -> AgentSandboxLifecycleRecord | None:
        sandbox = await self._helper.get_sandbox(sandbox_name, namespace)
        if not sandbox:
            return None
        worker_url = _incluster_worker_url(
            sandbox_name=sandbox_name,
            namespace=namespace,
            port=worker_port,
        )
        return AgentSandboxLifecycleRecord(
            claim_name=claim_name,
            sandbox_name=sandbox_name,
            worker_url=worker_url,
        )

    async def delete(self, *, claim_name: str, namespace: str) -> None:
        await self._helper.delete_sandbox_claim(claim_name, namespace)

    async def aclose(self) -> None:
        await self._helper.close()
