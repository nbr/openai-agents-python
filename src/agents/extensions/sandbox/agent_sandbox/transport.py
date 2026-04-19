from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx


def http_url_to_ws(base_url: str, path: str) -> str:
    split = urlsplit(base_url)
    scheme = "wss" if split.scheme == "https" else "ws"
    clean_path = f"{split.path.rstrip('/')}/{path.lstrip('/')}"
    return urlunsplit((scheme, split.netloc, clean_path, "", ""))


@dataclass
class AgentSandboxHttpTransport:
    base_url: str
    timeout_s: float = 60.0
    _client: httpx.AsyncClient | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url.rstrip("/") + "/",
                timeout=httpx.Timeout(self.timeout_s),
            )
        return self._client

    async def get(self, path: str, **kwargs: Any) -> httpx.Response:
        return await self.client.get(path.lstrip("/"), **kwargs)

    async def post(self, path: str, **kwargs: Any) -> httpx.Response:
        return await self.client.post(path.lstrip("/"), **kwargs)

    async def post_json(self, path: str, payload: Any, **kwargs: Any) -> httpx.Response:
        return await self.post(path, json=json.loads(payload.model_dump_json()), **kwargs)

    async def aclose(self) -> None:
        if self._client is None:
            return
        await self._client.aclose()
        self._client = None
