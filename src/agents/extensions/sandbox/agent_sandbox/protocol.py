from __future__ import annotations

import base64
from typing import Literal

from pydantic import BaseModel, ConfigDict


class AgentSandboxExecRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: list[str]
    cwd: str
    env: dict[str, str] | None = None
    shell: bool = False


class AgentSandboxExecResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stdout: str
    stderr: str
    exit_code: int


class AgentSandboxWriteFileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    content_base64: str

    @classmethod
    def from_bytes(cls, *, path: str, content: bytes) -> AgentSandboxWriteFileRequest:
        return cls(path=path, content_base64=base64.b64encode(content).decode("ascii"))


class AgentSandboxMkdirRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    parents: bool = False


class AgentSandboxPtyStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["start"] = "start"
    command: list[str]
    cwd: str
    env: dict[str, str] | None = None


class AgentSandboxPtyWriteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["write"] = "write"
    data_base64: str

    @classmethod
    def from_text(cls, chars: str) -> AgentSandboxPtyWriteRequest:
        return cls(data_base64=base64.b64encode(chars.encode("utf-8")).decode("ascii"))


class AgentSandboxPtyKillRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["kill"] = "kill"


class AgentSandboxPtyStartedEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: Literal["started"]


class AgentSandboxPtyOutputEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: Literal["output"]
    data_base64: str

    def decoded_bytes(self) -> bytes:
        return base64.b64decode(self.data_base64.encode("ascii"))


class AgentSandboxPtyExitEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: Literal["exit"]
    exit_code: int


class AgentSandboxPtyErrorEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: Literal["error"]
    message: str
