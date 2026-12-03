"""Pydantic request/response schemas for the OpenAI-compatible and /api surfaces."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator


# --------------------------------------------------------------------------
# OpenAI-compatible chat completions
# --------------------------------------------------------------------------

class TextContentPart(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: Optional[Union[str, List[TextContentPart], None]] = None
    name: Optional[str] = None

    def text(self) -> str:
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        return "\n".join(part.text for part in self.content if part.type == "text")


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    user: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "ChatCompletionRequest":
        if not self.messages:
            raise ValueError("messages must contain at least one message")
        return self

    @property
    def effective_max_tokens(self) -> Optional[int]:
        return self.max_completion_tokens or self.max_tokens

    @property
    def effective_stop(self) -> Optional[List[str]]:
        if self.stop is None:
            return None
        return [self.stop] if isinstance(self.stop, str) else list(self.stop)


class CompletionRequest(BaseModel):
    model: Optional[str] = None
    prompt: Union[str, List[str]]
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    user: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "CompletionRequest":
        if isinstance(self.prompt, list):
            if not self.prompt:
                raise ValueError("prompt must not be empty")
        return self

    @property
    def effective_max_tokens(self) -> Optional[int]:
        return self.max_completion_tokens or self.max_tokens

    @property
    def effective_stop(self) -> Optional[List[str]]:
        if self.stop is None:
            return None
        return [self.stop] if isinstance(self.stop, str) else list(self.stop)


# --------------------------------------------------------------------------
# Management API
# --------------------------------------------------------------------------

class ApiKeyCreate(BaseModel):
    name: str = Field(default="default", max_length=100)


class ApiKeyPatch(BaseModel):
    enabled: bool


class ModelAddHfRepo(BaseModel):
    source: Literal["hf_repo"]
    repo: str = Field(min_length=1)
    file: Optional[str] = None          # empty -> auto-pick recommended quant
    download: bool = True


class ModelAddHfUrl(BaseModel):
    source: Literal["hf_url"]
    url: str = Field(min_length=1)
    download: bool = True


class ModelAddDirectUrl(BaseModel):
    source: Literal["direct_url"]
    url: str = Field(min_length=1)
    display_name: Optional[str] = None
    download: bool = True


class ModelAddLocal(BaseModel):
    source: Literal["local"]
    path: str = Field(min_length=1)
    display_name: Optional[str] = None


ModelAdd = Union[ModelAddHfRepo, ModelAddHfUrl, ModelAddDirectUrl, ModelAddLocal]


class RuntimeSettingsPatch(BaseModel):
    n_ctx: Optional[int] = Field(default=None, ge=256, le=262144)
    n_threads: Optional[int] = Field(default=None, ge=0, le=256)
    n_gpu_layers: Optional[int] = Field(default=None, ge=0, le=999)
    auto_swap_on_request: Optional[bool] = None


def new_completion_id(prefix: str) -> str:
    import uuid

    return f"{prefix}-{int(time.time())}-{uuid.uuid4().hex[:12]}"
