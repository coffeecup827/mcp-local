"""Async OpenAI-compatible client for local llama-server chat completions."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from mcp_local.config import Settings

Role = Literal["system", "user", "assistant"]


class LLMClientError(Exception):
  """Raised when llama-server fails, times out, or returns an invalid completion."""


@dataclass(frozen=True, slots=True)
class ChatMessage:
  """One chat turn sent to /v1/chat/completions."""

  role: Role
  content: str


@dataclass(frozen=True, slots=True)
class CompletionResult:
  """Parsed assistant reply and token accounting from llama-server."""

  content: str
  finish_reason: str | None
  prompt_tokens: int
  completion_tokens: int


class _ChoiceMessage(BaseModel):
  content: str | None = None


class _Choice(BaseModel):
  message: _ChoiceMessage
  finish_reason: str | None = None


class _Usage(BaseModel):
  prompt_tokens: int = 0
  completion_tokens: int = 0


class _ChatCompletionResponse(BaseModel):
  choices: list[_Choice] = []
  usage: _Usage = Field(default_factory=_Usage)


class LlamaClient:
  """Thin async wrapper around llama-server's /v1/chat/completions endpoint."""

  def __init__(self, http: httpx.AsyncClient, settings: Settings) -> None:
    self._http = http
    self._settings = settings

  async def complete(
    self,
    messages: Sequence[ChatMessage],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
  ) -> CompletionResult:
    """Send chat messages to llama-server and return the parsed completion."""
    if not messages:
      raise LLMClientError("Cannot send an empty message list to llama-server.")

    resolved_temp = self._settings.llm_temperature if temperature is None else temperature
    resolved_max_tokens = self._settings.llm_max_tokens if max_tokens is None else max_tokens

    payload: dict[str, object] = {
      "model": self._settings.llm_model,
      "messages": [{"role": m.role, "content": m.content} for m in messages],
      "temperature": resolved_temp,
      "max_tokens": resolved_max_tokens,
      "stream": False,
      "top_p": self._settings.llm_top_p,
      "presence_penalty": self._settings.llm_presence_penalty,
      "chat_template_kwargs": {"enable_thinking": self._settings.llm_enable_thinking},
    }

    try:
      resp = await self._http.post("/v1/chat/completions", json=payload)
      resp.raise_for_status()
      parsed = _ChatCompletionResponse.model_validate(resp.json())
    except httpx.ConnectError as exc:
      raise LLMClientError(
        "Cannot connect to llama-server. Start it with `systemctl --user start llama-qwen`."
      ) from exc
    except httpx.TimeoutException as exc:
      raise LLMClientError(
        "llama-server timed out waiting for completion. Try a smaller file or shorter edit."
      ) from exc
    except httpx.HTTPStatusError as exc:
      detail = exc.response.text[:200].strip()
      raise LLMClientError(
        f"llama-server returned HTTP {exc.response.status_code}: {detail}"
      ) from exc
    except (httpx.HTTPError, ValueError) as exc:
      raise LLMClientError(f"Invalid response from llama-server: {exc}") from exc

    if not parsed.choices:
      raise LLMClientError("llama-server returned no completion choices.")

    first = parsed.choices[0]
    content = first.message.content
    if content is None or not content.strip():
      raise LLMClientError("llama-server returned empty completion content.")

    return CompletionResult(
      content=content,
      finish_reason=first.finish_reason,
      prompt_tokens=parsed.usage.prompt_tokens,
      completion_tokens=parsed.usage.completion_tokens,
    )