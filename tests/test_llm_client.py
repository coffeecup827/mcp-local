"""Unit tests for the async llama-server client using httpx.MockTransport."""

import json
from typing import Any

import httpx
import pytest

from mcp_local.config import Settings
from mcp_local.llm_client import ChatMessage, LlamaClient, LLMClientError


async def test_complete_sends_expected_payload_and_parses_response() -> None:
  captured: dict[str, Any] = {}

  def handler(request: httpx.Request) -> httpx.Response:
    assert request.method == "POST"
    assert request.url.path == "/v1/chat/completions"
    captured.update(json.loads(request.content))
    return httpx.Response(
      200,
      json={
        "choices": [
          {
            "message": {"role": "assistant", "content": "  return a + b\n"},
            "finish_reason": "stop",
          }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 15},
      },
    )

  settings = Settings(llm_model="Qwen3.5-4B", llm_enable_thinking=False)
  transport = httpx.MockTransport(handler)
  async with httpx.AsyncClient(base_url=settings.llm_base_url, transport=transport) as http:
    client = LlamaClient(http, settings)
    result = await client.complete(
      [
        ChatMessage(role="system", content="You emit patches."),
        ChatMessage(role="user", content="Fix add()."),
      ],
      temperature=0.0,
      max_tokens=512,
    )

  assert captured["model"] == "Qwen3.5-4B"
  assert captured["temperature"] == 0.0
  assert captured["max_tokens"] == 512
  assert captured["stream"] is False
  assert captured["chat_template_kwargs"] == {"enable_thinking": False}
  assert captured["messages"] == [
    {"role": "system", "content": "You emit patches."},
    {"role": "user", "content": "Fix add()."},
  ]
  assert result.content == "  return a + b\n"
  assert result.finish_reason == "stop"
  assert result.prompt_tokens == 120
  assert result.completion_tokens == 15


async def test_complete_uses_env_settings_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("MCP_LOCAL_LLM_MODEL", "Qwen3.5-4B")
  monkeypatch.setenv("MCP_LOCAL_LLM_TEMPERATURE", "0.15")
  monkeypatch.setenv("MCP_LOCAL_LLM_MAX_TOKENS", "2048")
  monkeypatch.setenv("MCP_LOCAL_LLM_ENABLE_THINKING", "true")

  captured: dict[str, Any] = {}

  def handler(request: httpx.Request) -> httpx.Response:
    captured.update(json.loads(request.content))
    return httpx.Response(
      200,
      json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
    )

  settings = Settings()
  async with httpx.AsyncClient(
    base_url=settings.llm_base_url,
    transport=httpx.MockTransport(handler),
  ) as http:
    client = LlamaClient(http, settings)
    await client.complete([ChatMessage(role="user", content="ping")])

  assert captured["model"] == "Qwen3.5-4B"
  assert captured["temperature"] == 0.15
  assert captured["max_tokens"] == 2048
  assert captured["chat_template_kwargs"] == {"enable_thinking": True}


async def test_complete_rejects_empty_messages() -> None:
  settings = Settings(llm_model="Qwen3.5-4B")
  transport = httpx.MockTransport(lambda _req: httpx.Response(200))
  async with httpx.AsyncClient(base_url=settings.llm_base_url, transport=transport) as http:
    client = LlamaClient(http, settings)
    with pytest.raises(LLMClientError, match="empty message list"):
      await client.complete([])


async def test_complete_maps_connect_timeout_and_http_errors() -> None:
  def raise_connect(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("Connection refused", request=request)

  def raise_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("Timed out", request=request)

  def return_503(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(503, text="Loading model")

  settings = Settings(llm_model="Qwen3.5-4B")
  for handler, expected in (
    (raise_connect, "Cannot connect to llama-server"),
    (raise_timeout, "timed out"),
    (return_503, "HTTP 503: Loading model"),
  ):
    async with httpx.AsyncClient(
      base_url=settings.llm_base_url,
      transport=httpx.MockTransport(handler),
    ) as http:
      client = LlamaClient(http, settings)
      with pytest.raises(LLMClientError, match=expected):
        await client.complete([ChatMessage(role="user", content="hi")])


@pytest.mark.parametrize(
  ("body", "expected"),
  [
    ({"choices": []}, "no completion choices"),
    ({"choices": [{"message": {"content": "   "}}]}, "empty completion content"),
    ({"choices": [{"message": {"content": None}}]}, "empty completion content"),
  ],
)
async def test_complete_rejects_empty_model_output(body: dict[str, Any], expected: str) -> None:
  settings = Settings(llm_model="Qwen3.5-4B")
  transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=body))
  async with httpx.AsyncClient(base_url=settings.llm_base_url, transport=transport) as http:
    client = LlamaClient(http, settings)
    with pytest.raises(LLMClientError, match=expected):
      await client.complete([ChatMessage(role="user", content="hi")])