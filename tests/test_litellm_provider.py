"""Tests for the LiteLLM provider, run through the real LiteLLM SDK locally."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import AsyncMock, patch

import pytest

pytest.importorskip("litellm")

from noodles.llm import LLMResponse, calculate_cost, get_provider  # noqa: E402
from noodles.llm.litellm import LiteLLMProvider  # noqa: E402
from noodles.llm.provider import LLMProviderError, RetryingProvider  # noqa: E402


class ChatAPI(BaseHTTPRequestHandler):
    """Records each request and answers with the next queued (status, body)."""

    requests: list = []
    replies: list = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).requests.append((self.path, self.headers, json.loads(body)))
        status, reply = type(self).replies.pop(0)
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def _completion(text, prompt_tokens=100, completion_tokens=50):
    return 200, {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _error(status, kind):
    return status, {"error": {"message": kind, "type": kind, "code": None}}


@pytest.fixture(scope="module")
def api_base():
    server = ThreadingHTTPServer(("127.0.0.1", 0), ChatAPI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def _api(monkeypatch, api_base):
    ChatAPI.requests.clear()
    ChatAPI.replies.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_BASE_URL", api_base)


class TestLiteLLMProviderFactory:
    """get_provider() wiring for LLM_PROVIDER=litellm."""

    def test_litellm_provider_creation(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "LiteLLM")
        monkeypatch.setenv("LLM_MODEL", "anthropic/claude-haiku-4-5")
        provider = get_provider()
        assert isinstance(provider, RetryingProvider)
        assert isinstance(provider._provider, LiteLLMProvider)
        assert provider.model == "anthropic/claude-haiku-4-5"

    def test_model_is_required(self, monkeypatch):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        with pytest.raises(ValueError):
            get_provider(provider="litellm")


class TestLiteLLMProviderComplete:
    """LiteLLMProvider.complete against a local OpenAI-compatible API."""

    @pytest.mark.asyncio
    async def test_complete_returns_response_with_litellm_cost(self):
        ChatAPI.replies.append(_completion("Test response from LiteLLM"))
        provider = LiteLLMProvider(model="openai/gpt-4o-mini")

        response = await provider.complete(
            system_prompt="You are a helpful assistant.",
            user_prompt="Hello!",
            max_tokens=256,
        )

        assert isinstance(response, LLMResponse)
        assert response.text == "Test response from LiteLLM"
        assert (response.input_tokens, response.output_tokens) == (100, 50)
        assert response.model == "openai/gpt-4o-mini"
        # gpt-4o-mini in LiteLLM's cost map: $0.15/M input, $0.60/M output
        assert response.cost_usd == pytest.approx((100 * 0.15 + 50 * 0.60) / 1_000_000)
        [(path, headers, sent)] = ChatAPI.requests
        assert path == "/v1/chat/completions"
        assert headers["Authorization"] == "Bearer sk-test"
        assert sent["model"] == "gpt-4o-mini"
        assert sent["max_tokens"] == 256
        assert sent["messages"] == [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
        ]

    @pytest.mark.asyncio
    async def test_unpriced_model_falls_back_to_pricing_table(self):
        ChatAPI.replies.append(_completion("ok", 1_000, 2_000))
        provider = LiteLLMProvider(model="openai/team-alias")

        response = await provider.complete("System", "User")

        assert response.cost_usd == pytest.approx(
            calculate_cost("openai/team-alias", 1_000, 2_000)
        )

    @pytest.mark.asyncio
    async def test_explicit_base_url_overrides_env(self, api_base, monkeypatch):
        monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/unused")
        ChatAPI.replies.append(_completion("ok"))
        provider = LiteLLMProvider(model="openai/gpt-4o-mini", base_url=api_base)

        response = await provider.complete("System", "User")

        assert response.text == "ok"
        assert len(ChatAPI.requests) == 1

    @pytest.mark.asyncio
    async def test_bad_key_is_not_retried(self):
        ChatAPI.replies.append(_error(401, "invalid_api_key"))
        provider = RetryingProvider(LiteLLMProvider(model="openai/gpt-4o-mini"))

        with pytest.raises(LLMProviderError) as info:
            await provider.complete("System", "User")

        assert info.value.retryable is False
        assert info.value.provider == "LiteLLM"
        assert len(ChatAPI.requests) == 1

    @pytest.mark.asyncio
    async def test_bad_request_is_not_retried(self):
        ChatAPI.replies.append(_error(400, "invalid_request_error"))
        provider = LiteLLMProvider(model="openai/gpt-4o-mini")

        with pytest.raises(LLMProviderError) as info:
            await provider.complete("System", "User")

        assert info.value.retryable is False

    @pytest.mark.asyncio
    async def test_rate_limit_is_retried_then_succeeds(self):
        ChatAPI.replies.extend(
            [_error(429, "rate_limit_exceeded")] * 3 + [_completion("after retry")]
        )
        provider = RetryingProvider(LiteLLMProvider(model="openai/gpt-4o-mini"))

        with patch("noodles.llm.provider.asyncio.sleep", new=AsyncMock()) as sleep:
            response = await provider.complete("System", "User")

        assert response.text == "after retry"
        # The OpenAI client under LiteLLM absorbs the first 429s itself (as in the
        # OpenAI provider); the next one reaches RetryingProvider, which backs off.
        assert sleep.await_args_list == [((2.0,),)]
        assert ChatAPI.replies == []
