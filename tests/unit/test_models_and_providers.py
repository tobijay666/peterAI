"""Unit tests for updated LLM providers, model ladders, rate limit parsing, and OpenRouter caching."""

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from core.interfaces import Message
from llm.providers.base import BaseProvider, ProviderError
from llm.providers.groq import GroqProvider
from llm.providers.nvidia import NvidiaProvider
from llm.providers.openrouter import OpenRouterProvider
from llm.router import LLMRouter


def test_groq_provider_models_and_rate_limits():
    """Validates Groq provider model ladder and rate limit header extraction."""
    provider = GroqProvider()
    assert "openai/gpt-oss-120b" in provider.models
    assert "openai/gpt-oss-20b" in provider.models
    assert "qwen/qwen3.8-27b" in provider.models

    headers = {
        "x-ratelimit-limit-requests": "14400",
        "x-ratelimit-limit-tokens": "18000",
        "x-ratelimit-remaining-requests": "14370",
        "x-ratelimit-remaining-tokens": "17997",
        "x-ratelimit-reset-requests": "2m59s",
        "x-ratelimit-reset-tokens": "7.66s",
        "retry-after": "2",
    }
    parsed = provider._extract_rate_limits(headers)
    assert parsed["remaining_requests"] == "14370"
    assert parsed["remaining_tokens"] == "17997"
    assert parsed["retry_after"] == "2"
    assert provider.last_rate_limits == parsed


def test_nvidia_provider_models():
    """Validates NVIDIA provider updated model ladder."""
    provider = NvidiaProvider()
    expected_models = [
        "deepseek-ai/deepseek-v4.1-flash",
        "z-ai/glm-5-3",
        "z-ai/glm-5-3-flash",
        "moonshotai/kimi-k3",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "meta/llama-3.3-70b-instruct",
    ]
    for model in expected_models:
        assert model in provider.models


def test_openrouter_caching_and_ttl(temp_dir):
    """Validates OpenRouter model caching and 15-day TTL handling."""
    cache_file = temp_dir / "openrouter_models_cache.json"

    # Pre-populate valid cache (<15 days old)
    now = time.time()
    valid_cache = {
        "timestamp": now - (5 * 86400),  # 5 days old
        "models": ["meta-llama/llama-3.3-70b-instruct", "custom/test-model-1"],
    }
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(valid_cache, f)

    provider = OpenRouterProvider(cache_path=cache_file)
    assert "meta-llama/llama-3.3-70b-instruct" in provider.models
    assert "custom/test-model-1" in provider.models

    # Test expired cache (>15 days old) triggers re-fetch
    expired_cache = {
        "timestamp": now - (16 * 86400),  # 16 days old
        "models": ["old/expired-model"],
    }
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(expired_cache, f)

    with patch.object(OpenRouterProvider, "fetch_remote_models", return_value=["fetched/new-model"]):
        provider_refreshed = OpenRouterProvider(cache_path=cache_file)
        assert "fetched/new-model" in provider_refreshed.models

        # Verify updated cache file was saved
        with open(cache_file, "r", encoding="utf-8") as f:
            saved_data = json.load(f)
        assert "fetched/new-model" in saved_data["models"]


def test_router_integration_and_model_completion():
    """Validates LLMRouter integration with updated providers using mock completion."""
    router = LLMRouter("config/providers.yaml")
    assert "groq" in router.providers
    assert "nvidia" in router.providers
    assert "openrouter" in router.providers

    mock_provider = GroqProvider()
    mock_provider.api_key = "mock_key"

    mock_choice = MagicMock()
    mock_choice.message.content = "Hello, Sir Anton."
    mock_choice.message.role = "assistant"
    mock_choice.message.tool_calls = None

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage.prompt_tokens = 10
    mock_response.usage.completion_tokens = 5
    mock_response.usage.total_tokens = 15

    mock_raw_response = MagicMock()
    mock_raw_response.parse.return_value = mock_response
    mock_raw_response.headers = {
        "x-ratelimit-remaining-requests": "14000",
        "x-ratelimit-remaining-tokens": "17500",
    }

    mock_client = MagicMock()
    mock_client.chat.completions.with_raw_response.create.return_value = mock_raw_response
    mock_client.chat.completions.create.return_value = mock_response

    mock_provider.client = mock_client
    router.providers["groq"] = mock_provider

    res = router.complete(messages=[Message(role="user", content="Hello")], policy=["groq"])
    assert res["provider"] == "Groq"
    assert res["content"] == "Hello, Sir Anton."
    assert res["rate_limits"]["remaining_requests"] == "14000"
    assert router.get_token_usage()["groq"] == 15


def _make_mock_response(content="ok", role="assistant", tool_calls=None, usage=(10, 5, 15)):
    mock_choice = MagicMock()
    mock_choice.message.content = content
    mock_choice.message.role = role
    mock_choice.message.tool_calls = tool_calls

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    if usage is None:
        mock_response.usage = None
    else:
        mock_response.usage.prompt_tokens = usage[0]
        mock_response.usage.completion_tokens = usage[1]
        mock_response.usage.total_tokens = usage[2]
    return mock_response


def test_base_provider_availability_and_missing_key(monkeypatch):
    monkeypatch.delenv("TEST_API_KEY", raising=False)
    p = BaseProvider(name="Test", base_url="https://example.invalid/v1", api_key_env="TEST_API_KEY", models=["m1"])
    assert p.is_available() is False
    with pytest.raises(ProviderError, match="missing API key"):
        p.complete([Message(role="user", content="hi")])

    monkeypatch.setenv("TEST_API_KEY", "secret-key")
    p2 = BaseProvider(name="Test", base_url="https://example.invalid/v1", api_key_env="TEST_API_KEY", models=["m1"])
    assert p2.is_available() is True


def test_base_provider_tool_calls_thinking_and_raw_fallback(monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "secret-key")
    p = BaseProvider(name="Test", base_url="https://example.invalid/v1", api_key_env="TEST_API_KEY", models=["m1"])

    tc = MagicMock()
    tc.id = "call_1"
    tc.type = "function"
    tc.function.name = "web_search"
    tc.function.arguments = '{"query": "python"}'

    resp = _make_mock_response(
        content="<think>internal reasoning</think>Final answer.",
        tool_calls=[tc],
        usage=None,
    )
    mock_client = MagicMock()
    mock_client.chat.completions.with_raw_response.create.side_effect = RuntimeError("raw wrapper unsupported")
    mock_client.chat.completions.create.return_value = resp
    p.client = mock_client

    tools = [{"type": "function", "function": {"name": "web_search"}}]
    res = p.complete([Message(role="user", content="search")], tools=tools, temperature=0.2, max_tokens=256)

    assert res["content"] == "Final answer."
    assert res["usage"] == {}
    assert res["tool_calls"] == [
        {"id": "call_1", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "python"}'}}
    ]
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["tools"] == tools
    assert call_kwargs["temperature"] == 0.2
    assert call_kwargs["max_tokens"] == 256

    # Unterminated <think> block is stripped completely
    resp_unterminated = _make_mock_response(content="  <think>never closed")
    mock_client.chat.completions.create.return_value = resp_unterminated
    res2 = p.complete([Message(role="user", content="hi")])
    assert res2["content"] == ""


def test_base_provider_request_specific_error_not_blacklisted_and_probe(monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "secret-key")
    p = BaseProvider(
        name="Test",
        base_url="https://example.invalid/v1",
        api_key_env="TEST_API_KEY",
        models=["m1", "m2"],
    )

    class BadToolCallError(Exception):
        status_code = 400

    mock_client = MagicMock()
    del mock_client.chat.completions.with_raw_response
    mock_client.chat.completions.create.side_effect = [
        BadToolCallError("tool_use_failed: invalid arguments"),
        _make_mock_response(content="m2 recovered"),
    ]
    p.client = mock_client

    res = p.complete([Message(role="user", content="hi")])
    assert res["model"] == "m2"
    assert res["content"] == "m2 recovered"
    # m1 had a request-specific 400 error so it must NOT be blacklisted
    assert "m1" not in p._failed_models

    # Non-request error blacklists both models -> ProviderError
    mock_client.chat.completions.create.side_effect = RuntimeError("503 service unavailable")
    with pytest.raises(ProviderError, match="All models exhausted"):
        p.complete([Message(role="user", content="hi")])
    assert "m1" in p._failed_models
    assert "m2" in p._failed_models

    # Successful probe clears m1 from _failed_models
    mock_client.chat.completions.create.side_effect = None
    mock_client.chat.completions.create.return_value = _make_mock_response(content="pong")
    assert p.probe("m1") is True
    assert "m1" not in p._failed_models

    # Failed probe or empty choices returns False
    mock_client.chat.completions.create.return_value = MagicMock(choices=[])
    assert p.probe("m2") is False
    mock_client.chat.completions.create.side_effect = RuntimeError("timeout")
    assert p.probe("m2") is False

    p.clear_failed_models()
    assert p._failed_models == set()

    # Probe on unavailable provider returns False
    p.api_key = ""
    assert p.probe("m1") is False


def test_huggingface_provider_defaults_and_completion(monkeypatch):
    from llm.providers.huggingface import HuggingFaceProvider

    monkeypatch.setenv("HF_API_KEY", "hf-test-key")
    hf = HuggingFaceProvider()
    assert hf.name == "HuggingFace"
    assert hf.api_key_env == "HF_API_KEY"
    assert "meta-llama/Llama-3.3-70B-Instruct" in hf.models
    assert hf.is_available() is True

    mock_client = MagicMock()
    del mock_client.chat.completions.with_raw_response
    mock_client.chat.completions.create.return_value = _make_mock_response(content="HF reply")
    hf.client = mock_client

    res = hf.complete([Message(role="user", content="hello")])
    assert res["provider"] == "HuggingFace"
    assert res["content"] == "HF reply"


def test_ollama_provider_init_and_availability(monkeypatch):
    from llm.providers.ollama import OllamaProvider

    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_MODELS", "llama3.2:3b, qwen2.5:7b")

    ollama = OllamaProvider()
    assert ollama.api_key == "ollama"
    assert ollama._completion_timeout == 60.0
    assert ollama.models == ["llama3.2:3b", "qwen2.5:7b"]

    # Reachable server with matching model trims self.models
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"models": [{"name": "qwen2.5:7b"}, {"name": "other:1b"}]}
    with patch("requests.get", return_value=mock_resp):
        assert ollama.is_available() is True
        assert ollama.models == ["qwen2.5:7b"]

    # Non-200 or no matching models -> False
    ollama_unmatched = OllamaProvider(models=["missing:1b"])
    with patch("requests.get", return_value=mock_resp):
        assert ollama_unmatched.is_available() is False

    with patch("requests.get", return_value=MagicMock(status_code=500)):
        assert ollama_unmatched.is_available() is False

    with patch("requests.get", side_effect=ConnectionError("refused")):
        assert ollama_unmatched.is_available() is False


def test_openrouter_provider_no_cache_and_fetch_errors(temp_dir, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key-123")
    cache_file = temp_dir / "missing_cache.json"

    mock_api_resp = MagicMock(status_code=200)
    mock_api_resp.json.return_value = {"data": [{"id": "google/gemini-2.5-flash"}, {"id": "custom/model-a"}]}
    with patch("requests.get", return_value=mock_api_resp) as mock_get:
        provider = OpenRouterProvider(cache_path=cache_file)
        assert "google/gemini-2.5-flash" in provider.models
        assert "custom/model-a" in provider.models
        assert mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer or-key-123"

    # When remote API fails and no cache exists, falls back to default_fallback
    cache_file2 = temp_dir / "missing_cache2.json"
    with patch("requests.get", side_effect=RuntimeError("network down")):
        provider_fb = OpenRouterProvider(cache_path=cache_file2)
        assert "google/gemini-2.5-flash" in provider_fb.models
        assert provider_fb.fetch_remote_models() == []

    with patch("requests.get", return_value=MagicMock(status_code=503)):
        assert provider_fb.fetch_remote_models() == []


def test_health_prober_circuit_breaker_and_cooldown(fake_clock):
    from llm.health import HealthProber

    p_ok = MagicMock()
    p_ok.is_available.return_value = True
    p_ok.models = ["m-ok", "m-flaky"]
    p_ok.probe.side_effect = lambda m, timeout=5.0: m == "m-ok"

    p_down = MagicMock()
    p_down.is_available.return_value = False
    p_down.models = ["m-skip"]

    router = LLMRouter(providers={"groq": p_ok, "nvidia": p_down})
    prober = HealthProber(router, probe_interval_sec=60, cooldown_sec=300, clock=fake_clock)

    assert prober.is_model_alive("groq", "m-unknown") is True

    # 3 consecutive failed probes trip the circuit breaker
    prober.run_full_probe()
    assert prober.is_model_alive("groq", "m-ok") is True
    assert prober.is_model_alive("groq", "m-flaky") is True  # fail_cnt = 1 (<3)
    p_down.probe.assert_not_called()

    prober.run_full_probe()
    assert prober.is_model_alive("groq", "m-flaky") is True  # fail_cnt = 2 (<3)

    prober.run_full_probe()
    assert prober.is_model_alive("groq", "m-flaky") is False  # fail_cnt = 3

    # Advance past cooldown_sec (300s) -> retry allowed
    fake_clock.advance(seconds=301)
    assert prober.is_model_alive("groq", "m-flaky") is True


def test_policy_tuner_proposals_and_lifecycle(temp_dir, fake_clock, monkeypatch):
    import llm.policy_tuner as pt
    from llm.policy_tuner import PolicyTuner

    proposals_dir = temp_dir / "proposals"
    monkeypatch.setattr(pt, "PROPOSALS_DIR", proposals_dir)

    cfg_path = temp_dir / "evolution.yaml"
    cfg_path.write_text("tuner:\n  min_samples: 5\n", encoding="utf-8")

    # Insufficient samples -> []
    ledger_small = MagicMock()
    ledger_small.stats.return_value = [{"key": "m1", "total": 2, "successes": 2, "avg_latency_ms": 100}]
    tuner = PolicyTuner(ledger=ledger_small, config_path=str(cfg_path), clock=fake_clock)
    assert tuner.generate_proposals() == []

    # Better model listed second -> generates reorder proposal
    ledger = MagicMock()
    ledger.stats.return_value = [
        {"key": "slow-model", "total": 10, "successes": 5, "avg_latency_ms": 500},
        {"key": "fast-model", "total": 10, "successes": 9, "avg_latency_ms": 100},
    ]
    tuner2 = PolicyTuner(ledger=ledger, config_path=str(cfg_path), clock=fake_clock)
    proposals = tuner2.generate_proposals()
    assert len(proposals) == 1
    prop_id = proposals[0]["id"]
    assert proposals[0]["proposed_order"] == ["fast-model", "slow-model"]
    assert proposals[0]["status"] == "pending"

    listed = tuner2.list_proposals()
    assert len(listed) == 1 and listed[0]["id"] == prop_id

    assert tuner2.approve_proposal(prop_id) is True
    assert tuner2.list_proposals()[0]["status"] == "approved"
    assert tuner2.reject_proposal(prop_id) is True
    assert tuner2.list_proposals()[0]["status"] == "rejected"
    assert tuner2.approve_proposal("missing-id") is False
    assert tuner2.reject_proposal("missing-id") is False

    # Protected path in model key -> aborted
    ledger_bad = MagicMock()
    ledger_bad.stats.return_value = [
        {"key": "m1", "total": 10, "successes": 2, "avg_latency_ms": 100},
        {"key": "config/guardrails.json", "total": 10, "successes": 9, "avg_latency_ms": 50},
    ]
    tuner3 = PolicyTuner(ledger=ledger_bad, config_path=str(cfg_path), clock=fake_clock)
    assert tuner3.generate_proposals() == []


@pytest.mark.live
def test_live_llm_router_completion():
    """Live API smoke check (runs only when RUN_LIVE_TESTS=1)."""
    import os
    if os.getenv("RUN_LIVE_TESTS") != "1":
        pytest.skip("Set RUN_LIVE_TESTS=1 to run live LLM API tests")

    from dotenv import load_dotenv
    load_dotenv()

    router = LLMRouter("config/providers.yaml")
    available = [k for k, p in router.providers.items() if p.is_available()]
    if not available:
        pytest.skip("No LLM provider API keys configured in environment")

    res = router.complete(messages=[Message(role="user", content="Reply with just the word OK.")], max_tokens=256)
    assert res["content"]
    assert res["provider"]
