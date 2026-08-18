from types import SimpleNamespace

import pytest

from tusoai import CostAccountingError, DEFAULT_MODEL_SETTINGS, OPENROUTER_MODELS, Tusoai
from tusoai.llm import run_prompt_full, submit_prompt_batch


class Response:
    choices = [SimpleNamespace(message=SimpleNamespace(content=" answer "))]

    def __init__(self, usage):
        self.usage = usage

    def model_dump(self):
        return {"usage": self.usage}


def test_registry_defaults_and_request_shape(capsys):
    calls = []
    response = Response({
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 5},
        "completion_tokens_details": {"reasoning_tokens": 10},
        "cost": 0.0123,
        "cost_details": {"upstream_inference_cost": 0.01},
    })
    completions = SimpleNamespace(create=lambda **kwargs: calls.append(kwargs) or response)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        responses=SimpleNamespace(create=lambda **kwargs: pytest.fail("Responses API used")),
    )

    text, cost = run_prompt_full(
        prompt="hello", client=client, temperature=0.5,
        model=OPENROUTER_MODELS["glm_5_2"], provider="openrouter",
        reasoning_mode="xhigh", max_tokens=123, session_id="tusoai:test:optimization",
        provider_preferences={"allow_fallbacks": False},
    )

    assert OPENROUTER_MODELS == {"glm_5_2": "z-ai/glm-5.2", "kimi_k3": "moonshotai/kimi-k3"}
    assert DEFAULT_MODEL_SETTINGS["openrouter"]["pdf"]["reasoning_mode"] == "high"
    assert (text, cost) == ("answer", 0.0123)
    assert calls[0]["extra_body"] == {
        "session_id": "tusoai:test:optimization",
        "provider": {"require_parameters": True, "allow_fallbacks": False},
        "reasoning": {"effort": "xhigh", "exclude": True},
    }
    assert calls[0]["max_tokens"] == 123
    logged = capsys.readouterr().out
    assert "cached_tokens" in logged and "reasoning_tokens" in logged


def test_missing_cost_and_invalid_effort_fail_before_request():
    calls = []
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: calls.append(kwargs) or Response({})
    )))
    with pytest.raises(ValueError):
        run_prompt_full(prompt="x", client=client, temperature=1, model="z-ai/glm-5.2",
                        provider="openrouter", reasoning_mode="low")
    assert not calls
    with pytest.raises(CostAccountingError):
        run_prompt_full(prompt="x", client=client, temperature=1, model="z-ai/glm-5.2",
                        provider="openrouter", reasoning_mode="high")


def test_openrouter_models_validate_and_batch_is_explicitly_unsupported():
    ai = Tusoai(client=object(), provider="openrouter")
    assert ai.optimization_model == "z-ai/glm-5.2"
    with pytest.raises(NotImplementedError):
        submit_prompt_batch(["x"], client=object(), provider="openrouter",
                            model="z-ai/glm-5.2", temperature=1)


def test_init_uses_openrouter_base_url_and_default_title(monkeypatch):
    import openai
    import tusoai.llm as llm

    captured = {}
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: captured.update(kwargs) or object())
    llm.init("key", provider="openrouter", openrouter_kwargs={
        "default_headers": {"HTTP-Referer": "https://example.test"}
    })
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert captured["default_headers"] == {
        "HTTP-Referer": "https://example.test", "X-OpenRouter-Title": "TusoAI"
    }
