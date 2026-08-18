from types import SimpleNamespace

import pytest

from tusoai import CLAUDE_MODELS, DEFAULT_MODEL_SETTINGS, Tusoai
import tusoai.llm as llm
from tusoai.llm import _estimate_cost_usd, run_prompt_full, submit_prompt_batch


LATEST_CLAUDE_MODELS = {
    "fable_5": "claude-fable-5",
    "opus_5": "claude-opus-5",
    "sonnet_5": "claude-sonnet-5",
    "haiku_4_5": "claude-haiku-4-5-20251001",
}


@pytest.mark.parametrize("key,model", LATEST_CLAUDE_MODELS.items())
def test_latest_claude_model_aliases_and_costs(key, model):
    assert CLAUDE_MODELS[key] == model
    expected = {
        "fable_5": 60.0, "opus_5": 30.0, "sonnet_5": 12.0, "haiku_4_5": 6.0
    }
    assert _estimate_cost_usd(
        provider="claude",
        model=f"{model}-20260101",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
    ) == expected[key]


def test_claude_provider_has_provider_compatible_defaults():
    ai = Tusoai(client=object(), provider="claude")

    assert ai.pdf_model == "claude-haiku-4-5-20251001"
    assert ai.construction_model == "claude-fable-5"
    assert ai.optimization_model == "claude-sonnet-5"
    assert DEFAULT_MODEL_SETTINGS["claude"]["pdf"]["model"] == ai.pdf_model


@pytest.mark.parametrize("model", LATEST_CLAUDE_MODELS.values())
def test_latest_claude_models_are_sent_to_messages_api(model):
    calls = []

    class Messages:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="ok")],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )

    text, cost = run_prompt_full(
        prompt="hello",
        client=SimpleNamespace(messages=Messages()),
        temperature=1.0,
        model=model,
        provider="claude",
        thinking=model.startswith(("claude-fable-5", "claude-opus-5", "claude-sonnet-5")),
    )

    assert text == "ok"
    assert cost > 0
    assert calls[0]["model"] == model


def test_from_api_key_uses_claude_defaults(monkeypatch):
    client = object()
    monkeypatch.setattr(llm, "init", lambda *args, **kwargs: client)

    ai = Tusoai.from_api_key(api_key="test-key", provider="claude")

    assert ai.client is client
    assert ai.provider == "claude"
    assert {stage: settings["model"] for stage, settings in ai.model_settings.items()} == {
        stage: settings["model"]
        for stage, settings in DEFAULT_MODEL_SETTINGS["claude"].items()
    }


def test_claude_models_reach_construction_and_optimization_calls(monkeypatch):
    calls = []

    class Messages:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="ok")],
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

    ai = Tusoai(client=SimpleNamespace(messages=Messages()), provider="claude")
    monkeypatch.setattr(llm, "GENERAL_CLIENT", None)

    with ai.use_construction_model():
        llm.run_prompt("construct")
    with ai.use_optimization_model():
        llm.run_prompt("optimize")

    assert [call["model"] for call in calls] == [
        "claude-fable-5",
        "claude-sonnet-5",
    ]
    assert llm.GENERAL_CLIENT is None


def test_claude_batch_uses_selected_model_and_settings():
    requests = []

    class Batches:
        def create(self, **kwargs):
            requests.extend(kwargs["requests"])
            return SimpleNamespace(id="batch-1")

    client = SimpleNamespace(messages=SimpleNamespace(batches=Batches()))
    handle = submit_prompt_batch(
        ["one", "two"],
        client=client,
        provider="claude",
        model=CLAUDE_MODELS["opus_5"],
        temperature=1.0,
        max_tokens=4096,
    )

    assert handle["provider"] == "claude"
    assert handle["batch_id"] == "batch-1"
    assert [request["params"]["model"] for request in requests] == [
        "claude-opus-5",
        "claude-opus-5",
    ]
    assert all(request["params"]["max_tokens"] == 4096 for request in requests)


def test_claude5_adaptive_thinking_effort_and_exact_cache_cost():
    calls = []
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        cache_read_input_tokens=30,
        cache_creation=SimpleNamespace(
            ephemeral_5m_input_tokens=40,
            ephemeral_1h_input_tokens=50,
        ),
    )
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: calls.append(kwargs) or SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")], usage=usage)))
    text, cost = run_prompt_full(
        prompt="x", client=client, temperature=0.2, model="claude-sonnet-5",
        provider="claude", thinking=True, reasoning_mode="high", cache_ttl="1h",
    )
    assert text == "ok"
    assert cost == pytest.approx((100*2 + 20*10 + 30*.2 + 40*2.5 + 50*4) / 1_000_000)
    assert calls[0]["thinking"] == {"type": "adaptive", "display": "omitted"}
    assert "budget_tokens" not in calls[0]["thinking"]
    assert calls[0]["output_config"] == {"effort": "high"}
    assert "temperature" not in calls[0]


def test_haiku_retains_manual_thinking():
    calls = []
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: calls.append(kwargs) or SimpleNamespace(
        content=[], usage=SimpleNamespace(input_tokens=1, output_tokens=1))))
    run_prompt_full(prompt="x", client=client, temperature=1, model=CLAUDE_MODELS["haiku_4_5"],
                    provider="claude", thinking=True, thinking_tokens=2048)
    assert calls[0]["thinking"] == {"type": "enabled", "budget_tokens": 2048}
