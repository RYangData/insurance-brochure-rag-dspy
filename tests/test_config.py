"""Model wiring: builds the DSPy LM for each provider without credentials and without calling it."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import config  # noqa: E402


@pytest.mark.parametrize(
    "provider, expected",
    [
        ("anthropic", "anthropic/claude-sonnet-5-5"),
        ("bedrock", "bedrock-anthropic/anthropic.claude-sonnet-5-5"),
        ("openai", "openai/gpt-4-turbo"),
    ],
)
def test_get_lm_defaults(monkeypatch, provider, expected):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    for name in ("LLM_MODEL", "BEDROCK_MODEL_ID", "LLM_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    assert config.get_lm().model == expected


def test_blank_values_from_env_example_fall_back_to_defaults(monkeypatch):
    # `cp .env.example .env` leaves optional settings as empty strings.
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_MAX_TOKENS", "")
    assert config.get_lm().model == "anthropic/claude-sonnet-5-5"


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ValueError):
        config.get_lm()
