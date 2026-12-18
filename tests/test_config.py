"""Settings: documented defaults, the overlap rule and the Groq credential check."""

import pytest
from pydantic import ValidationError

from app.config import Settings

_ENV_NAMES = (
    "CHUNK_TOKENS",
    "CHUNK_OVERLAP",
    "TOP_K",
    "SIMILARITY_THRESHOLD",
    "TRUST_PROXY_HEADERS",
    "RATE_LIMIT_PER_MINUTE",
    "GROQ_API_KEY",
    "GROQ_MODEL",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch):
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def make(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_defaults_match_the_values_measured_in_the_evaluation():
    # These are the settings behind the README's results table; change them together.
    s = make()
    assert (s.chunk_tokens, s.chunk_overlap, s.top_k) == (160, 40, 8)
    assert s.similarity_threshold == 0.30
    assert s.rate_limit_per_minute == 20
    assert s.trust_proxy_headers is False


@pytest.mark.parametrize("overlap", [160, 161, 500])
def test_overlap_must_be_smaller_than_the_chunk_size(overlap: int):
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP must be smaller"):
        make(chunk_tokens=160, chunk_overlap=overlap)


def test_a_smaller_overlap_is_accepted():
    assert make(chunk_tokens=160, chunk_overlap=159).chunk_overlap == 159


def test_credentials_are_returned_when_both_are_set():
    s = make(groq_api_key="key-123", groq_model="some/model")
    assert s.require_llm_credentials() == ("key-123", "some/model")


def test_missing_key_is_reported_before_the_model():
    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not set"):
        make(groq_model="some/model").require_llm_credentials()


def test_an_empty_key_counts_as_missing():
    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not set"):
        make(groq_api_key="", groq_model="some/model").require_llm_credentials()


def test_missing_model_is_reported():
    with pytest.raises(RuntimeError, match="GROQ_MODEL is not set"):
        make(groq_api_key="key-123").require_llm_credentials()


def test_the_api_key_is_not_shown_in_the_repr():
    assert "key-123" not in repr(make(groq_api_key="key-123"))
