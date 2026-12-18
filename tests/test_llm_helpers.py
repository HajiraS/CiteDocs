"""Small pure helpers in the LLM layer: retry delays and citation snippets."""

from types import SimpleNamespace

import pytest

from app.llm import _SNIPPET_CHARS, GroqLLMClient, _snippet


def error_with_retry_after(value: str) -> SimpleNamespace:
    return SimpleNamespace(response=SimpleNamespace(headers={"retry-after": value}))


def test_backoff_doubles_with_each_attempt_plus_a_little_jitter():
    for attempt, base in [(0, 0.5), (1, 1.0), (2, 2.0)]:
        assert base <= GroqLLMClient._backoff(attempt, Exception()) <= base + 0.25


def test_backoff_is_capped_at_eight_seconds_plus_jitter():
    assert 8.0 <= GroqLLMClient._backoff(10, Exception()) <= 8.25


def test_a_retry_after_header_can_lengthen_the_delay_but_never_beyond_ten_seconds():
    assert GroqLLMClient._backoff(0, error_with_retry_after("4")) == pytest.approx(4.0)
    assert GroqLLMClient._backoff(0, error_with_retry_after("120")) == pytest.approx(10.0)


def test_a_retry_after_date_is_ignored_in_favour_of_our_own_delay():
    date = "Wed, 21 Oct 2026 07:28:00 GMT"
    assert 0.5 <= GroqLLMClient._backoff(0, error_with_retry_after(date)) <= 0.75


def test_short_snippets_are_returned_with_whitespace_collapsed():
    assert _snippet("one\n\n  two   three") == "one two three"


def test_long_snippets_are_cut_at_a_word_boundary_with_an_ellipsis():
    text = "lorem " * 200
    snippet = _snippet(text)
    assert snippet.endswith("…") and len(snippet) <= _SNIPPET_CHARS + 1
    assert not snippet[:-1].endswith("lore")  # never cut in the middle of a word
