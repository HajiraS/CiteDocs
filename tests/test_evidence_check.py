"""The chunk-level evidence check (no embedding model needed)."""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from eval import evidence_check
from eval.evidence_check import EVIDENCE, first_rank, main, norm


@dataclass
class FakeChunk:
    text: str


@dataclass
class FakeHit:
    chunk: FakeChunk
    score: float


class FakeRetriever:
    def __init__(self, texts: list[str]) -> None:
        self._texts = texts

    def search(self, query: str, k: int) -> list[FakeHit]:
        return [FakeHit(FakeChunk(t), 0.5) for t in self._texts[:k]]


def test_norm_ignores_case_and_whitespace():
    assert norm("  Set  by\nDEFAULT ") == " set by default "


def test_first_rank_is_one_based_and_none_when_missing():
    texts = ["nothing here", "The limit is\nSET by default to 6 retries"]
    assert first_rank(texts, "set by default to 6") == 2
    assert first_rank(texts, "absent phrase") is None


def test_every_answerable_question_has_an_evidence_phrase():
    assert sorted(EVIDENCE) == [f"a{n:02d}" for n in range(1, 21)]
    assert all(phrase.strip() for phrase in EVIDENCE.values())


def test_main_reports_which_questions_miss_the_top_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    texts = ["startingDeadlineSeconds skips late runs", "filler", "filler", "filler"]
    texts.append("the limit is set by default to 6")

    class FakeRetrieverLoader:
        @staticmethod
        def load(index_dir: Path, embedder: object) -> FakeRetriever:
            return FakeRetriever(texts)

    monkeypatch.setattr(evidence_check, "Retriever", FakeRetrieverLoader)
    monkeypatch.setattr(evidence_check, "SentenceTransformerEmbedder", lambda name: None)
    questions = tmp_path / "q.jsonl"
    rows = [
        {"id": "a02", "question": "CronJob late start?", "expected_source_url": "u"},
        {"id": "a07", "question": "Job failure limit?", "expected_source_url": "u"},
        {"id": "u01", "question": "Capital of Australia?", "expected_source_url": None},
    ]
    questions.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    code = main(["--questions", str(questions), "--index-dir", str(tmp_path), "--k", "2", "--depth", "5"])

    printed = capsys.readouterr().out
    assert code == 0
    assert "Evidence in top-2 chunks: 1/2 = 50.0%" in printed
    assert printed.count("not in top-k") == 1  # only a07 (rank 5); u01 has no phrase and is skipped
