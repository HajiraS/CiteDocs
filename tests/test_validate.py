"""Pre-flight validation of data/docs, and the ingest command line."""

from pathlib import Path

import pytest

from app import ingest
from app.ingest import main
from app.validate import flag_chunk_counts, format_report, validate_documents
from tests.corpus import CHUNK_OVERLAP, CHUNK_TOKENS
from tests.fakes import FakeEmbedder

LONG_BODY = " ".join(f"word{i}" for i in range(120))


def write_doc(directory: Path, name: str, url: str, title: str, body: str = LONG_BODY) -> None:
    (directory / name).write_text(
        f'---\nsource_url: {url}\ntitle: "{title}"\n---\n{body}\n', encoding="utf-8"
    )


@pytest.fixture
def clean_dir(tmp_path: Path) -> Path:
    path = tmp_path / "docs"
    path.mkdir()
    write_doc(path, "a.md", "https://docs.example.com/a", "Page A")
    write_doc(path, "b.txt", "https://docs.example.com/b", "Page B")
    return path


def messages(report, level: str) -> list[str]:
    return [f"{f.file}: {f.message}" for f in report.findings if f.level == level]


def test_clean_folder_has_no_findings(clean_dir: Path):
    report = validate_documents(clean_dir)
    assert report.ok and report.findings == []
    assert report.files_checked == 2 and len(report.documents) == 2
    assert "2 documents are ready to ingest" in format_report(report)


def test_all_problems_are_reported_together(clean_dir: Path):
    (clean_dir / "nofm.md").write_text("just text", encoding="utf-8")
    (clean_dir / "nourl.md").write_text("---\ntitle: x\n---\nbody", encoding="utf-8")
    (clean_dir / "badyaml.md").write_text("---\nsource_url: u\ntitle: A: B\n---\nx", "utf-8")
    report = validate_documents(clean_dir)
    assert not report.ok
    assert {f.file for f in report.errors} == {"nofm.md", "nourl.md", "badyaml.md"}
    assert "missing front matter" in " ".join(messages(report, "error"))


def test_error_text_does_not_repeat_the_file_name(clean_dir: Path):
    (clean_dir / "nofm.md").write_text("just text", encoding="utf-8")
    assert messages(validate_documents(clean_dir), "error") == [
        "nofm.md: missing front matter (--- block with source_url, title)"
    ]


def test_source_url_must_be_a_single_http_url(clean_dir: Path):
    write_doc(clean_dir, "c.md", "docs.example.com/c", "Page C")
    write_doc(clean_dir, "d.md", "https://docs.example.com/d e", "Page D")
    report = validate_documents(clean_dir)
    assert {f.file for f in report.errors} == {"c.md", "d.md"}


def test_empty_body_is_an_error(clean_dir: Path):
    (clean_dir / "empty.md").write_text("---\nsource_url: https://x.io/e\ntitle: E\n---\n", "utf-8")
    assert any("no text" in m for m in messages(validate_documents(clean_dir), "error"))


def test_duplicate_source_urls_are_errors_and_duplicate_titles_warnings(clean_dir: Path):
    write_doc(clean_dir, "c.md", "https://docs.example.com/a", "Page A")
    report = validate_documents(clean_dir)
    assert {f.file for f in report.errors} == {"a", "c"}
    assert {f.file for f in report.warnings} == {"a", "c"}  # same title as well


def test_duplicate_stems_are_errors(clean_dir: Path):
    write_doc(clean_dir, "a.txt", "https://docs.example.com/other", "Other")
    report = validate_documents(clean_dir)
    assert {f.file for f in report.errors} >= {"a.md", "a.txt"}


def test_short_pages_html_and_unsupported_files_are_warnings_only(clean_dir: Path):
    write_doc(clean_dir, "short.md", "https://docs.example.com/s", "Short", "tiny page")
    html = LONG_BODY + " <div><p>" * 8
    write_doc(clean_dir, "html.md", "https://docs.example.com/h", "Html", html)
    (clean_dir / "notes.csv").write_text("a,b", encoding="utf-8")
    (clean_dir / ".gitkeep").write_text("", encoding="utf-8")
    report = validate_documents(clean_dir)
    assert report.ok
    text = " ".join(messages(report, "warning"))
    assert "only 2 words" in text and "HTML tags" in text and "notes.csv: ignored" in text
    assert ".gitkeep" not in text


def test_missing_directory_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        validate_documents(tmp_path / "nope")


def test_empty_directory_gets_a_helpful_verdict(tmp_path: Path):
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")
    report = validate_documents(tmp_path)
    assert report.ok and report.documents == []
    assert "Add .md or .txt pages" in format_report(report)


def test_flag_chunk_counts_finds_single_and_outlier_pages():
    per_doc = [{"title": f"P{i}", "source_url": f"u{i}", "chunks": 4} for i in range(5)]
    per_doc += [
        {"title": "Tiny", "source_url": "tiny", "chunks": 1},
        {"title": "Huge", "source_url": "huge", "chunks": 40},
    ]
    flags = flag_chunk_counts(per_doc)
    assert len(flags) == 2
    assert "Tiny" in flags[0] and "only 1 chunk" in flags[0]
    assert "Huge" in flags[1] and "40 chunks" in flags[1]
    assert flag_chunk_counts([]) == []


def test_flag_chunk_counts_does_not_flag_a_normal_spread():
    per_doc = [{"title": f"P{i}", "source_url": f"u{i}", "chunks": n} for i, n in enumerate((3, 5, 8))]
    assert flag_chunk_counts(per_doc) == []


# --- command line ---


def test_main_validate_returns_zero_for_clean_docs_and_builds_nothing(
    clean_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture
):
    out = tmp_path / "idx"
    assert main(["--validate", "--docs-dir", str(clean_dir), "--index-dir", str(out)]) == 0
    assert not out.exists()
    assert "0 errors" in capsys.readouterr().out


def test_main_validate_fails_on_errors(clean_dir: Path, capsys: pytest.CaptureFixture):
    (clean_dir / "bad.md").write_text("no front matter", encoding="utf-8")
    assert main(["--validate", "--docs-dir", str(clean_dir)]) == 1
    assert "ERROR   bad.md" in capsys.readouterr().out


def test_main_fails_cleanly_for_a_missing_or_empty_docs_dir(tmp_path: Path):
    assert main(["--docs-dir", str(tmp_path / "nope")]) == 1
    (tmp_path / "empty").mkdir()
    assert main(["--docs-dir", str(tmp_path / "empty")]) == 1


def test_main_builds_the_index_and_prints_chunk_flags(
    clean_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    embedder = FakeEmbedder(LONG_BODY + " page")
    monkeypatch.setattr(ingest, "SentenceTransformerEmbedder", lambda name: embedder)
    monkeypatch.setenv("CHUNK_TOKENS", str(CHUNK_TOKENS))
    monkeypatch.setenv("CHUNK_OVERLAP", str(CHUNK_OVERLAP))
    ingest.get_settings.cache_clear()
    out = tmp_path / "idx"
    assert main(["--docs-dir", str(clean_dir), "--index-dir", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "Indexed" in printed and "Worth a manual look" in printed  # 1 chunk each
    assert (out / "faiss.index").exists()
