"""The question-writing helpers."""

import json
from pathlib import Path

import pytest

from app.ingest import Document
from eval.scaffold import build_worksheet, grep_documents, headings, main
from tests.corpus import DHCP_URL, DNS_URL

BODY = "# Leases\nText about renewal.\n## Reservations\nMore text."


@pytest.fixture
def documents() -> list[Document]:
    return [
        Document("dhcp", DHCP_URL, "DHCP Leases", BODY),
        Document("dns", DNS_URL, "DNS Caching", "The TTL says how long an answer is reused."),
    ]


def test_headings_extracts_markdown_headings():
    assert headings(BODY) == ["# Leases", "## Reservations"]
    assert headings("no headings here") == []


def test_worksheet_has_each_page_with_a_valid_stub(documents: list[Document]):
    sheet = build_worksheet(documents)
    assert DHCP_URL in sheet and DNS_URL in sheet
    assert "headings: # Leases | ## Reservations" in sheet
    stubs = [
        json.loads(block.split("```")[0].strip())
        for block in sheet.split("```json\n")[1:]
    ]
    assert [s["expected_source_url"] for s in stubs] == [DHCP_URL, DNS_URL]
    assert [s["id"] for s in stubs] == ["a01", "a02"]


def test_worksheet_truncates_long_pages_unless_full(documents: list[Document]):
    long_doc = Document("long", "https://x.io/l", "Long", "word " * 1000)
    assert "excerpt only" in build_worksheet([long_doc])
    assert "excerpt only" not in build_worksheet([long_doc], full=True)


def test_grep_is_case_insensitive_and_reports_misses(documents: list[Document]):
    hits = grep_documents(documents, ["ttl", "RESERVATIONS", "firewall"])
    assert hits == {"ttl": ["dns"], "RESERVATIONS": ["dhcp"], "firewall": []}


def test_main_writes_the_worksheet(docs_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture):
    out = tmp_path / "out" / "sheet.md"
    assert main(["--docs-dir", str(docs_dir), "--output", str(out)]) == 0
    assert DHCP_URL in out.read_text(encoding="utf-8")
    assert "Wrote" in capsys.readouterr().out


def test_main_grep_prints_hits_and_misses(docs_dir: Path, capsys: pytest.CaptureFixture):
    assert main(["--docs-dir", str(docs_dir), "--grep", "lease", "firewall"]) == 0
    printed = capsys.readouterr().out
    assert "'lease': 1 page(s): dhcp-leases" in printed
    assert "'firewall': no page mentions it" in printed


def test_main_reports_an_empty_corpus(tmp_path: Path, capsys: pytest.CaptureFixture):
    (tmp_path / "docs").mkdir()
    assert main(["--docs-dir", str(tmp_path / "docs")]) == 1
    assert "No documents" in capsys.readouterr().out
