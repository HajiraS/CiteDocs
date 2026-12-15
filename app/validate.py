"""Pre-flight checks for data/docs.

Ingestion stops at the first bad file. This module checks every file and reports all the
problems at once, so a folder of 20 pages can be fixed in one pass.

Run with:  python -m app.ingest --validate
"""

import re
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from app.ingest import Document, parse_document

DOC_SUFFIXES = {".md", ".txt"}
MIN_WORDS = 80  # shorter pages rarely contain an answer worth retrieving
MAX_HTML_TAGS = 10  # more than this suggests the page was pasted as raw HTML
MANY_CHUNKS_FLOOR = 10  # never call a page "long" below this many chunks
MANY_CHUNKS_FACTOR = 3  # ... or below this multiple of the median chunk count

_HTML_TAG = re.compile(r"</?[a-zA-Z][^>\n]*>")
_URL = re.compile(r"^https?://\S+$")


@dataclass(frozen=True)
class Finding:
    level: Literal["error", "warning"]
    file: str
    message: str


@dataclass
class ValidationReport:
    files_checked: int = 0
    documents: list[Document] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_documents(docs_dir: Path, min_words: int = MIN_WORDS) -> ValidationReport:
    """Check every file in docs_dir and collect all problems instead of raising on the first."""
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    report = ValidationReport()
    candidates = sorted(p for p in docs_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    paths = [p for p in candidates if p.suffix.lower() in DOC_SUFFIXES]
    for path in candidates:
        if path.suffix.lower() not in DOC_SUFFIXES:
            report.findings.append(
                Finding("warning", path.name, "ignored: only .md and .txt files are ingested")
            )
    report.files_checked = len(paths)

    stems: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        stems[path.stem].append(path.name)
    for names in stems.values():
        if len(names) > 1:
            for name in names:
                report.findings.append(
                    Finding("error", name, f"same name as {', '.join(set(names) - {name})}")
                )

    for path in paths:
        _check_one(path, report, min_words)

    _check_duplicates(report)
    return report


def _check_one(path: Path, report: ValidationReport, min_words: int) -> None:
    name = path.name
    try:
        doc = parse_document(path)
    except (ValueError, UnicodeDecodeError, OSError) as exc:
        message = str(exc)
        if message.startswith(f"{name}: "):  # the file name is already shown in the report
            message = message[len(name) + 2 :]
        report.findings.append(Finding("error", name, message))
        return

    if not _URL.match(doc.source_url):
        report.findings.append(
            Finding("error", name, f"source_url is not a single http(s) URL: {doc.source_url!r}")
        )
    if not doc.body:
        report.findings.append(Finding("error", name, "no text after the front matter"))
        return

    words = len(doc.body.split())
    if words < min_words:
        report.findings.append(
            Finding("warning", name, f"only {words} words; too short to answer questions from?")
        )
    tags = len(_HTML_TAG.findall(doc.body))
    if tags > MAX_HTML_TAGS:
        report.findings.append(
            Finding("warning", name, f"{tags} HTML tags found; was the page pasted as raw HTML?")
        )
    report.documents.append(doc)


def _check_duplicates(report: ValidationReport) -> None:
    by_url: dict[str, list[Document]] = defaultdict(list)
    by_title: dict[str, list[Document]] = defaultdict(list)
    for doc in report.documents:
        by_url[doc.source_url].append(doc)
        by_title[doc.title.casefold()].append(doc)
    for url, docs in by_url.items():
        if len(docs) > 1:
            names = ", ".join(sorted(d.doc_id for d in docs))
            for doc in docs:
                report.findings.append(
                    Finding("error", doc.doc_id, f"source_url {url} is also used by: {names}")
                )
    for docs in by_title.values():
        if len(docs) > 1:
            names = ", ".join(sorted(d.doc_id for d in docs))
            for doc in docs:
                report.findings.append(
                    Finding("warning", doc.doc_id, f"title is shared with other pages: {names}")
                )


def flag_chunk_counts(per_document: list[dict]) -> list[str]:
    """Pages whose chunk count is worth a manual look after ingestion.

    One chunk is normal for a short page, but it can also mean the text is missing or badly
    formatted. A page with many more chunks than the rest may contain repeated or pasted content.
    """
    if not per_document:
        return []
    median = statistics.median(item["chunks"] for item in per_document)
    many = max(MANY_CHUNKS_FLOOR, MANY_CHUNKS_FACTOR * median)
    flags = []
    for item in per_document:
        n = item["chunks"]
        label = f"{item['title']} ({item['source_url']})"
        if n == 1:
            flags.append(f"{label}: only 1 chunk; check the page has all of its text")
        elif n > many:
            flags.append(f"{label}: {n} chunks (median is {median:g}); check for repeated content")
    return flags


def format_report(report: ValidationReport) -> str:
    """Human-readable report: problems first, then a one-line verdict."""
    lines: list[str] = []
    for finding in report.errors + report.warnings:
        tag = "ERROR  " if finding.level == "error" else "WARNING"
        lines.append(f"{tag} {finding.file}: {finding.message}")
    verdict = (
        f"{report.files_checked} files checked: "
        f"{len(report.errors)} errors, {len(report.warnings)} warnings"
    )
    if report.ok and report.files_checked:
        verdict += f"; {len(report.documents)} documents are ready to ingest"
    if report.files_checked == 0:
        verdict += ". Add .md or .txt pages (with front matter) to the docs directory."
    lines.append(verdict)
    return "\n".join(lines)
