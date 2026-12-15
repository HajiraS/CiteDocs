"""Helpers for writing eval/questions.jsonl from the pages actually in data/docs.

    python -m eval.scaffold                  # write eval/worksheet.md (excerpts)
    python -m eval.scaffold --full           # include whole pages, e.g. to paste into an LLM
    python -m eval.scaffold --grep failover "split scope"
                                             # which pages mention each term

The worksheet gives, for every page, the exact source_url to copy into a question (so a typo
cannot silently turn a question into a miss) and a ready-to-fill JSON line. `--grep` helps
confirm that a "near miss" question really is not answered anywhere in the corpus.
"""

import argparse
import json
import re
from pathlib import Path

from app.config import get_settings
from app.ingest import Document, load_documents

DEFAULT_OUTPUT = Path("eval/worksheet.md")
EXCERPT_CHARS = 1500
_HEADING = re.compile(r"^#{1,6}\s+\S.*$", re.MULTILINE)


def headings(body: str) -> list[str]:
    return [m.group(0).strip() for m in _HEADING.finditer(body)]


def build_worksheet(documents: list[Document], full: bool = False) -> str:
    """Markdown with one section per page: URL, headings, text, and a question stub."""
    parts = [
        "# Question-writing worksheet\n",
        "Write questions only from the text below. Paraphrase; do not copy sentences.\n"
        "Answerable: exactly one page answers it. Unanswerable: no page does.\n",
    ]
    for number, doc in enumerate(documents, start=1):
        text = doc.body if full or len(doc.body) <= EXCERPT_CHARS else doc.body[:EXCERPT_CHARS]
        truncated = "" if text == doc.body else "\n\n[... excerpt only; use --full for the rest]"
        outline = headings(doc.body)
        stub = json.dumps(
            {"id": f"a{number:02d}", "question": "", "expected_source_url": doc.source_url}
        )
        parts.append(
            f"\n---\n\n## {number}. {doc.title}\n\n"
            f"- file: `{doc.doc_id}`\n- source_url: {doc.source_url}\n"
            f"- words: {len(doc.body.split())}\n"
            + (f"- headings: {' | '.join(outline)}\n" if outline else "")
            + f"\n{text}{truncated}\n\n"
            "Stub (copy to questions.jsonl once the question is written):\n\n"
            f"```json\n{stub}\n```\n"
        )
    return "\n".join(parts)


def grep_documents(documents: list[Document], terms: list[str]) -> dict[str, list[str]]:
    """Map each term to the ids of pages whose title or text contains it (case-insensitive)."""
    hits: dict[str, list[str]] = {}
    for term in terms:
        needle = term.casefold()
        hits[term] = [
            doc.doc_id
            for doc in documents
            if needle in doc.body.casefold() or needle in doc.title.casefold()
        ]
    return hits


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Helpers for writing evaluation questions.")
    parser.add_argument("--docs-dir", type=Path, default=settings.docs_dir)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--full", action="store_true", help="include whole pages, not excerpts")
    parser.add_argument(
        "--grep", nargs="+", metavar="TERM", help="list the pages that mention each term"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    documents = load_documents(args.docs_dir)
    if not documents:
        print(f"No documents in {args.docs_dir}. Add pages first (see the README).")
        return 1

    if args.grep:
        for term, ids in grep_documents(documents, args.grep).items():
            if ids:
                print(f"{term!r}: {len(ids)} page(s): {', '.join(ids)}")
            else:
                print(f"{term!r}: no page mentions it (check synonyms before using it as a miss)")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_worksheet(documents, args.full), encoding="utf-8")
    print(f"Wrote {args.output} for {len(documents)} pages (git-ignored; not for committing).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
