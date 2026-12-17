"""Chunk-level retrieval check: does a retrieved chunk contain the answer sentence?

The normal hit rate only asks whether the right PAGE is in the top-k. A long page can be found
while the chunk holding the answer is not, and the model then (correctly) says "I don't know".
This script measures that directly, using one answer phrase per answerable question.

    python -m eval.evidence_check             # top-4, searching 20 deep
    python -m eval.evidence_check --k 6

Run it against an index built with the chunk size you intend to use.
"""

import argparse
import json
import re
from pathlib import Path

from app.config import get_settings
from app.retriever import Retriever, SentenceTransformerEmbedder

# id -> phrase that must appear verbatim on the page for the question to be answerable.
EVIDENCE = {
    "a01": "cannot exceed 1 MiB",
    "a02": "startingDeadlineSeconds",
    "a03": "NodeIP and Known Port",
    "a04": "By default, it is 10",
    "a05": 'then "ClusterFirst" is used',
    "a06": "will fail validation",
    "a07": "set by default to 6",
    "a08": "63 characters or less (can be empty)",
    "a09": "After a probe fails failureThreshold times in a row",
    "a10": "0.4 bytes",
    "a11": "public top-level domains",
    "a12": "Default deny all ingress traffic",
    "a13": "which defaults to Delete",
    "a14": "CrashLoopBackOff state: This indicates",
    "a15": "Pod updates may not change fields other than",
    "a16": "stringData field instead",
    "a17": "create a RoleBinding object in the maintenance namespace",
    "a18": "default: 30000-32767",
    "a19": "StatefulSetAutoDeletePVC",
    "a20": "deleted when the Pod is removed from that node",
}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def first_rank(chunk_texts: list[str], phrase: str) -> int | None:
    """1-based rank of the first chunk containing the phrase, or None."""
    needle = norm(phrase)
    for rank, text in enumerate(chunk_texts, start=1):
        if needle in norm(text):
            return rank
    return None


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Chunk-level evidence recall.")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("--index-dir", type=Path, default=settings.index_dir)
    parser.add_argument("--k", type=int, default=settings.top_k)
    parser.add_argument("--depth", type=int, default=20, help="how far down to look for a miss")
    args = parser.parse_args(argv)

    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    retriever = Retriever.load(args.index_dir, embedder)
    lines = args.questions.read_text().splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]

    print(f"{'id':4} {'best':>5} {'evidence rank':>14}  question")
    found = total = 0
    for q in questions:
        phrase = EVIDENCE.get(q["id"])
        if phrase is None:
            continue
        hits = retriever.search(q["question"], args.depth)
        rank = first_rank([h.chunk.text for h in hits], phrase)
        total += 1
        found += rank is not None and rank <= args.k
        shown = f"{rank}" if rank else f">{args.depth}"
        flag = "" if rank and rank <= args.k else "   <-- not in top-k"
        print(f"{q['id']:4} {hits[0].score:5.3f} {shown:>14}  {q['question'][:58]}{flag}")
    print(f"\nEvidence in top-{args.k} chunks: {found}/{total} = {found / total:.1%}")
    print("A '>depth' for a phrase that exists may mean it straddles a chunk boundary.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
