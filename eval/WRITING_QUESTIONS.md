# Writing the evaluation questions

`eval/questions.jsonl` is the only thing the evaluation scores, so its quality caps the
quality of every number in the README.

## Targets

| Kind | Minimum | Rule |
|---|---|---|
| Answerable | 20 | Exactly one page answers it; `expected_source_url` is that page |
| Unanswerable, off-topic | 5 | Nothing to do with the product (keep u01 to u05) |
| Unanswerable, near miss | 5 | Sounds in-domain but no page answers it |

Near misses are the valuable ones: they test whether the threshold and the grounding prompt
stop the system from answering something that merely *sounds* covered.

## Workflow

1. `python -m app.ingest --validate` until it reports no errors.
2. `python -m eval.scaffold --full` writes `eval/worksheet.md` (git-ignored) with each page's
   exact `source_url` and a JSON stub.
3. Draft questions from the worksheet (by hand, or with the prompt below), then **review every
   one yourself**. A machine-drafted set is a starting point, not ground truth.
4. For every near miss, run `python -m eval.scaffold --grep "<key term>"`. If a page covers the
   topic, it is not a miss: change the question or drop it.
5. `python -m eval.run --check` must print `OK`.

## Style rules

- Paraphrase. A question copied from a sentence in the page makes retrieval look easier than it is.
- Mix kinds: how-to, definition, a specific configuration value or limit, troubleshooting,
  and a comparison made within one page.
- One page per answerable question. If two pages could answer it, rewrite it.
- Ids: `a01..` answerable, `u01..` off-topic, `n01..` near miss. Unique.
- Use `null` (not an empty string) for `expected_source_url` on unanswerable questions.

## Prompt for drafting with an LLM

Paste the prompt, then the contents of `eval/worksheet.md`.

```
You are helping build an evaluation set for a documentation question-answering system.
Use ONLY the pages pasted below. Do not use outside knowledge of the product.

Write JSON Lines, one object per line, with keys: id, question, expected_source_url.

1. 20 answerable questions (ids a01-a20). Each must be fully answered by exactly ONE page;
   set expected_source_url to that page's source_url, copied exactly. Paraphrase; never copy
   a sentence from the page. Vary the style: how-to, definition, a specific value or limit,
   troubleshooting, and comparison within one page. Cover as many different pages as possible.
2. 5 near-miss questions (ids n01-n05): they sound like they belong to this product area
   but are NOT answered by any page below. Set expected_source_url to null.
   For each, add a separate line after the JSON explaining which page is closest and what
   it lacks, so I can verify it.

Output the JSON lines in one code block and the near-miss explanations after it.
```
