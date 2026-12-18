# CiteDocs

[![CI](https://github.com/HajiraS/CiteDocs/actions/workflows/ci.yml/badge.svg)](https://github.com/HajiraS/CiteDocs/actions/workflows/ci.yml)
[![CodeQL](https://github.com/HajiraS/CiteDocs/actions/workflows/codeql.yml/badge.svg)](https://github.com/HajiraS/CiteDocs/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A small retrieval-augmented generation (RAG) service that answers questions about a set of documentation pages. Every answer cites the pages it came from, and when the documentation does not support an answer, the service says **"I don't know based on the provided documentation"** instead of guessing.

It ships with an evaluation harness, so every quality claim below comes from numbers the scripts print.

## Why this exists

Documentation assistants fail in two ways: they invent answers, and they give answers nobody can check. CiteDocs is built around the opposite rules:

- **Grounded:** the model only sees retrieved documentation chunks and is told to use nothing else.
- **Cited:** every answer lists the pages it relied on, and citations that point to chunks that were not retrieved are rejected.
- **Honest:** if the best match is not similar enough, the service answers "I don't know" **without calling the LLM**.
- **Measured:** `python -m eval.run` reports retrieval hit rate, citation accuracy, "I don't know" accuracy and latency on a labelled question set.

The bundled corpus is 20 pages of the Kubernetes documentation (see [Credits](#credits)), but the service works on any pages you put in `data/docs/`.

## Project status

| Area | State |
|---|---|
| Ingestion, retrieval, API (`/ask`, `/summarize`, `/sources`, `/health`) | Done |
| Offline test suite (139 tests, 97% coverage) and linting | Done |
| Evaluation harness, 30-question set and results | Done (see [Evaluation](#evaluation)) |
| Dockerfile and Docker Compose | Included |
| CI, CodeQL, Dependabot | Included (see the badges above) |

## Quick start

Requires Python 3.11+ and a free [Groq](https://console.groq.com) API key.

```bash
git clone https://github.com/HajiraS/CiteDocs.git && cd CiteDocs
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
printf 'GROQ_API_KEY=\nGROQ_MODEL=openai/gpt-oss-120b\n' > .env   # then paste your key after GROQ_API_KEY=
python -m app.ingest                                              # builds the index; downloads the embedding model once
uvicorn app.main:app --port 8000
```

Then ask a question:

```bash
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Which port range is used for NodePort Services by default?"}'
```

`.env` is git-ignored. Never commit real keys. `GROQ_MODEL` can be any chat model on your Groq account; model IDs change, so check Groq's model list if you get a 404.

### With Docker

Docker Desktop (or any Docker engine with Compose) must be running, and `.env` must exist as above.

```bash
docker compose build
docker compose run --rm app python -m app.ingest   # builds the index into a named volume
docker compose up -d                               # http://localhost:8000
```

The image uses CPU-only PyTorch, runs as a non-root user and bakes in the embedding model, so it starts without network access. `data/docs` is mounted read-only and the index lives in a Docker volume.

## Architecture

```mermaid
flowchart LR
  subgraph Ingest["Ingest: python -m app.ingest"]
    D["data/docs/*.md<br/>front matter: source_url, title"] --> P["Parse and chunk<br/>tokens + overlap"]
    P --> E1["Embed title + text<br/>MiniLM, local"]
    E1 --> I[("index/<br/>FAISS + chunks.json + meta.json")]
  end
  subgraph Query["Query path"]
    C["Client"] --> API["FastAPI<br/>validate input, rate limit"]
    API --> R["Retriever<br/>embed question, top-k cosine"]
    I --> R
    R --> T{"best score >= threshold?"}
    T -- no --> N["answered=false<br/>no LLM call"]
    T -- yes --> G["Groq LLM<br/>context-only prompt, JSON"]
    G --> V{"valid JSON and cited IDs were retrieved?"}
    V -- "no: retry once" --> G
    V -- "still no" --> N
    V -- yes --> A["answer + citations + confidence"]
  end
```

**Ingestion** reads local `.md` / `.txt` files only (no scraping), splits each page into overlapping token windows, embeds each chunk locally and writes a FAISS index to `./index/`.

**Querying** embeds the question, finds the top-k chunks by cosine similarity and compares the best score with a threshold. Below it, the service returns `answered=false`. Above it, the chunks go to Groq with a prompt that restricts the answer to that context and requires JSON naming the chunk IDs used. The reply is validated with Pydantic, and its chunk IDs are checked against the chunks that were actually retrieved.

### Project layout

```
app/        config, ingestion, retrieval, LLM client, API, validation, rate limiting
eval/       evaluation harness (run.py), question set, helper scripts, saved runs
tests/      offline tests (fake embedder and fake LLM, real FAISS index)
data/docs/  documentation pages with front matter
```

## Adding documentation

1. Save each page as a `.md` or `.txt` file in `data/docs/`. Every file must start with front matter containing the page's `source_url` and `title`:

   ```markdown
   ---
   source_url: https://kubernetes.io/docs/concepts/workloads/controllers/deployment/
   title: "Deployments"
   ---
   Page text starts here...
   ```

   Quote any title that contains a colon, or the YAML parser will reject it.

2. Check the files. This reports every problem at once (missing front matter, bad or duplicate URLs, empty or very short pages, pasted HTML) and builds nothing:

   ```bash
   python -m app.ingest --validate
   ```

3. Build the index with `python -m app.ingest`. It validates first, prints chunks per document and the total, and lists pages worth a manual look (a single chunk, or far more chunks than the rest). Re-run it whenever the files change. The index records which embedding model built it, and the service refuses to load an index built with a different one.

Use public documentation you are allowed to copy, and check the publisher's terms before committing page text to a public repository.

## API

### `POST /ask`

```bash
curl -s -X POST localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How many old ReplicaSets does a Deployment keep by default?"}'
```

Response shape:

```json
{
  "answer": "<text, or the I-don't-know message>",
  "citations": [{"title": "<page title>", "source_url": "<page url>", "snippet": "<up to ~300 chars>"}],
  "confidence": 0.0,
  "answered": true
}
```

<!-- Paste a real response from your own run here, e.g. the output of the curl above piped through `python -m json.tool`. -->

`confidence` is the best retrieval similarity clamped to [0, 1]. It measures how close the question is to the docs. It is not a calibrated probability that the answer is correct.

### `POST /summarize`

```bash
curl -s -X POST localhost:8000/summarize \
  -H 'Content-Type: application/json' \
  -d '{"topic": "Network policies"}'
```

Returns `topic`, 3 to 5 `bullets`, `citations`, `confidence` and `answered`. It uses the same retrieval, threshold and grounding rules as `/ask`. When it cannot answer, `bullets` is empty and `message` explains why.

### `GET /sources` and `GET /health`

```bash
curl -s localhost:8000/sources   # indexed documents with chunk counts
curl -s localhost:8000/health    # {"status": "ok" | "degraded", "index_loaded": bool, "chunks": int}
```

If the index or the Groq settings are missing, the service still starts: `/health` reports `"status": "degraded"` and the affected endpoints return a clear 503.

### Errors

| Status | When |
|---|---|
| 200 with `answered: false` | Nothing in the docs matches well enough, or the model's output stayed invalid after one retry |
| 422 | Empty question, only whitespace or control characters, or longer than `MAX_QUESTION_LENGTH` |
| 429 | Rate limit exceeded; includes a `Retry-After` header |
| 503 | Index not loaded, Groq not configured, or Groq unavailable after retries |

### Rate limiting and proxies

The limiter is in memory, per process, and keyed on the client address. Directly exposed, that is the caller's IP. Behind Docker networking or a reverse proxy it is the proxy's IP, so all users would share one bucket. Set `TRUST_PROXY_HEADERS=true` only when exactly one trusted proxy sits in front and sets `X-Forwarded-For`; the service then uses the last entry of that header, since earlier entries can be forged by the client. With the default (`false`) the header is ignored. Running several worker processes gives each its own counter.

## Configuration

All settings are environment variables (or entries in `.env`).

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | none | Groq API key (required for answers) |
| `GROQ_MODEL` | none | Groq chat model ID (required for answers) |
| `TOP_K` | 8 | Chunks retrieved per question |
| `SIMILARITY_THRESHOLD` | 0.30 | Minimum best similarity to call the LLM |
| `CHUNK_TOKENS` | 160 | Chunk size, in embedding-model tokens (the model reads at most 256) |
| `CHUNK_OVERLAP` | 40 | Tokens shared by neighbouring chunks |
| `MAX_QUESTION_LENGTH` | 500 | Longest accepted question or topic, in characters |
| `RATE_LIMIT_PER_MINUTE` | 20 | Requests per minute per client IP on `/ask` and `/summarize` |
| `TRUST_PROXY_HEADERS` | false | Use the last `X-Forwarded-For` entry as the client address. Enable only behind exactly one trusted reverse proxy |
| `LLM_TIMEOUT_SECONDS` | 20 | Per-request timeout for Groq |
| `LLM_MAX_RETRIES` | 3 | Retries with backoff on timeouts, 429s and 5xx errors |
| `DOCS_DIR` | `data/docs` | Where ingestion reads pages from |
| `INDEX_DIR` | `index` | Where the index is written and loaded from |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |

## Tests

```bash
ruff check .
pytest
```

The tests run offline and need no API key. They use a deterministic fake embedder over a tiny corpus and a scripted fake LLM, with a real FAISS index. They cover chunking, the threshold fallback, citation validation, the invalid-JSON retry, input validation, rate limiting, Groq backoff, docs validation and the API endpoints. CI runs them on Python 3.11 and 3.12 without downloading PyTorch.

Code that needs a model download or a live network call (the real embedding model and the Groq network path) is not covered by unit tests. The evaluation exercises it.

## Evaluation

`eval/questions.jsonl` holds 30 labelled questions, one JSON object per line:

- **20 answerable:** each carries the `expected_source_url` of the single page that answers it.
- **5 off-topic:** nothing to do with the docs (`expected_source_url` is `null`).
- **5 near misses:** they sound like Kubernetes questions but no page answers them (for example, how to taint a node or use `kubectl top`).

The answerable and near-miss questions were drafted by an AI assistant from the page text, with one answer sentence per question checked against the pages by script, and are not independently audited. See [eval/WRITING_QUESTIONS.md](eval/WRITING_QUESTIONS.md) for how the set is built and checked.

```bash
python -m eval.run --check     # validate the questions against data/docs (no model or key)
python -m eval.run --no-llm    # retrieval only, no Groq key needed
python -m eval.run --delay 20  # full run; --delay spaces out Groq calls for free-tier limits
python -m eval.run --help      # threshold, chunk-size and top-k sweeps and other options
python -m eval.evidence_check  # does a retrieved chunk contain the sentence that answers each question?
```

### Results

Run in December 2026 on a laptop with `openai/gpt-oss-120b` on Groq's free tier, 20 Kubernetes pages (989 chunks of 160 tokens, 40 overlap), threshold 0.30. 25 LLM calls per run, no failures.

| Setting | Right page retrieved | Correct citation | Correct "I don't know" | Avg latency |
|---|---|---|---|---|
| top-k 4 | 20/20 | 19/20 | 10/10 | 1.3 s |
| **top-k 8 (default)** | 20/20 | 20/20 | 10/10 | 1.6 s |

Retrieval-only chunk-size sweep (top-k 4, no LLM):

| Chunk tokens | Chunks | Right page in top 4 |
|---|---|---|
| 120 | 1,480 | 20/20 |
| **160** | 989 | 20/20 |
| 200 | 747 | 19/20 |

What the numbers show:

- **The threshold only stops off-topic questions.** They scored 0.09 to 0.18 at best and never reach the model. Near-miss questions scored 0.53 to 0.69, inside the 0.46 to 0.82 range of real questions, so no similarity threshold can separate them. They were refused by the grounded prompt: all 5 returned "I don't know".
- **Hit rate can hide a miss.** At top-k 4, the Job page was retrieved but the chunk holding the answer was not, and the model correctly refused (a false refusal). `eval.evidence_check` measures this at chunk level: the answer sentence was in the top 4 chunks for 18 of 20 questions and within the top 8 for all 20. Raising `TOP_K` to 8 fixed it without any near miss being answered.

How to read them:

- This is a small set (one answerable question is 5 percentage points) and a single run per setting. The model is a reasoning model, so results can differ slightly between runs.
- Chunk size and top-k were chosen using these same 30 questions, so the numbers show the configuration works on this set, not how it will perform on unseen questions.
- A citation counts as correct when the cited page matches the expected page; the harness does not grade the wording of the answer. A refusal counts as correct when `answered` is false, whatever the reason.

## Design decisions

- **Refuse before calling the model.** A low retrieval score means the docs likely do not cover the question, so the service answers "I don't know" without spending an LLM call or inviting a guess.
- **Validate citations.** The model must name the chunk IDs it used, and IDs that were not retrieved are rejected. An invalid reply is retried once, then treated as "I don't know".
- **Local embeddings.** MiniLM runs on the CPU, so indexing needs no API key and no document text leaves the machine. Only the retrieved chunks are sent to Groq.
- **Small chunks.** MiniLM reads at most 256 tokens, so 500-token chunks silently lose their second half. 160 tokens fits with room to spare and retrieved more precisely than 200 in the sweep above.
- **No scraping.** Ingestion reads only files you put in `data/docs/`.

## Limitations

- The corpus (20 pages) and the evaluation set (30 questions) are small and hand-built.
- `confidence` is a retrieval signal, not a probability that the answer is correct.
- The rate limiter is per process and in memory, and there is no authentication, so this is not production-ready as is.
- Each question is expected to be answered by one page; questions that combine several pages are not evaluated.
- The service answers from the documents you provide. If they are out of date, so are the answers.
- Latency depends on Groq's free-tier limits and the model chosen.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `command not found: python` (or `pytest`, `ruff`) | The virtual environment is not active in this terminal. Run `source .venv/bin/activate`. |
| `invalid front matter (mapping values are not allowed here ...)` | A front-matter line is malformed. Check for a missing space after a colon, a hidden non-breaking space from copy and paste, or an unquoted title containing `:`. `head -5 file.md \| cat -vet` shows hidden characters. |
| Ingest warns `CHUNK_TOKENS=... exceeds the embedding model's limit of 256 tokens` | The end of each chunk is not reflected in its embedding. Use `CHUNK_TOKENS=200` or smaller (the default is 160). |
| `/health` says `"status": "degraded"` | The index has not been built (run `python -m app.ingest`) or `GROQ_API_KEY` / `GROQ_MODEL` are not set. |
| Groq call fails with HTTP 404 | `GROQ_MODEL` is not available to your key. List the models your key can use with `python -c "import groq; print(*sorted(m.id for m in groq.Groq().models.list().data), sep='\n')"` after exporting `GROQ_API_KEY`. |
| Groq call fails with `RateLimitError` | Free-tier limits are per model and per minute. Raise `--delay` (for example `--delay 20`) or pick a model with higher limits. Reasoning models spend extra output tokens, so prefer a plain chat model if you hit limits. |
| `Cannot connect to the Docker daemon` | Docker Desktop is not running. Start it (`open -a Docker` on macOS) and wait until `docker info` works. |
| `git push` is rejected with "fetch first" | The remote has commits you do not have. Run `git pull --rebase origin main`, then push again. Never force-push. |

## Credits

Documentation excerpts in `data/docs/` are © The Kubernetes Authors, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from <https://kubernetes.io/docs/>. Copied from the live site; formatting changed.

## License

The code in this repository is released under the [MIT License](LICENSE). The documentation excerpts keep their own license, as stated above.
