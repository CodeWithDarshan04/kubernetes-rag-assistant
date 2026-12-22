# Kubernetes Docs RAG Service

A small question-answering service over the Kubernetes documentation pages listed in `urls.txt`. It scrapes and cleans the pages, indexes them in ChromaDB, and answers questions with Gemini using **only** the retrieved docs. If the docs don't contain the answer, it refuses.

```
urls.txt ─► src/scraping/ ─► data/processed/pages.jsonl ─► src/database/ (chunk + index) ─► chroma_db/
                                                                                                 │
      ui/app.py (Streamlit) ─► src/api/main.py (/ask) ─► src/rag/service.py: retrieve ─► Layer 1 ─► Gemini ─► Layer 2 ─► answer + sources
```

**Demo video:** _add your video link here_ (scraping → indexing → answers with sources → a refused question)

## Quick start

Requires Python 3.11+. The first run downloads the embedding model (~130 MB) from Hugging Face. No key is needed for that.

**Primary setup (using `requirements.txt`):**

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env              # Windows PowerShell: Copy-Item .env.example .env
# edit .env and set GEMINI_API_KEY  (free key: https://aistudio.google.com/apikey)

python -m src.scraping.scraper        # 1. fetch + clean -> data/processed/pages.jsonl
python -m src.database.indexer        # 2. chunk + embed -> chroma_db/
uvicorn src.api.main:app --reload     # 3. API on http://127.0.0.1:8000  (docs at /docs)
streamlit run ui/app.py               # 4. UI (second terminal)
```

**Optional — with `uv` (reads the same `requirements.txt`):**

```bash
uv pip install -r requirements.txt
```
Then prefix the same four commands with `uv run` (e.g. `uv run uvicorn src.api.main:app --reload`).

### Ask a question

```bash
curl -s -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How do I roll back a Deployment?"}'
```

PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType 'application/json' `
  -Body '{"question": "How do I roll back a Deployment?"}'
```

Response:

```json
{
  "answer": "Use `kubectl rollout undo deployment/nginx-deployment` ... [1]",
  "refused": false,
  "sources": [
    {"url": "https://kubernetes.io/docs/concepts/workloads/controllers/deployment/",
     "title": "Deployments", "section": "Rolling Back a Deployment", "score": 0.84}
  ],
  "refusal_reason": null,
  "top_score": 0.84
}
```

`refusal_reason` (`low_similarity` / `insufficient_context`) and `top_score` are extra fields beyond the required schema. They show which refusal layer fired. The `[n]` citations in the answer point at `sources[n-1]`.

### Tests and evaluation

```bash
pytest -q                                        # 23 unit tests, no network / model / API key needed
python -m evaluation.evaluate_ragas --delay 0.5  # full RAGAS + retrieval + refusal evaluation
python -m evaluation.evaluate_ragas --skip-ragas # fast retrieval + layer 1 refusal check
python -m evaluation.evaluate_ragas --threshold 0.65  # try a different threshold
```

## Project layout

| Path | What it does |
|---|---|
| `src/config.py` | Every setting in one place, each overridable from env / `.env` |
| `src/scraping/scraper.py` | URL normalisation + dedupe, robots.txt, rate limiting, HTML cache, Docsy cleaning → `pages.jsonl` |
| `src/database/chunker.py` | Heading-aware chunking that never splits a fenced code block |
| `src/database/indexer.py` | Local embeddings (`EMBEDDING_MODEL` from `.env`) + idempotent Chroma upserts driven by `index_manifest.json` |
| `src/rag/service.py` | Retrieval, two-layer refusal, Gemini prompt + client |
| `src/api/main.py` | FastAPI: `/health`, `/ask`, validation and error → status-code mapping |
| `ui/app.py` | Streamlit UI. Only calls the API, no RAG logic |
| `evaluation/` | Labeled dataset (`ragas_eval_dataset.json`), `evaluate_ragas.py`, and generated reports in `evaluation/results/` |
| `tests/test_core.py` | URL dedupe, HTML cleaning, code-block integrity, indexer idempotency, API errors, refusal gates |

## How each requirement is met

### 1. Collect and clean (`src/scraping/scraper.py`)

- **Dedupe:** `normalize_url` lowercases scheme/host, drops `#fragment`, and adds a trailing slash to directory-style paths. `…/service` and `…/service/#defining-a-service` therefore collapse to one URL, and the skipped duplicate is logged.
- **Politeness:** `robots.txt` is fetched once per host with the custom `User-Agent` and checked with `urllib.robotparser.can_fetch`. Requests to the network are spaced by `RATE_LIMIT_SECONDS` (1.0 s). Cache hits are not delayed.
- **Cache:** raw HTML goes to `data/raw_html/<sha256(url)>.html`, and re-runs read from it. Use `--force` to refetch.
- **Errors:** 404s, timeouts and connection errors are logged per URL and counted. One bad page never stops the batch. A summary prints at the end (total, duplicates, robots-disallowed, fetched, cached, failed).
- **Cleaning:** the scraper takes `.td-content` (falling back to `<main>`) and removes sidebars, TOC, breadcrumbs, edit links, feedback widgets, banners, scripts and styles. It keeps h1–h4 (as section boundaries), paragraphs, nested lists, tables (as Markdown tables), callouts (as `>` quotes) and `<pre><code>` blocks. Code text comes from `get_text()` on the `<pre>`, so highlighted `<span>`s are joined with whitespace, indentation and blank lines unchanged. The language comes from `class="language-yaml"`.
- **Output:** one JSON line per page with `url`, `title`, `content_hash` (SHA-256 of the cleaned title + sections), and `sections: [{heading, content}]`.

### 2. Index (`src/database/chunker.py`, `src/database/indexer.py`)

- Chunks never cross a heading. Within a section, text is split into paragraphs and **fenced code blocks, which are atomic units**. A code block is never split, even when it is longer than `CHUNK_SIZE`. A short paragraph right before a code block (e.g. "The following manifest creates…") is glued to it, so they are retrieved together. Overlap only carries prose, never partial code.
- Each chunk's text starts with `Page Title > Section` to give short chunks context. Metadata: `source_url`, `page_title`, `section_heading`, `chunk_index`.
- IDs: `sha256(url | heading | chunk_index)`. They are deterministic, so re-indexing the same content gives the same IDs.
- **Idempotency** (`index_manifest.json`):
  - same URL + same hash → skip (no embedding work)
  - new URL → insert
  - same URL + new hash → `collection.delete(where={"source_url": url})`, then insert, then update the manifest

  A page is also re-indexed if the manifest says "indexed" but Chroma doesn't actually hold its chunks (e.g. someone deleted `chroma_db/`). The manifest is written atomically after every page, so stopping the run halfway is safe.
- `--rebuild` drops the collection and manifest.

### 3. API and RAG (`src/api/main.py`, `src/rag/service.py`)

| Situation | Status | Body |
|---|---|---|
| empty / whitespace / > 1000 chars / missing / wrong type | 422 | `{"error": "validation_error", "message": "question: …"}` |
| Chroma missing, unreadable or empty | 503 | `vector_store_unavailable` |
| Gemini failure, timeout, or no `GEMINI_API_KEY` | 502 | `llm_error` (exception class only, never the raw message or key) |
| anything else | 500 | generic message, stack trace only in server logs |

**Two-layer refusal:**
1. **Threshold gate:** `similarity = 1 - cosine_distance`. If no retrieved chunk reaches `SIMILARITY_THRESHOLD`, the service refuses without calling the LLM. This step is cheap and deterministic.
2. **Prompt gate:** The configured LLM (`LLM_MODEL` in `.env`) gets only the chunks that passed (numbered `[1]…[n]`). The system prompt says to answer only from them, cite, keep YAML verbatim, and otherwise reply exactly `INSUFFICIENT_CONTEXT`, which the service turns into a refusal. Temperature is 0, and thinking budget is disabled on supported Flash models to keep latency low.

Layer 2 catches near-miss questions (Helm, Docker Swarm) that look similar to the docs but aren't answered by them.

## Tuning the similarity threshold

Local embedding models can return fairly high cosine scores even for loosely related text, so the threshold should come from data, not a guess. The default `0.60` is a starting point. After indexing:

```bash
python -m evaluation.evaluate_ragas --skip-ragas
```

The report prints the **lowest in-scope top score** and the **highest out-of-scope top score**. Set `SIMILARITY_THRESHOLD` in `.env` between them, favouring the lower side, since layer 2 still catches what layer 1 lets through. False refusals hurt more than an extra LLM call.

## Stack and why

| Layer | Choice | Why |
|---|---|---|
| Language / API | Python 3.11+, FastAPI, Pydantic v2, Uvicorn | Python has the best RAG / scraping ecosystem. FastAPI gives typed request validation (clean 422s), automatic `/docs`, and simple dependency injection for tests. |
| Scraping | `requests` + BeautifulSoup + `urllib.robotparser` | The pages are server-rendered Hugo/Docsy HTML, so no headless browser is needed. `robotparser` is the standard-library way to obey `robots.txt`. |
| Embeddings | `BAAI/bge-small-en-v1.5` (sentence-transformers, local) | Free, no API key, runs on CPU, and is reproducible on a clean machine. Strong for its size on English retrieval benchmarks, and 384-dimension vectors keep the index small. |
| Keyword search | Pure-Python BM25 + Reciprocal Rank Fusion (`src/rag/hybrid.py`) | Exact Kubernetes terms (`maxUnavailable`, `kubernetes.io/tls`) are matched more reliably by keywords than by embeddings. No extra dependency. |
| Vector database | ChromaDB (persistent, cosine) | Embedded, so there's no server to run. It persists to `./chroma_db`, supports metadata filters (`where={"source_url": ...}`), which the "replace changed pages" logic needs, and is one of the databases the brief lists. |
| LLM | Google Gemini `gemini-2.5-flash` via `google-genai` | Fast and cheap with a free tier, good at following "answer only from context" instructions. Temperature 0 and thinking disabled keep answers deterministic and quick. Any LLM can be swapped in behind `generate()`. |
| UI | Streamlit | A usable UI in about 100 lines that only calls the API, as the brief asks. |
| Evaluation | Custom retrieval/refusal metrics + RAGAS | Retrieval accuracy and refusal accuracy are what the brief asks for. RAGAS adds answer-quality scores (faithfulness, correctness). |

### Design trade-offs

- **Embeddings are computed in our code, not by a Chroma embedding function:** we control normalisation and the BGE query prefix, and tests can inject a fake embedder.
- **Character-based chunks (1200 chars ≈ 300 tokens):** simple and inside bge's 512-token limit for normal chunks. A very long code block can exceed it; the embedding then sees only its start, but the full block is still stored and sent to the LLM.
- **Two refusal layers:** a similarity threshold (cheap, no LLM call) plus a strict prompt that must return `INSUFFICIENT_CONTEXT`. The threshold is deliberately lenient (0.60) so that unseen in-scope questions aren't falsely refused; layer 2 catches near-misses such as Docker Swarm questions.
- **Sync FastAPI endpoints:** embedding and the Gemini SDK are blocking calls, so plain `def` handlers run in FastAPI's threadpool and don't block the event loop.

## Live-modification cheat sheet

| Change | Where |
|---|---|
| Chunk size / overlap / top-k / threshold / model | `.env` or `src/config.py` |
| What counts as page chrome | `NOISE_SELECTORS` in `src/scraping/scraper.py` |
| How a tag becomes Markdown | `_convert_html()` in `src/scraping/scraper.py` |
| Code-block pairing rule | `INTRO_MAX_CHARS`, `_attach_intro_to_code()` in `src/database/chunker.py` |
| Prompt / refusal wording | `SYSTEM_PROMPT` in `src/rag/service.py`, `REFUSAL_MESSAGE` in `src/config.py` |
| Status-code mapping | exception handlers in `src/api/main.py` |
| Swap the LLM | implement `generate(system_prompt, prompt) -> str` and pass it to `RAGService(llm=...)` |

After changing scraping or chunking, re-run `uv run python -m src.scraping.scraper` and `uv run python -m src.database.indexer`. Pages whose content hash changed are replaced automatically. A chunking-only change keeps the same hashes, so use `--rebuild` for that.

## RAGAS Evaluation (`evaluation/evaluate_ragas.py`)

### Why RAGAS?
RAGAS (`ragas>=0.4.4`) measures both **retrieval quality** and **generation quality** end-to-end using an LLM judge and embeddings. In this project, it reuses the existing `RAGService` (`src/rag/service.py`), ChromaDB vector store, the configured local `EMBEDDING_MODEL`, and `GEMINI_API_KEY` + `LLM_MODEL` from `.env` (`google-genai` via `ragas.llms.llm_factory(..., adapter="instructor")`)—no OpenAI key or duplicate RAG pipeline is needed.

### Metrics Explained
| Metric | Type | What it measures |
| --- | --- | --- |
| **Faithfulness** | RAGAS | Whether every factual claim in the generated answer is supported by the retrieved context chunks (checks hallucinations). |
| **Answer Relevancy** | RAGAS | Whether the generated answer directly addresses the user's question. |
| **Context Precision** | RAGAS (`ContextPrecisionWithReference`) | Whether relevant retrieved chunks are ranked higher than irrelevant chunks relative to the reference answer. |
| **Context Recall** | RAGAS | Whether the retrieved contexts contain the information needed to produce the ground-truth answer. |
| **Answer Correctness** | RAGAS | Combined factual F1 and semantic similarity score comparing the generated answer against `ground_truth`. |
| **Recall@K** | Custom retrieval | Fraction of unique `expected_source` URLs retrieved in the top-K chunks. |
| **Precision@K** | Custom retrieval | Fraction of the top-K retrieved chunks whose URL belongs to `expected_source`. |
| **Refusal Accuracy** | Custom refusal | `(Correctly Refused Out-of-Scope / Total Out-of-Scope) * 100`. Reported separately alongside **False Refusals** on in-scope questions. |

### Dataset Structure (`evaluation/ragas_eval_dataset.json`)
20 labeled records grounded in the indexed `data/processed/pages.jsonl` Kubernetes documentation:
- **15 in-scope questions** (simple + moderate) covering Workloads, Pods, Controllers, Deployments, Services, ConfigMaps, Secrets, Liveness Probes, Readiness Probes, and Startup Probes.
- **5 out-of-scope questions**: `Who invented Python?`, `What is today's weather?`, `Who is the Prime Minister of India?`, `Explain machine learning.`, and an adjacent near-miss (`How do I create an overlay network in Docker Swarm mode?`).

Each record contains `id`, `topic`, `difficulty`, `in_scope`, `expected_refused`, `question`, `ground_truth`, and `expected_source`.

### How to Run
```bash
# Install dependencies from requirements.txt (includes jsonref for Gemini structured output)
pip install -r requirements.txt
# or with uv: uv pip install -r requirements.txt

# Full RAGAS + retrieval + refusal evaluation (saves JSON, CSV, and Markdown to evaluation/results/)
python -m evaluation.evaluate_ragas --delay 0.5

# Fast retrieval + Layer 1 refusal check (no Gemini calls)
python -m evaluation.evaluate_ragas --skip-ragas
```

Reports generated in `evaluation/results/`:
- `ragas_report.json` — full structured metrics, per-question outputs, errors, and failure analysis
- `ragas_results.csv` — flat per-question table
- `ragas_report.md` — readable summary report

### Evaluation results

Settings: `TOP_K=5`, `SIMILARITY_THRESHOLD=0.60`, embeddings `BAAI/bge-small-en-v1.5`, LLM and RAGAS judge `gemini-3.5-flash-lite` (set via `LLM_MODEL` in `.env`), 20 labelled questions (15 in-scope, 5 out-of-scope).
Run on 2026-12-22 with `python -m evaluation.evaluate_ragas --delay 7`. Full output: `evaluation/results/ragas_report.md` (also `.json` and `.csv`).

| Category | Metric | Result |
| --- | --- | --- |
| Retrieval | Hit@5 (an expected page in the top 5) | **15/15 (100%)** |
| Retrieval | Recall@5 / Precision@5 | **0.967 / 0.960** |
| Refusal | Out-of-scope correctly refused | **5/5 (100%)** |
| Refusal | False refusals (in-scope) | **0/15 (0%)** |
| RAGAS | Faithfulness | 1.000 (4 questions scored) |
| RAGAS | Answer relevancy | 0.932 (6 scored) |
| RAGAS | Context precision | 0.688 (4 scored) |
| RAGAS | Context recall | 0.964 (7 scored) |
| RAGAS | Answer correctness | 0.703 (8 scored) |

The retrieval and refusal numbers cover all 20 questions. The RAGAS scores cover only the questions the judge could grade: most judge calls hit Gemini free-tier limits (`429 RESOURCE_EXHAUSTED` / `503 UNAVAILABLE`), and those are listed as errors in the report rather than counted as zeros. Treat the RAGAS figures as indicative.

RAGAS uses Gemini as the judge, making several calls per question. On the Gemini free tier this can hit `429 RESOURCE_EXHAUSTED` / `503 UNAVAILABLE`. Those questions are reported as errors, never as zero scores, and the "Samples scored" column in the report shows how many questions each metric covers.

## Known limitations

- **Fixed page set:** only the 11 pages in `urls.txt` are indexed, so anything outside them is (correctly) refused, even basic Kubernetes questions they don't cover.
- **The threshold was tuned on a small labelled set (20 questions)**, so it may need adjusting for very different question styles.
- **Gemini free-tier limits:** under heavy use the API can return 429/503. The service returns a clean `502 llm_error` instead of crashing, but the answer is unavailable until the quota resets.
- **The BM25 index lives in memory** and is rebuilt from Chroma when the chunk count changes. That's fine for a few hundred chunks, but not for millions.
- **Removed pages stay indexed:** a page deleted from `urls.txt` keeps its chunks until `--rebuild`.
- **No conversation memory:** each question is answered on its own.

## What I would improve

- Add a cross-encoder reranker (e.g. `bge-reranker-base`) over the top 20 candidates to improve precision.
- Retry Gemini 429/503 errors with exponential backoff, and cache answers to repeated questions.
- Add `--prune` to remove chunks of pages no longer in `urls.txt`.
- Add a Dockerfile / docker-compose and a GitHub Actions workflow that runs the tests on every push.
- Add API authentication, rate limiting and request IDs in the logs for a public deployment.
- Grow the evaluation set and tune the threshold per question type.

## AI tools used

- **Claude (Anthropic)** helped generate the initial project structure and code suggested fixes, and helped write this README.
- _List any other AI assistants you used here (e.g. ChatGPT, Gemini) and what for._
- **Gemini `gemini-2.5-flash`** is used at runtime to generate answers and as the RAGAS judge model.

I reviewed, ran and tested all the code myself. I understand how every component works and can modify it live.
