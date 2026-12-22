# Kubernetes Docs RAG Service

A question-answering service over 11 pages of the Kubernetes documentation. It scrapes and cleans the pages, indexes them for search, and answers questions **only from that content, with page and section references**. Questions the docs don't cover are refused with a clear `refused: true` signal.

**Demo video:** _add your video link here_

## Results at a glance

Evaluated on 20 labelled questions (15 in-scope, 5 out-of-scope). Details are in [Evaluation](#evaluation).

| Metric | Result |
|---|---|
| Retrieval: correct page in the top 5 (Hit@5) | **15/15 (100%)** |
| Recall@5 / Precision@5 | **0.967 / 0.960** |
| Out-of-scope questions correctly refused | **5/5 (100%)** |
| In-scope questions wrongly refused | **0/15 (0%)** |

## Quick start (with uv)

This project uses [uv](https://docs.astral.sh/uv/) for Python and dependency management. `uv sync` installs the exact versions pinned in `uv.lock`, and downloads the right Python version (3.12) automatically if you don't have it.

### 1. Install uv (one time)

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Close and reopen the terminal, then check it with `uv --version`.

### 2. Clone the project, create the virtual environment and install dependencies

```bash
git clone https://github.com/CodeWithDarshan04/kubernetes-rag-assistant.git
cd kubernetes-rag-assistant
```

Choose **one** of the two options below. Both create a virtual environment in a `.venv` folder inside the project and install all dependencies into it.

**Option A (recommended): `uv sync`**

```bash
uv sync
```
This single command creates `.venv` (with Python 3.12, from `.python-version`) and installs the exact versions pinned in `uv.lock`.

**Option B: from `requirements.txt`**

```bash
uv venv                               # 1. create the virtual environment (.venv)
uv pip install -r requirements.txt    # 2. install requirements.txt into it
```

The first install takes a few minutes because of PyTorch.

**Activating the environment (optional):** `uv run <command>` always uses `.venv` automatically, so you don't need to activate it. To run commands without the `uv run` prefix, activate it:

```powershell
.venv\Scripts\activate            # Windows PowerShell
```
```bash
source .venv/bin/activate          # macOS / Linux
```

**Adding a new package later:** run `uv add <package-name>`. This installs it and records it in `pyproject.toml` and `uv.lock`. To import every package from `requirements.txt` into `pyproject.toml`, run `uv add -r requirements.txt`.

### 3. Add your Gemini API key

Get a free key at <https://aistudio.google.com/apikey>, then:

```powershell
Copy-Item .env.example .env     # Windows PowerShell
notepad .env
```
```bash
cp .env.example .env            # macOS / Linux
nano .env
```
Replace `your-api-key-here` with your key and save. That is the only required setting.

### 4. Scrape and index the docs (run once, in this order)

```bash
uv run python -m src.scraping.scraper     # downloads + cleans the pages -> data/processed/pages.jsonl
uv run python -m src.database.indexer     # chunks + embeds them         -> chroma_db/
```
Expected scraper summary: 13 URLs, 1 duplicate skipped, 11 pages saved, 1 failed (the deliberate 404).
The first indexer run downloads the embedding model (~130 MB). Run the indexer again and every page is logged as `SKIP ... (unchanged)`, which shows that re-indexing creates no duplicates.

### 5. Start the API (terminal 1)

```bash
uv run uvicorn src.api.main:app
```
Open <http://127.0.0.1:8000/docs> to try `/ask` in the browser. Keep this terminal running.

### 6. Start the UI (terminal 2)

```bash
cd kubernetes-rag-assistant
uv run streamlit run ui/app.py
```
The UI opens at <http://localhost:8501>. Try "How do I roll back a Deployment?" (answered with sources) and "What is the capital of France?" (refused).

### 7. Tests and evaluation (optional)

```bash
uv run pytest -q                                          # 23 unit tests, offline, no API key needed
uv run python -m evaluation.evaluate_ragas --skip-ragas   # retrieval + refusal metrics, no LLM calls
uv run python -m evaluation.evaluate_ragas --delay 2     # full evaluation incl. RAGAS (uses Gemini)
```

### Command summary

| Step | Command |
|---|---|
| Create venv + install dependencies | `uv sync`  (or `uv venv` then `uv pip install -r requirements.txt`) |
| Scrape pages | `uv run python -m src.scraping.scraper` (add `--force` to refetch) |
| Build / update index | `uv run python -m src.database.indexer` (add `--rebuild` to start fresh) |
| Run API | `uv run uvicorn src.api.main:app` |
| Run UI | `uv run streamlit run ui/app.py` |
| Run tests | `uv run pytest -q` |
| Run evaluation | `uv run python -m evaluation.evaluate_ragas` |

<details>
<summary>Without uv (plain pip)</summary>

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Then run the same commands without the `uv run` prefix.
</details>

## How it works

```
urls.txt ─► scraper ─► pages.jsonl ─► chunker + indexer ─► ChromaDB
                                                              │
Streamlit UI ─► FastAPI /ask ─► hybrid search ─► Gate 1: similarity ─► Gemini ─► Gate 2: INSUFFICIENT_CONTEXT ─► answer + sources
```

### 1. Collect and clean (`src/scraping/scraper.py`)
- **Duplicate URL:** URLs are normalised (lowercase host, `#fragment` removed, trailing slash added), so `…/service` and `…/service/#defining-a-service` count as one page. The skipped duplicate is logged.
- **Broken URL:** the 404 page is logged and counted as failed. One bad page never stops the run.
- **Polite:** obeys `robots.txt`, waits 1 second between requests, and caches raw HTML in `data/raw_html/`, so re-runs don't refetch. `--force` refetches.
- **Cleaning:** keeps only the article body. Navigation, sidebars, banners, footers, breadcrumbs and feedback widgets are removed. Headings, lists, tables (as Markdown), notes and code blocks are kept.
- **Code is exact:** code is copied character-for-character from `<pre>`, so indentation and blank lines are unchanged.

### 2. Index (`src/database/chunker.py`, `src/database/indexer.py`)
- Chunks follow headings, and each chunk stores its `source_url`, `page_title` and `section_heading`.
- **A code example is never split.** It always stays whole in one chunk, together with the sentence that introduces it.
- **No duplicates on re-run:** each page's content hash is saved in `data/index_manifest.json`. An unchanged page is skipped. For a changed page, all its old chunks are deleted, then the new ones are inserted.

### 3. Answer (`src/rag/service.py`, `src/api/main.py`)
- **Hybrid search:** semantic search (embeddings) is combined with keyword search (BM25), so exact terms like `maxUnavailable` are found too.
- **Gate 1 (no LLM call):** if no retrieved chunk is similar enough (`SIMILARITY_THRESHOLD`, default 0.60), the question is refused immediately.
- **Gate 2 (LLM):** Gemini gets only the retrieved chunks and must answer from them with citations `[1]`, `[2]`, or reply `INSUFFICIENT_CONTEXT`, which becomes a refusal.
- Only the sources the answer actually cites are returned.

### 4. Measure (`evaluation/evaluate_ragas.py`)
Runs a labelled question set and reports retrieval accuracy, refusal accuracy and every failure. See [Evaluation](#evaluation).

### 5. Interface (`ui/app.py`)
A Streamlit page that calls the API and shows the answer, its sources, or a clear "refused" message. It contains no RAG logic.

## API

**`POST /ask`**

```json
// request
{ "question": "How do I roll back a Deployment?" }

// response
{
  "answer": "Use `kubectl rollout undo deployment/nginx-deployment` ... [1]",
  "refused": false,
  "sources": [
    { "url": "https://kubernetes.io/docs/concepts/workloads/controllers/deployment/",
      "title": "Deployments", "section": "Rolling Back a Deployment", "score": 0.84 }
  ],
  "refusal_reason": null,
  "top_score": 0.84
}
```

A refused question returns `"refused": true`, an empty `sources` list, and `refusal_reason` set to `low_similarity` (gate 1) or `insufficient_context` (gate 2).

**`GET /health`** returns the service status, the ChromaDB connection state and the number of indexed chunks.

| Problem | Status | `error` |
|---|---|---|
| Empty, whitespace-only, over 1000 characters, or missing question | 422 | `validation_error` |
| Database missing or empty | 503 | `vector_store_unavailable` |
| Gemini failure, timeout or missing key | 502 | `llm_error` |
| Anything unexpected | 500 | `internal_error` (no stack trace or secrets exposed) |

## Stack and why

| Part | Choice | Why |
|---|---|---|
| Language / API | Python, FastAPI, Pydantic v2 | Best RAG and scraping ecosystem. FastAPI gives input validation, automatic `/docs` and easy testing. |
| Scraping | requests + BeautifulSoup | The pages are static HTML, so no browser is needed. `urllib.robotparser` handles `robots.txt`. |
| Embeddings | `BAAI/bge-small-en-v1.5` (local) | Free, runs on CPU with no API key, and is reproducible on any machine. Strong retrieval quality for its size. |
| Vector database | ChromaDB | Runs inside the app with no server to set up. Saves to disk and supports the metadata filters used to replace a changed page's chunks. |
| LLM | Google Gemini (`gemini-2.5-flash` by default, set via `LLM_MODEL`) | Fast, has a free tier, and follows "answer only from context" instructions well. Runs at temperature 0. |
| UI | Streamlit | A working UI in about 100 lines that only calls the API. |

## Evaluation

**Dataset:** `evaluation/ragas_eval_dataset.json` contains 15 in-scope questions covering every topic in the scraped pages (workloads, Pods, Deployments, Services, ConfigMaps, Secrets, probes) and 5 out-of-scope questions. Four of these are clearly unrelated; one is a near-miss (Docker Swarm networking) to test gate 2. Each question lists its expected source page(s) and a reference answer.

**Run it:**
```bash
uv run python -m evaluation.evaluate_ragas --skip-ragas            # retrieval + refusal, fast, no LLM
uv run python -m evaluation.evaluate_ragas --delay 7               # full run incl. RAGAS answer-quality scores
uv run python -m evaluation.evaluate_ragas --dataset my_qs.json    # run any other labelled question file
```
Reports, including a failure list, are saved to `evaluation/results/` (`.md`, `.json`, `.csv`).

**Results** (top-k 5, threshold 0.60, LLM `gemini-3.5-flash-lite`):

| Metric | Result |
|---|---|
| Hit@5 | 15/15 (100%) |
| Recall@5 / Precision@5 | 0.967 / 0.960 |
| Out-of-scope refused | 5/5 (100%). The Docker Swarm near-miss passed gate 1 and was caught by gate 2. |
| False refusals | 0/15 |
| RAGAS faithfulness / answer relevancy | 1.00 / 0.93 |
| RAGAS context recall / context precision | 0.96 / 0.69 |
| RAGAS answer correctness | 0.70 |

The RAGAS scores cover only 4–8 questions each. Most judge calls hit Gemini free-tier rate limits (429/503), and those are reported as errors, not as zero scores. The retrieval and refusal numbers cover all 20 questions.

## Project structure

```
src/
  config.py              all settings, overridable from .env
  scraping/scraper.py    fetch, dedupe, robots.txt, cache, clean
  database/chunker.py    heading-aware chunking, code blocks kept whole
  database/indexer.py    embeddings + idempotent ChromaDB indexing
  rag/hybrid.py          BM25 keyword search + rank fusion
  rag/service.py         retrieval, two refusal gates, Gemini client
  api/main.py            FastAPI app: /ask, /health, error handling
ui/app.py                Streamlit interface
evaluation/              labelled questions, evaluation script, results
tests/test_core.py       unit tests
urls.txt                 the pages to index
```

**Main settings** (`.env`): `GEMINI_API_KEY` (required), `LLM_MODEL`, `EMBEDDING_MODEL`, `TOP_K` (5), `SIMILARITY_THRESHOLD` (0.60), `CHUNK_SIZE` (1200 characters), `CHUNK_OVERLAP` (150).

## Known limitations

- Only the 11 pages in `urls.txt` are indexed, so general Kubernetes questions outside them are refused.
- The similarity threshold was tuned on 20 questions and may need adjusting for very different question styles.
- On the Gemini free tier, heavy use can hit rate limits. The API then returns a clean 502 instead of an answer.
- The keyword index is held in memory. That's fine for this size, but not for millions of chunks.
- A page removed from `urls.txt` stays indexed until `uv run python -m src.database.indexer --rebuild`.

## What I would improve

- Add a reranker model over the top 20 results for better precision.
- Retry Gemini rate-limit errors with backoff, and cache repeated questions.
- Add Docker / docker-compose for one-command startup, and CI that runs the tests on every push.
- Add authentication and rate limiting before any public deployment.
- Grow the evaluation set.

## AI tools used

- **Claude (Anthropic):** helped generate the initial code structure, suggested fixes, and helped write this README.
- **Gemini:** used inside the app to generate answers and as the RAGAS judge.

I reviewed, ran and tested all of the code, and I understand how each part works.
