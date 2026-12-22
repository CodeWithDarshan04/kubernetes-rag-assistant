"""Core unit tests. Run:  pytest -q

No network, no embedding model and no Gemini key needed: the RAG service and
embedder are replaced by small fakes.
"""

from __future__ import annotations

import hashlib

import pytest
from fastapi.testclient import TestClient

from src.database.chunker import chunk_page, fences_balanced, split_units
from src.scraping.scraper import extract_page, load_urls, normalize_url

# ---------------------------------------------------------------------------
# URL normalisation & de-duplication
# ---------------------------------------------------------------------------

def test_fragment_and_trailing_slash_are_normalised():
    a = normalize_url("https://kubernetes.io/docs/concepts/services-networking/service")
    b = normalize_url("https://kubernetes.io/docs/concepts/services-networking/service/#defining-a-service")
    assert a == b == "https://kubernetes.io/docs/concepts/services-networking/service/"


def test_scheme_and_host_lowercased_but_path_kept():
    assert normalize_url("HTTPS://Kubernetes.IO/docs/Concepts/") == "https://kubernetes.io/docs/Concepts/"


def test_file_like_paths_get_no_trailing_slash():
    assert normalize_url("https://example.com/manifests/pod.yaml") == "https://example.com/manifests/pod.yaml"


def test_load_urls_dedupes_and_reports(tmp_path):
    f = tmp_path / "urls.txt"
    f.write_text(
        "https://kubernetes.io/docs/concepts/services-networking/service\n"
        "\n"
        "https://kubernetes.io/docs/concepts/services-networking/service/#defining-a-service\n"
        "https://kubernetes.io/docs/concepts/workloads/pods/\n",
        encoding="utf-8",
    )
    unique, dups = load_urls(f)
    assert unique == [
        "https://kubernetes.io/docs/concepts/services-networking/service/",
        "https://kubernetes.io/docs/concepts/workloads/pods/",
    ]
    assert len(dups) == 1 and dups[0][0].endswith("#defining-a-service")


# ---------------------------------------------------------------------------
# HTML cleaning
# ---------------------------------------------------------------------------

YAML = """apiVersion: apps/v1
kind: Deployment
metadata:
  name: nginx-deployment

spec:
  replicas: 3
  template:
    spec:
      containers:
      - name: nginx
        image: nginx:1.14.2"""

SAMPLE_HTML = f"""
<html><head><title>Deployments | Kubernetes</title></head><body>
<nav class="td-sidebar">Sidebar link soup</nav>
<main>
  <div class="td-content">
    <nav class="breadcrumb">Docs / Concepts</nav>
    <h1>Deployments</h1>
    <div class="td-page-meta">Edit this page</div>
    <p>A <em>Deployment</em> provides declarative updates for <a href="#">Pods</a>.</p>
    <h2 id="creating">Creating a Deployment</h2>
    <p>The following is an example of a Deployment:</p>
    <div class="highlight"><pre tabindex="0"><code class="language-yaml" data-lang="yaml">{
        "".join(f'<span class="line"><span class="cl">{line}\n</span></span>' for line in YAML.splitlines())
    }</code></pre></div>
    <div class="alert alert-info"><h4 class="alert-heading">Note:</h4><p>Use <code>kubectl apply</code>.</p></div>
    <table><tr><th>Field</th><th>Meaning</th></tr><tr><td>replicas</td><td>Pod count</td></tr></table>
    <ul><li>first</li><li>second<ul><li>nested</li></ul></li></ul>
    <div class="feedback--prompt">Was this page helpful?</div>
  </div>
</main>
<footer>Footer</footer>
</body></html>
"""


def test_extract_page_keeps_content_and_drops_chrome():
    page = extract_page("https://kubernetes.io/docs/x/", SAMPLE_HTML)
    everything = "\n".join(s["content"] for s in page.sections)

    assert page.title == "Deployments"
    assert [s["heading"] for s in page.sections] == ["Deployments", "Creating a Deployment"]
    for noise in ("Sidebar", "Docs / Concepts", "Edit this page", "Was this page helpful", "Footer"):
        assert noise not in everything
    assert "A Deployment provides declarative updates for Pods." in everything
    assert f"```yaml\n{YAML}\n```" in everything  # verbatim, indentation and blank line intact
    assert "> **Note:**\n>\n> Use `kubectl apply`." in everything
    assert "| Field | Meaning |\n| --- | --- |\n| replicas | Pod count |" in everything
    assert "- second\n  - nested" in everything


def test_content_hash_is_stable_and_content_sensitive():
    a = extract_page("u", SAMPLE_HTML)
    b = extract_page("u", SAMPLE_HTML)
    c = extract_page("u", SAMPLE_HTML.replace("replicas: 3", "replicas: 4"))
    assert a.content_hash == b.content_hash != c.content_hash


# ---------------------------------------------------------------------------
# Code-block-safe chunking
# ---------------------------------------------------------------------------

def _page_with_big_code_block() -> tuple[dict, str]:
    code = "```yaml\n" + "\n".join(f"key{i}:\n  nested: value-{i}\n" for i in range(60)) + "\n```"
    content = (
        "Intro paragraph about the feature. " * 15
        + "\n\nThis manifest shows the full configuration:\n\n"
        + code
        + "\n\n"
        + "Trailing explanation sentence. " * 40
    )
    page = {"url": "https://kubernetes.io/docs/t/", "title": "T", "content_hash": "h",
            "sections": [{"heading": "Config", "content": content}]}
    return page, code


def test_code_block_is_never_split():
    page, code = _page_with_big_code_block()
    chunks = chunk_page(page, chunk_size=400, overlap=60)

    assert len(code) > 400  # bigger than the chunk size on purpose
    assert len(chunks) > 2
    assert all(fences_balanced(c.text) for c in chunks)
    containing = [c for c in chunks if code in c.text]
    assert len(containing) == 1, "the code block must appear whole, in exactly one chunk"
    assert "This manifest shows the full configuration:" in containing[0].text  # intro paired with code


def test_blank_lines_inside_fence_do_not_split_unit():
    units = split_units("Text before.\n\n```\nline1\n\nline3\n```\n\nAfter.")
    assert [u.is_code for u in units] == [False, True, False]
    assert units[1].text == "```\nline1\n\nline3\n```"


def test_chunk_metadata_and_deterministic_ids():
    page, _ = _page_with_big_code_block()
    first = chunk_page(page, chunk_size=400, overlap=60)
    second = chunk_page(page, chunk_size=400, overlap=60)
    assert [c.id for c in first] == [c.id for c in second]
    assert len({c.id for c in first}) == len(first)
    c0 = first[0]
    assert c0.metadata == {"source_url": page["url"], "page_title": "T", "section_heading": "Config", "chunk_index": 0}
    assert c0.id == hashlib.sha256(f"{page['url']}|Config|0".encode()).hexdigest()


# ---------------------------------------------------------------------------
# Idempotent indexing (real Chroma in a temp dir, fake embedder)
# ---------------------------------------------------------------------------

class FakeEmbedder:
    """Deterministic 8-d vectors from a hash - enough to exercise the indexer."""

    def _vec(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [b / 255 + 0.01 for b in digest[:8]]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def test_indexer_skips_unchanged_and_replaces_changed(tmp_path):
    pytest.importorskip("chromadb")
    from src.database.indexer import Indexer, get_collection

    collection = get_collection(tmp_path / "db", "test")
    manifest = tmp_path / "manifest.json"
    page = {"url": "https://k8s/a/", "title": "A", "content_hash": "v1",
            "sections": [{"heading": "S", "content": "Para one.\n\nPara two."}]}

    s1 = Indexer(collection, FakeEmbedder(), manifest).index_pages([page])
    assert (s1["pages_added"], s1["pages_skipped"]) == (1, 0)
    n1 = collection.count()

    s2 = Indexer(collection, FakeEmbedder(), manifest).index_pages([page])
    assert (s2["pages_added"], s2["pages_skipped"], collection.count()) == (0, 1, n1)

    changed = {**page, "content_hash": "v2",
               "sections": [{"heading": "New heading", "content": "Totally new content."}]}
    s3 = Indexer(collection, FakeEmbedder(), manifest).index_pages([changed])
    assert s3["pages_updated"] == 1
    docs = collection.get(where={"source_url": "https://k8s/a/"})["documents"]
    assert docs and all("Para one" not in d for d in docs)  # old chunks really deleted


# ---------------------------------------------------------------------------
# API validation & error mapping
# ---------------------------------------------------------------------------

from src.api.main import app, get_rag_service  # noqa: E402
from src.rag.service import LLMError, VectorStoreUnavailable  # noqa: E402


class FakeRAG:
    def __init__(self, exc: Exception | None = None, count: int = 10):
        self.exc, self.count = exc, count

    def chunk_count(self):
        if isinstance(self.exc, VectorStoreUnavailable):
            raise self.exc
        return self.count

    def answer(self, question):
        if self.exc:
            raise self.exc
        return {"answer": "A Pod is the smallest deployable unit [1].", "refused": False, "refusal_reason": None,
                "top_score": 0.82,
                "sources": [{"url": "https://kubernetes.io/docs/concepts/workloads/pods/", "title": "Pods",
                             "section": "What is a Pod?", "score": 0.82}]}


@pytest.fixture
def client_with():
    def make(fake, **kwargs):
        app.dependency_overrides[get_rag_service] = lambda: fake
        return TestClient(app, **kwargs)
    yield make
    app.dependency_overrides.clear()


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "   \n\t "}, {"question": "x" * 1001}, {}, {"question": 5}])
def test_invalid_questions_return_422(client_with, payload):
    r = client_with(FakeRAG()).post("/ask", json=payload)
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_error" and body["message"]


def test_ask_success_schema(client_with):
    r = client_with(FakeRAG()).post("/ask", json={"question": "  What is a Pod?  "})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is False and body["answer"]
    assert set(body["sources"][0]) == {"url", "title", "section", "score"}


def test_vector_store_down_returns_503(client_with):
    r = client_with(FakeRAG(VectorStoreUnavailable("index empty"))).post("/ask", json={"question": "What is a Pod?"})
    assert r.status_code == 503 and r.json()["error"] == "vector_store_unavailable"


def test_llm_failure_returns_502_without_leaking(client_with):
    r = client_with(FakeRAG(LLMError("LLM request failed (TimeoutError)."))).post("/ask", json={"question": "Pods?"})
    assert r.status_code == 502
    assert "Traceback" not in r.text and "api_key" not in r.text.lower()


def test_unexpected_error_returns_clean_500(client_with):
    client = client_with(FakeRAG(RuntimeError("secret internals")), raise_server_exceptions=False)
    r = client.post("/ask", json={"question": "Pods?"})
    assert r.status_code == 500 and "secret internals" not in r.text


def test_health_reports_count_and_503_when_down(client_with):
    ok = client_with(FakeRAG(count=42)).get("/health")
    assert ok.status_code == 200 and ok.json()["indexed_chunks"] == 42
    down = client_with(FakeRAG(VectorStoreUnavailable("no db"))).get("/health")
    assert down.status_code == 503 and down.json()["chromadb"] == "disconnected"


# ---------------------------------------------------------------------------
# Two-layer refusal logic (fake store + fake LLM)
# ---------------------------------------------------------------------------

class FakeCollection:
    def __init__(self, distance: float):
        self.distance = distance

    def count(self):
        return 1

    def query(self, **_):
        return {"documents": [["Pods > Intro\n\nA Pod is a group of containers."]],
                "metadatas": [[{"source_url": "https://k8s/pods/", "page_title": "Pods",
                                "section_heading": "Intro", "chunk_index": 0}]],
                "distances": [[self.distance]]}


class FakeLLM:
    def __init__(self, reply: str):
        self.reply, self.calls = reply, 0

    def generate(self, system_prompt, prompt):
        self.calls += 1
        return self.reply


def test_threshold_gate_refuses_without_calling_llm():
    from src.rag.service import RAGService

    llm = FakeLLM("should not be used")
    result = RAGService(FakeCollection(distance=0.9), FakeEmbedder(), llm).answer("capital of France?")
    assert result["refused"] and result["refusal_reason"] == "low_similarity"
    assert llm.calls == 0


def test_llm_gate_refuses_on_insufficient_context():
    from src.rag.service import RAGService

    llm = FakeLLM("INSUFFICIENT_CONTEXT")
    result = RAGService(FakeCollection(distance=0.1), FakeEmbedder(), llm).answer("What is a Pod's QoS class?")
    assert result["refused"] and result["refusal_reason"] == "insufficient_context" and llm.calls == 1


def test_grounded_answer_returns_sources_with_similarity():
    from src.rag.service import RAGService

    result = RAGService(FakeCollection(distance=0.2), FakeEmbedder(), FakeLLM("A group of containers [1].")).answer("Pod?")
    assert not result["refused"]
    assert result["sources"] == [{"url": "https://k8s/pods/", "title": "Pods", "section": "Intro", "score": 0.8}]
