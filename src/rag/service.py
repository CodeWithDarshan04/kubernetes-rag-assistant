"""RAG pipeline: Search ChromaDB -> Refuse if unrelated -> Ask Gemini -> Return answer + sources.

Two refusal layers:
- Layer 1 (cheap, no LLM): If top similarity score < threshold, refuse immediately.
- Layer 2 (strict prompt): Gemini must answer ONLY from the retrieved chunks,
  otherwise it returns INSUFFICIENT_CONTEXT and we refuse.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

from src.config import INSUFFICIENT_CONTEXT_TOKEN, REFUSAL_MESSAGE, settings
from src.rag.hybrid import BM25Index, reciprocal_rank_fusion

logger = logging.getLogger("rag")


# Custom errors that the API converts to HTTP 503 and 502.
class VectorStoreUnavailable(Exception):
    """ChromaDB is missing, unreachable, or empty (HTTP 503)."""


class LLMError(Exception):
    """Gemini failed, timed out, or API key is missing (HTTP 502)."""


@dataclass
class RetrievedChunk:
    """One search result returned from ChromaDB."""
    text: str
    url: str
    title: str
    section: str
    score: float  # 1 - cosine distance (higher = more similar)


SYSTEM_PROMPT = f"""You are a Kubernetes documentation assistant.

Rules:
1. Answer ONLY with facts stated in the numbered CONTEXT passages. Do not use outside knowledge.
2. Be concise. Cite the passages you used with bracketed numbers, e.g. [1] or [2][3].
3. When the context contains a relevant YAML manifest or command, include it exactly as written in a fenced code block.
4. If the context does not contain the information needed to answer the question, reply with exactly
   {INSUFFICIENT_CONTEXT_TOKEN}
   and nothing else. Do not guess and do not answer partially from general knowledge."""


def build_prompt(question: str, chunks: list[RetrievedChunk], labels: list[int] | None = None) -> str:
    """Format retrieved chunks as numbered passages [1], [2], ... for Gemini."""
    if labels is None:
        labels = list(range(1, len(chunks) + 1))

    blocks = []
    for label, chunk in zip(labels, chunks):
        header = f"[{label}] (source: {chunk.title} - {chunk.section} | {chunk.url})"
        blocks.append(f"{header}\n{chunk.text}")

    context_text = "\n\n---\n\n".join(blocks)
    return f"CONTEXT:\n\n{context_text}\n\nQUESTION: {question}\n\nANSWER:"


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------

class GeminiClient:
    """Simple wrapper around the Google Gemini SDK."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        if api_key is not None:
            self.api_key = api_key
        else:
            self.api_key = settings.gemini_api_key
        self.model = model or settings.llm_model
        self._client = None

    def _get_client(self):
        if not self.api_key:
            raise LLMError("GEMINI_API_KEY is not set. Add it to .env and restart the API.")
        if not self.model:
            raise LLMError("LLM_MODEL is not set. Add it to .env and restart the API.")
        if self._client is None:
            from google import genai
            from google.genai import types

            timeout_ms = int(settings.llm_timeout_seconds * 1000)
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        return self._client

    def _candidate_models(self) -> list[str]:
        """Primary model first, followed by unique fallback models from .env."""
        models = [self.model]
        for backup in settings.llm_fallback_models:
            if backup and backup not in models:
                models.append(backup)
        return models

    def _build_config(self, model_name: str, system_prompt: str):
        from google.genai import types

        config_args = {
            "system_instruction": system_prompt,
            "max_output_tokens": settings.llm_max_output_tokens,
        }
        # Skip deprecated sampling/thinking parameters on newer model versions.
        if not model_name.startswith("gemini-3"):
            config_args["temperature"] = settings.llm_temperature
        if "2.5-flash" in model_name:
            config_args["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**config_args)

    def generate(self, system_prompt: str, prompt: str) -> str:
        client = self._get_client()
        candidates = self._candidate_models()
        last_error = "unknown error"

        for idx, model_name in enumerate(candidates):
            config = self._build_config(model_name, system_prompt)
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            except Exception as exc:
                err_name = exc.__class__.__name__
                status_code = getattr(exc, "code", None)
                label = f"{err_name} {status_code}" if status_code else err_name
                last_error = label

                # Stop immediately on bad/unauthorized API key (fallback won't fix auth).
                if status_code in (401, 403):
                    logger.error("LLM auth failed (%s)", label)
                    raise LLMError(f"LLM request failed ({label}).") from exc

                has_next = idx + 1 < len(candidates)
                if has_next:
                    logger.warning(
                        "LLM model failed (%s) - switching to fallback model #%d",
                        label,
                        idx + 2,
                    )
                    continue

                logger.error("LLM call failed on all %d configured model(s): %s", len(candidates), label)
                raise LLMError(f"LLM request failed ({label}).") from exc

            text = (response.text or "").strip()
            if text:
                if idx > 0:
                    logger.info("Answered using fallback model #%d", idx + 1)
                return text

            last_error = "empty response"
            if idx + 1 < len(candidates):
                logger.warning("LLM model returned empty response - switching to fallback model #%d", idx + 2)
                continue

        raise LLMError(f"LLM returned an empty response ({last_error}).")


# ---------------------------------------------------------------------------
# Main RAG service
# ---------------------------------------------------------------------------

class RAGService:
    """Connects ChromaDB retrieval with Gemini answer generation."""

    def __init__(self, collection=None, embedder=None, llm=None):
        # Optional arguments let tests pass fake objects instead of real DB/LLM.
        self._collection = collection
        self._embedder = embedder
        self._bm25_index: BM25Index | None = None
        self._bm25_doc_count: int = -1
        self.llm = llm or GeminiClient()

    @property
    def collection(self):
        if self._collection is None:
            try:
                from src.database.indexer import get_collection

                self._collection = get_collection(create=False)
            except Exception as exc:
                raise VectorStoreUnavailable(
                    "Vector store is not available. Run `uv run python -m src.scraping.scraper` and `uv run python -m src.database.indexer` first."
                ) from exc
        return self._collection

    @property
    def embedder(self):
        if self._embedder is None:
            from src.database.indexer import get_embedder

            self._embedder = get_embedder()
        return self._embedder

    def chunk_count(self) -> int:
        try:
            return self.collection.count()
        except VectorStoreUnavailable:
            raise
        except Exception as exc:
            self._collection = None
            raise VectorStoreUnavailable(f"ChromaDB query failed ({exc.__class__.__name__}).") from exc

    def _get_bm25_index(self, current_count: int) -> BM25Index | None:
        """Build (or refresh) the lightweight in-memory BM25 index for keyword search."""
        if not hasattr(self.collection, "get"):
            return None  # fake test collections only implement count() + query()
        if self._bm25_index is not None and self._bm25_doc_count == current_count:
            return self._bm25_index
        try:
            all_docs = self.collection.get(include=["documents", "metadatas"])
            self._bm25_index = BM25Index(
                ids=all_docs["ids"],
                documents=all_docs["documents"],
                metadatas=all_docs["metadatas"],
            )
            self._bm25_doc_count = current_count
            logger.info("BM25 keyword index ready (%d chunks)", current_count)
        except Exception as exc:
            logger.warning("BM25 index build failed (%s) - using semantic search only", exc.__class__.__name__)
            return None
        return self._bm25_index

    @staticmethod
    def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = sum(a * a for a in vec_a) ** 0.5
        norm_b = sum(b * b for b in vec_b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Hybrid search: combine ChromaDB semantic search + BM25 keyword search using RRF.

        Each returned chunk still carries its real cosine similarity `score` so the
        Layer 1 threshold gate behaves accurately for out-of-scope refusal.
        """
        total_chunks = self.chunk_count()
        if total_chunks == 0:
            raise VectorStoreUnavailable("The document index is empty. Run `uv run python -m src.database.indexer` first.")

        limit = top_k or settings.top_k
        # Fetch a wider pool so keyword + semantic signals can merge cleanly.
        pool_size = min(total_chunks, max(limit * 4, 20))
        try:
            query_vector = self.embedder.embed_query(question)
            result = self.collection.query(
                query_embeddings=[query_vector],
                n_results=pool_size,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreUnavailable(f"ChromaDB query failed ({exc.__class__.__name__}).") from exc

        # 1. Semantic candidates (keep real cosine similarity for each doc).
        chunks_by_id: dict[str, RetrievedChunk] = {}
        semantic_ids: list[str] = []
        raw_ids = result.get("ids", [[]])[0] if "ids" in result else []
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        distances = result["distances"][0]

        for idx, (doc, meta, dist) in enumerate(zip(docs, metas, distances)):
            doc_id = raw_ids[idx] if idx < len(raw_ids) else f"sem_{idx}"
            semantic_ids.append(doc_id)
            chunks_by_id[doc_id] = RetrievedChunk(
                text=doc,
                url=meta.get("source_url", ""),
                title=meta.get("page_title", ""),
                section=meta.get("section_heading", ""),
                score=round(1.0 - float(dist), 4),
            )

        # 2. Keyword candidates (BM25) + Reciprocal Rank Fusion (RRF).
        bm25 = self._get_bm25_index(total_chunks)
        if bm25 is None:
            return [chunks_by_id[doc_id] for doc_id in semantic_ids[:limit]]

        keyword_hits = bm25.search(question, top_k=pool_size)
        keyword_ids = [doc.doc_id for doc, _ in keyword_hits]

        # If a keyword-only chunk wasn't in the semantic pool, compute its real cosine score.
        missing_ids = [doc_id for doc_id in keyword_ids if doc_id not in chunks_by_id]
        if missing_ids:
            try:
                extra = self.collection.get(ids=missing_ids, include=["documents", "metadatas", "embeddings"])
                for doc_id, doc, meta, emb in zip(
                    extra["ids"], extra["documents"], extra["metadatas"], extra["embeddings"]
                ):
                    sim = self._cosine_similarity(query_vector, emb)
                    chunks_by_id[doc_id] = RetrievedChunk(
                        text=doc,
                        url=meta.get("source_url", ""),
                        title=meta.get("page_title", ""),
                        section=meta.get("section_heading", ""),
                        score=round(float(sim), 4),
                    )
            except Exception as exc:
                logger.warning("Could not fetch embeddings for keyword-only hits (%s)", exc.__class__.__name__)

        fused_ids = reciprocal_rank_fusion(semantic_ids, keyword_ids)
        final_chunks = [chunks_by_id[doc_id] for doc_id in fused_ids if doc_id in chunks_by_id][:limit]
        return final_chunks

    @staticmethod
    def _unique_sources(chunks: list[RetrievedChunk]) -> list[dict]:
        """Keep one source entry per (url, section), sorted by best score."""
        best_by_key: dict[tuple[str, str], RetrievedChunk] = {}
        for chunk in chunks:
            key = (chunk.url, chunk.section)
            if key not in best_by_key or chunk.score > best_by_key[key].score:
                best_by_key[key] = chunk

        sorted_chunks = sorted(best_by_key.values(), key=lambda c: c.score, reverse=True)
        sources = []
        for c in sorted_chunks:
            sources.append({"url": c.url, "title": c.title, "section": c.section, "score": c.score})
        return sources

    @staticmethod
    def _filter_and_renumber_citations(answer: str, sources: list[dict]) -> tuple[str, list[dict]]:
        """Keep only the sources Gemini actually cited and renumber them [1], [2], ...

        Example: if Gemini only cites [3], the answer is updated to [1] and only
        sources[2] is returned. If Gemini includes no valid [n] tags, return all
        sources unchanged so every answer still has references.
        """
        max_label = len(sources)
        citation_re = re.compile(r"\[(\d+)\]")

        # Find unique cited labels in order of first appearance (ignore code blocks).
        outside_code = re.sub(r"```.*?```", "", answer, flags=re.DOTALL)
        cited_labels: list[int] = []
        for match in citation_re.finditer(outside_code):
            num = int(match.group(1))
            if 1 <= num <= max_label and num not in cited_labels:
                cited_labels.append(num)

        if not cited_labels:
            return answer, sources

        # Build old_label -> new_label map and filtered source list.
        remap = {old: new for new, old in enumerate(cited_labels, start=1)}
        filtered_sources = [sources[old - 1] for old in cited_labels]

        # Replace [n] outside fenced code blocks so YAML/code examples stay untouched.
        parts = re.split(r"(```.*?```)", answer, flags=re.DOTALL)
        for i in range(0, len(parts), 2):
            parts[i] = citation_re.sub(
                lambda m: f"[{remap[int(m.group(1))]}]" if int(m.group(1)) in remap else m.group(0),
                parts[i],
            )
        return "".join(parts), filtered_sources

    def answer(self, question: str) -> dict:
        """Full RAG flow: retrieve -> Layer 1 check -> Gemini -> Layer 2 check."""
        t0 = time.perf_counter()
        retrieved = self.retrieve(question)
        retrieve_ms = (time.perf_counter() - t0) * 1000
        top_score = max((c.score for c in retrieved), default=0.0)

        # Layer 1: Only keep chunks above the similarity threshold.
        relevant = [c for c in retrieved if c.score >= settings.similarity_threshold]
        if not relevant:
            logger.info(
                "Refused by threshold gate (retrieve=%.0fms top=%.3f < %.2f)",
                retrieve_ms,
                top_score,
                settings.similarity_threshold,
            )
            return {
                "answer": REFUSAL_MESSAGE,
                "refused": True,
                "refusal_reason": "low_similarity",
                "top_score": top_score,
                "sources": [],
            }

        # Map each chunk to its citation number [1], [2], ... in the final sources list.
        sources = self._unique_sources(relevant)
        label_map = {}
        for index, source in enumerate(sources, start=1):
            label_map[(source["url"], source["section"])] = index
        labels = [label_map[(c.url, c.section)] for c in relevant]

        # Layer 2: Ask the LLM using ONLY the relevant chunks.
        prompt = build_prompt(question, relevant, labels)
        t_llm = time.perf_counter()
        reply = self.llm.generate(SYSTEM_PROMPT, prompt)
        llm_ms = (time.perf_counter() - t_llm) * 1000
        logger.info("RAG timing: retrieve=%.0fms llm=%.0fms chunks=%d", retrieve_ms, llm_ms, len(relevant))
        if INSUFFICIENT_CONTEXT_TOKEN in reply:
            logger.info("Refused by LLM gate (INSUFFICIENT_CONTEXT)")
            return {
                "answer": REFUSAL_MESSAGE,
                "refused": True,
                "refusal_reason": "insufficient_context",
                "top_score": top_score,
                "sources": [],
            }

        reply, final_sources = self._filter_and_renumber_citations(reply, sources)

        return {
            "answer": reply,
            "refused": False,
            "refusal_reason": None,
            "top_score": top_score,
            "sources": final_sources,
        }
