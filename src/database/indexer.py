"""Converts cleaned pages into vectors and stores them in ChromaDB.

No duplicates (idempotent):
- We track each page's `content_hash` in `data/index_manifest.json`.
- Same URL + same hash  -> skip (nothing changes).
- New URL               -> chunk, embed, insert.
- Same URL + new hash   -> delete old chunks for that URL, then insert new ones.

Run:  uv run python -m src.database.indexer            (only new/changed pages)
      uv run python -m src.database.indexer --rebuild  (clear DB and re-index all)
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from src.config import settings, setup_logging
from src.database.chunker import Chunk, chunk_page

logger = logging.getLogger("indexer")


# ---------------------------------------------------------------------------
# 1. Embedding model (turns text into number vectors)
# ---------------------------------------------------------------------------

class BGEEmbedder:
    """Wrapper around sentence-transformers BGE embedding model."""

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.embedding_model
        if not self.model_name:
            raise RuntimeError("EMBEDDING_MODEL is not set. Add it to .env.")
        logger.info("Loading configured embedding model ...")
        self.model = SentenceTransformer(self.model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        # Prefix queries with the configured instruction when searching.
        full_query = settings.query_instruction + text
        vector = self.model.encode(full_query, normalize_embeddings=True)
        return vector.tolist()


_embedder: BGEEmbedder | None = None


def get_embedder() -> BGEEmbedder:
    """Load the embedding model once and reuse it."""
    global _embedder
    if _embedder is None:
        _embedder = BGEEmbedder()
    return _embedder


# ---------------------------------------------------------------------------
# 2. ChromaDB and manifest helpers
# ---------------------------------------------------------------------------

def get_collection(chroma_dir: Path | None = None, name: str | None = None, create: bool = True):
    """Open the local ChromaDB collection (uses cosine similarity)."""
    import chromadb

    folder = str(chroma_dir or settings.chroma_dir)
    collection_name = name or settings.collection_name
    client = chromadb.PersistentClient(path=folder)
    if create:
        return client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
    return client.get_collection(name=collection_name)


def load_manifest(path: Path) -> dict:
    """Load the saved URL -> hash map, or return {} if missing/corrupt."""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("Manifest %s is corrupt - starting fresh", path)
        return {}


def save_manifest(path: Path, manifest: dict) -> None:
    """Save the manifest safely using a temp file so crashes never corrupt it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(path)


def load_pages(path: Path) -> list[dict]:
    """Read all cleaned page records from pages.jsonl."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `uv run python -m src.scraping.scraper` first")
    pages = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                pages.append(json.loads(line))
    return pages


# ---------------------------------------------------------------------------
# 3. Main indexer logic
# ---------------------------------------------------------------------------

class Indexer:
    BATCH_SIZE = 64

    def __init__(self, collection, embedder, manifest_path: Path):
        self.collection = collection
        self.embedder = embedder
        self.manifest_path = manifest_path
        self.manifest = load_manifest(manifest_path)

    def _count_chunks_for_url(self, url: str) -> int:
        existing = self.collection.get(where={"source_url": url}, include=[])
        return len(existing["ids"])

    def _save_chunks(self, chunks: list[Chunk]) -> None:
        """Embed and upsert chunks in small batches."""
        for start in range(0, len(chunks), self.BATCH_SIZE):
            batch = chunks[start:start + self.BATCH_SIZE]
            texts = [c.text for c in batch]
            self.collection.upsert(
                ids=[c.id for c in batch],
                documents=texts,
                metadatas=[c.metadata for c in batch],
                embeddings=self.embedder.embed_documents(texts),
            )

    def index_pages(self, pages: list[dict]) -> dict:
        stats = {
            "pages_skipped": 0,
            "pages_added": 0,
            "pages_updated": 0,
            "chunks_written": 0,
            "chunks_deleted": 0,
        }

        for page in pages:
            url = page["url"]
            new_hash = page["content_hash"]
            old_entry = self.manifest.get(url)
            stored_count = self._count_chunks_for_url(url)

            # Skip only when both the hash and actual chunk count match.
            is_unchanged = (
                old_entry is not None
                and old_entry.get("content_hash") == new_hash
                and stored_count == old_entry.get("num_chunks")
            )
            if is_unchanged:
                stats["pages_skipped"] += 1
                logger.info("SKIP   %s (unchanged)", url)
                continue

            # If this page existed before, remove its old chunks first.
            is_update = (old_entry is not None) or (stored_count > 0)
            if stored_count > 0:
                self.collection.delete(where={"source_url": url})
                stats["chunks_deleted"] += stored_count

            chunks = chunk_page(page)
            self._save_chunks(chunks)
            stats["chunks_written"] += len(chunks)
            if is_update:
                stats["pages_updated"] += 1
                logger.info("UPDATE %s (%d chunks)", url, len(chunks))
            else:
                stats["pages_added"] += 1
                logger.info("ADD    %s (%d chunks)", url, len(chunks))

            # Update manifest after every page so stopping halfway is safe.
            self.manifest[url] = {
                "content_hash": new_hash,
                "num_chunks": len(chunks),
                "title": page["title"],
                "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            save_manifest(self.manifest_path, self.manifest)

        stats["total_chunks_in_db"] = self.collection.count()
        return stats


def run(rebuild: bool = False) -> dict:
    pages = load_pages(settings.processed_file)

    if rebuild:
        import chromadb

        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        try:
            client.delete_collection(settings.collection_name)
        except Exception:
            pass
        if settings.manifest_file.exists():
            settings.manifest_file.unlink()
        logger.info("Rebuild requested: collection and manifest cleared")

    indexer = Indexer(get_collection(), get_embedder(), settings.manifest_file)
    stats = indexer.index_pages(pages)

    print("\n=== Index summary ===")
    for key, value in stats.items():
        print(f"  {key:<20} {value}")
    print(f"  chroma_dir           {settings.chroma_dir}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Index processed pages into ChromaDB")
    parser.add_argument("--rebuild", action="store_true", help="drop the collection and re-index all pages")
    args = parser.parse_args()
    setup_logging()
    run(rebuild=args.rebuild)


if __name__ == "__main__":
    main()
