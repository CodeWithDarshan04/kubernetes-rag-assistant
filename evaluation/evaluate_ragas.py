"""RAGAS + Retrieval + Refusal evaluation pipeline for the Kubernetes Docs RAG service.

Reuses the existing RAGService (`src.rag.service`), ChromaDB store, BGE embeddings,
and Gemini API configuration without duplicating or modifying the RAG pipeline.

Metrics computed:
  1. RAGAS (in-scope questions, modern ragas 0.4.x collections API):
     - Faithfulness
     - Answer Relevancy
     - Context Precision (ContextPrecisionWithReference)
     - Context Recall
     - Answer Correctness
  2. Retrieval Accuracy (custom, separate from RAGAS):
     - Recall@K (fraction of expected_source URLs retrieved in top-K)
     - Precision@K (fraction of top-K retrieved chunks matching expected_source)
     - Hit@K success / failure counts
  3. Out-of-Scope Refusal Accuracy (custom, separate from RAGAS):
     - Correct / incorrect refusals on out-of-scope questions
     - Refusal Accuracy (%) = correctly refused / total out-of-scope * 100
     - False refusals on in-scope questions

Run:
  uv run python -m evaluation.evaluate_ragas                  # full evaluation
  uv run python -m evaluation.evaluate_ragas --skip-ragas     # retrieval + refusal only
  uv run python -m evaluation.evaluate_ragas --delay 1.0      # pause between Gemini calls
  uv run python -m evaluation.evaluate_ragas --api http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DATASET = EVAL_DIR / "ragas_eval_dataset.json"
DEFAULT_RESULTS_DIR = EVAL_DIR / "results"

RAGAS_METRIC_NAMES = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
]


# ---------------------------------------------------------------------------
# 1. Dataset loading & validation
# ---------------------------------------------------------------------------

def load_and_validate_dataset(path: Path) -> tuple[list[dict], list[dict]]:
    """Load evaluation JSON and split into (valid_records, invalid_errors)."""
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError(f"Evaluation dataset must be a JSON list: {path}")

    valid: list[dict] = []
    errors: list[dict] = []

    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            errors.append({"index": idx, "id": None, "error": "Record is not a JSON object."})
            continue

        rec_id = item.get("id") or f"row_{idx + 1}"
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            errors.append({"index": idx, "id": rec_id, "error": "Missing or empty 'question'."})
            continue

        expected_source = item.get("expected_source")
        if expected_source is None:
            expected_source = []
        if not isinstance(expected_source, list) or not all(isinstance(u, str) for u in expected_source):
            errors.append({"index": idx, "id": rec_id, "error": "'expected_source' must be a list of URL strings."})
            continue

        in_scope = item.get("in_scope")
        if not isinstance(in_scope, bool):
            in_scope = len(expected_source) > 0

        expected_refused = item.get("expected_refused")
        if not isinstance(expected_refused, bool):
            expected_refused = not in_scope

        ground_truth = item.get("ground_truth", "")
        if ground_truth is None:
            ground_truth = ""
        if not isinstance(ground_truth, str):
            errors.append({"index": idx, "id": rec_id, "error": "'ground_truth' must be a string."})
            continue

        # Warn if an in-scope record is missing ground_truth, but keep it so retrieval/refusal still run.
        warnings = []
        if in_scope and not ground_truth.strip():
            warnings.append("missing_ground_truth")
        if in_scope and not expected_source:
            warnings.append("missing_expected_source")

        valid.append({
            "id": str(rec_id),
            "topic": str(item.get("topic", "general")),
            "difficulty": str(item.get("difficulty", "unspecified")),
            "in_scope": in_scope,
            "expected_refused": expected_refused,
            "question": question.strip(),
            "ground_truth": ground_truth.strip(),
            "expected_source": expected_source,
            "warnings": warnings,
        })

    return valid, errors


# ---------------------------------------------------------------------------
# 2. Helper math (never replace missing/failed values with zero)
# ---------------------------------------------------------------------------

def _is_valid_score(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return not math.isnan(num) and not math.isinf(num)


def _mean(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if _is_valid_score(v)]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def _normalize_source_url(url: str) -> str:
    return url.strip().rstrip("/")


# ---------------------------------------------------------------------------
# 3. Custom Retrieval Accuracy Evaluation (separate from RAGAS)
# ---------------------------------------------------------------------------

def evaluate_retrieval(records: list[dict], top_k: int) -> dict:
    """Compute Recall@K, Precision@K, Hit@K success/failure counts using expected_source."""
    in_scope = [r for r in records if r["in_scope"] and r["expected_source"]]
    recall_scores: list[float | None] = []
    precision_scores: list[float | None] = []
    hits = 0
    failures: list[dict] = []

    for rec in in_scope:
        if rec.get("retrieval_error"):
            rec["recall_at_k"] = None
            rec["precision_at_k"] = None
            rec["retrieval_hit"] = False
            failures.append({
                "id": rec["id"],
                "question": rec["question"],
                "expected_result": f"Sources: {rec['expected_source']}",
                "actual_result": "Retrieval error",
                "retrieved_sources": rec.get("retrieved_urls", []),
                "failure_reason": f"retrieval_error: {rec['retrieval_error']}",
            })
            continue

        expected_set = {_normalize_source_url(u) for u in rec["expected_source"]}
        retrieved_urls = rec.get("retrieved_urls", [])[:top_k]

        if not retrieved_urls:
            rec["recall_at_k"] = 0.0
            rec["precision_at_k"] = 0.0
            rec["retrieval_hit"] = False
            recall_scores.append(0.0)
            precision_scores.append(0.0)
            failures.append({
                "id": rec["id"],
                "question": rec["question"],
                "expected_result": f"Sources: {rec['expected_source']}",
                "actual_result": "Empty retrieved contexts",
                "retrieved_sources": [],
                "failure_reason": "empty_retrieved_contexts",
            })
            continue

        normalized_retrieved = [_normalize_source_url(u) for u in retrieved_urls]
        unique_retrieved = set(normalized_retrieved)

        matched_expected = expected_set & unique_retrieved
        recall_at_k = len(matched_expected) / len(expected_set)
        relevant_chunks = sum(1 for u in normalized_retrieved if u in expected_set)
        precision_at_k = relevant_chunks / len(normalized_retrieved)
        is_hit = len(matched_expected) > 0

        rec["recall_at_k"] = round(recall_at_k, 4)
        rec["precision_at_k"] = round(precision_at_k, 4)
        rec["retrieval_hit"] = is_hit

        recall_scores.append(recall_at_k)
        precision_scores.append(precision_at_k)

        if is_hit:
            hits += 1
        else:
            failures.append({
                "id": rec["id"],
                "question": rec["question"],
                "expected_result": f"Expected at least one source from: {rec['expected_source']}",
                "actual_result": "None of the expected sources appeared in top-K",
                "retrieved_sources": list(dict.fromkeys(retrieved_urls)),
                "failure_reason": "expected_source_not_retrieved",
            })

    total = len(in_scope)
    return {
        "k": top_k,
        "total_in_scope_evaluated": total,
        "recall_at_k": _mean(recall_scores),
        "precision_at_k": _mean(precision_scores),
        "retrieval_success_count": hits,
        "retrieval_failure_count": total - hits,
        "hit_rate_percent": round((hits / total) * 100, 2) if total > 0 else None,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 4. Custom Out-of-Scope Refusal Evaluation (separate from RAGAS)
# ---------------------------------------------------------------------------

def evaluate_refusals(records: list[dict]) -> dict:
    """Measure refusal accuracy on out-of-scope questions and false refusals on in-scope ones."""
    out_of_scope = [r for r in records if r["expected_refused"]]
    in_scope = [r for r in records if not r["expected_refused"]]

    correct_refusals = 0
    incorrect_refusals = 0
    oos_errors = 0
    failures: list[dict] = []

    for rec in out_of_scope:
        if rec.get("answer_error"):
            oos_errors += 1
            failures.append({
                "id": rec["id"],
                "question": rec["question"],
                "expected_result": "Refused (out-of-scope)",
                "actual_result": f"Pipeline error: {rec['answer_error']}",
                "retrieved_sources": rec.get("retrieved_urls", []),
                "failure_reason": f"pipeline_error: {rec['answer_error']}",
            })
            continue

        if rec.get("actual_refused") is True:
            correct_refusals += 1
        else:
            incorrect_refusals += 1
            failures.append({
                "id": rec["id"],
                "question": rec["question"],
                "expected_result": "Refused (out-of-scope)",
                "actual_result": f"Answered: {str(rec.get('generated_answer', ''))[:160]}",
                "retrieved_sources": list(dict.fromkeys(rec.get("retrieved_urls", []))),
                "failure_reason": "out_of_scope_question_answered",
            })

    false_refusals = 0
    for rec in in_scope:
        if rec.get("answer_error"):
            failures.append({
                "id": rec["id"],
                "question": rec["question"],
                "expected_result": "Grounded answer (in-scope)",
                "actual_result": f"Pipeline error: {rec['answer_error']}",
                "retrieved_sources": list(dict.fromkeys(rec.get("retrieved_urls", []))),
                "failure_reason": f"pipeline_error: {rec['answer_error']}",
            })
            continue

        if rec.get("actual_refused") is True:
            false_refusals += 1
            failures.append({
                "id": rec["id"],
                "question": rec["question"],
                "expected_result": "Grounded answer (in-scope)",
                "actual_result": f"Refused ({rec.get('refusal_reason')})",
                "retrieved_sources": list(dict.fromkeys(rec.get("retrieved_urls", []))),
                "failure_reason": f"false_refusal:{rec.get('refusal_reason')}",
            })

    total_oos = len(out_of_scope)
    # Count only evaluated (non-error) OOS denominator? Keep formula exact: total OOS in dataset.
    refusal_accuracy_pct = round((correct_refusals / total_oos) * 100, 2) if total_oos > 0 else None

    return {
        "total_out_of_scope": total_oos,
        "correct_refusals": correct_refusals,
        "incorrect_refusals": incorrect_refusals,
        "out_of_scope_errors": oos_errors,
        "refusal_accuracy_percent": refusal_accuracy_pct,
        "total_in_scope": len(in_scope),
        "false_refusals": false_refusals,
        "false_refusal_rate_percent": round((false_refusals / len(in_scope)) * 100, 2) if in_scope else None,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 5. RAGAS Judge Adapters (reusing existing API key & local embedding model)
# ---------------------------------------------------------------------------

def build_ragas_models(judge_model: str):
    """Build RAGAS InstructorLLM (Gemini) and local BGE BaseRagasEmbedding adapters."""
    from google import genai
    from google.genai import types
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms import llm_factory

    from src.config import settings
    from src.database.indexer import get_embedder

    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env. Required for RAGAS LLM-based metrics.")
    if not judge_model:
        raise RuntimeError("LLM_MODEL is not set in .env. Required for RAGAS LLM-based metrics.")

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(timeout=int(settings.llm_timeout_seconds * 1000)),
    )
    # Reuse the project's Google GenAI SDK through RAGAS llm_factory + instructor adapter.
    llm_kwargs: dict[str, Any] = {"max_tokens": 4096}
    if not judge_model.startswith("gemini-3"):
        llm_kwargs["temperature"] = 0.0
    judge_llm = llm_factory(
        judge_model,
        provider="google",
        client=client,
        adapter="instructor",
        **llm_kwargs,
    )

    # Reuse the already-loaded embedding model instead of loading it twice.
    class ProjectBGEEmbeddings(BaseRagasEmbedding):
        def __init__(self):
            super().__init__()
            self._embedder = get_embedder()

        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            return self._embedder.model.encode(text, normalize_embeddings=True).tolist()

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text, **kwargs)

        def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return self._embedder.embed_documents(texts)

        async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_texts, texts, **kwargs)

    judge_embeddings = ProjectBGEEmbeddings()
    return judge_llm, judge_embeddings


def build_ragas_dataset(records: list[dict]):
    """Convert captured in-scope pipeline outputs into a RAGAS 0.4 EvaluationDataset."""
    from ragas import EvaluationDataset
    from ragas.dataset_schema import SingleTurnSample

    samples = []
    for rec in records:
        if not rec["in_scope"]:
            continue
        samples.append(
            SingleTurnSample(
                user_input=rec["question"],
                response=rec.get("generated_answer") or "",
                retrieved_contexts=rec.get("retrieved_contexts") or [],
                reference=rec.get("ground_truth") or None,
            )
        )
    return EvaluationDataset(samples=samples)


async def run_ragas_metrics(
    records: list[dict],
    judge_model: str,
    delay_seconds: float = 0.0,
) -> tuple[dict, list[dict]]:
    """Score in-scope records with all 5 RAGAS 0.4.x collections metrics.

    Each (question, metric) call is isolated in try/except so a single error
    never crashes the whole run and failed metrics stay None (never set to 0).
    """
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    try:
        judge_llm, judge_embeddings = build_ragas_models(judge_model)
    except Exception as exc:
        err = f"Failed to initialize RAGAS models ({exc.__class__.__name__}): {exc}"
        for rec in records:
            if rec["in_scope"]:
                rec["ragas"] = {name: None for name in RAGAS_METRIC_NAMES}
                rec["ragas_errors"] = {"setup": err}
        return {
            "judge_model": judge_model,
            "error": err,
            "scores": {name: None for name in RAGAS_METRIC_NAMES},
            "samples_evaluated": 0,
        }, [{"id": None, "metric": "setup", "error": err}]

    # Also build the formal EvaluationDataset schema to validate compatibility.
    ragas_dataset = build_ragas_dataset(records)

    metrics = {
        "faithfulness": Faithfulness(llm=judge_llm),
        "answer_relevancy": AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings, strictness=3),
        "context_precision": ContextPrecisionWithReference(llm=judge_llm),
        "context_recall": ContextRecall(llm=judge_llm),
        "answer_correctness": AnswerCorrectness(llm=judge_llm, embeddings=judge_embeddings),
    }

    per_metric_values: dict[str, list[float | None]] = {name: [] for name in RAGAS_METRIC_NAMES}
    all_errors: list[dict] = []
    samples_evaluated = 0

    in_scope_records = [r for r in records if r["in_scope"]]
    for rec in in_scope_records:
        rec["ragas"] = {name: None for name in RAGAS_METRIC_NAMES}
        rec["ragas_errors"] = {}

        question = rec["question"]
        answer = rec.get("generated_answer") or ""
        contexts = rec.get("retrieved_contexts") or []
        reference = rec.get("ground_truth") or ""
        refused = rec.get("actual_refused") is True

        # Only run RAGAS when we have usable inputs for each metric.
        calls: dict[str, tuple[Any, dict[str, Any]] | str] = {}

        if refused or not answer:
            skip_msg = "skipped: pipeline refused or returned no answer"
            for name in ("faithfulness", "answer_relevancy", "answer_correctness"):
                calls[name] = skip_msg
        else:
            calls["answer_relevancy"] = (metrics["answer_relevancy"], {"user_input": question, "response": answer})
            if contexts:
                calls["faithfulness"] = (
                    metrics["faithfulness"],
                    {"user_input": question, "response": answer, "retrieved_contexts": contexts},
                )
            else:
                calls["faithfulness"] = "skipped: empty_retrieved_contexts"

            if reference:
                calls["answer_correctness"] = (
                    metrics["answer_correctness"],
                    {"user_input": question, "response": answer, "reference": reference},
                )
            else:
                calls["answer_correctness"] = "skipped: missing_ground_truth"

        if not contexts:
            calls["context_precision"] = "skipped: empty_retrieved_contexts"
            calls["context_recall"] = "skipped: empty_retrieved_contexts"
        elif not reference:
            calls["context_precision"] = "skipped: missing_ground_truth"
            calls["context_recall"] = "skipped: missing_ground_truth"
        else:
            calls["context_precision"] = (
                metrics["context_precision"],
                {"user_input": question, "reference": reference, "retrieved_contexts": contexts},
            )
            calls["context_recall"] = (
                metrics["context_recall"],
                {"user_input": question, "retrieved_contexts": contexts, "reference": reference},
            )

        print(f"  [RAGAS] Scoring {rec['id']}: {question[:65]}...")
        any_scored = False

        for name in RAGAS_METRIC_NAMES:
            spec = calls[name]
            if isinstance(spec, str):
                rec["ragas_errors"][name] = spec
                continue

            metric_obj, kwargs = spec
            try:
                result = await metric_obj.ascore(**kwargs)
                value = float(result.value)
                if _is_valid_score(value):
                    rounded = round(value, 4)
                    rec["ragas"][name] = rounded
                    per_metric_values[name].append(rounded)
                    any_scored = True
                else:
                    rec["ragas_errors"][name] = "RAGAS returned NaN/non-finite score"
                    all_errors.append({"id": rec["id"], "metric": name, "error": "NaN/non-finite score"})
            except Exception as exc:
                err_msg = f"{exc.__class__.__name__}: {str(exc)[:240]}"
                rec["ragas_errors"][name] = err_msg
                all_errors.append({"id": rec["id"], "metric": name, "error": err_msg})

            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

        if any_scored:
            samples_evaluated += 1

    summary = {
        "judge_model": judge_model,
        "dataset_samples": len(ragas_dataset.samples),
        "samples_evaluated": samples_evaluated,
        "scores": {name: _mean(per_metric_values[name]) for name in RAGAS_METRIC_NAMES},
        "scored_counts": {name: len(per_metric_values[name]) for name in RAGAS_METRIC_NAMES},
        "error_count": len(all_errors),
    }
    return summary, all_errors


# ---------------------------------------------------------------------------
# 6. Run existing RAG pipeline on every question
# ---------------------------------------------------------------------------

def collect_pipeline_outputs(
    records: list[dict],
    rag,
    top_k: int,
    api_url: str | None = None,
    skip_generation: bool = False,
    delay_seconds: float = 0.0,
) -> None:
    """Send every evaluation question through the real RAGService (or live API)."""
    from src.config import settings
    from src.rag.service import LLMError, VectorStoreUnavailable

    for i, rec in enumerate(records, start=1):
        question = rec["question"]
        rec["retrieved_contexts"] = []
        rec["retrieved_urls"] = []
        rec["retrieved_sources"] = []
        rec["top_score"] = None
        rec["retrieval_error"] = None
        rec["generated_answer"] = ""
        rec["actual_refused"] = None
        rec["refusal_reason"] = None
        rec["answer_error"] = None

        # Step A: Retrieve chunks using the existing hybrid retriever.
        try:
            chunks = rag.retrieve(question, top_k=top_k)
            rec["retrieved_contexts"] = [c.text for c in chunks]
            rec["retrieved_urls"] = [c.url for c in chunks]
            rec["retrieved_sources"] = [
                {"url": c.url, "title": c.title, "section": c.section, "score": c.score}
                for c in chunks
            ]
            rec["top_score"] = chunks[0].score if chunks else 0.0
        except (VectorStoreUnavailable, Exception) as exc:
            rec["retrieval_error"] = f"{exc.__class__.__name__}: {exc}"
            rec["answer_error"] = rec["retrieval_error"]
            print(f"  [{i}/{len(records)}] {rec['id']} RETRIEVAL ERROR: {rec['retrieval_error']}")
            continue

        # Step B: Generate answer (or check Layer 1 threshold only when --skip-ragas).
        if skip_generation:
            top_score = rec["top_score"] or 0.0
            refused = top_score < settings.similarity_threshold
            rec["actual_refused"] = refused
            rec["refusal_reason"] = "low_similarity" if refused else None
            print(f"  [{i}/{len(records)}] {rec['id']} top={top_score:.3f} refused={refused} (retrieval-only)")
            continue

        if api_url:
            import requests

            try:
                resp = requests.post(
                    f"{api_url.rstrip('/')}/ask",
                    json={"question": question},
                    timeout=120,
                )
                data = resp.json()
                if resp.status_code != 200:
                    rec["answer_error"] = f"HTTP {resp.status_code}: {data.get('message', data)}"
                else:
                    rec["generated_answer"] = data.get("answer", "")
                    rec["actual_refused"] = bool(data.get("refused"))
                    rec["refusal_reason"] = data.get("refusal_reason")
                    rec["top_score"] = data.get("top_score", rec["top_score"])
            except Exception as exc:
                rec["answer_error"] = f"{exc.__class__.__name__}: {exc}"
        else:
            try:
                result = rag.answer(question)
                rec["generated_answer"] = result.get("answer", "")
                rec["actual_refused"] = bool(result.get("refused"))
                rec["refusal_reason"] = result.get("refusal_reason")
                rec["top_score"] = result.get("top_score", rec["top_score"])
            except (LLMError, VectorStoreUnavailable, Exception) as exc:
                rec["answer_error"] = f"{exc.__class__.__name__}: {exc}"

        status = f"ERROR ({rec['answer_error']})" if rec["answer_error"] else f"refused={rec['actual_refused']}"
        print(f"  [{i}/{len(records)}] {rec['id']} top={rec['top_score']:.3f} {status}")

        if delay_seconds > 0 and i < len(records):
            time.sleep(delay_seconds)


# ---------------------------------------------------------------------------
# 7. Save JSON, CSV & readable Markdown report
# ---------------------------------------------------------------------------

def _fmt_score(value: float | None, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    return f"{value}{suffix}"


def write_reports(report: dict, out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "ragas_report.json"
    csv_path = out_dir / "ragas_results.csv"
    md_path = out_dir / "ragas_report.md"

    # 1. JSON report
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. CSV per-question metrics table
    fieldnames = [
        "id",
        "topic",
        "difficulty",
        "in_scope",
        "expected_refused",
        "actual_refused",
        "refusal_reason",
        "top_score",
        "recall_at_k",
        "precision_at_k",
        "retrieval_hit",
        *RAGAS_METRIC_NAMES,
        "question",
        "expected_source",
        "retrieved_urls",
        "errors",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in report["records"]:
            ragas_scores = rec.get("ragas") or {}
            errs = []
            if rec.get("retrieval_error"):
                errs.append(f"retrieval:{rec['retrieval_error']}")
            if rec.get("answer_error"):
                errs.append(f"answer:{rec['answer_error']}")
            for m, e in (rec.get("ragas_errors") or {}).items():
                if not str(e).startswith("skipped:"):
                    errs.append(f"{m}:{e}")

            writer.writerow({
                "id": rec["id"],
                "topic": rec["topic"],
                "difficulty": rec["difficulty"],
                "in_scope": rec["in_scope"],
                "expected_refused": rec["expected_refused"],
                "actual_refused": rec.get("actual_refused"),
                "refusal_reason": rec.get("refusal_reason") or "",
                "top_score": rec.get("top_score"),
                "recall_at_k": rec.get("recall_at_k"),
                "precision_at_k": rec.get("precision_at_k"),
                "retrieval_hit": rec.get("retrieval_hit"),
                **{m: ragas_scores.get(m) for m in RAGAS_METRIC_NAMES},
                "question": rec["question"],
                "expected_source": "; ".join(rec.get("expected_source", [])),
                "retrieved_urls": "; ".join(dict.fromkeys(rec.get("retrieved_urls", []))),
                "errors": " | ".join(errs),
            })

    # 3. Markdown report
    meta = report["metadata"]
    ragas_summary = report["ragas_metrics"]
    ret_summary = report["retrieval_metrics"]
    ref_summary = report["refusal_metrics"]

    lines = [
        "# RAGAS Evaluation Report",
        "",
        f"- **Generated:** {meta['generated_at']}",
        f"- **Dataset:** `{meta['dataset_path']}` ({meta['valid_records']} valid records, {meta['invalid_records']} invalid)",
        f"- **Embedding Model:** `{meta['embedding_model']}`",
        f"- **LLM Model:** `{meta['llm_model']}` (Judge: `{ragas_summary.get('judge_model') or 'skipped'}`)",
        f"- **Top-K:** `{meta['top_k']}` | **Similarity Threshold:** `{meta['similarity_threshold']}`",
        f"- **Mode:** `{meta['mode']}`",
        "",
        "## RAGAS Metrics",
        "",
        "| Metric | Mean Score | Samples Scored |",
        "| --- | --- | --- |",
    ]
    scores = ragas_summary.get("scores", {})
    counts = ragas_summary.get("scored_counts", {})
    for m in RAGAS_METRIC_NAMES:
        lines.append(f"| {m.replace('_', ' ').title()} | {_fmt_score(scores.get(m))} | {counts.get(m, 0)} |")

    if ragas_summary.get("error"):
        lines.extend(["", f"> **RAGAS Error:** {ragas_summary['error']}"])

    lines.extend([
        "",
        "## Retrieval Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Recall@{ret_summary['k']} | {_fmt_score(ret_summary['recall_at_k'])} |",
        f"| Precision@{ret_summary['k']} | {_fmt_score(ret_summary['precision_at_k'])} |",
        f"| Retrieval Success Count | {ret_summary['retrieval_success_count']}/{ret_summary['total_in_scope_evaluated']} ({_fmt_score(ret_summary['hit_rate_percent'], '%')}) |",
        f"| Retrieval Failure Count | {ret_summary['retrieval_failure_count']} |",
        "",
        "## Refusal Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Out-of-Scope Questions | {ref_summary['total_out_of_scope']} |",
        f"| Correct Refusals | {ref_summary['correct_refusals']} |",
        f"| Incorrect Refusals (Answered OOS) | {ref_summary['incorrect_refusals']} |",
        f"| Refusal Accuracy | {_fmt_score(ref_summary['refusal_accuracy_percent'], '%')} |",
        f"| False Refusals (In-Scope) | {ref_summary['false_refusals']}/{ref_summary['total_in_scope']} ({_fmt_score(ref_summary['false_refusal_rate_percent'], '%')}) |",
        "",
        "## Failure Analysis",
        "",
    ])

    all_failures = report["failure_analysis"]
    if not all_failures:
        lines.append("No retrieval, refusal, or pipeline failures detected.")
    else:
        for f in all_failures:
            srcs = ", ".join(f["retrieved_sources"]) if f["retrieved_sources"] else "(none)"
            lines.extend([
                f"### [{f['category']}] {f['id']}: {f['question']}",
                f"- **Expected:** {f['expected_result']}",
                f"- **Actual:** {f['actual_result']}",
                f"- **Retrieved Sources:** {srcs}",
                f"- **Failure Reason:** `{f['failure_reason']}`",
                "",
            ])

    if report["ragas_errors"]:
        lines.extend(["## Metric / Evaluation Errors", ""])
        for err in report["ragas_errors"]:
            lines.append(f"- `{err.get('id')}` / `{err.get('metric')}`: {err.get('error')}")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, csv_path, md_path


def print_summary(report: dict) -> None:
    print("\n================ RAGAS Evaluation Report ================")
    print("\n--- RAGAS Metrics ---")
    scores = report["ragas_metrics"].get("scores", {})
    counts = report["ragas_metrics"].get("scored_counts", {})
    for m in RAGAS_METRIC_NAMES:
        print(f"  {m:<22} {_fmt_score(scores.get(m)):<8} (n={counts.get(m, 0)})")
    if report["ragas_metrics"].get("error"):
        print(f"  ERROR: {report['ragas_metrics']['error']}")

    r = report["retrieval_metrics"]
    print("\n--- Retrieval Metrics ---")
    print(f"  Recall@{r['k']:<15} {_fmt_score(r['recall_at_k'])}")
    print(f"  Precision@{r['k']:<12} {_fmt_score(r['precision_at_k'])}")
    print(f"  Success / Total        {r['retrieval_success_count']}/{r['total_in_scope_evaluated']} ({_fmt_score(r['hit_rate_percent'], '%')})")
    print(f"  Failures               {r['retrieval_failure_count']}")

    f = report["refusal_metrics"]
    print("\n--- Refusal Metrics ---")
    print(f"  Out-of-scope total     {f['total_out_of_scope']}")
    print(f"  Correct refusals       {f['correct_refusals']}")
    print(f"  Incorrect refusals     {f['incorrect_refusals']}")
    print(f"  Refusal accuracy       {_fmt_score(f['refusal_accuracy_percent'], '%')}")
    print(f"  False refusals (in)    {f['false_refusals']}/{f['total_in_scope']} ({_fmt_score(f['false_refusal_rate_percent'], '%')})")

    print("\n--- Failure Analysis ---")
    if not report["failure_analysis"]:
        print("  None")
    else:
        for item in report["failure_analysis"]:
            print(f"  [{item['category']}] {item['id']}: {item['question']}")
            print(f"      reason:   {item['failure_reason']}")
            print(f"      expected: {item['expected_result']}")
            print(f"      actual:   {item['actual_result']}")
            print(f"      sources:  {item['retrieved_sources']}")

    if report["ragas_errors"]:
        print(f"\n--- Metric Errors ({len(report['ragas_errors'])}) ---")
        for err in report["ragas_errors"][:10]:
            print(f"  {err.get('id')} / {err.get('metric')}: {err.get('error')}")


# ---------------------------------------------------------------------------
# 8. CLI entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the Kubernetes Docs RAG pipeline with RAGAS.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to evaluation JSON dataset")
    parser.add_argument("--out-dir", default=str(DEFAULT_RESULTS_DIR), help="Folder to save reports")
    parser.add_argument("--k", type=int, default=None, help="Top-K chunks to retrieve (default: TOP_K from config)")
    parser.add_argument("--threshold", type=float, default=None, help="Override SIMILARITY_THRESHOLD")
    parser.add_argument("--judge-model", default=None, help="Override RAGAS judge model (default: RAGAS_JUDGE_MODEL or LLM_MODEL)")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to wait between LLM API calls")
    parser.add_argument("--api", default=None, help="Optional running FastAPI base URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--skip-ragas", action="store_true", help="Skip Gemini answer/RAGAS calls (retrieval + Layer 1 refusal only)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Apply threshold override before importing src.config.
    if args.threshold is not None:
        os.environ["SIMILARITY_THRESHOLD"] = str(args.threshold)

    from src.config import settings, setup_logging
    from src.rag.service import RAGService

    setup_logging("WARNING")
    dataset_path = Path(args.dataset)
    out_dir = Path(args.out_dir)
    top_k = args.k or settings.top_k
    judge_model = args.judge_model or os.getenv("RAGAS_JUDGE_MODEL") or settings.llm_model

    print(f"Loading dataset: {dataset_path}")
    records, invalid_errors = load_and_validate_dataset(dataset_path)
    print(f"Valid records: {len(records)} | Invalid records skipped: {len(invalid_errors)}")

    if not records:
        raise RuntimeError("No valid evaluation records found.")

    print(f"\nRunning existing RAG pipeline (top_k={top_k}, threshold={settings.similarity_threshold})...")
    rag = RAGService()
    collect_pipeline_outputs(
        records=records,
        rag=rag,
        top_k=top_k,
        api_url=args.api,
        skip_generation=args.skip_ragas,
        delay_seconds=args.delay,
    )

    retrieval_metrics = evaluate_retrieval(records, top_k=top_k)
    refusal_metrics = evaluate_refusals(records)

    if args.skip_ragas:
        ragas_metrics = {
            "judge_model": None,
            "dataset_samples": 0,
            "samples_evaluated": 0,
            "scores": {m: None for m in RAGAS_METRIC_NAMES},
            "scored_counts": {m: 0 for m in RAGAS_METRIC_NAMES},
            "error_count": 0,
            "skipped": True,
        }
        ragas_errors: list[dict] = []
    else:
        print(f"\nRunning RAGAS evaluation (judge={judge_model})...")
        ragas_metrics, ragas_errors = asyncio.run(
            run_ragas_metrics(records, judge_model=judge_model, delay_seconds=args.delay)
        )

    failure_analysis = []
    for item in retrieval_metrics["failures"]:
        failure_analysis.append({"category": "Retrieval", **item})
    for item in refusal_metrics["failures"]:
        failure_analysis.append({"category": "Refusal", **item})

    mode = "retrieval-only" if args.skip_ragas else ("api+ragas" if args.api else "full-ragas")
    report = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dataset_path": str(dataset_path),
            "valid_records": len(records),
            "invalid_records": len(invalid_errors),
            "invalid_record_errors": invalid_errors,
            "embedding_model": settings.embedding_model,
            "llm_model": settings.llm_model,
            "top_k": top_k,
            "similarity_threshold": settings.similarity_threshold,
            "mode": mode,
        },
        "ragas_metrics": ragas_metrics,
        "retrieval_metrics": retrieval_metrics,
        "refusal_metrics": refusal_metrics,
        "failure_analysis": failure_analysis,
        "ragas_errors": ragas_errors,
        "records": records,
    }

    json_path, csv_path, md_path = write_reports(report, out_dir)
    print_summary(report)
    print(f"\nSaved reports:\n  - {json_path}\n  - {csv_path}\n  - {md_path}")


if __name__ == "__main__":
    main()
