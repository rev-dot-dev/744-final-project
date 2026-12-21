# Evaluates pgvector cosine-similarity retrieval on the PubMedQA dev set.

import argparse
import math
import time
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from db import get_connection
from embed_pipeline import BATCH_SIZE, DEFAULT_MODEL, flush_batch
from eval_pmqa import DEFAULT_DATASET_PATH, load_pubmedqa_dataset, save_json

DEFAULT_OUT_PATH = Path(__file__).resolve().parent / "runs" / "retrieval_eval_pmqa_dev.json"

RETRIEVE_KEYS_SQL = """
SELECT pmid, section_index
FROM pubmed_sections
ORDER BY embedding <=> %s::vector
LIMIT %s;
"""

def build_context_records(dataset):
    # Turn each context element into a section record for embedding and upserting
    records = []
    relevant_map = {}

    for pmid, item in dataset.items():
        # Grab the contexts from PubMedQA dev-set if they exist (should always be 1 or more)
        contexts = item.get("CONTEXTS") or []
        labels = item.get("LABELS") or []
        rel_keys = set()

        for idx, raw_context in enumerate(contexts):
            text = str(raw_context).strip()
            if not text:
                continue
            label = str(labels[idx]).strip().upper() if idx < len(labels) and labels[idx] else None
            content = f"{label}: {text}" if label else text
            records.append(
                {
                    "pmid": pmid,
                    "section_index": idx,
                    "section_label": label,
                    "title": None,
                    "content": content,
                    "authors": None,
                    "journal": None,
                    "pub_date": None,
                    "embed_text": content,
                }
            )
            rel_keys.add((pmid, idx))

        if rel_keys:
            relevant_map[pmid] = rel_keys

    return records, relevant_map


def evaluate_retrieval(conn, model, dataset, relevant_map, top_k):
    # Encode all dev-set **questions**, then retrieve top-k contexts from the database 
    # and compute precision@k, recall@k, and hit rate@k
    pmids = [pmid for pmid in dataset if pmid in relevant_map]
    questions = [str(dataset[pmid]["QUESTION"]).strip() for pmid in pmids]
    print(f"Encoding {len(questions)} questions on device='{model.device}'...")
    query_embeddings = model.encode(
        questions,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    precisions = []
    recalls = []
    hits = 0

    # Find top-k for each question and score using original contexts as the only relevant records
    with conn.cursor() as cur:
        for pmid, q_emb in tqdm(
            zip(pmids, query_embeddings),
            total=len(pmids),
            desc=f"Evaluating @{top_k}",
            unit="query",
        ):
            cur.execute(RETRIEVE_KEYS_SQL, (q_emb.tolist(), top_k))
            retrieved_keys = {(row[0], int(row[1])) for row in cur.fetchall()}
            rel_keys = relevant_map[pmid]
            n_rel_retrieved = len(retrieved_keys & rel_keys)

            # Keep track of metrics, compute avg at end
            precisions.append(n_rel_retrieved / top_k)
            recalls.append(n_rel_retrieved / len(rel_keys))
            if n_rel_retrieved > 0:
                hits += 1


    n = len(pmids)
    return {
        "n_questions": n,
        "top_k": top_k,
        "precision_at_k": sum(precisions) / n if n else 0.0,
        "recall_at_k": sum(recalls) / n if n else 0.0,
        "hit_rate_at_k": hits / n if n else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Upsert PubMedQA dev-set contexts and evaluate Precision@k / Recall@k."
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for smoke tests")
    args = parser.parse_args()

    # Load PubMedQA dev set and use ceil(avg contexts per question) as top_k
    dataset = load_pubmedqa_dataset(DEFAULT_DATASET_PATH, limit=args.limit)
    records, relevant_map = build_context_records(dataset)
    context_counts = [len(relevant_map[pmid]) for pmid in relevant_map]
    avg_contexts = sum(context_counts) / len(context_counts)
    top_k = math.ceil(avg_contexts)
    print(
        f"Loaded {len(relevant_map)} dev-set examples ({len(records)} contexts). "
        f"Avg contexts = {avg_contexts:.4f} -> top_k = {top_k}."
    )

    # Load the embedding model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model '{DEFAULT_MODEL}' on device='{device}'...")
    model = SentenceTransformer(DEFAULT_MODEL, device=device)

    # Upsert dev-set **contexts** into the database and check if any overlap (hopefully not)
    t0 = time.time()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM pubmed_sections;")
            rows_before = cur.fetchone()[0]
        print(f"Rows in pubmed_sections before upsert: {rows_before}")

        # Reuse embed_pipeline.flush_batch to embed and upsert contexts
        upserted = 0
        for start in tqdm(range(0, len(records), BATCH_SIZE), desc="Upserting dev contexts", unit="batch"):
            upserted += flush_batch(conn, model, records[start : start + BATCH_SIZE])

        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM pubmed_sections;")
            rows_after = cur.fetchone()[0]
        print(f"Rows in pubmed_sections after upsert: {rows_after} (upserted {upserted} records)")

        # With all contexts inserted, perform evals
        metrics = evaluate_retrieval(conn, model, dataset, relevant_map, top_k=top_k)

    # Save summary JSON and print the report
    summary = {
        "dataset": str(DEFAULT_DATASET_PATH),
        "model": DEFAULT_MODEL,
        "device": device,
        "rows_before_upsert": rows_before,
        "rows_after_upsert": rows_after,
        "contexts_upserted": upserted,
        "avg_contexts": avg_contexts,
        "min_contexts": min(context_counts),
        "max_contexts": max(context_counts),
        "elapsed_seconds": round(time.time() - t0, 2),
        **metrics,
    }
    save_json(summary, DEFAULT_OUT_PATH)

    # Print eval summary, 4 decimal places
    print("\n=== Retrieval Evaluation Summary (PubMedQA Dev Set) ===")
    print(f"Questions evaluated : {summary['n_questions']}")
    print(f"DB rows (after)     : {summary['rows_after_upsert']}")
    print(f"Avg contexts / Q    : {summary['avg_contexts']:.4f} (min={summary['min_contexts']}, max={summary['max_contexts']})")
    print(f"top_k (ceil avg)    : {summary['top_k']}")
    print(f"Precision@{top_k:<2}        : {summary['precision_at_k']:.4f}")
    print(f"Recall@{top_k:<2}           : {summary['recall_at_k']:.4f}")
    print(f"Hit Rate@{top_k:<2}         : {summary['hit_rate_at_k']:.4f}")
    print(f"Full Recall@{top_k:<2}      : {summary['full_recall_rate_at_k']:.4f}")
    print(f"Elapsed             : {summary['elapsed_seconds']:.1f}s")
    print(f"Saved summary to    : {DEFAULT_OUT_PATH}")


if __name__ == "__main__":
    main()
