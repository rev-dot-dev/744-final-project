import argparse

import torch
from sentence_transformers import SentenceTransformer

from db import get_connection, search_similar
from embed_pipeline import DEFAULT_MODEL

class PubMedRetriever:
    def __init__(self):
        # Auto-select GPU if available and load the embedding model.
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(DEFAULT_MODEL, device=self.device)

    def retrieve(self, query, top_k=5):
        # Encode the query and fetch the closest sections from Postgres.
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()
        with get_connection() as conn:
            return search_similar(conn, query_embedding, top_k=top_k)

def format_context(results):
    # Format retrieved sections into a compact prompt block for Llama 3.1.
    blocks = []
    for i, r in enumerate(results, start=1):
        meta_parts = [f"PMID: {r['pmid']}"]
        if r.get("pub_date"):
            meta_parts.append(r["pub_date"])
        if r.get("journal"):
            meta_parts.append(r["journal"])
        header = f"[{i}] {' | '.join(meta_parts)} (sim={r['similarity']:.3f})"
        lines = [header] + ([f"Title: {r['title']}"] if r.get("title") else []) + [r["content"]]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)

def main():
    parser = argparse.ArgumentParser(
        description="Retrieve top-k PubMed abstract sections via cosine similarity."
    )
    parser.add_argument("query", help="Search query text")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return")
    args = parser.parse_args()

    results = PubMedRetriever().retrieve(args.query, top_k=args.top_k)
    print(format_context(results))


if __name__ == "__main__":
    main()
