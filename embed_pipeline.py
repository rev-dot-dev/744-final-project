import argparse
import re
import time

import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from db import get_connection, upsert_sections
from xml_parser import parse_xml

DEFAULT_MODEL = "neuml/bioclinical-modernbert-base-embeddings"
DEFAULT_XML_PATH = "./pubmed_data/pubmed26n1100.xml.gz"
BATCH_SIZE = 16

# Regex to match the "LABEL: text" prefix produced by xml_parser.extract_abstract_text
LABEL_PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 /\-]{0,48}):\s+(.*)$", re.DOTALL)

def split_label(section_text):
    # Only treat all-caps prefixes as structured abstract section labels.
    match = LABEL_PREFIX_RE.match(section_text)
    if match and match.group(1).isupper():
        return match.group(1).strip(), section_text
    return None, section_text


def iter_section_records(xml_path, limit_articles=None):
    articles_seen = 0
    for article in parse_xml(xml_path):
        # Skip articles without a non-empty abstract or PMID
        abstract_sections = [s for s in (article.get("abstract") or []) if s and s.strip()]
        pmid = article.get("pmid")
        if not abstract_sections or not pmid:
            continue

        title = article.get("title").strip() if article.get("title") else None

        # Yield one record per abstract section
        for section_index, raw_section in enumerate(abstract_sections):
            section_text = raw_section.strip()
            section_label, content = split_label(section_text)
            # Bring title for useful information 
            embed_text = f"{title}\n{content}" if title else content
            yield {
                "pmid": pmid,
                "section_index": section_index,
                "section_label": section_label,
                "title": title,
                "content": content,
                "authors": article.get("authors"),
                "journal": article.get("journal"),
                "pub_date": article.get("pub_date"),
                "embed_text": embed_text,
            }

        articles_seen += 1
        if limit_articles is not None and articles_seen >= limit_articles:
            break


def flush_batch(conn, model, batch, encode_batch_size=BATCH_SIZE):
    # Get embeddings and upsert
    texts = [item["embed_text"] for item in batch]
    embeddings = model.encode(
        texts,
        batch_size=encode_batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    rows = [
        (
            item["pmid"],
            item["section_index"],
            item["section_label"],
            item["title"],
            item["content"],
            item["authors"],
            item["journal"],
            item["pub_date"],
            emb.tolist(),
        )
        for item, emb in zip(batch, embeddings)
    ]
    return upsert_sections(conn, rows)

def run_pipeline(limit=None):
    # Use gpu if available and load the embedding model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model '{DEFAULT_MODEL}' on device='{device}'...")
    model = SentenceTransformer(DEFAULT_MODEL, device=device)

    start = time.time()
    total_sections = 0
    batch = []

    # Stream sections from XML and upsert in batches
    with get_connection() as conn:
        # Progress bar for sections, not articles, since don't know how many sections there will be in advance
        pbar = tqdm(desc="Embedding sections", unit="sec")
        for record in iter_section_records(DEFAULT_XML_PATH, limit_articles=limit):
            batch.append(record)
            if len(batch) >= BATCH_SIZE:
                inserted = flush_batch(conn, model, batch)
                total_sections += inserted
                pbar.update(inserted)
                batch.clear()

        if batch:
            inserted = flush_batch(conn, model, batch)
            total_sections += inserted
            pbar.update(inserted)

        pbar.close()

    print(f"Done. Upserted {total_sections} sections in {time.time() - start:.1f}s.")


def main():
    parser = argparse.ArgumentParser(
        description="Embed PubMed labeled abstract sections into PostgreSQL (pgvector)."
    )
    parser.add_argument("--limit", type=int, default=None, help="Max number of articles (with abstracts) to ingest")
    args = parser.parse_args()
    run_pipeline(limit=args.limit)


if __name__ == "__main__":
    main()
