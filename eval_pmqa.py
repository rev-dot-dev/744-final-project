# Baseline evaluation of llama3.1:8b on PubMedQA using reusable QKA intermediate states.

import argparse
import json
import re
import string
from pathlib import Path

import ollama
import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = ROOT_DIR / "pubmedqa_data" / "data" / "pqaa_dev_set.json"
DEFAULT_QKA_OUT = ROOT_DIR / "runs" / "pmqa_baseline_qka.json"
DEFAULT_PRED_OUT = ROOT_DIR / "runs" / "pmqa_baseline_preds.json"

DEFAULT_LLAMA_MODEL = "llama3.1:8b"
# Matches kev_finetune.py DEFAULT_WORKLOAD_SPEC["domain"]
BIOMEDICAL_DOMAIN_CONTEXT = (
    "Biomedical question answering grounded in retrieved PubMed abstracts."
)

def load_pubmedqa_dataset(dataset_path=DEFAULT_DATASET_PATH, limit=None, filter_pmids=None):
    with Path(dataset_path).open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Allow filtering for kev evaluation, since --limit might be used
    if filter_pmids is not None:
        data = {pmid: row for pmid, row in data.items() if pmid in filter_pmids}
    if limit is not None:
        data = dict(list(data.items())[:limit])
    return data

def save_json(data, path):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return out_path

def parse_decision(raw_text):
    # Strip output or default to "maybe"
    cleaned = raw_text.strip().lower().strip(string.punctuation + string.whitespace)
    if cleaned in ("yes", "no", "maybe"):
        return cleaned
    return "maybe"

def evaluate_predictions(predictions, dataset):
    # Check to make sure pmids are in both predictions and dataset
    pmids = [p for p in predictions if p in dataset and "final_decision" in dataset[p]]
    if not pmids:
        raise ValueError("No overlapping PMIDs with 'final_decision' labels found for evaluation.")

    labels = ["yes", "no", "maybe"]
    truth = [dataset[p]["final_decision"] for p in pmids]
    preds = [predictions[p] for p in pmids]

    # Compute confusion matrix and sklearn's formatted per-class report
    cm = confusion_matrix(truth, preds, labels=labels)
    report = classification_report(truth, preds, labels=labels, digits=4, zero_division=0)

    return {
        "n": len(pmids),
        "labels": labels,
        "accuracy": float(accuracy_score(truth, preds)),
        "macro_f1": float(f1_score(truth, preds, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "report": report,
    }


def format_evaluation_report(metrics):
    labels = metrics["labels"]
    lines = [
        f"Evaluated n={metrics['n']}",
        f"Accuracy {metrics['accuracy']:.6f}",
        f"Macro-F1 {metrics['macro_f1']:.6f}",
        "",
        metrics["report"].rstrip(),
        "",
        "Confusion Matrix (rows=truth, cols=pred):",
        f"{'':<8}" + "".join(f"{label:>8}" for label in labels),
    ]
    for label, row in zip(labels, metrics["confusion_matrix"]):
        lines.append(f"{label:<8}" + "".join(f"{val:>8d}" for val in row))
    return "\n".join(lines)

def run_baseline_eval(limit=None):
    dataset = load_pubmedqa_dataset(DEFAULT_DATASET_PATH, limit=limit)
    qka_records = {}
    predictions = {}

    for pmid, item in tqdm.tqdm(dataset.items(), total=len(dataset)):
        # Build Question + Knowledge from the PubMedQA entry
        question = str(item["QUESTION"]).strip()
        contexts = item["CONTEXTS"]
        knowledge = contexts if isinstance(contexts, str) else "\n\n".join(str(c).strip() for c in contexts)

        # Generate Answer with llama3.1:8b (temp=0 for determinism)
        answer_prompt = (
            f"Domain: {BIOMEDICAL_DOMAIN_CONTEXT}\n"
            "Answer the Question using only the provided Knowledge (retrieved PubMed abstracts). "
            "Do not invent facts or claims that are unsupported by or contradict the Knowledge.\n\n"
            f"Question:\n{question}\n\n"
            f"Knowledge:\n{knowledge}\n\n"
            "Answer:"
        )
        answer_resp = ollama.chat(
            model=DEFAULT_LLAMA_MODEL,
            messages=[{"role": "user", "content": answer_prompt}],
            options={"temperature": 0.0},
        )
        answer = answer_resp["message"]["content"].strip()
        qka = {"Question": question, "Knowledge": knowledge, "Answer": answer}

        # For evaluation, ask llama3.1:8b to classify the QKA state into yes/no/maybe
        decision_prompt = (
            f"Domain: {BIOMEDICAL_DOMAIN_CONTEXT}\n"
            "Based on the Question, Knowledge, and Answer below, classify the final answer "
            "to the Question as yes, no, or maybe.\n"
            "Respond with ONLY one word: yes, no, or maybe. "
            "Do not include any punctuation, explanation, or extra text.\n\n"
            f"Question:\n{qka['Question']}\n\n"
            f"Knowledge:\n{qka['Knowledge']}\n\n"
            f"Answer:\n{qka['Answer']}\n\n"
            "Decision:"
        )
        decision_resp = ollama.chat(
            model=DEFAULT_LLAMA_MODEL,
            messages=[{"role": "user", "content": decision_prompt}],
            options={"temperature": 0.0},
        )
        decision = parse_decision(decision_resp["message"]["content"])

        qka_records[pmid] = qka
        predictions[pmid] = decision

    # Save QKA states (for kev eval) and final predictions, then report metrics
    save_json(qka_records, DEFAULT_QKA_OUT)
    save_json(predictions, DEFAULT_PRED_OUT)
    metrics = evaluate_predictions(predictions, dataset)
    print(f"\nSaved QKA states to: {DEFAULT_QKA_OUT}")
    print(f"Saved predictions to: {DEFAULT_PRED_OUT}")
    print(format_evaluation_report(metrics))
    return qka_records, predictions, metrics

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate llama3.1:8b on PubMedQA with reusable QKA intermediate states."
    )
    parser.add_argument("--limit", type=int, help="Optional maximum number of instances to evaluate.")
    args = parser.parse_args()
    run_baseline_eval(limit=args.limit)

if __name__ == "__main__":
    main()
