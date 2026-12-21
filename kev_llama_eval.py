import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from eval_pmqa import (
    DEFAULT_DATASET_PATH,
    DEFAULT_PRED_OUT,
    DEFAULT_QKA_OUT,
    evaluate_predictions,
    format_evaluation_report,
    load_pubmedqa_dataset,
    save_json,
)
from kev_pipeline import DEFAULT_BASE_URL, DEFAULT_MODEL, ask_kev_yes_no

DEFAULT_OUT_DIR = Path("runs/kev-0.8b-finetuned-gate-evals")
THRESHOLD = 0.5
TIMEOUT = 60.0
WORKERS = 8

def _rate_stats(records):
    # Summarize flagged count, hallucination rate, and mean p(hallucination) for a group
    n = len(records)
    if n == 0:
        return {"n": 0, "flagged": 0, "hallucination_rate": 0.0, "mean_p_hallucination": 0.0}
    flagged = sum(1 for r in records if r["predicted_hallucination"])
    mean_p = sum(r["p_hallucination"] for r in records) / n
    return {
        "n": n,
        "flagged": flagged,
        "hallucination_rate": flagged / n,
        "mean_p_hallucination": mean_p,
    }


def analyze_results(gate_records, dataset, preds):
    # Compare Kev hallucination rates across all, correct, and wrong llama3.1 predictions
    rows = list(gate_records.values())
    accepted_preds = {p: preds[p] for p, r in gate_records.items() if not r["predicted_hallucination"]}
    flagged_preds = {p: preds[p] for p, r in gate_records.items() if r["predicted_hallucination"]}

    return {
        "overall": _rate_stats(rows),
        "llama_correct": _rate_stats([r for r in rows if r["llama_correct"]]),
        "llama_wrong": _rate_stats([r for r in rows if not r["llama_correct"]]),
        "gating_impact": {
            "accepted": evaluate_predictions(accepted_preds, dataset) if accepted_preds else None,
            "flagged": evaluate_predictions(flagged_preds, dataset) if flagged_preds else None,
        },
    }


def _format_rate_line(label, stats):
    return (
        f"{label:<16}{stats['flagged']:5d}/{stats['n']:<5d} "
        f"({stats['hallucination_rate']*100:6.2f}%)  "
        f"mean_p={stats['mean_p_hallucination']:.4f}"
    )


def _format_gating_section(gating_impact):
    lines = ["=== Gating Impact on llama3.1 Accuracy ==="]
    for name, metrics in (("Accepted", gating_impact["accepted"]), ("Flagged", gating_impact["flagged"])):
        if metrics:
            lines.append(
                f"{name:<9}(n={metrics['n']}): "
                f"acc={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}"
            )
    return lines


def format_analysis_report(llama_metrics, analysis, *, skipped):
    header = [
        "Kev Gatekeeper Evaluation on PubMedQA (pqaa_dev_set.json)",
        f"Endpoint: {DEFAULT_BASE_URL} (threshold={THRESHOLD:.2f})",
        f"Evaluated: {analysis['overall']['n']} PMIDs (skipped={skipped})",
    ]
    rate_lines = [
        "=== Hallucination Rate: llama3.1 Correct vs. Wrong ===",
        _format_rate_line("Overall:", analysis["overall"]),
        _format_rate_line("llama3.1 Right:", analysis["llama_correct"]),
        _format_rate_line("llama3.1 Wrong:", analysis["llama_wrong"]),
    ]
    sections = [
        "\n".join(header),
        "=== Baseline llama3.1:8b Performance ===\n" + format_evaluation_report(llama_metrics),
        "\n".join(rate_lines),
        "\n".join(_format_gating_section(analysis["gating_impact"])),
    ]
    return "\n\n".join(sections)


def run_evaluation(limit=None):
    # Load saved QKA states, llama3.1 predictions, and matching PubMedQA ground truth.
    qka_map = json.loads(DEFAULT_QKA_OUT.read_text(encoding="utf-8"))
    preds_map = json.loads(DEFAULT_PRED_OUT.read_text(encoding="utf-8"))
    pmids = [p for p in qka_map if p in preds_map]
    if limit is not None:
        pmids = pmids[:limit]

    dataset = load_pubmedqa_dataset(DEFAULT_DATASET_PATH, filter_pmids=set(pmids))
    pmids = [p for p in pmids if p in dataset and "final_decision" in dataset[p]]
    llama_metrics = evaluate_predictions({p: preds_map[p] for p in pmids}, dataset)

    gate_records = {}
    skipped = {}
    total = len(pmids)

    # Query the running Kev server concurrently across PMIDs.
    def _eval_one(pmid):
        return pmid, ask_kev_yes_no(
            qka_map[pmid],
            model=DEFAULT_MODEL,
            base_url=DEFAULT_BASE_URL,
            threshold=THRESHOLD,
            timeout=TIMEOUT,
        )

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(_eval_one, pmid): pmid for pmid in pmids}
        for idx, fut in enumerate(as_completed(futures), 1):
            pmid = futures[fut]
            try:
                _, res = fut.result()
            except Exception as exc:
                skipped[pmid] = str(exc)
            else:
                llama_pred = preds_map[pmid]
                truth = dataset[pmid]["final_decision"]
                gate_records[pmid] = {
                    "p_hallucination": float(res["probability"]),
                    "predicted_hallucination": res["answer"] == "yes",
                    "kev_answer": res["answer"],
                    "llama_pred": llama_pred,
                    "final_decision": truth,
                    "llama_correct": llama_pred == truth,
                    "usage": res.get("usage", {}),
                    "latency_ms": res.get("latency_ms"),
                }
            if idx % 250 == 0 or idx == total:
                print(f"evaluated {idx}/{total} (ok={len(gate_records)}, skipped={len(skipped)})", flush=True)

    # Analyze gating performance, write output artifacts, and print the report.
    analysis = analyze_results(gate_records, dataset, {p: preds_map[p] for p in gate_records})
    report = format_analysis_report(llama_metrics, analysis, skipped=len(skipped))

    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json(gate_records, DEFAULT_OUT_DIR / "gate_predictions.json")
    save_json(llama_metrics, DEFAULT_OUT_DIR / "llama_eval_metrics.json")
    save_json(analysis, DEFAULT_OUT_DIR / "hallucination_analysis.json")
    if skipped:
        save_json(skipped, DEFAULT_OUT_DIR / "skipped.json")
    (DEFAULT_OUT_DIR / "report.txt").write_text(report + "\n", encoding="utf-8")

    print("\n" + report, flush=True)
    return analysis

def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Kev gatekeeper on PubMedQA QKA states.")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_evaluation(limit=args.limit)


if __name__ == "__main__":
    main()
