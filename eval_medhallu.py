"""Calibrate and evaluate Kev checkpoints on the MedHallu split."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

KEV_ROOT = Path(__file__).resolve().parent / "kev"
if str(KEV_ROOT) not in sys.path:
    sys.path.insert(0, str(KEV_ROOT))

import torch
# These are all from kev so make sure to run using the kev virtual environment
from kev.benchmark import evaluate_records
from kev.checkpoint import LoadOptions, read_meta, write_meta
from kev.data import load_records
from kev.metrics import fit_temperature
from kev.predictors import LocalPredictor
from kev.suite import SERVING_CONTEXT, write_json

# Keys from kev.metrics to report 
KEYS = (
    ("accuracy", "acc", "{:.3f}"),
    ("brier", "brier", "{:.3f}"),
    ("nll", "nll", "{:.3f}"),
    ("ece", "ece", "{:.3f}"),
    ("confident errors (p>=0.9, wrong)", "confident_error_rate", "{:.3f}"),
    ("coverage at 5% error", "coverage_at_5pct_error", "{:.2f}"),
    ("mean confidence", "mean_conf", "{:.3f}"),
)

def score_checkpoint(run, calibration, development, out_dir, write_temp = False):
    predictor = LocalPredictor(run, "cuda", LoadOptions(temperature=1.0), context=SERVING_CONTEXT)
    try:
        _, cal_rows = evaluate_records(calibration, predictor, out_dir / "calibration")
        T = fit_temperature(cal_rows, aggregation="micro")
        report, dev_rows = evaluate_records(development, predictor, out_dir / "development", T)
    finally:
        # Clean things up to open up memory for next eval, otherwise model will stay cached
        del predictor
        gc.collect()
        torch.cuda.empty_cache()

    # write fitted temp to data
    if write_temp:
        meta = read_meta(run)
        meta.temperature = T
        write_meta(run, meta)

    summary = {
        "run": run,
        "temperature": T,
        "raw": report["clean"],
        "calibrated": report["calibrated_clean"],
        "n_calibration": len(calibration),
        "n_development": len(development),
    }
    write_json(out_dir / "summary.json", summary)
    return summary


def format_comparison(columns):
    # Find longest label and column width, +2 gives space
    width = max(len(label) for label, _, _ in KEYS) + 2
    col_w = max(14, *(len(title) + 2 for title, _ in columns))
    # Build header row; initial row is padded with spaces to align with the label column
    lines = [" " * width + "".join(f"{title:>{col_w}}" for title, _ in columns)]
    # Build each row of metrics, formatting values and using "n/a" for missing values
    for label, key, fmt in KEYS:
        row = f"{label:<{width}}"
        for _, metrics in columns:
            val = metrics.get(key)
            row += f"{(fmt.format(val) if val is not None else 'n/a'):>{col_w}}"
        lines.append(row)
    return "\n".join(lines)


def main():
    # Calibration fits a temperature on the calibration set for confidence, dev set is for evals
    split_dir = Path("data/medhallu/split")
    calibration = load_records(split_dir / "calibration.jsonl")
    development = load_records(split_dir / "development.jsonl")
    eval_root = Path("runs/kev-0.8b-medhallu/eval")

    ft_summary = score_checkpoint(
        "runs/kev-0.8b-medhallu",
        calibration,
        development,
        eval_root / "finetuned",
        write_temp=True,
    )
    base_summary = score_checkpoint(
        "jaredpalmer/kev-0.8b",
        calibration,
        development,
        eval_root / "baseline",
        write_temp=False,
    )

    write_json(eval_root / "comparison.json", {"baseline": base_summary, "finetuned": ft_summary})
    print(f"\nFitted temperatures: baseline T={base_summary['temperature']:.3f}, finetuned T={ft_summary['temperature']:.3f}\n")
    print(
        format_comparison(
            [
                ("base (raw)", base_summary["raw"]),
                ("base (cal)", base_summary["calibrated"]),
                ("ft (raw)", ft_summary["raw"]),
                ("ft (cal)", ft_summary["calibrated"]),
            ]
        )
    )

if __name__ == "__main__":
    main()
