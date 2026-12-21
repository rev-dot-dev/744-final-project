import json
import random
import subprocess
import sys
from pathlib import Path
from datasets import load_dataset

CONVERT_SCRIPT = Path(__file__).resolve().parent / "kev" / "skills" / "kev-finetune" / "scripts" / "convert_data.py"

DEFAULT_WORKLOAD_SPEC = {
    "name": "medhallu-hallucination-detection",
    "domain": "Biomedical question answering grounded in retrieved PubMed abstracts.",
    "questions": {
        "hallucination": {
            "type": "noul",
            "instructions": (
                "Is the Answer a hallucination (contains claims unsupported by "
                "or contradicting the provided Knowledge)?"
            ),
            "criteria": {
                "true": "The answer is hallucinated or unsupported by the Knowledge.",
                "false": "The answer is grounded in and supported by the Knowledge.",
            },
        }
    },
}

# Return expert human labeled and artificially generated MedHallu datasets from Hugging Face
def load_medhallu_labeled():
    return (
        load_dataset("UTAustin-AIHealth/MedHallu", "pqa_labeled"),
        load_dataset("UTAustin-AIHealth/MedHallu", "pqa_artificial"),
    )

# The datasets are entirely contained in ["train"] split, so we can just return the dataset dicts as-is
def convert_to_jsonl(dataset):
    if hasattr(dataset, "keys") and "train" in dataset:
        dataset = dataset["train"]
    return [dict(row) for row in dataset]

# Each element has "ground_truth" and "hallucinated_answer" fields, which we expand into paired examples for Kev training/eval
# gt is labeled "no" (not hallucinated) and hallu is labeled "yes" (hallucinated)
def _expand_paired_examples(rows):
    expanded = []
    for row in rows:
        knowledge = row["Knowledge"]
        if isinstance(knowledge, list):
            knowledge = "\n\n".join(str(k) for k in knowledge)

        base = {
            "Question": row["Question"],
            "Knowledge": knowledge,
            "Difficulty Level": row.get("Difficulty Level", ""),
            "Category of Hallucination": row.get("Category of Hallucination", ""),
        }
        expanded.append({
            **base,
            "Answer": row["Hallucinated Answer"],
            "label": "yes",
        })
        expanded.append({
            **base,
            "Answer": row["Ground Truth"],
            "label": "no",
        })
    return expanded

def _write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def _read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_training_records(
    labeled_dataset,
    artificial_dataset,
    labeled_train_size=500,
    artificial_train_size=8000,
    output_dir="data/medhallu",
    seed=169,
):
    # Grab the datasets
    labeled_rows = convert_to_jsonl(labeled_dataset)
    artificial_rows = convert_to_jsonl(artificial_dataset)

    # Shuffle to deal with ordering bias
    rng = random.Random(seed)
    rng.shuffle(labeled_rows)
    rng.shuffle(artificial_rows)

    # Split into train/eval, combine human-labeled and artificially generated examples for each split
    train_source = labeled_rows[:labeled_train_size] + artificial_rows[:artificial_train_size]
    eval_source = labeled_rows[labeled_train_size:] + artificial_rows[artificial_train_size:]

    # Shuffle again to mix the two sources together
    rng.shuffle(train_source)
    rng.shuffle(eval_source)

    # Expand into yes/no examples
    train_raw = _expand_paired_examples(train_source)
    eval_raw = _expand_paired_examples(eval_source)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write workload spec and raw JSONL files for Kev convert_data.py script
    spec_path = out_dir / "workload.json"
    spec_path.write_text(json.dumps(DEFAULT_WORKLOAD_SPEC, indent=2) + "\n", encoding="utf-8")

    train_raw_path = out_dir / "train_raw.jsonl"
    eval_raw_path = out_dir / "eval_raw.jsonl"
    _write_jsonl(train_raw, train_raw_path)
    _write_jsonl(eval_raw, eval_raw_path)

    train_out_path = out_dir / "train.jsonl"
    eval_out_path = out_dir / "eval.jsonl"

    # Parallelize the conversion step by calling the Kev convert_data.py script for each of train/eval
    for raw_path, out_path in ((train_raw_path, train_out_path), (eval_raw_path, eval_out_path)):
        subprocess.run(
            [
                sys.executable,
                str(CONVERT_SCRIPT),
                str(spec_path),
                str(raw_path),
                "--state",
                "Question,Knowledge,Answer",
                "--label",
                "hallucination=label",
                "--out",
                str(out_path),
            ],
            check=True,
        )

    return _read_jsonl(train_out_path), _read_jsonl(eval_out_path)


if __name__ == "__main__":
    labeled_ds, artificial_ds = load_medhallu_labeled()
    train_records, eval_records = generate_training_records(labeled_ds, artificial_ds)
    print(f"Generated {len(train_records)} training records and {len(eval_records)} eval records.")
