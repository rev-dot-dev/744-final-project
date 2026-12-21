import argparse
import json
import sys
import urllib.error
import urllib.request

import ollama

from kev_finetune import DEFAULT_WORKLOAD_SPEC

HALLUCINATION_Q = DEFAULT_WORKLOAD_SPEC["questions"]["hallucination"]
DEFAULT_QUESTION_ID = "hallucination"
DEFAULT_MODEL = "kev:0.8b-q8_0"
DEFAULT_BASE_URL = "http://localhost:8009"
DEFAULT_QUESTION = HALLUCINATION_Q["instructions"]
DEFAULT_CRITERIA = HALLUCINATION_Q.get("criteria")
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"

def ask_kev_yes_no(
    text,
    question=DEFAULT_QUESTION,
    question_id=DEFAULT_QUESTION_ID,
    criteria=DEFAULT_CRITERIA,
    model=DEFAULT_MODEL,
    base_url=DEFAULT_BASE_URL,
    threshold=0.5,
    timeout=30.0,
):
    # Build the /v1/systemone payload using the fine-tuned hallucination question spec.
    endpoint = f"{base_url.rstrip('/')}/v1/systemone"
    q_payload = {"type": HALLUCINATION_Q["type"], "instructions": question}
    if criteria is not None:
        q_payload["criteria"] = criteria

    payload = {
        "model": model,
        "state": text,
        "questions": {question_id: q_payload},
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    # POST to the local kev.serve instance and distinguish HTTP vs. connection errors.
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Kev API error ({exc.code}): {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach Kev at {endpoint}. Make sure `kev.serve` is running."
        ) from exc

    prob = float(data["answers"][question_id]["noul"])
    return {
        "answer": "yes" if prob >= threshold else "no",
        "probability": prob,
        "model": data.get("model", model),
        "usage": data.get("usage", {}),
        "latency_ms": data.get("latency_ms"),
    }


def run_llama_kev_pipeline(message):
    # Generate a response with llama3.1:8b, then score it with Kev.
    chat_result = ollama.chat(
        model=DEFAULT_OLLAMA_MODEL,
        messages=[{"role": "user", "content": message}],
    )
    llama_response = chat_result["message"]["content"]
    kev_response = ask_kev_yes_no(text=llama_response)
    return {"llama_response": llama_response, "kev_response": kev_response}

def main():
    parser = argparse.ArgumentParser(
        description="Run a yes/no decision pipeline against a locally hosted Kev model."
    )
    parser.add_argument("text", nargs="?", help="Input text to evaluate (or pass via stdin / prompt).")
    parser.add_argument("--pipeline", action="store_true", help="Run llama3.1 -> Kev instead of Kev directly.")
    args = parser.parse_args()

    # Read input text from CLI arg, piped stdin, or interactive prompt.
    if args.text is not None:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read().strip()
    else:
        text = input("Enter input text: ").strip()

    if not text:
        print("Error: input text cannot be empty.", file=sys.stderr)
        return 1

    if args.pipeline:
        out = run_llama_kev_pipeline(text)
        kev = out["kev_response"]
        print("=== llama3.1 response ===")
        print(out["llama_response"])
        print("\n=== Kev response ===")
        print(f"{kev['answer']} (p={kev['probability']:.3f})")
    else:
        result = ask_kev_yes_no(text)
        print(f"{result['answer']} (p={result['probability']:.3f})")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
