"""Compare zero-shot and few-shot prompting on the labelled test set.

    python evaluate.py                    # both modes, phi3:mini
    python evaluate.py --model phi3:medium
"""

from __future__ import annotations

import argparse
import json
import time

from extractor import Extractor, OllamaLLM, score


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(extractor: Extractor, test: list[dict]) -> tuple[dict, float]:
    start = time.perf_counter()
    preds = [extractor.extract(row["text"]).posting for row in test]
    seconds = (time.perf_counter() - start) / len(test)
    return score(preds, [row["label"] for row in test]), seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Ollama model name (default phi3:mini)")
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--test", default="data/test.jsonl")
    args = parser.parse_args()

    llm = OllamaLLM(model=args.model)
    train, test = load_jsonl(args.train), load_jsonl(args.test)
    results = {
        "zero-shot": run(Extractor(llm, []), test),
        f"few-shot ({len(train)} examples)": run(Extractor(llm, train), test),
    }

    metrics = ["valid_json_rate", "overall_field_accuracy", "job_title", "company", "location",
               "employment_type", "work_mode", "min_years_experience", "skills_precision",
               "skills_recall", "skills_f1"]
    names = list(results)
    print(f"Model: {llm.model}   Test postings: {len(test)}\n")
    print(f"{'metric':<24}" + "".join(f"{n:>26}" for n in names))
    for m in metrics:
        print(f"{m:<24}" + "".join(f"{results[n][0][m]:>26.1%}" for n in names))
    print(f"{'seconds / posting':<24}" + "".join(f"{results[n][1]:>26.1f}" for n in names))


if __name__ == "__main__":
    main()
