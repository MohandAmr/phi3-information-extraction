"""Extract fields from a job posting.

    python run.py posting.txt
    python run.py --text "We are hiring a Data Analyst in Cairo..."
"""

import argparse
import json
import sys
from pathlib import Path

from evaluate import load_jsonl
from extractor import Extractor, OllamaLLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("file", nargs="?", help="Text file with one job posting")
    parser.add_argument("--text", help="Posting text (instead of a file)")
    parser.add_argument("--zero-shot", action="store_true", help="Don't include worked examples in the prompt")
    args = parser.parse_args()

    if args.text:
        text = args.text
    elif args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()

    examples = [] if args.zero_shot else load_jsonl("data/train.jsonl")
    result = Extractor(OllamaLLM(), examples).extract(text)
    if result.posting is None:
        sys.exit(f"Extraction failed after {result.attempts} attempt(s): {result.error}\nRaw output:\n{result.raw}")
    print(json.dumps(result.posting.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
