"""Tests with scripted fake model outputs: no Ollama needed.  python -m pytest"""

import json

import pytest

from evaluate import load_jsonl
from extractor import Extractor, JobPosting, build_prompt, parse_json, score

GOOD = {"job_title": "Data Analyst", "company": "Acme", "location": "Cairo",
        "employment_type": "Full Time", "work_mode": "on-site",
        "min_years_experience": 2, "skills": ["SQL", "sql", " Python "]}


class ScriptedLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.outputs.pop(0)


def test_parse_json_handles_fences_and_chatter():
    raw = "Sure! Here it is:\n```json\n" + json.dumps(GOOD) + "\n```"
    assert parse_json(raw)["company"] == "Acme"


def test_parse_json_rejects_non_json():
    with pytest.raises(ValueError):
        parse_json("I cannot help with that.")


def test_schema_normalises_values():
    p = JobPosting.model_validate(GOOD)
    assert p.employment_type == "full-time"
    assert p.work_mode == "onsite"
    assert p.skills == ["SQL", "Python"]


def test_extractor_retries_after_invalid_output():
    llm = ScriptedLLM(["not json at all", json.dumps(GOOD)])
    result = Extractor(llm, max_retries=1).extract("posting text")
    assert result.posting is not None and result.attempts == 2
    assert "invalid" in llm.prompts[1]


def test_extractor_gives_up_cleanly():
    bad = json.dumps({**GOOD, "employment_type": "sometimes"})
    result = Extractor(ScriptedLLM([bad, bad])).extract("x")
    assert result.posting is None and result.error


def test_few_shot_examples_in_prompt():
    prompt = build_prompt("NEW POSTING", [{"text": "EXAMPLE POSTING", "label": GOOD}])
    assert prompt.index("EXAMPLE POSTING") < prompt.index("NEW POSTING")
    assert prompt.rstrip().endswith("JSON:")


def test_score_perfect_and_failed_predictions():
    test = load_jsonl("data/test.jsonl")
    golds = [r["label"] for r in test]
    perfect = score([JobPosting.model_validate(g) for g in golds], golds)
    assert perfect["overall_field_accuracy"] == 1.0 and perfect["skills_f1"] == 1.0
    failed = score([None] * len(golds), golds)
    assert failed["valid_json_rate"] == 0.0 and failed["skills_recall"] == 0.0


def test_dataset_labels_are_valid():
    for path in ("data/train.jsonl", "data/test.jsonl"):
        for row in load_jsonl(path):
            JobPosting.model_validate(row["label"])
