"""Field-level scoring of extracted postings against hand labels."""

from __future__ import annotations

from collections import defaultdict

from .schema import FIELDS, JobPosting


def _norm(v):
    return v.strip().lower() if isinstance(v, str) else v


def skills_prf(pred: list[str], gold: list[str]) -> tuple[float, float, float]:
    p, g = {s.lower() for s in pred}, {s.lower() for s in gold}
    if not p and not g:
        return 1.0, 1.0, 1.0
    tp = len(p & g)
    precision = tp / len(p) if p else 0.0
    recall = tp / len(g) if g else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def score(preds: list[JobPosting | None], golds: list[dict]) -> dict:
    """Exact-match accuracy per scalar field (case-insensitive) and
    micro-averaged precision/recall/F1 for the skills list.
    A failed extraction (None) counts as wrong on every field."""
    correct = defaultdict(int)
    tp = n_pred = n_gold = 0
    valid = 0
    for pred, gold in zip(preds, golds):
        gold_p = JobPosting.model_validate(gold)
        if pred is not None:
            valid += 1
        for f in FIELDS:
            if f == "skills":
                continue
            if pred is not None and _norm(getattr(pred, f)) == _norm(getattr(gold_p, f)):
                correct[f] += 1
        ps = {s.lower() for s in (pred.skills if pred else [])}
        gs = {s.lower() for s in gold_p.skills}
        tp += len(ps & gs)
        n_pred += len(ps)
        n_gold += len(gs)

    n = len(golds)
    result = {f: correct[f] / n for f in FIELDS if f != "skills"}
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    result["skills_precision"] = precision
    result["skills_recall"] = recall
    result["skills_f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    result["valid_json_rate"] = valid / n
    scalar = [result[f] for f in FIELDS if f != "skills"]
    result["overall_field_accuracy"] = sum(scalar) / len(scalar)
    return result
