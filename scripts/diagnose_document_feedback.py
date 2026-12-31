#!/usr/bin/env python3
"""Exploratory delayed feedback on archived sentences, with no new inference.

Ask once per document at the first difference between the two completed
baseline outputs. A simulated reviewer chooses the one with fewer connector
errors on that sentence. A tie spends the opportunity without picking a rule.
Only later sentences use the reviewer's choice. This deliberately tests the
simple idea of locking a decoder after one correction.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_document_markers as markers
from scripts.verify_document_markers import parent, read, require, interval, _scores

REPORT = markers.REPORT / "delayed_feedback.json"


def errors(outcome):
    return outcome["hyphen"]["fp"] + outcome["hyphen"]["fn"]


def route(document):
    """Choose current predictions before comparing this sentence's errors."""
    choice, asked = None, False
    for case in sorted(document, key=lambda x: x["index"]):
        scores = case["conditions"]
        selected = choice or "markers"
        ask = (not asked and scores["fitted"]["prediction_sha256"] != scores["lexical"]["prediction_sha256"])
        if ask:
            asked = True
            difference = errors(scores["fitted"]) - errors(scores["lexical"])
            if difference:
                choice = "lexical" if difference > 0 else "fitted"
        yield {**case, "selected": selected, "feedback": (choice or "tie") if ask else None,
               "conditions": {**scores, "adaptive": scores[selected]}}


def summarize(cases, cfg):
    documents = defaultdict(list)
    for case in cases:
        documents[case["document_sha256"]].append(case)
    require(all(len({r["index"] for r in doc}) == len(doc) for doc in documents.values()),
            "Repeated sentence within document")
    rows = [r for d in documents.values() for r in route(d)]
    changed = [r for r in rows if r["selected"] != "markers"]
    requests = [r for r in rows if r["feedback"]]
    require(len(requests) <= len(documents) and all(r["selected"] == "markers" for r in requests),
            "The reviewed sentence must keep its original prediction")
    result = {"cases": len(rows), "documents": len(documents), "requests": len(requests),
              "feedback": dict(Counter(r["feedback"] for r in requests)),
              "later_sentences_with_choice": len(changed),
              "documents_with_later_choice": len({r["document_sha256"] for r in changed}),
              "changed_predictions": sum(r["conditions"]["adaptive"]["prediction_sha256"] !=
                                         r["conditions"]["markers"]["prediction_sha256"] for r in changed)}
    for arm, name in (("adaptive", "delayed_choice"), ("markers", "no_feedback")):
        result[name] = {"nonwhite_f1": parent.aggregate(rows, arm)["nonwhite"]["micro_f1"],
                        "hyphen_errors": sum(errors(r["conditions"][arm]) for r in rows),
                        "later_hyphen_errors": sum(errors(r["conditions"][arm]) for r in changed)}
    if rows[0]["group"].startswith("iu_"):
        result.update(interval(rows, "markers", cfg))
    return result


def audit(*, create=False, check_sources=True):
    checked = markers.audit(markers.REPORT, check_sources=check_sources)
    plan = read(markers.REPORT / "plan.json")["contract"]
    groups = defaultdict(list)
    for case, prior, marked in zip(plan["cases"], _scores(parent.REPORT), _scores(markers.REPORT)):
        if case["group"] in parent.CONNECTORS:
            require(case["sample_id"] == prior["sample_id"] == marked["sample_id"], "Case mismatch")
            groups[case["group"]].append({**case, "conditions": {**prior["conditions"],
                                            "markers": marked["conditions"]["adaptive"]}})
    report = {"marker_contract": checked["contract_sha256"], "marker_scores_sha256": checked["scores_sha256"],
              "primary_scores_sha256": read(parent.REPORT / "complete.json")["scores_sha256"],
              "new_inference": False, "simulated_labels": True, "max_reviews_per_document": 1,
              "policy": "Lock the lower-error baseline only after the first disagreement. Ties abstain.",
              "groups": {g: summarize(rows, plan["config"]) for g, rows in groups.items()}}
    if create:
        with REPORT.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    require(read(REPORT) == report, "Changed delayed feedback summary")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    report = audit(create=args.create, check_sources=not args.scores_only)
    for name, row in report["groups"].items():
        print(name, row["requests"], "simulated reviews.", row["no_feedback"]["hyphen_errors"],
              "to", row["delayed_choice"]["hyphen_errors"], "errors")
