#!/usr/bin/env python3
"""Check optional acquisition limits and compare stored document decisions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_document_markers as markers
from scripts.verify_document_markers import parent, read, require, digest, interval, _scores

REPORT = parent.REPORT / "reads"
CONFIG = ROOT / "configs/document-reads-diagnostic.json"


def hindsight(rows):
    """Only for interpreting errors. Neither model receives these choices."""
    docs = defaultdict(list)
    for row in rows:
        docs[row["document_sha256"]].append(row)
    for doc in docs.values():
        doc.sort(key=lambda r: r["index"])
    modes = ("fitted", "lexical", "adaptive", "markers")

    def errors(items):
        return {k: sum(r[k]["fp"] + r[k]["fn"] for r in items) for k in modes}

    def kind(items):
        cuts = sum(r["fitted"]["tp"] + r["fitted"]["fn"] for r in items)
        positions = sum(r["fitted"]["positions"] for r in items)
        return "all_join" if cuts == 0 else "all_split" if cuts == positions else "mixed"

    def minimum(items):
        counts = errors(items)
        return min(counts[k] for k in ("lexical", "fitted"))

    return {"documents": len(docs), "single_case_documents": sum(len(d) == 1 for d in docs.values()),
            "document_labels": dict(Counter(kind(d) for d in docs.values())),
            "sentence_labels": dict(Counter(kind([r]) for r in rows)),
            "first_case_errors": errors([doc[0] for doc in docs.values()]),
            "later_errors": errors([r for doc in docs.values() for r in doc[1:]]),
            "best_of_two_per_document": sum(minimum(doc) for doc in docs.values()),
            "best_of_two_per_sentence": sum(minimum([r]) for r in rows)}


def summarize(base, scores, original, marker_scores):
    require(len(scores) == len(original) == len(marker_scores) == len(base["cases"]), "Incomplete comparison")
    by_group, labels = defaultdict(list), defaultdict(list)
    for case, row, prior, marked in zip(base["cases"], scores, original, marker_scores):
        key = case["sample_id"]
        require(key == row["sample_id"] == prior["sample_id"] == marked["sample_id"]
                and set(row["conditions"]) == {"reference", "prefix"}, "Different cases or policies")
        a, b = (row["conditions"][k] for k in ("reference", "prefix"))
        require(a["skipped"] == 0 and parent._count(a["skipped"]) and parent._count(b["skipped"])
                and b["skipped"] <= b["metrics"]["commit_actions"], "Invalid decision count")
        ref = marked["conditions"]["adaptive"]
        check = ("prediction_sha256", "nonwhite", "hyphen", "metrics", "reads")
        require(all(a[k] == ref[k] for k in check), "Marker stream did not reproduce")
        if not b["skipped"]:
            require(all(a[k] == b[k] for k in check), "Unexplained change without filtering")
        for outcome in (a, b):
            # Both runs checked their final belief against the same full
            # text. Reuse its counters to check the common score schema.
            values = {**prior["conditions"], **marked["conditions"], "adaptive": {**outcome, "rule": ref["rule"]}}
            parent._check_case(case, {**marked, "conditions": values}, base)
        group = case["group"]
        by_group[group].append({**case, **row})
        if group in parent.CONNECTORS:
            labels[group].append({"index": case["index"], "document_sha256": case["document_sha256"],
                                  "markers": ref["hyphen"], **{k: prior["conditions"][k]["hyphen"]
                                  for k in ("fitted", "lexical", "adaptive")}})
    results = {}
    for group, rows in by_group.items():
        cell = {name: parent.aggregate(rows, name) for name in ("reference", "prefix")}
        a, b = cell["reference"], cell["prefix"]
        cell.update(skipped=sum(r["conditions"]["prefix"]["skipped"] for r in rows),
                    changed=sum(r["conditions"]["prefix"]["prediction_sha256"] !=
                                r["conditions"]["reference"]["prediction_sha256"] for r in rows),
                    error_delta=b["hyphen"]["errors"] - a["hyphen"]["errors"])
        if group in parent.CONNECTORS:
            cell.update(delta=b["nonwhite"]["micro_f1"] - a["nonwhite"]["micro_f1"],
                        hindsight=hindsight(labels[group]))
        if group.startswith("iu_"):
            paired = [{**r, "conditions": {**r["conditions"], "adaptive": r["conditions"]["prefix"]}} for r in rows]
            cell.update(interval(paired, "reference", base["config"]))
        results[group] = cell
    focal = results["iu_unseen"]
    a, b = focal["reference"], focal["prefix"]
    gates = {"fewer_reads": b["reads"] < a["reads"], "less_wait": b["mean_wait"] < a["mean_wait"],
             "iu_error": focal["error_delta"] <= 0,
             "iu_f1": focal["paired_95_percent"][0] >= -base["config"]["limits"]["retention_loss"],
             "retention": all(results[g]["error_delta"] <= 0 for g in ("parliament", "parliament_dev", "historical")),
             "control_identity": all(results[g]["changed"] == 0 for g in ("en", "ja", "zh", "other"))}
    return {"episodes": 2 * len(scores), "reproduced": len(scores), "groups": results,
            "gates": gates, "joint": all(gates.values())}


def audit(directory, *, create=False, check_sources=True):
    marker = markers.audit(markers.REPORT, check_sources=check_sources)
    plan, receipt = read(directory / "plan.json"), read(directory / "complete.json")
    contract, spec = plan["contract"], read(CONFIG)
    require(parent._hash(contract) == plan["contract_sha256"] == receipt["contract_sha256"]
            and spec == contract["config"] and spec["arms"] == ["reference", "prefix"]
            and marker["contract_sha256"] == spec["marker_contract"]
            and marker["receipt_sha256"] == spec["marker_receipt_sha256"]
            and receipt["unchanged_model_sha256"] == marker["unchanged_model_sha256"], "Plan or parent changed")
    if check_sources:
        for path, sha in contract["sources"].items():
            require(digest((ROOT / path).read_bytes()) == sha, "Changed source " + path)
    require(digest((directory / "paired_scores.jsonl.gz").read_bytes()) == receipt["scores_sha256"],
            "Changed scores")
    base = read(markers.REPORT / "plan.json")["contract"]
    report = {**receipt, **summarize(base, _scores(directory), _scores(parent.REPORT), _scores(markers.REPORT))}
    path = directory / "summary.json"
    if create:
        with path.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    require(read(path) == report, "Changed read summary")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    report = audit(args.directory, create=args.create, check_sources=not args.scores_only)
    print("Verified", report["episodes"], "read comparisons including", report["reproduced"],
          "reproduced references. Joint result", report["joint"])
