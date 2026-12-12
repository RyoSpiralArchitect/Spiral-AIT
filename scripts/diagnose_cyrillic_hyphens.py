#!/usr/bin/env python3
"""Post-hoc audit of connector labels and missed boundaries, without inference.

Requires local pinned text and the published paired scores. Compare a digest
of gold tokens with only hyphen cuts removed to the recorded prediction hash.
An exact match identifies a lower bound on missed hyphen boundaries.
"""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_cyrillic_adapter as study


def audit(pairs):
    connectors = Counter()
    affected, matched, confirmed, missed = 0, 0, 0, 0
    for row, score in pairs:
        text = row["text"]
        gaps = study._layout(text)[1]
        if score is not None:
            if score["sample_id"] != row["sample_id"] or score["labels_sha256"] != row["labels_sha256"]:
                raise ValueError("Mismatched audit case")
            missed += score["conditions"]["fitted"]["nonwhitespace"]["fn"]
        if 2 not in gaps:
            continue
        affected += 1
        labels = study.old.boundary_targets(text, row["segments"])
        for i in range(1, len(text) - 1):
            if text[i] in "-‐‑" and gaps[i] == 2:
                kind = "digit" if text[i - 1].isdigit() or text[i + 1].isdigit() else "letters"
                connectors[kind + "_cuts_" + str(int(labels[i - 1] + labels[i]))] += 1
        if score is None:
            continue
        tokens = []
        start = removed = 0
        for i, (cut, key) in enumerate(zip(labels, gaps), 1):
            if cut and key == 2:
                removed += 1
            elif cut:
                tokens.append(text[start:i])
                start = i
        tokens.append(text[start:])
        if removed and study.old.digest(tokens) == score["conditions"]["fitted"]["prediction_sha256"]:
            matched += 1
            confirmed += removed
    return {"examples": len(pairs), "with_connector": affected, "connectors": dict(connectors),
            "all_nonwhite_fn": missed if pairs and pairs[0][1] is not None else None,
            "confirmed_hyphen_fn_lower_bound": confirmed if pairs and pairs[0][1] is not None else None,
            "examples_with_only_missing_hyphen_cuts": matched if pairs and pairs[0][1] is not None else None}


def main():
    report = ROOT / "reports/cyrillic-adapter-2026-12-13"
    plan, _, train, rows = study.prepare(study.read(study.CONFIG))
    frozen = study.read(report / "plan.json")["contract"]
    if (plan["contract"]["evaluation_sha256"] != frozen["evaluation_sha256"]
            or plan["contract"]["train_sha256"] != frozen["train_sha256"]
            or plan["contract"]["sources"] != frozen["sources"]):
        raise ValueError("Study data or implementation differs")
    with gzip.open(report / "paired_scores.jsonl.gz", "rt", encoding="utf-8") as source:
        scores = [json.loads(line) for line in source]
    if len(rows) != len(scores):
        raise ValueError("Missing scores")
    results = {"train": audit([(row, None) for row in train])}
    for role in ("slavic_test", "fresh_test", "unscored_test"):
        results[role] = audit([(row, score) for row, score in zip(rows, scores)
                               if row["language"] == "uk" and row["evaluation_role"] == role])
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
