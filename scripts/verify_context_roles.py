#!/usr/bin/env python3
"""Check paired role predictions and bootstrap by the original document."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verify_local_meaning import _count, _hash, _scores, digest, read, require

CONFIG = ROOT / "configs/context-roles-diagnostic.json"
REPORT = ROOT / "reports/local-meaning-2026-12-31/roles"
ARMS = ("majority", "word", "context", "rotated")
GROUPS = ("all", "known", "unseen", "ambiguous", "hyphenated")


def _f1(matrices):
    hits = np.diagonal(matrices, axis1=-2, axis2=-1)
    denom = matrices.sum(axis=-1) + matrices.sum(axis=-2)
    return np.divide(2 * hits, denom, out=np.zeros(hits.shape, dtype=float), where=denom != 0)


def summarize(contract, data):
    spec, cases = contract["config"], contract["cases"]
    require(len(data) == len(cases) == len({c["document_sha256"] for c in cases}), "Incomplete role panel")
    matrices = np.zeros((len(GROUPS), len(cases), 4, 4, 4), dtype=np.int64)
    for i, (row, case) in enumerate(zip(data, cases)):
        require(case["document_sha256"] == row["document_sha256"] and row["majority"] == 0,
                "Unexpected document or majority")
        seen = set()
        for cell in row["counts"]:
            known, ambiguous, hyphen, gold, word, context, rotated, n = cell
            key = tuple(cell[:-1])
            require(all(map(_count, cell)) and max(known, ambiguous, hyphen) <= 1 and ambiguous <= known
                    and max(gold, word, context, rotated) < 4 and 0 < n <= case["tokens"]
                    and key not in seen, "Invalid role cell")
            seen.add(key)
            for j, use in enumerate((True, known, not known, ambiguous, hyphen)):
                if use:
                    for k, pred in enumerate((row["majority"], word, context, rotated)):
                        matrices[j, i, k, gold, pred] += n
        require(int(matrices[0, i, 0].sum()) == case["tokens"], "Missing examples")
    require(int(matrices[0, :, 0].sum()) == spec["expected"]["tokens"][1], "Different test size")
    result = {}
    for group, matrix in zip(GROUPS, matrices):
        totals = matrix.sum(axis=0)
        scores = _f1(totals)
        n = int(totals[0].sum())
        stats = {arm: {"macro_f1": float(s.mean()), "f1": dict(zip(spec["roles"], s.tolist())),
                       "accuracy": float(np.trace(m) / n), "confusion": m.tolist()}
                 for arm, s, m in zip(ARMS, scores, totals)}
        valid = matrix[matrix[:, 0].sum(axis=(1, 2)) > 0]
        cell = {"samples": n, "documents": len(valid), "conditions": stats}
        # All groups report four-class macro F1, zero for an absent class.
        # Only the full 160-document comparison has a predeclared interval.
        if group == "all":
            rng = np.random.default_rng(spec["seed"])
            draws = rng.integers(len(valid), size=(spec["bootstrap_samples"], len(valid)))
            frequencies = np.stack([np.bincount(d, minlength=len(valid)) for d in draws])
            resampled = (frequencies @ valid.reshape((len(valid), -1))).reshape((-1, 4, 4, 4))
            macro = _f1(resampled).mean(axis=-1)
            cell["paired_95_percent"] = {ARMS[k]: np.quantile(
                macro[:, 2] - macro[:, k], [.025, .975]).tolist() for k in (1, 3)}
        result[group] = cell
    unseen = result["unseen"]["conditions"]
    gates = {k: v[0] > 0 for k, v in result["all"]["paired_95_percent"].items()}
    gates["unseen"] = unseen["context"]["macro_f1"] >= unseen["word"]["macro_f1"]
    return {"groups": result, "gates": gates, "joint": all(gates.values())}


def audit(directory=REPORT, *, create=False, check_sources=True):
    plan, receipt = read(directory / "plan.json"), read(directory / "complete.json")
    contract, spec = plan["contract"], read(CONFIG)
    require(_hash(contract) == plan["contract_sha256"] == receipt["contract_sha256"]
            == "9b5f1237e33f3e31e1aae64d727ac449d1cac994a819ebba32bab1a4b66ea3d4"
            and contract["config"] == spec and contract["counts"] == spec["expected"]
            and read(directory / "attempt.json") == {"contract_sha256": plan["contract_sha256"]},
            "Unexpected role panel or attempt")
    if check_sources:
        for path, sha in contract["sources"].items():
            require(digest((ROOT / path).read_bytes()) == sha, "Changed source " + path)
    require(digest((directory / "paired_scores.jsonl.gz").read_bytes()) == receipt["scores_sha256"],
            "Changed scores")
    report = {**receipt, **summarize(contract, _scores(directory))}
    path = directory / "summary.json"
    if create:
        with path.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    require(read(path) == report, "Changed role summary")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    report = audit(args.directory, create=args.create, check_sources=not args.scores_only)
    print("Verified", report["groups"]["all"]["samples"], "known-span examples. Joint criteria", report["joint"])


if __name__ == "__main__":
    main()
