#!/usr/bin/env python3
"""Verify all shifted deliveries and resample documents with the four offsets kept together."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_observation_value as parent
from scripts.verify_local_meaning import _count, _hash, _scores, aggregate, digest, read, require

first = parent.first
CONFIG = ROOT / "configs/delivery-offsets-diagnostic.json"
REPORT = first.REPORT / "offsets"
PANELS = {
    "iu_added": first.PRIMARY,
    "iu_unseen": ("iu_unseen",),
    "iu_replay": ("iu_replay",),
    "parliament": ("parliament", "parliament_dev", "parliament_long"),
    "historical": ("historical", "historical_extra", "historical_long"),
    "iu_long": ("iu_long",),
    "iu_extra_long": ("iu_extra_long",),
    "controls": first.CONTROL,
}
COMPARISONS = {
    "price": ("adaptive", "immediate"),
    "price_with_roles": ("bridge", "bridge_immediate"),
    "roles": ("bridge", "adaptive"),
    "roles_immediate": ("bridge_immediate", "immediate"),
}


def check_record(case, row, contract, previous, n):
    first.check_case(case, row, contract, common_arm="adaptive", separate=(), initial=.9)
    require(row["initial_chars"] == n and all(row[k] == previous[k] for k in ("before", "after", "prior_characters")),
            "Different delivery or document history")
    conditions = row["conditions"]
    parent.check_prices(conditions)
    for arm, score in conditions.items():
        events = score["reads"]
        require(len(events) == len(score["visible"]) and all(
            _count(v) and v + 1 <= contract["active"]["max_window_chars"]
            and v + e["offset"] <= case["characters"] for e, v in zip(events, score["visible"])),
            "Impossible right context")
        if arm.endswith("immediate"):
            require(not score["offers"] and not events, "Immediate controller made offers")
        if n == 8 and arm != "bridge_immediate":
            reference = previous["conditions"][arm]
            require({k: v for k, v in score.items() if k not in ("elapsed_ns", "visible")} ==
                    {k: v for k, v in reference.items() if k not in ("elapsed_ns", "peak_bytes")},
                    "Earlier eight-character replay changed")
    for priced, immediate in (("adaptive", "immediate"), ("bridge", "bridge_immediate")):
        a, b = conditions[priced], conditions[immediate]
        if not a["reads"]:
            require(a["prediction_sha256"] == b["prediction_sha256"] and a["metrics"] == b["metrics"],
                    "Changed output or costs without a purchase")


def route(row):
    """Choose one complete archived path using only the pre-sentence belief."""
    choices = row["conditions"]
    use_reads = row["before"] <= .1
    return {**row, "conditions": {**choices, "joined_only": choices["adaptive" if use_reads else "immediate"],
            "bridge_joined_only": choices["bridge" if use_reads else "bridge_immediate"]}}


def effects(rows, arm):
    """Count first versus final errors once per gap and keep call costs separate."""
    buckets = {}
    for row in rows:
        score = row["conditions"][arm]
        seen = set()
        for e, v, p in zip(score["reads"], score["visible"], score["prices"]):
            key = "trailing_hyphen" if not v else "partial_word"
            bucket = buckets.setdefault(key, Counter())
            bucket["reads"] += 1
            if e["offset"] in seen:
                continue
            seen.add(e["offset"])
            bucket["gaps"] += 1
            bucket["corrected"] += int(e["was_error"] and not e["final_error"])
            bucket["harmed"] += int(not e["was_error"] and e["final_error"])
            bucket["below_one_short_request"] += int(p[0] - p[-1] < .01)
            bucket["joined_prior"] += int(row["before"] <= .1)
    return {k: dict(v) for k, v in buckets.items()}


def cell(rows, arm):
    # Workers run concurrently. Report deterministic work and waiting only.
    stats = aggregate(rows, arm)
    return {k: v for k, v in stats.items() if k not in ("median_ms", "total_seconds")}


def paired(offsets, spec, comparisons=COMPARISONS):
    """Resample documents once per draw, preserving pairs and all four sizes."""
    documents = sorted({r["document_sha256"] for r in offsets[0]})
    index = {name: i for i, name in enumerate(documents)}
    arms = spec["arms"]
    counts = np.zeros((len(documents), len(offsets), len(arms), 4), dtype=np.int64)
    for i, rows in enumerate(offsets):
        for row in rows:
            for j, arm in enumerate(arms):
                score = row["conditions"][arm]
                h = score["hyphen"]
                counts[index[row["document_sha256"]], i, j] += [
                    *(score["nonwhite"][k] for k in ("tp", "fp", "fn")), h["fp"] + h["fn"]]
    rng = np.random.default_rng(spec["seed"])
    draws = rng.integers(len(documents), size=(spec["bootstrap_samples"], len(documents)))
    frequencies = np.stack([np.bincount(d, minlength=len(documents)) for d in draws])
    samples = (frequencies @ counts.reshape(len(documents), -1)).reshape((-1, *counts.shape[1:]))
    def scores(data):
        tp, fp, fn = (data[..., j] for j in range(3))
        den = 2 * tp + fp + fn
        return np.divide(2 * tp, den, out=np.ones_like(den, dtype=float), where=den != 0)
    full = counts.sum(axis=0)
    observed = scores(full)
    means = scores(samples).mean(axis=1)
    results = {}
    for label, (a, b) in comparisons.items():
        i, j = arms.index(a), arms.index(b)
        errors = (full[:, i, 3] - full[:, j, 3]).tolist()
        difference = observed[:, i] - observed[:, j]
        interval = np.quantile(means[:, i] - means[:, j], [.025, .975]).tolist()
        results[label] = {"hyphen_error_delta": errors, "f1_delta": difference.tolist(),
                          "mean_f1_delta": float(difference.mean()), "paired_95_percent": interval,
                          "stable": all(e < 0 for e in errors) and interval[0] > 0}
    return {"documents": len(documents), "comparisons": results}


def source_documents(cases, links):
    """Unify the panel-specific archive keys before resampling combined panels."""
    ids, used = {}, set()
    for case in cases:
        if case["group"] not in PANELS["historical"] + PANELS["parliament"]:
            continue
        key = case["document_sha256"]
        if key in links["aliases"]:
            used.add(key)
        ids[case["sample_id"]] = links["aliases"].get(key, key)
    require(len(ids) == links["verified"] and _hash(ids) == links["assignment_sha256"]
            and used == set(links["aliases"]), "Different original document membership")
    return ids


def summarize(data, spec, ids):
    results = {}
    arms = [*spec["arms"], "joined_only", "bridge_joined_only"]
    for panel, groups in PANELS.items():
        offsets = [[route({**row, "document_sha256": ids.get(row["sample_id"], row["document_sha256"])})
                    for row in rows if row["group"] in groups] for rows in data]
        by_size = {}
        for n, rows in zip(spec["initial_chars"], offsets):
            by_size[str(n)] = {"arms": {a: cell(rows, a) for a in arms},
                               "effects": {a: effects(rows, a) for a in ("adaptive", "bridge")},
                               "joined_at_start": sum(r["before"] <= .1 for r in rows)}
        changed = {a: sum(len({r["conditions"][a]["prediction_sha256"] for r in cases}) > 1
                          for cases in zip(*offsets)) for a in arms}
        results[panel] = {"initial": by_size, "changed_across_sizes": changed, "sentences": len(offsets[0]),
                          **paired(offsets, spec)}
    controls = {str(n): {g: sum(r["group"] == g and len({
        v["prediction_sha256"] for v in r["conditions"].values()}) == 1 for r in rows) for g in first.CONTROL}
        for n, rows in zip(spec["initial_chars"], data)}
    identical = all(sum(c.values()) == results["controls"]["sentences"] for c in controls.values())
    return {"panels": results, "identical_within_size": controls, "control_identity": identical, "cases": len(data[0]),
            "episodes": len(data) * len(data[0]) * len(spec["arms"]), "replayed": len(data[0]) * 3}


def audit(directory=REPORT, *, create=False, check_sources=True):
    reference = parent.audit(check_sources=check_sources)
    plan, receipt = read(directory / "plan.json"), read(directory / "complete.json")
    contract, spec = plan["contract"], read(CONFIG)
    base = read(parent.REPORT / "plan.json")["contract"]
    require(_hash(contract) == plan["contract_sha256"] == receipt["contract_sha256"] ==
            "8779ae990ea60866963594713cd74d8a6a1c3b058906b3676d1cae0003300ab6"
            and contract["config"] == spec and contract["case_order_sha256"] == _hash(base["cases"]),
            "Unexpected plan or cases")
    require(reference["contract_sha256"] == spec["parent_contract"]
            and digest((parent.REPORT / "complete.json").read_bytes()) == spec["parent_receipt"]
            and receipt["unchanged_model_sha256"] == reference["unchanged_model_sha256"]
            and set(receipt["scores_sha256"]) == {f"initial-{n}.jsonl.gz" for n in spec["initial_chars"]}
            and read(directory / "attempt.json") == {"contract_sha256": plan["contract_sha256"]},
            "Different attempt, scores, weights or parent")
    if check_sources:
        require(digest((ROOT / "scripts/benchmark_delivery_offsets.py").read_bytes()) == contract["script_sha256"],
                "Different numerical script")
    links = read(directory / "documents.json")
    require(_hash(links) == "a6d55e4171a3b4541066e718b12612fdbbca5141b0da2a5ffb70f10891212d1c"
            and links["contract_sha256"] == plan["contract_sha256"], "Unexpected source document audit")
    if check_sources:
        require(digest((ROOT / "scripts/delivery_documents.py").read_bytes()) == links["script_sha256"],
                "Different source document audit script")
    ids = source_documents(base["cases"], links)
    previous = _scores(parent.REPORT)
    data = []
    require(Counter(g for groups in PANELS.values() for g in groups) ==
            Counter(set(r["group"] for r in base["cases"])), "Missing or duplicated panel")
    for n in spec["initial_chars"]:
        path = directory / f"initial-{n}.jsonl.gz"
        require(digest(path.read_bytes()) == receipt["scores_sha256"][path.name], "Changed offset scores")
        with gzip.open(path, "rt") as f:
            scores = list(map(json.loads, f))
        require(len(scores) == len(base["cases"]) == len(previous), "Incomplete scores")
        study = {"active": {**base["active"], "initial_chars": n}, "memory_cases": [],
                 "config": {**spec, "max_chars": base["config"]["max_chars"]}}
        for case, row, original in zip(base["cases"], scores, previous):
            check_record(case, row, study, original, n)
        data.append([{**case, **row} for case, row in zip(base["cases"], scores)])
    report = {**receipt, "documents_sha256": _hash(links), **summarize(data, spec, ids)}
    path = directory / "summary.json"
    if create:
        with path.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    require(read(path) == report, "Changed offset summary")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    report = audit(args.directory, create=args.create, check_sources=not args.scores_only)
    print("Verified", report["episodes"], "shifted episodes including", report["replayed"], "exact replays")
    for group, panel in report["panels"].items():
        print(group, "stable gains", [k for k, v in panel["comparisons"].items() if v["stable"]])


if __name__ == "__main__":
    main()
