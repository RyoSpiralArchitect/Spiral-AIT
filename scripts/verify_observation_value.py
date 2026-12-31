#!/usr/bin/env python3
"""Check the crossed value comparison, both parents, and shared profile measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_context_roles as roles, verify_phrase_rules as prior
from scripts.verify_local_meaning import _count, _hash, _scores, aggregate, digest, read, require

first = prior.first
REPORT = first.REPORT / "value"
CONFIG = ROOT / "configs/observation-value-diagnostic.json"


def check_allocations(*, check_sources=True):
    plan = read(first.REPORT / "plan.json")
    record = read(first.REPORT / "allocations.json")
    require(record["contract_sha256"] == plan["contract_sha256"]
            and record["runtime"] == plan["contract"]["runtime"]
            and set(record["profiles"]) == {"authored", "adaptive"},
            "Wrong shared profile measurement")
    if check_sources:
        require(digest((ROOT / "scripts/measure_meaning_profiles.py").read_bytes()) == record["script_sha256"],
                "Changed measurement script")
    for name, row in record["profiles"].items():
        target = plan["contract"]["profiles"][name]
        require(_hash(target) == row["profile_sha256"] and row["entries"] == target["entries"]
                and len(row["untraced_ns"]) == 3
                and all(_count(n) and n > 0 for n in [row["retained_bytes"], row["peak_bytes"], *row["untraced_ns"]])
                and row["peak_bytes"] >= row["retained_bytes"], "Inconsistent resource measurement")
    return record


def check_prices(conditions):
    for arm, score in conditions.items():
        offers = score["offers"]
        m = score["metrics"]
        require(_count(offers) and len(score["reads"]) <= offers <= m["commit_actions"] + len(score["reads"])
                and (arm != "immediate" or not offers)
                and (arm != "fixed" or offers == len(score["reads"])), "Impossible number of offers")
        if arm not in ("original", "odds_only"):
            for risk, residual, *_ in score["prices"]:
                require(risk <= .5 and (arm == "fixed" or residual < risk - 1e-12),
                        "Impossible visible-prefix risk")


def check_replay(case, row, previous, reference):
    require(case == previous and all(reference[k] == row[k] for k in ("before", "after", "prior_characters")),
            "Different document context")
    old, new = reference["conditions"]["adaptive"], row["conditions"]["original"]
    require(set(new) == set(old) | {"offers"}
            and all(v == new[k] for k, v in old.items() if k not in ("elapsed_ns", "peak_bytes")),
            "Original predictions, reads or decisions changed")


def summarize(contract, data):
    cfg = contract["config"]
    rows = [{**case, **row} for case, row in zip(contract["cases"], data)]
    groups = {g: [r for r in rows if r["group"] == g] for g in sorted({r["group"] for r in rows})}
    groups["iu_added"] = [r for r in rows if r["group"] in first.PRIMARY]
    stats = {g: {a: {**aggregate(cases, a), "offers": sum(r["conditions"][a]["offers"] for r in cases)}
                 for a in cfg["arms"]} for g, cases in groups.items()}
    paired = {g: {a: first._difference(groups[g], stats[g], a, cfg) for a in cfg["arms"] if a != "adaptive"}
              for g in groups if g not in first.CONTROL}
    same = {g: sum(len({v["prediction_sha256"] for v in r["conditions"].values()}) == 1
                   for r in groups[g]) for g in first.CONTROL}
    primary, limits = paired["iu_added"], cfg["limits"]
    a, fixed, odds, ref = (stats["iu_added"][k] for k in ("adaptive", "fixed", "odds_only", "immediate"))
    gates = {key + "_gain": primary[key]["paired_95_percent"][0] > 0 and primary[key]["hyphen_error_delta"] < 0
             for key in ("surface", "immediate")}
    for arm in ("odds_only", "fixed", "no_document"):
        gates[arm + "_retention"] = primary[arm]["delta"] >= -limits["retention_loss"]
    for g in ("parliament", "parliament_dev", "parliament_long"):
        gates[g + "_retention"] = paired[g]["original"]["delta"] >= -limits["retention_loss"]
    gates.update(fewer_than_fixed=a["reads"] < fixed["reads"], fewer_than_odds=a["reads"] < odds["reads"],
                 control_identity=all(n == len(groups[g]) for g, n in same.items()),
                 wait=a["mean_wait"] - ref["mean_wait"] <= limits["wait_increase"],
                 wall=a["median_ms"] <= ref["median_ms"] * limits["time_ratio"],
                 memory=a["median_peak_bytes"] <= ref["median_peak_bytes"] * limits["memory_ratio"])
    return {"cases": len(rows), "episodes": len(rows) * len(cfg["arms"]),
            "allocation_replays": len(contract["memory_cases"]) * len(cfg["arms"]),
            "groups": stats, "adaptive_minus": paired, "identical": same,
            "relations": {g: {a: first._relations(cases, a) for a in ("adaptive", "bridge")}
                          for g, cases in groups.items() if g not in first.CONTROL},
            "read_effects": {g: {a: first._read_effects(cases, a) for a in cfg["arms"] if a != "immediate"}
                             for g, cases in groups.items() if g not in first.CONTROL},
            "gates": gates, "joint": all(gates.values())}


def audit(directory=REPORT, *, create=False, check_sources=True):
    parent = prior.audit(check_sources=check_sources)
    role = roles.audit(check_sources=check_sources)
    allocations = check_allocations(check_sources=check_sources)
    spec = read(CONFIG)
    plan, receipt = read(directory / "plan.json"), read(directory / "complete.json")
    contract, base = plan["contract"], read(prior.REPORT / "plan.json")["contract"]
    require(_hash(contract) == plan["contract_sha256"] == receipt["contract_sha256"]
            == "c1fce5eafc86ad63c85f9545866507e11a5e0f9f246228b32e2c3604fdc6b249"
            and contract["config"] == spec and contract["memory_cases"] == base["memory_cases"]
            and contract["active"] == {**base["active"], "trace_limit": spec["trace_limit"]},
            "Unexpected observation plan")
    require(parent["contract_sha256"] == spec["parent_contract"] and role["contract_sha256"] == spec["role_contract"]
            and digest((prior.REPORT / "complete.json").read_bytes()) == spec["parent_receipt"]
            and parent["unchanged_model_sha256"] == receipt["unchanged_model_sha256"]
            and read(directory / "attempt.json") == {"contract_sha256": plan["contract_sha256"]},
            "Different parent, attempt or weights")
    require(contract["bridge"]["labels"] == read(roles.CONFIG)["expected"]["tokens"][0]
            and contract["bridge"]["excluded"] == 0, "Different role training split")
    if check_sources:
        for path, sha in contract["sources"].items():
            require(digest((ROOT / path).read_bytes()) == sha, "Changed source " + path)
    require(digest((directory / "paired_scores.jsonl.gz").read_bytes()) == receipt["scores_sha256"],
            "Changed scores")
    cases, scores = contract["cases"], _scores(directory)
    prior_cases = {c["sample_id"]: c for c in base["cases"]}
    stored = {r["sample_id"]: r for r in _scores(prior.REPORT)}
    require(len(scores) == len(cases) == len({r["sample_id"] for r in cases}) == len(prior_cases) + 6,
            "Different panels")
    replay = 0
    for case, row in zip(cases, scores):
        first.check_case(case, row, contract, common_arm="adaptive", separate=(), initial=base["config"]["rules"]["prior"])
        check_prices(row["conditions"])
        key = case["sample_id"]
        if key in prior_cases:
            check_replay(case, row, prior_cases[key], stored[key])
            replay += 1
        else:
            require(case["characters"] > 640 and case["group"] == "iu_extra_long", "Unexpected new case")
    require(replay == len(prior_cases), "Missing prior cases")
    report = {**receipt, "reproduced": replay, "allocation_sha256": _hash(allocations), **summarize(contract, scores)}
    path = directory / "summary.json"
    if create:
        with path.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    require(read(path) == report, "Changed observation summary")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    report = audit(args.directory, create=args.create, check_sources=not args.scores_only)
    print("Verified", report["episodes"], "observation episodes. Joint criteria", report["joint"])


if __name__ == "__main__":
    main()
