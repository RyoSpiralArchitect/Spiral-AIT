#!/usr/bin/env python3
"""Link earlier and later sentence panels to the same source documents."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_delivery_offsets import old, prepare

COMBINED = ("parliament", "historical")


def crosswalk(cases, table):
    """Use only the original source and document IDs. Never publish either."""
    aliases = {}
    verified = {}
    for case in cases:
        row = table[case["sample_id"]][0]
        if any(case[k] != row[k] for k in ("sample_id", "source_sha256", "labels_sha256", "characters")):
            raise ValueError("Mismatched surface, labels or ID")
        if not case["group"].startswith(COMBINED):
            continue
        key = case["document_sha256"]
        canonical = old.digest(row["source_id"] + ":" + row["document_id"])
        if aliases.setdefault(key, canonical) != canonical:
            raise ValueError("One archived cluster contains more than one document")
        verified[case["sample_id"]] = canonical
    return {"aliases": {k: v for k, v in aliases.items() if k != v}, "verified": len(verified),
            "assignment_sha256": old.digest(verified)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan, base, (_, _, _, _, table) = prepare(args.data)
    links = crosswalk(base["cases"], table)
    result = {"contract_sha256": plan["contract_sha256"], "script_sha256": old.file_hash(__file__), **links}
    old.immutable_json(args.output, result)
    print("Matched", links["verified"], "sentences and", len(links["aliases"]), "document aliases")
    print(old.digest(result))


if __name__ == "__main__":
    main()
