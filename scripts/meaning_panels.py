"""Build the next sentence panel with no IU supervision in training."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from types import SimpleNamespace

from scripts import benchmark_document_rules as parent
from scripts import meaning_inputs as local
from scripts.document_rule_inputs import ROOT, old, previous, read

RETENTION = ROOT / "reports/retention-guard-2026-11-01/plan.json"
ADAPTER = ROOT / "reports/cyrillic-adapter-2026-12-13/plan.json"
IU = "UD_Ukrainian-IU"


def _spans(key):
    for i in range(len(key) - 63):
        yield key[i:i + 64]


def build(docs, plan, spec):
    """Check all prior document IDs, including the two older short test panels.

    Context stays in upstream file order within a split. The document cluster
    is shared across splits. Previously seen sentences can supply context
    only. Exclude training overlap from context too.
    """
    contract = plan["contract"]
    paths = parent.inputs.extra_files(contract["config"])
    _, train, _, _ = previous.inputs(read(parent.PARENT / "plan.json")["contract"]["config"])
    contrast, _ = parent.inputs._contrast(paths["contrast"],
        [r["text"] for doc in docs for r in doc] + [r["text"] for r in train])
    if (old.digest(contrast) != contract["inputs"]["contrast_sha256"]
            or old.digest(train) != contract["inputs"]["training_sha256"]):
        raise ValueError("Different marker training material")
    previous.verify(RETENTION, spec["earlier_plans"][0])
    previous.verify(ADAPTER, spec["earlier_plans"][1])
    earlier = [r for r in (read(RETENTION)["contract"]["provenance"]["evaluation"]
                           + read(ADAPTER)["contract"]["new_cases"]) if r["source_id"] == IU]
    if len(earlier) != 234:
        raise ValueError("Incorrect prior test cohort")
    older = earlier + [r for d in docs for r in d]
    old_docs = {r["document_id"] for r in older if r["source_id"] == IU}
    old_ids = {r["sample_id"] for r in older}
    old_surfaces = {r["source_sha256"] for r in older}
    material = [r["text"] for r in train] + contrast + [t for t, _ in local.examples()[1]]
    training = set(map(old.normalized_text, material))
    spans = {s for key in training for s in _spans(key)}
    sources = []
    for split in ("test", "dev", "train"):
        path = paths["iu"].with_name(f"uk_iu-ud-{split}.conllu")
        sources.append((split, parent.inputs._parse(path, IU)))
    sources.append(("test", parent.inputs._parse(paths["historical"], "UD_Ukrainian-Zhelekhivka")))
    # Discard every member of a normalized duplicate group before selection.
    all_keys = Counter(old.normalized_text(r.text) for _, data in sources for r in data)
    rejected, found = Counter(), Counter()
    streams, cases = defaultdict(list), []
    for split, data in sources:
        for record in data:
            key = old.normalized_text(record.text)
            if not 2 <= len(record.text) <= spec["max_chars"]:
                rejected["length"] += 1
                continue
            if key in training or any(s in spans for s in _spans(key)):
                rejected["training_overlap"] += 1
                continue
            if all_keys[key] != 1:
                rejected["duplicate"] += 1
                continue
            data_row = SimpleNamespace(**asdict(record), upstream_split=split, parallel_id=None)
            cluster = f"{record.source_id}:{record.document_id}"
            row = old.row_record(data_row, "test", cluster)
            stream = streams[split, cluster]
            index = len(stream)
            stream.append(row)
            if 2 not in previous.parent._layout(row["text"])[1]:
                rejected["context_only"] += 1
                continue
            if row["sample_id"] in old_ids or row["source_sha256"] in old_surfaces:
                rejected["earlier_connector"] += 1
                continue
            if record.source_id != IU:
                group = "historical_extra"
            elif record.document_id not in old_docs:
                group = "iu_new_document"
            else:
                group = "iu_shared_document"
            found[group, split] += 1
            cases.append({**{k: row[k] for k in ("sample_id", "characters", "source_sha256", "labels_sha256")},
                          "index": index, "pool": split, "group": group, "document_sha256": old.digest(cluster)})
    if len({c["sample_id"] for c in cases}) != len(cases):
        raise ValueError("Repeated sample")
    return list(streams.values()), cases, [r["text"] for r in train], {
        "earlier_test": len(earlier), "known_iu_document_ids": len(old_docs),
        "excluded": dict(rejected), "streams_sha256": old.digest(list(streams.values())),
        "cases_by_split": {f"{g}/{s}": n for (g, s), n in found.items()}}
