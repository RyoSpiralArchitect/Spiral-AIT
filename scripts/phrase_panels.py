"""Follow-up inputs. Preserve the exact old contexts and add longer held-out rows."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from types import SimpleNamespace

from scripts import benchmark_local_meaning as first, verify_local_meaning as audit, meaning_panels as panels
from scripts.benchmark_local_meaning import ROOT, markers, primary, previous, old, read
from spiralreality_AIT_onepass_aifcore_integrated.integrated.phrase_rules import PhraseRules, _pairs


def _extend(docs, plan, training, spec):
    files = primary.inputs.extra_files(plan["contract"]["config"])
    material = set(map(old.normalized_text, training))
    spans = {s for key in material for s in panels._spans(key)}
    sources = []
    for split in ("test", "dev", "train"):
        path = files["iu"].with_name(f"uk_iu-ud-{split}.conllu")
        sources.append((split, "iu_long", primary.inputs._parse(path, panels.IU)))
    sources.append(("test", "historical_long",
                    primary.inputs._parse(files["historical"], "UD_Ukrainian-Zhelekhivka")))
    dates = {d[0]["document_id"] for d in docs if d[0]["pool"].startswith("parliament")}
    manifest = read(ROOT / "configs/slavic-v2.18-sources.json")
    source = next(x for x in manifest["sources"] if x["language"] == "uk")
    for name, file in source["files"].items():
        if not name.endswith(".conllu"):
            continue
        path = ROOT / ".cache/slavic-ud/uk" / source["revision"] / name
        previous.verify(path, file["sha256"])
        split = file["upstream_split"]
        rows, rejected = primary.inputs.parse_slavic_conllu(path.read_text(), "uk", source_id=source["source_id"],
                                                           upstream_split=split)
        if rejected:
            raise ValueError("Unaligned parliamentary sentence")
        sources.append((split, "parliament_long", [r for r in rows if r.document_id in dates]))
    keys = Counter(old.normalized_text(r.text) for _, _, rows in sources for r in rows)
    by_document, cases, skipped = defaultdict(list), [], Counter()
    for split, group, rows in sources:
        for record in rows:
            key = old.normalized_text(record.text)
            if not 2 <= len(record.text) <= spec["max_chars"]:
                skipped["length"] += 1
                continue
            if key in material or any(s in spans for s in panels._spans(key)):
                skipped["training_overlap"] += 1
                continue
            if keys[key] > 1:
                skipped["duplicate"] += 1
                continue
            document = f"{record.source_id}:{record.document_id}"
            source = SimpleNamespace(**{**asdict(record), "upstream_split": split, "parallel_id": None})
            row = old.row_record(source, "test", document)
            stream = by_document[split, document]
            index = len(stream)
            stream.append(row)
            minimum = 192 if group == "parliament_long" else 384
            if len(record.text) <= minimum or 2 not in previous.parent._layout(record.text)[1]:
                skipped["context_only"] += 1
                continue
            cases.append({**{k: row[k] for k in ("sample_id", "characters", "source_sha256", "labels_sha256")},
                          "index": index, "pool": split, "group": group, "document_sha256": old.digest(document)})
    streams = list(by_document.values())
    return streams, cases, {"skipped": dict(skipped), "streams_sha256": old.digest(streams)}


def support(groups, contrast, min_count):
    """Leave a date and a disjoint third of the contrast out when counting hits."""
    rows = []
    for i, date in enumerate(sorted(groups)):
        held = contrast[i::len(groups)]
        rest = [t for j, t in enumerate(contrast) if j % len(groups) != i]
        model = PhraseRules.fit([v for d, v in groups.items() if d != date], rest, min_count=min_count)
        def counts(texts):
            pairs = _pairs(texts)
            return [sum(pairs[q] for q in model.phrases), sum(pairs.values())]
        rows.append({"entries": len(model.phrases), "group": counts(groups[date]), "contrast": counts(held)})
    return rows


def collect(spec):
    plan, cp, evidence, reference, docs, *_ = markers.prepare()
    base = plan["contract"]
    parent = read(audit.REPORT / "plan.json")["contract"]
    previous.verify(audit.REPORT / "complete.json", spec["parent_receipt"])
    previous.verify(audit.REPORT / "paired_scores.jsonl.gz", read(audit.REPORT / "complete.json")["scores_sha256"])
    if (old.digest(parent) != spec["parent_contract"] or base["markers"] != parent["markers"]
            or base["runtime"] != parent["runtime"] or base["config"]["active"] != parent["active"]):
        raise ValueError("Changed marker inputs or budgets")
    for path, sha in parent["sources"].items():
        previous.verify(ROOT / path, sha)
    extra, added, observations, info = panels.build(docs, plan, parent["config"])
    _, train, _, _ = previous.inputs(read(primary.PARENT / "plan.json")["contract"]["config"])
    contrast, _ = primary.inputs._contrast(primary.inputs.extra_files(base["config"])["contrast"],
        [r["text"] for doc in docs for r in doc] + observations)
    if old.digest(contrast) != base["inputs"]["contrast_sha256"] or old.digest(train) != base["inputs"]["training_sha256"]:
        raise ValueError("Different training data")
    groups = defaultdict(list)
    for row in train:
        groups[row["document_id"]].append(row["text"])
    if set(groups) & {d[0]["document_id"] for d in docs if d[0]["pool"].startswith("parliament")}:
        raise ValueError("Overlapping dates")
    if info != parent["extra"] or sorted(base["cases"] + added, key=old.digest) != sorted(parent["cases"], key=old.digest):
        raise ValueError("Changed panel")
    profiles = first.local.profiles(observations, extended=True)
    if old.tree({k: first.inventory(p) for k, p in profiles.items()}) != parent["profiles"]:
        raise ValueError("Different profiles")
    extended, cases, receipt = _extend(docs, plan,
        observations + contrast + [t for t, _ in first.local.examples()[1]], spec)
    rules = PhraseRules.fit(groups.values(), contrast, **spec["rules"])
    plain = PhraseRules.from_state({**rules.export_state(), "spelling": False})
    receipt.update(phrase_sha256=old.digest(rules.export_state()), phrases=len(rules.phrases),
                   support=support(groups, contrast, spec["rules"]["min_count"]))
    return (base, cp, evidence, profiles, {"adaptive": rules, "plain": plain, "original": reference},
            [(docs, base["cases"]), (extra, added), (extended, cases)], receipt)
