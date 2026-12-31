"""Checked, local-only inputs for the document-rule study.

No decoder receives a document ID, a corpus name or a reference partition.
All inter-sentence state is computed from strictly earlier eligible surfaces.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

from scripts import benchmark_active_cyrillic as previous
from spiralreality_AIT_onepass_aifcore_integrated.integrated.document_rules import DocumentRules
from spiralreality_AIT_onepass_aifcore_integrated.integrated.heldout_corpus import parse_heldout_conllu, select_unseen
from spiralreality_AIT_onepass_aifcore_integrated.integrated.slavic_corpus import parse_slavic_conllu

ROOT, read, old = previous.ROOT, previous.read, previous.old
SOURCES = ROOT / "configs/document-rule-sources.json"
PARENT = ROOT / "reports/active-cyrillic-2026-12-13"
CONFIG = ROOT / "configs/document-rules-pilot.json"


def extra_files(cfg, *, download=False):
    previous.verify(SOURCES, cfg["sources_sha256"])
    paths = {}
    for pool, source in read(SOURCES)["sources"].items():
        revision = source["revision"]
        for filename, (size, sha) in source["files"].items():
            path = ROOT / ".cache" / source["cache"] / revision / filename
            if download and not path.exists():
                with urlopen(f"{source['base']}/{revision}/{filename}", timeout=60) as response:
                    payload = response.read(size + 1)
                if len(payload) != size or hashlib.sha256(payload).hexdigest() != sha:
                    raise ValueError(f"Source mismatch for {pool} / {filename}")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(payload)
            previous.verify(path, sha)
            if path.stat().st_size != size:
                raise ValueError("Source size changed")
            if filename.endswith((".jsonl", ".conllu")):
                paths[pool] = path
    return paths


def _parse(path, repo):
    records, rejected = parse_heldout_conllu(path.read_bytes().decode(), "uk", repo)
    if rejected or any(not r.document_id for r in records):
        raise ValueError("Expected complete surface alignment and document provenance")
    return records


def _unseen(records, prior, excluded_docs, seed, split, label):
    allowed = [r for r in records if r.document_id not in excluded_docs]
    args = dict(max_chars=192, seed=seed)
    _, info = select_unseen(allowed, prior, cap=1, **args)
    selected, info = select_unseen(allowed, prior, cap=info["available_per_language"]["uk"], **args)
    keep = {r.sentence_id for r in selected}
    result = []
    for r in records:  # file order, never hash order
        if r.sentence_id in keep:
            data = SimpleNamespace(**asdict(r), parallel_id=None, upstream_split=split)
            result.append(dict(old.row_record(data, "test", label + ":" + r.document_id), pool=label))
    return result, {"rows": len(records), "overlapping_document_rows": len(records) - len(allowed),
                    "overlapping_docs": len({r.document_id for r in records} & excluded_docs),
                    "excluded": dict(Counter(r["reason"] for r in info["exclusions"]))}


def _parliament():
    settings = read(ROOT / "configs/slavic-learning-pilot.json")
    settings["caps_per_language"] = dict.fromkeys(old.ROLES, 10**6)
    args = SimpleNamespace(legacy_sources=ROOT / "configs/pud-v2.18-sources.json", legacy_cache=ROOT / ".cache/pud",
                           slavic_cache=ROOT / ".cache/slavic-ud", download=False)
    data, _ = old.prepare_inputs(settings, args)
    prior = read(ROOT / "reports/slavic-ukrainian-2026-10-29/plan.json")["contract"]["provenance"]["selected"]
    old_dev = {r["sample_id"] for r in prior["dev"]}
    candidates = {r["sentence_id"]: r for r in data["evaluation"]
                  if r["language"] == "uk" and r["sample_id"] not in old_dev}
    source = next(s for s in read(ROOT / settings["slavic_manifest"])["sources"] if s["language"] == "uk")
    rows = []
    for name, info in source["files"].items():
        if not name.endswith(".conllu"):
            continue
        path = args.slavic_cache / "uk" / source["revision"] / name
        previous.verify(path, info["sha256"])
        parsed, _ = parse_slavic_conllu(path.read_bytes().decode(), "uk", source_id=source["source_id"],
                                        upstream_split=info["upstream_split"])
        for item in parsed:
            if item.sentence_id in candidates:
                r = candidates.pop(item.sentence_id)
                pool = "parliament" if r["role"] == "test" else "parliament_dev"
                rows.append(dict(r, pool=pool))
    if candidates:
        raise ValueError("Missing parliamentary order information")
    return rows, settings, args


def _old_texts(settings, args):
    legacy, _ = previous.prior.load_pinned_sources(args.legacy_sources, args.legacy_cache)
    slavic, _ = previous.prior.load_slavic_sources(ROOT / settings["slavic_manifest"], args.slavic_cache,
        pud_document_for_parallel={a.parallel_id: a.document_id for a in legacy})
    held, _ = previous.prior.load_heldout_sources(ROOT / "configs/retention-ood-v2.18-sources.json",
                                                  ROOT / ".cache/retention-ood")
    return [r.text for r in [*legacy, *slavic, *held, *previous.prior.iter_samples()]], held


def _contrast(path, excluded):
    # This file mixes several prompts. Use only long Ukrainian-style output
    # fields as weak style evidence. Require >=95% Cyrillic among letters.
    normalized, counts = {}, Counter()
    for line in path.read_text().splitlines():
        text = json.loads(line)["output"]
        key = old.normalized_text(text)
        if len(text) < 300 or "http" in key:
            counts["short_or_url"] += 1
        elif len(previous.parent._layout(text)[0]) < 0.95 * max(1, sum(c.isalpha() for c in text)):
            counts["script"] += 1
        elif key in normalized:
            counts["duplicate"] += 1
        else:
            normalized[key] = text
    # Reject any long normalized substring in common with the evaluation
    # material. Training must not gain access to the labels or surface spans.
    blocked = {s[i:i + 64] for s in map(old.normalized_text, excluded) for i in range(len(s) - 63)}
    texts = []
    for key, text in sorted(normalized.items()):
        if any(key[i:i + 64] in blocked for i in range(len(key) - 63)):
            counts["shared_64_character_span"] += 1
        else:
            texts.append(text)
    return texts, dict(counts)


def build(cfg, *, download=False):
    paths = extra_files(cfg, download=download)
    plan = read(PARENT / "plan.json")
    base = plan["contract"]
    if old.digest(base) != cfg["parent_contract"] or plan["contract_sha256"] != cfg["parent_contract"]:
        raise ValueError("Parent contract mismatch")
    for name, sha in {**base["sources"], **cfg["pinned"]}.items():
        previous.verify(ROOT / name, sha)
    checkpoint, train, parent_rows, _ = previous.inputs(base["config"])
    if old.digest(train) != base["train_sha256"] or old.digest(parent_rows) != base["evaluation_sha256"]:
        raise ValueError("Previous training or evaluation mismatch")
    parliament, settings, args = _parliament()
    previous_texts, held = _old_texts(settings, args)
    dev = _parse(paths["iu"].with_name("uk_iu-ud-dev.conllu"), "UD_Ukrainian-IU")
    old_iu = {r["sentence_id"]: r for r in parent_rows if r["group"].startswith("iu_")}
    rows = [dict(old_iu[r.sentence_id], pool="iu_replay") for r in dev if r.sentence_id in old_iu]
    rows.extend(parliament)
    excluded_docs = {r.document_id for r in [*dev, *held] if r.language == "uk"}
    prior = previous_texts + [r.text for r in dev]
    new_iu = _parse(paths["iu"], "UD_Ukrainian-IU")
    historical = _parse(paths["historical"], "UD_Ukrainian-Zhelekhivka")
    fresh, iu_info = _unseen(new_iu, prior, excluded_docs, cfg["seed"], "train", "iu_unseen")
    news, historical_info = _unseen(historical, prior + [r.text for r in new_iu], set(),
                                    cfg["seed"], "test", "historical")
    rows.extend(fresh)
    rows.extend(news)
    rows.extend(dict(r, pool=r["language"]) for r in parent_rows if r["language"] in ("en", "ja", "zh"))
    contrast, contrast_info = _contrast(paths["contrast"], [r["text"] for r in rows] + [r["text"] for r in train])
    if len({r["sample_id"] for r in rows}) != len(rows) or (
            {old.normalized_text(r["text"]) for r in train} & {old.normalized_text(r["text"]) for r in rows}):
        raise ValueError("Duplicate sample or train/test overlap")
    old_hyphens = {r["sample_id"] for r in parent_rows if r["group"].endswith("_hyphen")}
    by_doc = defaultdict(list)
    for r in rows:
        r["connector"] = 2 in previous.parent._layout(r["text"])[1]
        by_doc[(r["pool"], r["document_group"])].append(r)
    if old_hyphens != {r["sample_id"] for r in rows if r["connector"] and r["pool"] in ("iu_replay", "parliament")}:
        raise ValueError("Different connector replay")
    docs = sorted(by_doc.values(), key=lambda d: old.digest([cfg["seed"], d[0]["document_group"]]))
    rules = DocumentRules.fit((r["text"] for r in train), contrast, **cfg["rules"])
    evidence = previous.HyphenEvidence.fit(r["segments"] for r in train)
    info = {"iu": iu_info, "historical": historical_info, "contrast_exclusions": contrast_info,
            "contrast_count": len(contrast), "contrast_sha256": old.digest(contrast),
            "style_vocabulary": len(rules.log_ratios), "style_sha256": old.digest(rules.export_state()),
            "training_sha256": old.digest(train), "stream_sha256": old.digest(docs),
            "pool_sizes": dict(Counter(r["pool"] for r in rows)),
            "connector_cases": dict(Counter(r["pool"] for r in rows if r["connector"])),
            "documents": dict(Counter(doc[0]["pool"] for doc in docs))}
    return checkpoint, evidence, rules, docs, info
