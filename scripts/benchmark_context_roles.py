#!/usr/bin/env python3
"""Known-span role classification on the official NER-UK 2.0 document split."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_slavic_learning as old
from spiralreality_AIT_onepass_aifcore_integrated.integrated import context_roles as roles, local_meaning

CONFIG = ROOT / "configs/context-roles-diagnostic.json"
WORD = re.compile(r"[а-яіїєґА-ЯІЇЄҐ]+(?:[’ʼ'‑‐-][а-яіїєґА-ЯІЇЄҐ]+)*")


def parse(text, ann):
    """Match original character offsets, including embedded line breaks."""
    spans = defaultdict(list)
    n = 0
    for line in re.split(r"\n(?=T\d+\t)", ann.strip()):
        if not line:
            continue
        _, name, start, end, surface = line.split("\t", 4)
        i, j = int(start), int(end)
        if not 0 <= i < j <= len(text) or text[i:j] != surface:
            raise ValueError("Annotation offset mismatch")
        if name in roles.ROLES:
            spans[i, j].append(name)
        n += 1
    examples = []
    previous, end = "", 0
    for m in WORD.finditer(text):
        labels = spans.get(m.span(), ())
        if len(labels) == 1:
            # One context word within the same line. Quotes and punctuation
            # can intervene. A real line boundary always clears the cue.
            cue = "" if "\n" in text[end:m.start()] else previous
            examples.append((cue, m[0], labels[0]))
        previous, end = m[0], m.end()
    return examples, n, sum(len(v) > 1 for v in spans.values())


def prepare(folder):
    spec = json.loads(CONFIG.read_text())
    files = sorted(folder.glob("*/*.*")) + [folder / "dev-test-split.txt"]
    if (len(files) != 1121 or old.digest([[str(f.relative_to(folder)), old.file_hash(f)] for f in files])
            != spec["files_sha256"]):
        raise ValueError("Use the pinned NER-UK 2.0 data tree")
    parts = (folder / "dev-test-split.txt").read_text().split("TEST")
    dev, test = [set(s.split()) - {"DEV"} for s in parts]
    if dev & test or set(f.stem for f in folder.glob("*/*.ann")) != dev | test:
        raise ValueError("Missing or repeated document")
    seen, groups = set(), [{}, {}]
    annotations = duplicates = 0
    for f in sorted(folder.glob("*/*.ann")):
        path = f.with_suffix(".txt")
        sha = old.file_hash(path)
        if sha in seen:
            raise ValueError("Duplicate document")
        seen.add(sha)
        examples, n, repeated = parse(path.read_text(), f.read_text())
        annotations += n
        duplicates += repeated
        if examples:
            groups[int(f.stem in test)][sha] = examples
    counts = dict(documents=[len(dev), len(test)], eligible_documents=list(map(len, groups)),
                  tokens=[sum(map(len, d.values())) for d in groups], annotations=annotations,
                  duplicate_spans=duplicates)
    if counts != spec["expected"] or list(roles.ROLES) != spec["roles"]:
        raise ValueError("Unexpected corpus or split")
    paths = [Path(p).resolve() for p in (roles.__file__, local_meaning.__file__, __file__)]
    contract = dict(config=spec, counts=counts, inputs_sha256=old.digest(groups),
                    sources={str(p.relative_to(ROOT)): old.file_hash(p) for p in paths},
                    cases=[{"document_sha256": sha, "tokens": len(ex)} for sha, ex in groups[1].items()])
    return {"contract": contract, "contract_sha256": old.digest(contract)}, groups


def evaluate(groups):
    train, test = groups
    model = roles.ContextRoles(item for doc in train.values() for item in doc)
    common = max(range(4), key=model.table[()].__getitem__)
    rotated = [cue for doc in test.values() for cue, _, _ in doc]
    rotated = iter(rotated[1:] + rotated[:1])
    for key, items in test.items():
        counts = Counter()
        for cue, surface, target in items:
            word = roles.normalize(surface)
            seen = model.table.get(("word", word), ())
            support = sum(bool(v) for v in seen)
            features = [int(support > 0), int(support > 1), int("-" in word)]
            before = model.classify(cue, surface, context=False)
            contextual = model.classify(cue, surface)
            shuffled = model.classify(next(rotated), surface)
            # No previous gold labels or document IDs in the classifier.
            labels = [roles.ROLES.index(value) for value in (target, before, contextual, shuffled)]
            counts[(*features, *labels)] += 1
        yield {"document_sha256": key, "majority": common,
               "counts": [[*cell, n] for cell, n in sorted(counts.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local NER-UK v2.0/data directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    plan, groups = prepare(args.data)
    old.immutable_json(args.output / "plan.json", plan)
    print(plan["contract_sha256"], plan["contract"]["counts"], flush=True)
    if args.prepare_only:
        return
    if (args.output / "complete.json").exists():
        from scripts.verify_context_roles import audit
        audit(args.output)
        print("Verified prior comparison")
        return
    with (args.output / "attempt.json").open("x") as f:
        json.dump({"contract_sha256": plan["contract_sha256"]}, f)
    payload = b"".join((json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n").encode()
                       for r in evaluate(groups))
    path = args.output / "paired_scores.jsonl.gz"
    with path.open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))
    old.immutable_json(args.output / "complete.json", {"contract_sha256": plan["contract_sha256"],
                                                      "scores_sha256": old.file_hash(path)})


if __name__ == "__main__":
    main()
