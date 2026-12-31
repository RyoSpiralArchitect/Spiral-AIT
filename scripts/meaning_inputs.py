"""Local, opt-in research lexicon and separate authored examples."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

from spiralreality_AIT_onepass_aifcore_integrated.integrated.local_meaning import (
    LocalMeaning, MeaningLexicon, normalize,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "configs/meaning-examples.json"
VOCABULARY = ROOT / "configs/meaning-vocabulary.json"


def vocabulary_files(*, download=False):
    data = json.loads(VOCABULARY.read_text())
    folder = ROOT / ".cache/meaning-vocab" / data["revision"]
    for name, (size, expected) in data["files"].items():
        path = folder / name
        if not path.exists() and download:
            with urlopen(f"{data['base']}/{data['revision']}/{name}", timeout=60) as response:
                payload = response.read(size + 1)
            if len(payload) != size or hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"Different upstream vocabulary file {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(payload)
        if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Vocabulary mismatch in {name}")
        if name.startswith("data/"):
            yield path


def _dictionary(name, line):
    fields = line.split()
    word = fields[0]
    if name == "base-composite":
        if " - " in line:
            yield word + "-" + line.split(" - ", 1)[1].split()[0], "title"
    elif name.startswith("geo-") or name == "names-other":
        if "-" in word and word[0].isupper():
            yield word, "name"
    elif name == "pronouns":
        if "-" in word:
            yield word, "function"
    elif name == "colors":
        yield word, "color"
    elif "-" in word and len(fields) > 1:
        tag = fields[1]
        if tag.startswith("/adj"):
            yield word, "modifier"
        elif tag.startswith(("adv", "prep", "part", "conj", "pron")):
            yield word, "function"
        elif tag.startswith("/n"):
            yield word, "unit"


def _entries(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.partition("#")[0].strip()
            if not line:
                continue
            if path.suffix == ".csv":
                word, _, senses = line.partition(",")
                tags = set(re.split(r"[:,&]", senses))
                if path.stem == "numr":
                    yield word, "quantity"
                elif path.stem == "adv" and "-" in word:
                    yield word, "manner"
                elif path.stem == "noun" and ("-" in word or "loc" in tags and word[0].isupper()):
                    if "loc" in tags:
                        yield word, "place"
                    elif "org" in tags or word[0].isupper():
                        yield word, "name"
                elif path.stem == "noun" and word[0].islower():
                    if "hum" in tags:
                        yield word, "human"
                    if "animal" in tags:
                        yield word, "animal"
                elif path.stem == "adj":
                    if "lang" in tags:
                        yield word, "language"
                    if "color" in tags:
                        yield word, "color"
            else:
                yield from _dictionary(path.stem, line)


def vocabulary(*, download=False):
    for path in vocabulary_files(download=download):
        for word, role in _entries(path):
            key = normalize(word)
            if 1 <= len(key) <= 48 and re.fullmatch(r"[а-яіїєґ0-9]+(?:['-][а-яіїєґ0-9]+)*", key):
                yield key, role


def examples():
    data = json.loads(EXAMPLES.read_text())
    entries = [(w, key) for key, words in data["roles"].items() for w in words.split()]
    train = [(text, label == "split") for label in ("joined", "split") for text in data[label]]
    probes = data["probes"]
    if {normalize(t.split()[-1]) for t, _ in train} & {normalize(t) for _, _, t in probes}:
        raise ValueError("A probe compound was used as a labelled example")
    if len({normalize(t) for t, _ in train}) != len(train):
        raise ValueError("Duplicate training text")
    return entries, train, probes


def profiles(observations=(), *, extended=False, download=False):
    entries, train, _ = examples()
    authored = MeaningLexicon(entries)
    result = {"surface": LocalMeaning.fit(authored, train, observations=observations, surface_only=True),
              "authored": LocalMeaning.fit(authored, train, observations=observations)}
    if extended:
        enriched = MeaningLexicon([*entries, *vocabulary(download=download)])
        result["adaptive"] = LocalMeaning.fit(enriched, train, observations=observations)
    return result
