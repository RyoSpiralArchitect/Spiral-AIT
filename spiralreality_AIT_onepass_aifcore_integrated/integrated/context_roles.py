"""Small supervised role counts for already identified word spans.

The only context feature is the immediately preceding word. The caller
must supply training labels. No labelled material ships with the model.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from types import MappingProxyType

from .local_meaning import LocalFrame, MeaningLexicon, normalize

ROLES = ("PERS", "LOC", "ORG", "JOB")


def _key(word):
    if not isinstance(word, str) or not word or len(word) > 96 or any(c.isspace() for c in word):
        raise ValueError("Expected one bounded word")
    return normalize(word)


def _shape(word):
    return ("caps" if word.isupper() else "title" if word[0].isupper() else "lower",
            "-" in normalize(word))


def _smooth(counts, backoff, mass):
    denom = sum(counts) + mass
    return tuple((n + mass * p) / denom for n, p in zip(counts, backoff))


@dataclass(frozen=True, init=False)
class ContextRoles:
    """Conditional distribution over person, location, organization and job.

    Fit once, then share immutable counts. The model requires a known
    candidate and performs no span detection. Keep the vocabulary private.
    """

    table: object = field(repr=False)

    def __init__(self, examples):
        groups = defaultdict(Counter)
        for previous, word, role in examples:
            if role not in ROLES:
                raise ValueError("Unknown role")
            for key in self._features(previous, word):
                groups[key][role] += 1
            if len(groups) > 250000:
                raise ValueError("Role vocabulary too large")
        if set(groups[()]) != set(ROLES):
            raise ValueError("Missing role supervision")
        object.__setattr__(self, "table", MappingProxyType({
            k: tuple(c[r] for r in ROLES) for k, c in groups.items()}))

    @staticmethod
    def _features(previous, word):
        key = _key(word)
        yield ()
        yield ("shape", *_shape(word))
        for n in (2, 3, 4):
            if len(key) > n:
                yield ("suffix", key[-n:])
        yield ("word", key)
        if previous != "":
            yield ("cue", _key(previous))

    def probabilities(self, previous, word, *, context=True):
        """Use smoothed suffix counts for unseen forms and a tempered cue."""
        if type(context) is not bool:
            raise TypeError("context must be boolean")
        prior = _smooth(self.table[()], (.25,) * 4, 1)
        p = prior
        for key in self._features(previous, word):
            if not key or key not in self.table:
                continue
            counts = self.table[key]
            if key[0] == "cue":
                if context:
                    cue = _smooth(counts, prior, 2)
                    scores = [p0 * math.sqrt(c / base) for p0, c, base in zip(p, cue, prior)]
                    total = sum(scores)
                    p = tuple(v / total for v in scores)
            else:
                p = _smooth(counts, p, 1 if key[0] == "word" else 4)
        return p

    def classify(self, previous, word, *, context=True):
        scores = self.probabilities(previous, word, context=context)
        return ROLES[max(range(len(ROLES)), key=scores.__getitem__)]


@dataclass(frozen=True, init=False)
class ContextLexicon(MeaningLexicon):
    """Optional typed backoff after an authored relation fails.

    Only previously observed words are eligible for the open-text bridge.
    A classifier trained on known spans alone cannot detect names in prose.
    """

    roles: ContextRoles = field(repr=False)

    def __init__(self, entries, roles):
        if not isinstance(roles, ContextRoles):
            raise TypeError("Expected trained ContextRoles")
        super().__init__(entries)
        object.__setattr__(self, "roles", roles)

    def relation(self, frame: LocalFrame, *, surface_only=False):
        direct = super().relation(frame, surface_only=surface_only)
        if (surface_only or direct not in ("unknown", "two_capitals") or not frame.left or not frame.right
                or max(len(frame.left), len(frame.right), len(frame.cue)) > 48):
            return direct
        # A seen full form can have a different role than the two words.
        whole = frame.left + "-" + frame.right
        for word, allowed in ((whole, {"PERS", "ORG", "LOC"}), (frame.left, {"JOB"})):
            if len(word) > 96 or ("word", word) not in self.roles.table:
                continue
            surface = word.title() if frame.capitals else word
            p = self.roles.probabilities(frame.cue, surface)
            i = max(range(len(p)), key=p.__getitem__)
            if p[i] >= .8 and ROLES[i] in allowed:
                return "paired_roles" if ROLES[i] == "JOB" else "named_unit"
        return direct


__all__ = ["ContextRoles", "ContextLexicon", "ROLES"]
