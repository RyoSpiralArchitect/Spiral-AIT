"""A slower document filter that looks for repeated, discriminative phrases."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import unicodedata

from .document_rules import DocumentRules, RuleBelief, RuleUpdate, _key_char, _valid_word, _WORD_LIMIT
from .meaning_session import MeaningCyrillicSession


@dataclass(frozen=True)
class PhraseBelief(RuleBelief):
    """The last completed word is only needed within a sentence."""

    previous: str = field(default="", repr=False)
    hits: int = 0

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.previous, str) or self.previous and not _valid_word(self.previous):
            raise ValueError("Invalid previous word")
        if type(self.hits) is not int or not 0 <= self.hits <= self.updates:
            raise ValueError("Invalid evidence count")


def _words(text, fragment="", overflow=False, *, end=False):
    """Keep an explicit break when a long run has been discarded."""
    if not isinstance(text, str) or type(end) is not bool:
        raise TypeError("Expected text and a boolean end flag")
    for pos, ch in enumerate(text):
        if _key_char(ch) or ((fragment or overflow) and unicodedata.category(ch).startswith("M")):
            if not overflow:
                fragment += ch.casefold()
                if len(fragment) > _WORD_LIMIT:
                    fragment, overflow = "", True
        elif fragment or overflow:
            yield fragment, pos, overflow
            fragment, overflow = "", False
    if end:
        if fragment or overflow:
            yield fragment, len(text), overflow
        fragment, overflow = "", False
    yield fragment, None, overflow


def _pairs(texts):
    counts = Counter()
    if isinstance(texts, str):
        raise TypeError("Expected sentences")
    for text in texts:
        last = ""
        for word, pos, overflow in _words(text, end=True):
            if last and word:
                counts[last, word] += 1
            last = word
    return counts


@dataclass(frozen=True, init=False)
class PhraseRules(DocumentRules):
    """Look for repeated evidence of a joined convention in the delivered prefix.

    Each match contributes a capped log likelihood ratio. An ordinary pair
    has a small opposing weight. The optional spelling cues come from the
    published description of Zhelekhivka, a separate explicit assumption.
    """

    phrases: frozenset[tuple[str, str]] = field(repr=False)
    spelling: bool

    def __init__(self, phrases, *, spelling=False, prior=.9, hazard=.00005, confidence=.9):
        super().__init__({}, prior=prior, hazard=hazard, confidence=confidence)
        keys = set()
        for pair in phrases:
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(map(_valid_word, pair))):
                raise ValueError("Expected a pair of case-folded words")
            keys.add(tuple(pair))
            if len(keys) > 65536:
                raise ValueError("Phrase vocabulary too large")
        if type(spelling) is not bool:
            raise TypeError("spelling must be boolean")
        object.__setattr__(self, "phrases", frozenset(keys))
        object.__setattr__(self, "spelling", spelling)

    @classmethod
    def fit(cls, joined_groups, lexical_texts, *, min_count=5, **settings):
        if type(min_count) is not int or min_count < 1:
            raise ValueError("Expected positive count")
        total, groups = Counter(), Counter()
        for texts in joined_groups:
            local = _pairs(texts)
            total.update(local)
            groups.update(local.keys())
        contrast = _pairs(lexical_texts)
        phrases = {pair for pair, n in total.items() if n >= min_count and groups[pair] >= 2 and not contrast[pair]}
        if not phrases or not contrast:
            raise ValueError("Need recurring phrases and a separate contrast")
        return cls(phrases, **settings)

    def export_state(self):
        return {"version": "ait-phrase-rules-v1", "phrases": sorted(self.phrases), "spelling": self.spelling,
                "prior": self.prior, "hazard": self.hazard, "confidence": self.confidence}

    @classmethod
    def from_state(cls, value):
        if (not isinstance(value, dict) or value.get("version") != "ait-phrase-rules-v1"
                or set(value) != {"version", "phrases", "spelling", "prior", "hazard", "confidence"}):
            raise ValueError("Unknown phrase profile")
        return cls(**{k: v for k, v in value.items() if k != "version"})

    def initial(self):
        return PhraseBelief(self.prior, self._anchor(self.prior))

    @staticmethod
    def _historical(word):
        return (word == "ся" or "сьв" in word or
                any(c == "ї" and word[i - 1] in "дтзсцлнр" for i, c in enumerate(word) if i))

    def observe(self, state, text, *, end=False):
        if not isinstance(state, PhraseBelief):
            raise TypeError("Expected a phrase belief")
        p, anchor, updates = state.lexical, state.anchor, state.updates
        last, hits, words = state.previous, state.hits, state.words
        changes = []
        for word, pos, overflow in _words(text, state.fragment, state.overflow, end=end):
            if pos is None:
                break
            if overflow:
                last = ""
                continue
            words += 1
            paired = (last, word) in self.phrases
            match = paired or self.spelling and self._historical(word)
            if match or last:
                p, anchor = self._step(p, anchor, -1.5 if match else .01, state.characters + pos,
                                       "phrase" if not match or paired else "spelling", changes)
                updates += 1
                hits += int(match)
            last = word
        new = PhraseBelief(p, anchor, state.characters + len(text), words, updates, state.switches + len(changes),
                           word, overflow, state.confirmation_id, "" if end else last, hits)
        return RuleUpdate(new, tuple(changes))

    def confirm(self, state, **kwargs):
        if not isinstance(state, PhraseBelief):
            raise TypeError("Expected a phrase belief")
        return super().confirm(state, **kwargs)


class PhraseCyrillicSession(MeaningCyrillicSession):
    """Same local decoder and prices, with a slower document observer."""

    def __init__(self, segmenter, evidence, rules, meaning, config=None, *,
                 state=None, mode="adaptive", use_document=True):
        if not isinstance(rules, PhraseRules):
            raise TypeError("Expected PhraseRules")
        if state is not None and (not isinstance(state, PhraseBelief) or state.previous):
            raise ValueError("Carry a phrase belief from a completed sentence")
        super().__init__(segmenter, evidence, rules, meaning, config, state=state, mode=mode,
                         use_document=use_document)


__all__ = ["PhraseBelief", "PhraseRules", "PhraseCyrillicSession"]
