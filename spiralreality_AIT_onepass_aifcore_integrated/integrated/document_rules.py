"""Small, causal filter over two competing hyphen conventions.

Completed Cyrillic words provide *style* evidence. Their relation to an
annotation convention is an assumption. If the convention is invisible
in the text, only a separate trusted observation can identify it.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from collections.abc import Mapping
import math
from numbers import Real
from types import MappingProxyType
import unicodedata


_WORD_LIMIT = 48
_SCHEMA = "ait-document-rules-v1"


def _number(value, low, high, name):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or not low <= value <= high):
        raise ValueError(f"{name} must be finite and in [{low}, {high}]")
    return float(value)


def _key_char(ch):
    return ch.isalpha() and unicodedata.name(ch, "").startswith("CYRILLIC ")


def _valid_word(word):
    return (isinstance(word, str) and 1 <= len(word) <= _WORD_LIMIT and word == word.casefold()
            and _key_char(word[0]) and all(_key_char(c) or unicodedata.category(c).startswith("M") for c in word))


def _words(text, fragment="", overflow=False, *, end=False):
    """Emit (word, end index, overflow) followed by a fragment sentinel.

    The end index is an exclusive character offset relative to the new
    delivery. Overflow discards one whole long word, including its suffix.
    """
    if not isinstance(text, str) or type(end) is not bool:
        raise TypeError("Expected text and a boolean end flag")
    for pos, ch in enumerate(text):
        if _key_char(ch) or ((fragment or overflow) and unicodedata.category(ch).startswith("M")):
            if not overflow:
                fragment += ch.casefold()
                if len(fragment) > _WORD_LIMIT:
                    fragment, overflow = "", True
        else:
            if fragment:
                yield fragment, pos, False
            fragment, overflow = "", False
    if end:
        if fragment:
            yield fragment, len(text), False
        fragment, overflow = "", False
    yield fragment, None, overflow


def _counts(texts):
    if isinstance(texts, str):
        raise TypeError("Expected a sequence of documents")
    counts = Counter()
    for text in texts:
        counts.update(word for word, pos, _ in _words(text, end=True) if pos is not None)
    if not counts:
        raise ValueError("Both style pools need Cyrillic words")
    return counts


@dataclass(frozen=True)
class RuleBelief:
    """Immutable document state. Carry it across sentences of one document."""

    lexical: float = 0.5
    anchor: str | None = None
    characters: int = 0
    words: int = 0
    updates: int = 0
    switches: int = 0
    fragment: str = ""
    overflow: bool = False
    confirmation_id: int = 0

    def __post_init__(self):
        object.__setattr__(self, "lexical", _number(self.lexical, 0, 1, "lexical"))
        if self.anchor not in (None, "joined", "lexical"):
            raise ValueError("Unknown rule")
        for value in (self.characters, self.words, self.updates, self.switches, self.confirmation_id):
            if type(value) is not int or value < 0:
                raise ValueError("Invalid document counter")
        if (type(self.overflow) is not bool or not isinstance(self.fragment, str)
                or self.fragment and (self.overflow or not _valid_word(self.fragment))
                or len(self.fragment) > self.characters):
            raise ValueError("Invalid word fragment")


@dataclass(frozen=True)
class RuleChange:
    """A confident reversal. The initial confident assignment is not an alarm."""

    offset: int
    previous: str
    current: str
    lexical: float
    source: str


@dataclass(frozen=True)
class RuleUpdate:
    state: RuleBelief
    changes: tuple[RuleChange, ...]


@dataclass(frozen=True, init=False)
class DocumentRules:
    """Two-state filter with a bounded style vocabulary and symmetric hazard.

    Positive weights favor the lexical decoder. Negative weights favor joined
    compounds. A switch is reported only after crossing the opposite confidence
    threshold. The filter never treats its own segmentations as observations.
    """

    prior: float
    hazard: float
    confidence: float
    log_ratios: Mapping[str, float]

    def __init__(self, log_ratios, *, prior=0.5, hazard=0.005, confidence=0.9):
        object.__setattr__(self, "prior", _number(prior, 0.0, 1.0, "prior"))
        object.__setattr__(self, "hazard", _number(hazard, 0.0, 0.5, "hazard"))
        object.__setattr__(self, "confidence", _number(confidence, 0.5, 1.0, "confidence"))
        if self.confidence <= 0.5 or self.confidence >= 1:
            raise ValueError("confidence must be strictly between 0.5 and 1")
        if not isinstance(log_ratios, dict) or len(log_ratios) > 65536 or not all(map(_valid_word, log_ratios)):
            raise ValueError("Expected a bounded dictionary of case-folded Cyrillic words")
        weights = {k: _number(v, -8, 8, "log ratio") for k, v in log_ratios.items()}
        object.__setattr__(self, "log_ratios", MappingProxyType(weights))

    @classmethod
    def fit(cls, joined_texts, lexical_texts, *, vocabulary=1024, min_count=4, **settings):
        """Learn clipped word log likelihood ratios from contrasting text pools.

        Balance pool sizes before additive smoothing. Ignore rare and nearly
        neutral types. The weights and fragment are private, potentially
        identifying text. Do not copy them into public traces.
        """
        if (type(vocabulary) is not int or not 1 <= vocabulary <= 65536
                or type(min_count) is not int or min_count < 1):
            raise ValueError("Invalid vocabulary bound or minimum count")
        left, right = _counts(joined_texts), _counts(lexical_texts)
        n, m = sum(left.values()), sum(right.values())
        scale = min(n, m)
        weights = {}
        for word in sorted(left.keys() | right.keys()):
            a, b = left[word] * scale / n, right[word] * scale / m
            if a + b < min_count:
                continue
            ratio = math.log((b + 0.5) / (a + 0.5))
            if abs(ratio) < 0.25:
                continue
            # Temper correlated words and bound the effect of one rare name.
            weights[word] = (abs(ratio) * math.sqrt(a + b), max(-1.5, min(1.5, 0.55 * ratio)))
        order = sorted(weights, key=lambda w: (-weights[w][0], w))[:vocabulary]
        if not order:
            raise ValueError("No distinguishable styles at the requested support")
        return cls({w: weights[w][1] for w in order}, **settings)

    def export_state(self):
        return {"version": _SCHEMA, "log_ratios": dict(self.log_ratios), "prior": self.prior,
                "hazard": self.hazard, "confidence": self.confidence}

    @classmethod
    def from_state(cls, value):
        if (not isinstance(value, dict) or value.get("version") != _SCHEMA
                or set(value) != {"version", "log_ratios", "prior", "hazard", "confidence"}):
            raise ValueError("Unknown document rules state")
        return cls(value["log_ratios"], prior=value["prior"], hazard=value["hazard"], confidence=value["confidence"])

    def _anchor(self, probability):
        if probability >= self.confidence:
            return "lexical"
        if 1 - probability >= self.confidence:
            return "joined"
        return None

    def initial(self):
        return RuleBelief(self.prior, self._anchor(self.prior))

    def _step(self, p, anchor, weight, offset, source, changes):
        # The hazard advances once per informative event, never per plan or
        # input chunk. Unrecognized text has no influence on the posterior.
        predicted = self.hazard + (1 - 2 * self.hazard) * p
        odds_mass = predicted * math.exp(weight)
        posterior = odds_mass / (odds_mass + (1 - predicted))
        confident = self._anchor(posterior)
        if confident and anchor and confident != anchor:
            changes.append(RuleChange(offset, anchor, confident, posterior, source))
        return posterior, confident or anchor

    def observe(self, state, text, *, end=False):
        """Consume exactly one fresh text delta. The input state is unchanged."""
        if not isinstance(state, RuleBelief):
            raise TypeError("Expected a document belief")
        p, anchor, words, updates = state.lexical, state.anchor, state.words, state.updates
        changes = []
        for word, pos, overflow in _words(text, state.fragment, state.overflow, end=end):
            if pos is None:
                break
            words += 1
            weight = self.log_ratios.get(word, 0)
            if weight:
                p, anchor = self._step(p, anchor, weight, state.characters + pos, "text", changes)
                updates += 1
        new = RuleBelief(p, anchor, state.characters + len(text), words, updates,
                         state.switches + len(changes), word, overflow, state.confirmation_id)
        return RuleUpdate(new, tuple(changes))

    def confirm(self, state, *, rule, observation_id, reliability=0.95):
        """Optional independent convention confirmation for future decisions.

        A known convention, or an external correction where the rules disagree,
        can provide this evidence. A guessed label or an agreement cannot.
        IDs are caller-owned and strictly increase within the document.
        """
        if not isinstance(state, RuleBelief):
            raise TypeError("Expected a document belief")
        if rule not in ("joined", "lexical"):
            raise ValueError("Expected a confirmed rule")
        if type(observation_id) is not int or observation_id <= state.confirmation_id:
            raise ValueError("Confirmation IDs must strictly increase")
        r = _number(reliability, 0.5, 1.0, "reliability")
        if not 0.5 < r < 1:
            raise ValueError("Reliability must be strictly between 0.5 and 1")
        weight = math.log(r / (1 - r)) * (1 if rule == "lexical" else -1)
        changes = []
        p, anchor = self._step(state.lexical, state.anchor, weight, state.characters, "confirmation", changes)
        return RuleUpdate(replace(state, lexical=p, anchor=anchor, confirmation_id=observation_id,
                                  switches=state.switches + len(changes)), tuple(changes))


__all__ = ["DocumentRules", "RuleBelief", "RuleChange", "RuleUpdate"]
