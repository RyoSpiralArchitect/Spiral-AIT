"""Small, private lexical evidence for a Cyrillic connector.

No data files or vocabulary downloads at import. The caller supplies word
senses and independent examples of a local splitting convention. Only
relation counts and bounded candidate right forms survive fitting.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
import unicodedata

from .active_cyrillic import _HYPHENS
from .cyrillic_adapter import _layout

_ROLES = frozenset(("place", "human", "animal", "color", "language", "quantity",
                    "modifier", "manner", "function", "name", "unit", "title", "bound", "particle",
                    "route_cue", "name_cue", "count_cue", "code_cue"))
_MAX_WORD = 48
_FOLD = str.maketrans("’ʼ‐‑", "''--", "\u0301")


def normalize(word):
    """Normalization is local to dictionary lookup. Offsets stay original."""
    return unicodedata.normalize("NFC", word.casefold().translate(_FOLD))


def _letter(c):
    return c.isalnum() or unicodedata.category(c).startswith("M")


def _word(word, *, compounds=False):
    if (not isinstance(word, str) or not 1 <= len(word) <= _MAX_WORD
            or not word[0].isalnum() or not _letter(word[-1])
            or not all(_letter(c) or c in ("'-" if compounds else "'") for c in word)):
        raise ValueError("Expected a bounded word")


@dataclass(frozen=True)
class LocalFrame:
    """Surface evidence visible at one connector, never a document identifier."""

    cue: str
    left: str
    right: str
    capitals: bool


def frame_at(text, index, *, cropped=False):
    """Nearest word on either side and at most one preceding context word."""
    a, b = index, index + 1
    while a and (_letter(text[a - 1]) or text[a - 1] in "'’"):
        a -= 1
    while b < len(text) and (_letter(text[b]) or text[b] in "'’"):
        b += 1
    end = a
    while end and (text[end - 1].isspace() or text[end - 1] in "«“„\""):
        end -= 1
    begin = end
    while begin and _letter(text[begin - 1]):
        begin -= 1
    left, right = text[a:index].strip("'’ʼ"), text[index + 1:b].strip("'’ʼ")
    cue = text[begin:end] if end < a and (begin or not cropped) else ""
    return LocalFrame(normalize(cue), normalize(left),
                      normalize(right), bool(left and right and left[0].isupper() and right[0].isupper()))


@dataclass(frozen=True, init=False)
class MeaningLexicon:
    """Read-only many-to-many role table shared by sessions."""

    entries: Mapping[str, frozenset[str]] = field(repr=False)

    def __init__(self, entries=()):
        # Intern small role sets. A word can belong to more than one sense.
        roles, cache = {}, {}
        for word, role in entries:
            if role not in _ROLES:
                raise ValueError("Unknown lexical role")
            if not isinstance(word, str):
                raise TypeError("Expected a surface string")
            key = normalize(word)
            _word(key, compounds=True)
            tags = roles.get(key, frozenset()) | {role}
            roles[key] = cache.setdefault(tags, tags)
            if len(roles) > 250000:
                raise ValueError("Too many lexical entries")
        object.__setattr__(self, "entries", MappingProxyType(roles))

    def _roles(self, key):
        return self.entries.get(key, ())

    def relation(self, frame, *, surface_only=False):
        """One ordered partition. Context can override the compound's form."""
        left, right = frame.left, frame.right
        if not left or not right or max(len(left), len(right)) > _MAX_WORD:
            return "unknown"
        if not surface_only:
            cue = self._roles(frame.cue)
            a, b = self._roles(left), self._roles(right)
            whole = self._roles(left + "-" + right)
            if "place" in a and "place" in b:
                if "route_cue" in cue:
                    return "route"
                if "name_cue" in cue:
                    return "named_unit"
            if "quantity" in a and "quantity" in b:
                if "code_cue" in cue:
                    return "named_unit"
                if "count_cue" in cue:
                    return "range"
            if "name" in whole or "place" in whole:
                return "named_unit"
            if "function" in whole or "manner" in whole or "bound" in a or "particle" in b:
                return "grammatical_unit"
            if "title" in whole or ("human" in a and "human" in b and not frame.capitals):
                return "paired_roles"
            if "animal" in a and "animal" in b:
                return "paired_types"
            if "quantity" in a and "quantity" in b:
                return "range"
            if ("color" in whole or "language" in whole or "modifier" in whole
                    or "color" in a and "color" in b or "language" in a and "language" in b):
                return "joint_modifier"
            if "unit" in whole:
                return "compound"
        if left.isdigit():
            return "number_suffix"
        if right.isdigit():
            return "identifier"
        if frame.capitals:
            return "two_capitals"
        if left == right:
            return "repeated"
        return "unknown"


@dataclass(frozen=True, init=False)
class LocalMeaning:
    """A smoothed conditional estimate and a separate completion inventory.

    Fit on authored or independently annotated connector examples. Each
    example is (text, boolean split) with exactly one internal connector.
    Right completions can additionally use unlabelled training text.
    """

    lexicon: MeaningLexicon = field(repr=False)
    surface_only: bool
    counts: Mapping[str, tuple[int, int]]
    completions: Mapping[tuple[bool, str], tuple[tuple[str, int], ...]] = field(repr=False)
    internal_rate: float

    def __init__(self):
        raise TypeError("Use LocalMeaning.fit()")

    @classmethod
    def fit(cls, lexicon, examples, *, observations=(), surface_only=False):
        if not isinstance(lexicon, MeaningLexicon) or type(surface_only) is not bool:
            raise TypeError("Expected a MeaningLexicon and boolean surface_only")
        counts, words = defaultdict(Counter), Counter()
        for text, split in examples:
            if not isinstance(text, str) or type(split) is not bool:
                raise ValueError("Expected a labelled connector example")
            indices = [i for i, g in enumerate(_layout(text)[1]) if g == 2 and text[i] in _HYPHENS]
            if len(indices) != 1:
                raise ValueError("Expected one internal Cyrillic hyphen")
            f = frame_at(text, indices[0])
            _word(f.left)
            _word(f.right)
            counts[lexicon.relation(f, surface_only=surface_only)][split] += 1
            words[f.left.isdigit(), f.right] += 1
        if not all(any(row[y] for row in counts.values()) for y in (True, False)):
            raise ValueError("Training needs both joined and split examples")
        internal = punctuation = 0
        if isinstance(observations, str):
            raise TypeError("Expected a collection of observation texts")
        for text in observations:
            if not isinstance(text, str):
                raise TypeError("Expected observation text")
            if not any(ch in text for ch in _HYPHENS):
                continue
            _, gaps = _layout(text)
            for i, ch in enumerate(text):
                if not i or ch not in _HYPHENS:
                    continue
                if i < len(gaps) and gaps[i] == 2:
                    internal += 1
                    f = frame_at(text, i)
                    if 0 < len(f.right) <= _MAX_WORD:
                        words[f.left.isdigit(), f.right] += 1
                elif gaps and gaps[i - 1] == 3 and _letter(text[i - 1]):
                    punctuation += 1
        # A first-character index shared across streams. Limit lookup work
        # even for very large corpora.
        groups = defaultdict(list)
        for (numeric, word), n in sorted(words.items(), key=lambda item: (-item[1], item[0])):
            group = groups[numeric, word[0]]
            if len(group) < 128:
                group.append((word, n))
        result = cls.__new__(cls)
        object.__setattr__(result, "lexicon", lexicon)
        object.__setattr__(result, "surface_only", surface_only)
        object.__setattr__(result, "counts", MappingProxyType({
            k: (v[False], v[True]) for k, v in counts.items()}))
        object.__setattr__(result, "completions", MappingProxyType({k: tuple(v) for k, v in groups.items()}))
        object.__setattr__(result, "internal_rate", (internal + 1) / (internal + punctuation + 2))
        return result

    def estimate(self, frame, lexical):
        """Return the relation and a local cut score with two neural pseudo-counts."""
        name = self.lexicon.relation(frame, surface_only=self.surface_only)
        joined, split = self.counts.get(name, (0, 0))
        if name == "unknown":
            # Unknown relation examples are a biased residual. Preserve the
            # neural decision in the absence of a structural match.
            return name, lexical
        return name, (split + 2 * lexical) / (joined + split + 2)

    def candidates(self, frame):
        """Use only the observed prefix. No suffix of the live stream is read."""
        key = frame.left.isdigit(), frame.right[:1]
        return tuple((word, n) for word, n in self.completions.get(key, ()) if word.startswith(frame.right))


__all__ = ["LocalFrame", "LocalMeaning", "MeaningLexicon"]
