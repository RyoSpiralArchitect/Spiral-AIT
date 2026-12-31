"""Fit document beliefs from recurring markers and a background vocabulary.

The result is an ordinary DocumentRules profile. Only training data enters
the counts. Equal per-token priors within a class make absence of recurring
markers informative without assigning evidence to unknown words.
"""
from __future__ import annotations

from collections import Counter
import math

from .document_rules import DocumentRules, _counts


def fit_marker_rules(joined_groups, lexical_texts, *, vocabulary=1024, min_count=4,
                     min_length=4, lift=4.0, **settings):
    """Fit a two-bin likelihood ratio on independently grouped joined texts.

    Each joined group contains one or more strings. Markers must occur in at
    least two groups and exceed the relative frequency threshold. The other
    bin contains the most frequent remaining types across balanced pools.
    All other types are ignored at inference, including arbitrary unknowns.
    """
    if any(type(n) is not int or n < 1 for n in (vocabulary, min_count, min_length)) or not 2 <= vocabulary <= 65536:
        raise ValueError("Invalid vocabulary, count or length bound")
    if type(lift) not in (int, float) or not math.isfinite(lift) or lift <= 1:
        raise ValueError("Expected a finite lift above one")
    joined, groups = Counter(), Counter()
    for texts in joined_groups:
        counts = _counts(texts)
        joined.update(counts)
        groups.update(counts.keys())
    other = _counts(lexical_texts)
    n, m = sum(joined.values()), sum(other.values())
    if not n:
        raise ValueError("Expected grouped training data")
    markers = sorted((w for w in joined if groups[w] >= 2 and len(w) >= min_length
                      and joined[w] >= min_count and (joined[w] + .5) * m >= lift * (other[w] + .5) * n),
                     key=lambda w: (-joined[w], w))[:vocabulary // 2]
    rest = (joined.keys() | other.keys()) - set(markers)
    background = sorted(rest, key=lambda w: (-(joined[w] * m + other[w] * n), w))[:vocabulary - len(markers)]
    if not markers or not background:
        raise ValueError("Need recurring markers and background words")

    def frequency(counts):
        hits = sum(counts[w] for w in markers)
        misses = sum(counts[w] for w in background)
        return (hits + .5) / (hits + misses + 1)

    a, b = frequency(joined), frequency(other)
    if a <= b:
        raise ValueError("Markers must be more frequent in the joined training pool")
    # Keep the original tempering and cap. A completed word contributes once.
    hit, miss = max(-1.5, .55 * math.log(b / a)), min(1.5, .55 * math.log((1 - b) / (1 - a)))
    return DocumentRules({**dict.fromkeys(markers, hit), **dict.fromkeys(background, miss)}, **settings)
