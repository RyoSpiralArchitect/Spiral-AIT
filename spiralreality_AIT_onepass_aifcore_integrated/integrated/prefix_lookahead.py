"""Experimental read filter for the document-aware hyphen session."""
from __future__ import annotations

from dataclasses import replace

from .active_cyrillic import _right
from .document_session import DocumentCyrillicSession


class PrefixLookaheadSession(DocumentCyrillicSession):
    """Price a partial right run only if a known joined form is still possible.

    This restriction affects optional adaptive reads only. An unseen right
    neighbor can still resolve punctuation. A visible prefix may be the whole
    form or just its beginning. New text may still change the underlying
    contextual scores even when a dictionary match is impossible.
    """

    def plan(self):
        decision = super().plan()
        if self._schedule != "adaptive" or decision.reason != "modeled_value_of_context":
            return decision
        j, visible, _, _ = self._observation["open_hyphen"]
        if not visible:
            return decision
        text = self._context + self._pending
        word, _ = _right(text, j)
        numeric = text[j - 1].isdigit()
        # The study has only 95 keys. Avoid a second prefix table per stream.
        if any(d == numeric and form.startswith(word) for d, form in self._evidence.joined):
            return decision
        return replace(decision, action="Commit", requested_chars=0, reason="no_joined_completion",
                       candidates=tuple(c for c in decision.candidates if c.action == "Commit"))

    @property
    def metrics(self):
        return {**super().metrics, "no_joined_completion": self._metrics["no_joined_completion"]}

    def _event(self, decision, **outcome):
        if decision.reason == "no_joined_completion":
            self._metrics["no_joined_completion"] += 1
        super()._event(decision, **outcome)


__all__ = ["PrefixLookaheadSession"]
