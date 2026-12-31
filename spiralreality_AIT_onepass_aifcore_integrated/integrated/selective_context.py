"""Restrict optional observations to one stage of a connector decision."""
from __future__ import annotations

from dataclasses import replace

from .observation_value import ValueCyrillicSession


class SelectiveCyrillicSession(ValueCyrillicSession):
    """Keep the original price but limit which open questions can buy text.

    "connector" allows a purchase when the delivered window ends at a
    hyphen. "completion" allows one when a right word is partly visible.
    "both" leaves the parent policy unchanged. Neither setting changes the
    mandatory reads, evidence update, local score, or commitment rules.
    """

    def __init__(self, segmenter, evidence, rules, meaning, config=None, *,
                 read_scope="both", **options):
        if read_scope not in ("both", "connector", "completion"):
            raise ValueError("Expected both, connector or completion")
        super().__init__(segmenter, evidence, rules, meaning, config, **options)
        self._scope = read_scope

    def plan(self):
        plan = super().plan()
        if self._scope == "both" or not self._focused(plan):
            return plan
        visible = self._observation["open_hyphen"][1]
        stage = "completion" if visible else "connector"
        if self._scope == stage:
            return plan
        return replace(plan, action="Commit", requested_chars=0, reason="outside_read_scope",
                       candidates=plan.candidates[:1])


__all__ = ["SelectiveCyrillicSession"]
