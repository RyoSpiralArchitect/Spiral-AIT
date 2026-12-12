"""Schedule-only control for the experimental Cyrillic hyphen decoder."""
from __future__ import annotations

from .active_context import marginal_tokens
from .active_cyrillic import ActiveCyrillicSession


class FittedLookaheadSession(ActiveCyrillicSession):
    """Use the fitted adapter for every cut while retaining the read policy.

    Inherit the same open-hyphen hypotheses and cost comparison, then restore
    the fitted marginal decision at every observed window before planning or
    committing. The learned right-form inventory cannot change a token here.
    """

    def _inspect(self, text):
        observed = super()._inspect(text)
        raw = observed["raw_boundary_probabilities"]
        if raw != observed["boundary_probabilities"]:
            observed.update(boundary_probabilities=raw.copy(), tokens=marginal_tokens(text, raw))
        return observed
