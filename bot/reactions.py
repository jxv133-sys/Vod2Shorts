"""Turning ✅/❌ reactions on a clip post into a review state."""

KEEP = "✅"
DISCARD = "❌"


def review_from_counts(keep: int, discard: int) -> str:
    """The clip's review from people's reaction counts (the bot's own excluded).

    ✅ wins over ❌: a clip anyone wants to keep is never deleted.
    """
    if keep > 0:
        return "kept"
    if discard > 0:
        return "discarded"
    return "unreviewed"
