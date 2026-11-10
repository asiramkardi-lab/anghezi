class Cancelled(Exception):
    """Raised cooperatively when a job is cancelled (checked between batches)."""

class SkipItem(Exception):
    """An item is skipped with a human-readable reason; the job continues."""
