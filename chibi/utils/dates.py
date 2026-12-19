"""Date and time helpers shared across services and tools."""

from datetime import datetime, timezone


def now_local() -> datetime:
    """Return the current moment in the system-local timezone (TZ-aware).

    Returns:
        Timezone-aware datetime in the process-local timezone.
    """
    return datetime.now(timezone.utc).astimezone()
