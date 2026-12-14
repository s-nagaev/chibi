"""Tests for date/time helpers."""

import os
import re
import time
from datetime import datetime
from pathlib import Path

import pytest

from chibi.utils.dates import now_local

# Captured at import time (i.e. before any TZ-switching test in this module runs).
_ORIGINAL_TZNAME = time.tzname
_ORIGINAL_UTCOFFSET = datetime.now().astimezone().utcoffset()


def test_now_local_returns_aware_datetime() -> None:
    """now_local should return a timezone-aware datetime."""
    result = now_local()
    assert isinstance(result, datetime)
    assert result.tzinfo is not None
    assert result.utcoffset() is not None


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="time.tzset() is Unix-only")
def test_now_local_follows_system_timezone(monkeypatch: pytest.MonkeyPatch) -> None:
    """now_local should reflect the process-local timezone set via TZ."""
    original_tz = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "Europe/Warsaw")
    time.tzset()  # noqa: B010 (monkeypatch restores the env var, but not the C tz state)
    try:
        result = now_local()
        offset = result.utcoffset()
        assert offset is not None
        assert offset.total_seconds() == 3600  # CET (December: +01:00)
        assert result.tzname() == "CET"
    finally:
        # Restore the TZ env var FIRST, then re-sync the C-library tz state.
        # tzset() while TZ is still patched would re-apply Europe/Warsaw and
        # leak the zone to every test that runs after this one on Linux/CI.
        if original_tz is None:
            monkeypatch.delenv("TZ", raising=False)
        else:
            monkeypatch.setenv("TZ", original_tz)
        time.tzset()  # noqa: B010 (now runs against the restored environment)


def test_process_timezone_restored_after_tz_switch() -> None:
    """After the TZ-switch test, the process must be back in its original zone.

    Runs after ``test_now_local_follows_system_timezone`` in file order; if the
    teardown there called ``tzset()`` with ``TZ`` still patched, the C-library
    tz state would still be Europe/Warsaw here (on Linux) and this fails.
    """
    assert time.tzname == _ORIGINAL_TZNAME
    assert datetime.now().astimezone().utcoffset() == _ORIGINAL_UTCOFFSET


def test_injection_sites_use_now_local() -> None:
    """The six user-facing datetime_now injections must go through now_local."""
    repo_root = Path(__file__).resolve().parents[2]
    files_with_sites = [
        repo_root / "chibi" / "services" / "user.py",
        repo_root / "chibi" / "services" / "providers" / "tools" / "utils.py",
    ]
    pattern = re.compile(r'"datetime_now": now_local\(\)\.strftime\("%Y-%m-%d %H:%M:%S %Z%z"\)')
    for path in files_with_sites:
        matches = pattern.findall(path.read_text(encoding="utf-8"))
        expected = 5 if path.name == "user.py" else 1
        assert len(matches) == expected, f"{path}: expected {expected} now_local() injections, got {len(matches)}"


def test_get_current_datetime_tool_uses_now_local() -> None:
    """GetCurrentDatetimeTool.function must call now_local (not naive datetime.now)."""
    import inspect

    from chibi.services.providers.tools.common import GetCurrentDatetimeTool

    source = inspect.getsource(GetCurrentDatetimeTool.function)
    assert "now_local()" in source
    assert "datetime.datetime.now()" not in source
