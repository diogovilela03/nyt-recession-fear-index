"""Trading-day alignment: holidays, early closes, DST, weekends (mandatory tests, CLAUDE.md)."""

from datetime import date

import pandas as pd
import pytest

from fearindex.trading_calendar import OutsideCalendarError, SessionCalendar


@pytest.fixture(scope="module")
def cal() -> SessionCalendar:
    return SessionCalendar.load("XNYS", date(2015, 1, 1), date(2026, 10, 31))


def session_of(cal: SessionCalendar, *eastern: str) -> list[str]:
    stamps = pd.Series(pd.to_datetime(list(eastern))).dt.tz_localize("America/New_York")
    return [d.strftime("%Y-%m-%d") for d in cal.assign(stamps.dt.tz_convert("UTC"))]


@pytest.mark.parametrize(
    ("published_et", "expected"),
    [
        ("2018-07-04 10:00", "2018-07-05"),  # 4 July on a Wednesday -> next session
        ("2018-07-03 12:59", "2018-07-03"),  # 3 July 2018 closed early at 13:00 ET
        ("2018-07-03 13:01", "2018-07-05"),
        ("2015-11-27 13:00", "2015-11-27"),  # day after Thanksgiving: 13:00 close, inclusive
        ("2015-11-27 13:00:01", "2015-11-30"),
        ("2024-12-24 14:00", "2024-12-26"),  # Christmas Eve early close, then the holiday
        ("2018-12-05 11:00", "2018-12-06"),  # ad hoc closure (national day of mourning)
        ("2025-01-09 09:00", "2025-01-10"),  # ad hoc closure (national day of mourning)
        ("2026-10-31 09:00", "2026-11-02"),  # Saturday at the end of the window -> Monday
        ("2026-10-30 16:00", "2026-10-30"),  # exactly at the close stays in that session
        ("2026-10-30 16:00:01", "2026-11-02"),
        ("2026-10-30 03:00", "2026-10-30"),  # overnight news belongs to the coming session
    ],
)
def test_holidays_early_closes_and_weekends(cal, published_et, expected) -> None:
    assert session_of(cal, published_et) == [expected]


def test_dst_spring_forward_uses_local_16h_close(cal) -> None:
    # 2026-03-08: clocks go forward. The 16:00 close is 21:00 UTC on Friday, 20:00 UTC on Monday.
    assert session_of(cal, "2026-03-06 15:59", "2026-03-06 16:01") == ["2026-03-06", "2026-03-09"]
    assert session_of(cal, "2026-03-09 15:59", "2026-03-09 16:01") == ["2026-03-09", "2026-03-10"]


def test_dst_fall_back_uses_local_16h_close(cal) -> None:
    # 2025-11-02: clocks go back. 15:30 EST Monday is 20:30 UTC, after the summer UTC close
    # time, but still before that day's 16:00 local close.
    assert session_of(cal, "2025-11-03 15:30", "2025-11-03 16:30") == ["2025-11-03", "2025-11-04"]


def test_sessions_match_nyse_count_and_skip_holidays(cal) -> None:
    sessions = cal.sessions(date(2015, 1, 1), date(2026, 10, 31))
    # Regression guard: the session count drives every daily series. It changes only if
    # exchange_calendars revises NYSE history; review the new closure before updating it.
    assert len(sessions) == 2975
    assert pd.Timestamp("2018-07-04") not in sessions
    assert pd.Timestamp("2018-07-05") in sessions


def test_naive_timestamps_are_rejected(cal) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        cal.assign(pd.Series(pd.to_datetime(["2020-01-02 10:00"])))


def test_timestamps_outside_loaded_window_raise(cal) -> None:
    late = pd.Series(pd.to_datetime(["2027-06-01 10:00"])).dt.tz_localize("UTC")
    early = pd.Series(pd.to_datetime(["2014-01-01 10:00"])).dt.tz_localize("UTC")
    with pytest.raises(OutsideCalendarError, match="after"):
        cal.assign(late)
    with pytest.raises(OutsideCalendarError, match="before"):
        cal.assign(early)
