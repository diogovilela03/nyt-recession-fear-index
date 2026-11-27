"""NYSE trading sessions and news-to-session assignment (PLAN.md 1.6).

A story belongs to the first session whose close is at or after its publication time: news
after session t-1's close, up to and including session t's close, is session t. Closes come
from `exchange_calendars` (16:00 ET, 13:00 ET on early-close days; holidays and ad hoc closures
such as national days of mourning are not sessions). Weekend and holiday news therefore rolls
to the next session. All comparisons are done in UTC, so DST transitions need no special case.

Named `trading_calendar` (not `calendar`) so it can never shadow the standard-library module.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import exchange_calendars as xcals
import numpy as np
import pandas as pd

# Sessions are loaded a little beyond the requested window so that late news on the last
# requested day still finds its next session.
LOOKAHEAD_DAYS = 14


class OutsideCalendarError(ValueError):
    """A timestamp falls after the last loaded session close (extend the calendar window)."""


@dataclass(frozen=True)
class SessionCalendar:
    closes_utc: pd.Series  # index: session date (naive midnight), values: close (UTC)

    @classmethod
    def load(cls, exchange: str, start: date, end: date) -> SessionCalendar:
        cal = xcals.get_calendar(
            exchange,
            start=pd.Timestamp(start - timedelta(days=LOOKAHEAD_DAYS)),
            end=pd.Timestamp(end + timedelta(days=LOOKAHEAD_DAYS)),
        )
        closes = cal.schedule["close"].copy()
        # assign() relies on these conventions; fail loudly if a library upgrade changes them.
        if str(closes.dt.tz) != "UTC" or closes.index.tz is not None:
            raise TypeError("expected tz-naive session index and UTC close times")
        return cls(closes)

    def with_cutoff(self, minutes_before_close: int) -> SessionCalendar:
        """The same sessions with each bucket ending `minutes_before_close` before the close
        (Phase 9 same-day-close variant: news after the cutoff rolls to the next session)."""
        if minutes_before_close < 0:
            raise ValueError("minutes_before_close must be >= 0")
        return SessionCalendar(self.closes_utc - pd.Timedelta(minutes=minutes_before_close))

    def sessions(self, start: date, end: date) -> pd.DatetimeIndex:
        idx = self.closes_utc.index
        return idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]

    def assign(self, published_utc: pd.Series) -> pd.Series:
        """Session date (naive datetime64) for each tz-aware UTC timestamp."""
        if published_utc.dt.tz is None:
            raise ValueError("published_utc must be timezone-aware (UTC)")
        closes = (
            self.closes_utc.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
        )
        stamps = published_utc.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
        # Without the session before the first loaded one, earlier news can't be placed safely.
        if (stamps < self.closes_utc.index[0].to_datetime64()).any():
            raise OutsideCalendarError("timestamp before the first loaded session")
        pos = np.searchsorted(closes, stamps, side="left")
        if (pos >= len(closes)).any():
            raise OutsideCalendarError("timestamp after the last loaded session close")
        sessions = self.closes_utc.index.to_numpy()[pos]
        return pd.Series(sessions, index=published_utc.index, name="session")
