from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from exchange_calendars.errors import RequestedSessionOutOfBounds
from exchange_calendars.exchange_calendar_xshg import XSHGExchangeCalendar
import pandas as pd


SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


# https://www.sse.com.cn/disclosure/dealinstruc/closed/c/c_20261224_10842072.shtml
# Weekends (including adjusted working weekends) are already excluded by XSHG.
class ShanghaiCalendar(XSHGExchangeCalendar):
    @classmethod
    def precomputed_holidays(cls):
        holidays = pd.DatetimeIndex(super().precomputed_holidays())
        if holidays.max().year >= 2027:
            return holidays
        return holidays.union(pd.to_datetime([
            "2027-01-01",
            "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10",
            "2027-02-11", "2027-02-12", "2027-04-05",
            "2027-05-03", "2027-05-04", "2027-05-05",
            "2027-06-09", "2027-09-15",
            "2027-10-01", "2027-10-04", "2027-10-05", "2027-10-06", "2027-10-07",
        ]))


@lru_cache(maxsize=1)
def get_calendar():
    return ShanghaiCalendar(end=ShanghaiCalendar.bound_max())


def _session_date(value: pd.Timestamp) -> date:
    return value.tz_localize(None).date() if value.tzinfo else value.date()


def expected_complete_session(
    now: datetime | None = None,
    close_buffer_minutes: int = 10,
) -> date:
    """Return the latest session whose daily bar should be complete now."""
    now = now or datetime.now(SHANGHAI_TZ)
    if now.tzinfo is None:
        now = now.replace(tzinfo=SHANGHAI_TZ)
    else:
        now = now.astimezone(SHANGHAI_TZ)

    calendar = get_calendar()
    today = pd.Timestamp(now.date())
    if today > calendar.last_session:
        raise ValueError(
            f"XSHG calendar ends at {calendar.last_session.date()}. "
            "Update exchange-calendars or the published SSE holiday schedule."
        )
    cutoff = datetime.combine(
        now.date(),
        time(15, 0),
        tzinfo=SHANGHAI_TZ,
    ) + timedelta(minutes=close_buffer_minutes)

    if calendar.is_session(today) and now >= cutoff:
        return now.date()

    if calendar.is_session(today):
        return _session_date(calendar.previous_session(today))

    return _session_date(calendar.date_to_session(today, direction="previous"))


def session_offset(session: date, count: int) -> date:
    calendar = get_calendar()
    current = calendar.date_to_session(pd.Timestamp(session), direction="none")
    step = calendar.next_session if count >= 0 else calendar.previous_session
    for _ in range(abs(count)):
        current = step(current)
    return _session_date(current)


@lru_cache(maxsize=512)
def watchlist_expiry(session: date, ttl: int) -> str:
    """Leave future dates pending if the exchange schedule is not yet known."""
    try:
        return session_offset(session, ttl).isoformat()
    except RequestedSessionOutOfBounds:
        if ttl < 0:
            raise
        return ""


@lru_cache(maxsize=2048)
def sessions_between(start: date, end: date) -> int:
    if end <= start:
        return 0
    sessions = get_calendar().sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    return max(0, len(sessions) - 1)

