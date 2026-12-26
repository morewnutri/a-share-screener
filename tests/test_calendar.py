from datetime import datetime
from zoneinfo import ZoneInfo

from ashare_scanner.calendar import expected_complete_session


TZ = ZoneInfo("Asia/Shanghai")


def test_before_close_uses_previous_session():
    now = datetime(2026, 7, 15, 8, 0, tzinfo=TZ)
    assert expected_complete_session(now).isoformat() == "2026-07-14"


def test_after_close_uses_current_session():
    now = datetime(2026, 7, 15, 15, 20, tzinfo=TZ)
    assert expected_complete_session(now).isoformat() == "2026-07-15"


def test_weekend_uses_previous_session():
    now = datetime(2026, 7, 18, 12, 0, tzinfo=TZ)
    assert expected_complete_session(now).isoformat() == "2026-07-17"



def test_cross_year_sessions_follow_2027_sse_closures():
    from datetime import date
    from ashare_scanner.calendar import session_offset, sessions_between

    assert expected_complete_session(datetime(2026, 12, 26)) == date(2026, 12, 25)
    assert session_offset(date(2026, 12, 25), 12) == date(2027, 1, 13)
    assert sessions_between(date(2026, 12, 25), date(2027, 1, 13)) == 12
    assert expected_complete_session(datetime(2027, 1, 4, 15, 9)) == date(2026, 12, 31)
    assert session_offset(date(2027, 2, 4), 1) == date(2027, 2, 15)
    assert session_offset(date(2027, 10, 8), -1) == date(2027, 9, 30)
