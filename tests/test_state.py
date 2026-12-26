from datetime import date

import pandas as pd

from ashare_scanner.state import update_watchlist


def test_watchlist_update_is_idempotent_for_same_session(tmp_path):
    row = {
        "code": "000001",
        "name": "sample",
        "score_total": 80,
        "close": 10.0,
        "prior_high_20": 10.2,
        "recent_breakout_level": float("nan"),
        "ma20": 9.5,
    }
    signals = {
        "chip_base_ready": pd.DataFrame([row]),
        "chip_base_launch": pd.DataFrame(),
    }
    indicators = pd.DataFrame([row])
    session = date(2026, 7, 15)
    first, active, transitions = update_watchlist(tmp_path, signals, indicators, session, 10)
    second, _, second_transitions = update_watchlist(tmp_path, signals, indicators, session, 10)
    assert first.loc[0, "state"] == "SETUP"
    assert len(active) == 1
    assert len(transitions) == 1
    assert second.loc[0, "age_sessions"] == 0
    assert second_transitions.empty


def test_empty_watchlist_csv_keeps_headers(tmp_path):
    signals = {
        "chip_base_ready": pd.DataFrame(),
        "chip_base_launch": pd.DataFrame(),
    }
    update_watchlist(
        tmp_path,
        signals,
        pd.DataFrame(),
        date(2026, 7, 15),
        10,
    )
    saved = pd.read_csv(tmp_path / "state" / "watchlist.csv")
    assert {"code", "name", "state", "signals"}.issubset(saved.columns)
    assert saved.empty


def test_unknown_expiry_does_not_crash_or_expire_early(tmp_path):
    from ashare_scanner.calendar import get_calendar

    row = pd.DataFrame([dict(code="000001", name="A", close=10, score_total=77)])
    signals = {"chip_base_ready": row}
    first, last = get_calendar().sessions[-2:].date
    _, active, _ = update_watchlist(tmp_path, signals, row, first, 12)
    assert active.iloc[0].expires_date == ""
    _, active, _ = update_watchlist(tmp_path, {}, row, last, 12)
    assert active.iloc[0].age_sessions == 1
    assert active.iloc[0].state == "SETUP"


def test_year_end_watchlist_renews_and_expires_after_ttl_even_if_quote_missing(tmp_path):
    row = pd.DataFrame([dict(code="000001", name="A", close=10, score_total=77)])
    signals = {"chip_base_ready": row}
    _, active, _ = update_watchlist(tmp_path, signals, row, date(2026, 12, 25), 12)
    assert active.iloc[0].expires_date == "2027-01-13"
    _, active, _ = update_watchlist(tmp_path, signals, row, date(2026, 12, 28), 12)
    assert active.iloc[0].age_sessions == 1
    assert active.iloc[0].expires_date == "2027-01-14"
    _, active, _ = update_watchlist(tmp_path, {}, row, date(2027, 1, 14), 12)
    assert len(active) == 1
    _, active, changes = update_watchlist(tmp_path, {}, pd.DataFrame(), date(2027, 1, 15), 12)
    assert active.empty and changes.iloc[0].to_state == "EXPIRED"
