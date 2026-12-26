"""Eastmoney individual-stock brokerage reports, separate from company visits."""
from __future__ import annotations

import json
import logging
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .cache import atomic_write_csv, atomic_write_json
from .config import DataConfig
from .http import HttpClient

LOGGER = logging.getLogger(__name__)
URL = "https://reportapi.eastmoney.com/report/list"
REFERER = "https://data.eastmoney.com/report/stock.jshtml"
DAY = timedelta(days=1)
FIELDS = ["stockCode", "infoCode", "publishDate", "orgCode", "orgSName", "emRatingName"]


def _fetch_period(http: HttpClient, start: date, end: date, deadline: float,
                  code: str = "") -> list[dict]:
    records = []
    seen_pages = set()
    page = 1
    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError("research stage time limit")
        payload = http.get_json(URL, {
            "qType": 0, "code": code, "beginTime": start.isoformat(),
            "endTime": end.isoformat(), "pageSize": 100, "pageNo": page,
        }, REFERER)
        rows = payload["data"]
        if page == 1:
            hits, pages = int(payload["hits"]), int(payload["TotalPage"])
        if (int(payload["pageNo"]) != page or int(payload["hits"]) != hits
                or int(payload["TotalPage"]) != pages or not isinstance(rows, list)
                or len(rows) != int(payload["size"]) or (hits and not rows)
                or not 0 <= pages <= 1000 or (hits and pages == 0)):
            raise ValueError(f"Inconsistent report page {page} for {start}..{end}")
        if rows:
            fingerprint = tuple((r["stockCode"], r["infoCode"]) for r in rows)
            if fingerprint in seen_pages:
                raise ValueError(f"Repeated report page {page} for {start}..{end}")
            seen_pages.add(fingerprint)
        for row in rows:
            item = {key: str(row[key] or "").strip() for key in FIELDS}
            item["publishDate"] = item["publishDate"][:10]
            if (not item["infoCode"] or not item["stockCode"]
                    or not start <= date.fromisoformat(item["publishDate"]) <= end
                    or (code and item["stockCode"] != code)):
                raise ValueError(f"Invalid stock report in {start}..{end}")
            records.append(item)
        if page >= pages:
            break
        page += 1
    if len(records) != hits:
        raise ValueError(f"Incomplete reports for {start}..{end}: {len(records)}/{hits}")
    return records


def load_reports(http: HttpClient, cache: Path, expected: date, force: bool = False,
                 timeout: float = 600) -> pd.DataFrame:
    """One market feed for all symbols. Only cache completed, validated periods."""
    start = expected - 364 * DAY
    deadline = time.monotonic() + timeout
    records = []
    while start <= expected:
        next_month = (start.replace(day=28) + 4 * DAY).replace(day=1)
        end = min(next_month - DAY, expected)
        path = cache / "research" / f"{start}_{end}.json"
        rows = None
        if not force and path.exists() and end <= expected - 7 * DAY:
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved["count"] == len(saved["rows"]) and saved["count"] > 0:
                    rows = saved["rows"]
            except (ValueError, KeyError, TypeError, OSError):
                LOGGER.warning("Ignoring unreadable report cache %s", path)
        if rows is None:
            rows = _fetch_period(http, start, end, deadline)
            if not rows and (end - start).days >= 7:
                raise ValueError(f"Empty market report feed for {start}..{end}")
            if end == next_month - DAY:
                atomic_write_json({"count": len(rows), "rows": rows}, path)
        records.extend(rows)
        LOGGER.info("Eastmoney reports %s..%s: %s rows", start, end, len(rows))
        start = end + DAY
    return pd.DataFrame(records, columns=FIELDS)


COUNTS = [
    "reports_365d", "reports_90d", "reports_30d", "brokers_365d", "brokers_90d",
    "buy_reports_365d", "buy_brokers_365d", "overweight_reports_365d",
    "unrated_reports_365d",
]
RANK_COLUMNS = [
    "rank", "code", "name", "signals", *COUNTS, "weighted_brokers",
    "last_report_date", "buy_rank", "as_of",
]


def rank_reports(universe: pd.DataFrame, signals: dict[str, pd.DataFrame],
                 reports: pd.DataFrame, expected: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank the screened universe independently of the technical selection."""
    stocks = universe[["code", "name"]].copy()
    stocks["code"] = stocks["code"].astype(str).str.zfill(6)
    stocks = stocks.drop_duplicates("code")
    labels = {}
    for signal, frame in signals.items():
        for code in frame.get("code", []):
            labels.setdefault(str(code).zfill(6), []).append(signal)
    stocks["signals"] = stocks["code"].map(lambda c: ",".join(labels.get(c, [])))
    detail = reports[FIELDS].copy().rename(columns={"stockCode": "code"})
    detail["code"] = detail["code"].astype(str).str.zfill(6)
    detail["publishDate"] = pd.to_datetime(detail["publishDate"]).dt.normalize()
    age = (pd.Timestamp(expected) - detail["publishDate"]).dt.days
    detail = detail[age.between(0, 364) & detail["code"].isin(stocks["code"])]
    detail = detail.drop_duplicates(["code", "infoCode"]).copy()
    detail["url"] = "https://data.eastmoney.com/report/info/" + detail["infoCode"] + ".html"
    age = (pd.Timestamp(expected) - detail["publishDate"]).dt.days
    broker = detail["orgCode"].replace("", pd.NA).fillna(detail["orgSName"]).replace("", pd.NA)
    rating = detail["emRatingName"].fillna("").str.strip()
    buy = rating.eq("买入")
    rows = detail.assign(
        recent=age.lt(90), month=age.lt(30), broker=broker,
        recent_broker=broker.where(age.lt(90)), buy=buy, buy_broker=broker.where(buy),
        overweight=rating.eq("增持"), unrated=rating.isin(["", "-", "--", "暂无评级", "未评级"]),
        weight=2.0 ** (-age / 90),
    )
    stats = rows.groupby("code").agg(
        reports_365d=("infoCode", "size"), reports_90d=("recent", "sum"),
        reports_30d=("month", "sum"), brokers_365d=("broker", "nunique"),
        brokers_90d=("recent_broker", "nunique"), buy_reports_365d=("buy", "sum"),
        buy_brokers_365d=("buy_broker", "nunique"), overweight_reports_365d=("overweight", "sum"),
        unrated_reports_365d=("unrated", "sum"), last_report_date=("publishDate", "max"),
    )
    # At most one contribution per brokerage. Repeated notes only update its recency.
    stats["weighted_brokers"] = (
        rows.groupby(["code", "broker"])["weight"].max().groupby(level=0).sum().round(4)
    )
    ranked = stocks.join(stats, on="code")
    ranked[COUNTS] = ranked[COUNTS].fillna(0).astype(int)
    ranked["weighted_brokers"] = ranked["weighted_brokers"].fillna(0.0)
    ranked["as_of"] = expected.isoformat()
    ranked = ranked.sort_values(
        ["reports_365d", "brokers_365d", "reports_90d", "weighted_brokers", "code"],
        ascending=[False, False, False, False, True], ignore_index=True,
    )
    ranked["rank"] = range(1, len(ranked) + 1)
    ranked["buy_rank"] = ranked["buy_reports_365d"].where(
        ranked["buy_reports_365d"] > 0
    ).rank(method="min", ascending=False).astype("Int64")
    return ranked[RANK_COLUMNS], detail.sort_values(["code", "publishDate", "infoCode"])


def publish_research(
    universe: pd.DataFrame, signals: dict[str, pd.DataFrame], expected: date,
    config: DataConfig, cache: Path, run_dir: Path, valid: bool,
) -> dict:
    meta = {
        "source": URL, "start": (expected - 364 * DAY).isoformat(),
        "end": expected.isoformat(), "half_life_days": 90, "status": "disabled",
    }
    ranked = pd.DataFrame(columns=RANK_COLUMNS)
    detail = pd.DataFrame(columns=["code", *FIELDS[1:], "url"])
    if not valid:
        meta["status"] = "invalid_data_coverage"
    elif config.research_enabled:
        try:
            http = HttpClient(config.request_timeout, config.max_retries,
                              max(0.4, config.request_min_interval_seconds))
            reports = load_reports(http, cache, expected, config.force_refresh,
                                   config.research_timeout_seconds)
            ranked, detail = rank_reports(universe, signals, reports, expected)
            if detail.empty:
                raise ValueError("No stock report matched the universe")
            meta.update(status="ok", stocks=len(ranked), reports=len(detail),
                        with_reports=int((ranked["reports_365d"] > 0).sum()))
        except Exception as exc:
            ranked = ranked.iloc[0:0]
            detail = detail.iloc[0:0]
            meta.update(status="unavailable", error=f"{type(exc).__name__}: {exc}")
            LOGGER.warning("Report ranking unavailable: %s", meta["error"])
    # Clear stale publications even on a disabled or unsuccessful same-day rerun.
    atomic_write_csv(ranked, run_dir / "research_rank.csv")
    atomic_write_csv(ranked[ranked["signals"] != ""], run_dir / "research_candidates.csv")
    atomic_write_csv(detail, run_dir / "research_detail.csv")
    return meta
