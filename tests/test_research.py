from datetime import date, timedelta
import time

import pandas as pd
import pytest

from ashare_scanner import research
from ashare_scanner.config import DataConfig


END = date(2026, 12, 25)
POOL = pd.DataFrame({"code": ["000001", "600001", "600002"], "name": ["A", "B", "C"]})


def item(key, age=0, org="a", rating="买入", code="000001"):
    return dict(stockCode=code, infoCode=key, publishDate=(END - timedelta(days=age)).isoformat(),
                orgCode=org, orgSName=org, emRatingName=rating)


def test_dedup_rolling_boundaries_rating_breadth_and_recency():
    rows = [
        item("A"), item("A"), item("B", 30), item("C", 90, "b", "增持"),
        item("D", 364, "b", ""), item("E", 365), item("F", -1),
        item("G", 29, "c", "中性", "600001"), item("H", 89, "d", "强烈推荐", "600001"),
    ]
    rank, detail = research.rank_reports(POOL, {}, pd.DataFrame(rows), END)
    assert len(detail) == 6
    assert rank.code.tolist() == POOL.code.tolist()
    assert rank.reports_365d.tolist() == [4, 2, 0]
    assert rank.reports_90d.tolist() == [2, 2, 0]
    assert rank.reports_30d.tolist() == [1, 1, 0]
    assert rank.buy_reports_365d.tolist() == [2, 0, 0]
    assert rank.buy_brokers_365d.tolist() == [1, 0, 0]
    assert rank.iloc[0].brokers_365d == 2
    assert rank.iloc[0].weighted_brokers == 1.5
    assert rank.iloc[0].overweight_reports_365d == rank.iloc[0].unrated_reports_365d == 1
    assert pd.isna(rank.iloc[1].buy_rank)


def test_paging_and_incomplete_responses():
    class Stub:
        def get_json(self, url, params, referer):
            page = params["pageNo"]
            assert params["qType"] == 0
            return dict(data=[item(str(page))], hits=2, TotalPage=2, size=1, pageNo=page)

    http = Stub()
    assert len(research._fetch_period(http, END, END, time.monotonic()+30)) == 2
    http.get_json = lambda *args: dict(data=[item("x")], hits=2, TotalPage=1, size=1, pageNo=1)
    with pytest.raises(ValueError, match="Incomplete"):
        research._fetch_period(http, END, END, time.monotonic()+30)


def test_publication_and_failed_or_invalid_rerun_clear_stale_ranks(tmp_path, monkeypatch):
    calls = []

    def load(*args):
        calls.append(1)
        if len(calls) > 1:
            raise TimeoutError("offline")
        return pd.DataFrame([item("A"), item("B", code="600001")])

    monkeypatch.setattr(research, "load_reports", load)
    args = (POOL, {"chip_base_ready": POOL.head(1)}, END, DataConfig(), tmp_path, tmp_path)
    assert research.publish_research(*args, True)["status"] == "ok"
    assert len(pd.read_csv(tmp_path / "research_candidates.csv")) == 1
    assert len(pd.read_csv(tmp_path / "research_rank.csv")) == 3
    assert research.publish_research(*args, True)["status"] == "unavailable"
    for name in ("rank", "candidates", "detail"):
        assert pd.read_csv(tmp_path / f"research_{name}.csv").empty
    assert research.publish_research(*args, False)["status"] == "invalid_data_coverage"
    assert len(calls) == 2
