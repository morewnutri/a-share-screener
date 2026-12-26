import pandas as pd

from ashare_scanner.config import DataConfig, StrategyConfig
from ashare_scanner.strategies import apply_strategies, screening_diagnostics


def _row(code: str, launch: bool) -> dict:
    return {
        "code": code,
        "name": code,
        "date": pd.Timestamp("2026-08-07"),
        "bars": 220,
        "open": 17.2 if launch else 15.0,
        "close": 18.0 if launch else 15.2,
        "amount_ma20_prev": 100_000_000.0,
        "one_price_limit": 0,
        "position_250": 0.25 if launch else 0.10,
        "base_high_20_pre3": 15.6,
        "base_drawdown_from_120_high_pct": -42.0,
        "pre_base_decline_60_pct": -28.0,
        "base_position_120_pre3": 0.08,
        "base_width_20_pre3_pct": 12.0,
        "base_return_20_pre3_pct": -2.0,
        "base_turnover_sum_20_pre3_pct": 55.0,
        "chip_model_coverage_pct": 97.0,
        "chip_peak_price": 15.1,
        "chip_peak_distance_pct": 19.2 if launch else 0.7,
        "chip_peak_band_share_pct": 48.0,
        "chip_70_width_pct": 18.0,
        "chip_low_zone_share_pct": 72.0,
        "chip_overhead_ratio_pct": 18.0 if launch else 48.0,
        "chip_peak_position": 0.10,
        "chip_peak_dominance": 2.5,
        "chip_significant_peak_count": 1,
        "early_launch_price_action": int(launch),
        "return_10d_pct": 22.0 if launch else 2.0,
        "return_5d_pct": 18.0 if launch else 1.0,
        "vol_ratio_20": 1.6 if launch else 0.9,
        "macd_rising": int(launch),
        "distribution_day_count_5": 0,
        "breakout_failed_fast": 0,
        "breakout_stall_distribution": 0,
        "benchmark_risk_ok": 1,
    }


def test_two_chip_base_phases_select_intended_rows():
    frame = pd.DataFrame([_row("000001", False), _row("000002", True)])
    _, signals = apply_strategies(frame, DataConfig(), StrategyConfig())
    assert signals["chip_base_ready"]["code"].tolist() == ["000001"]
    assert signals["chip_base_launch"]["code"].tolist() == ["000002"]


def test_long_term_ma_alignment_is_not_required_for_early_launch():
    frame = pd.DataFrame([_row("000001", True)])
    _, signals = apply_strategies(frame, DataConfig(), StrategyConfig())
    assert signals["chip_base_launch"]["code"].tolist() == ["000001"]


def test_flat_stock_without_prior_decline_is_rejected():
    row = _row("000001", False)
    row["base_drawdown_from_120_high_pct"] = -5.0
    row["pre_base_decline_60_pct"] = 1.0
    row["base_position_120_pre3"] = 0.95
    row["position_250"] = 0.95
    _, signals = apply_strategies(pd.DataFrame([row]), DataConfig(), StrategyConfig())
    assert signals["chip_base_ready"].empty


def test_diffuse_or_high_chip_profile_is_rejected():
    row = _row("000001", True)
    row["chip_70_width_pct"] = 58.0
    row["chip_peak_position"] = 0.96
    row["chip_peak_band_share_pct"] = 7.0
    _, signals = apply_strategies(pd.DataFrame([row]), DataConfig(), StrategyConfig())
    assert signals["chip_base_launch"].empty


def test_late_extended_launch_is_rejected():
    row = _row("000001", True)
    row["chip_peak_distance_pct"] = 70.0
    row["return_10d_pct"] = 60.0
    _, signals = apply_strategies(pd.DataFrame([row]), DataConfig(), StrategyConfig())
    assert signals["chip_base_launch"].empty


def test_recent_platform_rebound_has_its_own_signal():
    row = _row("000001", True)
    row.update(
        {
            "position_250": 0.80,
            "base_width_20_pre3_pct": 44.0,
            "chip_70_width_pct": 32.0,
            "chip_peak_position": 0.64,
            "chip_peak_band_share_pct": 18.0,
            "chip_low_zone_share_pct": 36.0,
            "chip_peak_distance_pct": 42.0,
            "rebound_base_high": 15.8,
            "rebound_base_width_pct": 18.0,
            "rebound_base_return_pct": 2.0,
            "rebound_base_turnover_sum_pct": 45.0,
            "rebound_base_drawdown_120_pct": -25.0,
            "rebound_base_position_120": 0.42,
            "rebound_pre_base_decline_60_pct": -16.0,
            "distance_from_rebound_base_high_pct": 14.0,
            "rebound_price_action": 1,
            "adaptive_base_high": 15.8,
            "adaptive_base_width_pct": 18.0,
            "adaptive_base_return_pct": 2.0,
            "adaptive_base_turnover_sum_pct": 45.0,
            "adaptive_base_drawdown_120_pct": -25.0,
            "adaptive_base_position_120": 0.42,
            "adaptive_pre_base_decline_60_pct": -16.0,
            "adaptive_base_window": 30,
            "adaptive_base_offset": 10,
            "distance_from_adaptive_base_high_pct": 14.0,
            "adaptive_ready_price_action": 0,
            "adaptive_launch_price_action": 0,
            "adaptive_rebound_price_action": 1,
            "adaptive_trend_votes": 4,
            "return_20d_pct": 24.0,
            "ma5": 17.8,
            "ma10": 17.0,
            "ma20": 16.2,
            "rs20_percentile": 0.70,
        }
    )
    _, signals = apply_strategies(pd.DataFrame([row]), DataConfig(), StrategyConfig())
    assert signals["chip_base_ready"].empty
    assert signals["chip_base_launch"].empty
    assert signals["chip_base_rebound"]["code"].tolist() == ["000001"]


def test_visible_peak_with_moderate_width_is_not_overfiltered():
    row = _row("000001", True)
    row["chip_70_width_pct"] = 39.0
    row["chip_peak_position"] = 0.76
    row["chip_peak_band_share_pct"] = 13.0
    row["chip_low_zone_share_pct"] = 28.0
    _, default = apply_strategies(pd.DataFrame([row]), DataConfig(), StrategyConfig())
    assert default["chip_base_launch"].empty
    _, signals = apply_strategies(
        pd.DataFrame([row]), DataConfig(), StrategyConfig(chip_min_low_zone_share_pct=28)
    )
    assert signals["chip_base_launch"]["code"].tolist() == ["000001"]


def test_twenty_day_moderate_width_platform_is_accepted():
    row = _row("000001", True)
    row.update(
        {
            "adaptive_base_window": 20,
            "adaptive_base_offset": 3,
            "adaptive_base_width_pct": 24.0,
            "adaptive_base_return_pct": 4.0,
        }
    )
    _, signals = apply_strategies(pd.DataFrame([row]), DataConfig(), StrategyConfig())
    assert signals["chip_base_launch"]["code"].tolist() == ["000001"]


def test_strong_visible_peak_can_offset_moderately_wide_cost_band():
    row = _row("000001", True)
    row["chip_70_width_pct"] = 55.0
    row["chip_peak_band_share_pct"] = 32.0
    row["chip_peak_position"] = 0.40
    _, signals = apply_strategies(pd.DataFrame([row]), DataConfig(), StrategyConfig())
    assert signals["chip_base_launch"]["code"].tolist() == ["000001"]


def test_five_day_turn_up_cannot_bypass_old_platform_or_negative_twenty_day_return():
    row = _row("000001", True)
    row.update(
        {
            "position_250": 0.80,
            "adaptive_base_high": 16.0,
            "adaptive_base_window": 20,
            "adaptive_base_offset": 20,
            "adaptive_base_width_pct": 24.0,
            "adaptive_base_return_pct": -4.0,
            "adaptive_base_drawdown_120_pct": -20.0,
            "adaptive_base_position_120": 0.50,
            "adaptive_pre_base_decline_60_pct": -12.0,
            "adaptive_launch_price_action": 0,
            "adaptive_rebound_price_action": 0,
            "adaptive_trend_votes": 3,
            "return_5d_pct": 6.0,
            "return_20d_pct": -8.0,
            "chip_peak_distance_pct": 20.0,
        }
    )
    _, signals = apply_strategies(pd.DataFrame([row]), DataConfig(), StrategyConfig())
    assert signals["chip_base_ready"].empty
    assert signals["chip_base_rebound"].empty
    row["adaptive_rebound_price_action"] = 1
    _, signals = apply_strategies(pd.DataFrame([row]), DataConfig(), StrategyConfig())
    assert signals["chip_base_rebound"].empty
    row["return_20d_pct"] = 8.0
    _, signals = apply_strategies(pd.DataFrame([row]), DataConfig(), StrategyConfig())
    assert signals["chip_base_rebound"]["code"].tolist() == ["000001"]


def test_scores_are_capped_and_funnel_matches_outputs():
    frame = pd.DataFrame([_row("000001", False), _row("000002", True)])
    data_config = DataConfig()
    strategy_config = StrategyConfig()
    scored, signals = apply_strategies(frame, data_config, strategy_config)
    assert scored["score_total"].between(0, 100).all()
    funnel, _ = screening_diagnostics(scored, data_config, strategy_config)
    final_counts = funnel.groupby("signal").tail(1).set_index("signal")["remaining_count"]
    for signal, selected in signals.items():
        assert final_counts[signal] == len(selected)


def test_threshold_edges_do_not_double_count_context():
    row = dict(_row("000001", False), pre_base_decline_60_pct=-12,
               base_drawdown_from_120_high_pct=-20, base_position_120_pre3=0.89)
    scored, _ = apply_strategies(pd.DataFrame([row]), DataConfig(), StrategyConfig())
    assert scored.iloc[0].chip_score_context == 10


def test_price_and_risk_filters_are_not_just_score_bonuses():
    cases = [
        dict(distribution_day_count_5=3), dict(distribution_day_count_5=4),
        dict(breakout_stall_distribution=1), dict(breakout_failed_fast=1),
        dict(adaptive_ready_price_action=0), dict(adaptive_base_offset=8),
    ]
    frame = pd.DataFrame([
        {**_row(str(i), False), "adaptive_ready_price_action": 1,
         "adaptive_base_offset": 3, **case} for i, case in enumerate(cases)
    ])
    _, signals = apply_strategies(frame, DataConfig(), StrategyConfig())
    assert signals["chip_base_ready"].code.tolist() == ["0"]


def test_ready_stock_uses_its_own_score_and_eight_day_boundary_is_exclusive():
    a = dict(_row("000001", False), adaptive_trend_votes=5, vol_ratio_20=2,
             adaptive_base_offset=3, return_20d_pct=2, adaptive_rebound_price_action=0)
    b = dict(_row("000002", True), adaptive_trend_votes=4, adaptive_base_offset=8,
             adaptive_rebound_price_action=1, return_20d_pct=6)
    scored, signals = apply_strategies(pd.DataFrame([a, b]), DataConfig(), StrategyConfig())
    assert scored.iloc[0].score_total == scored.iloc[0].chip_base_ready_score
    assert signals["chip_base_launch"].empty
    assert signals["chip_base_rebound"].code.tolist() == ["000002"]
