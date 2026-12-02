"""Tests for the Beyond-the-Stopwatch WR vertical speed translation module."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nfl_bdb.figures import (
    plot_audit_and_phase_gradient,
    plot_mirage_vs_fifth_gear,
    plot_optout_bridge,
    plot_scouting_residuals_and_cv,
)
from nfl_bdb.judge import blind_repeatability_report, evaluate_nfl_translation, CONTROL_COLS
from nfl_bdb.speed_translation import (
    _attempt_kinematics,
    audit_combine_telemetry,
    compute_oof_stopwatch_residual,
    evaluate_optout_bridge,
    extract_combine_speed_dataset,
    extract_ingame_vertical_dataset,
)


def _sprint_frames(v_peak: float, accel: float = 3.6, n_frames: int = 58) -> pd.DataFrame:
    """Create a 10 Hz straight sprint with brief pre-stance sway covering >= 40 yards."""
    dt = 0.1
    times = pd.date_range("2025-03-01", periods=n_frames, freq="100ms")
    s_idle = np.array([0.05, 0.10, 0.15, 0.25, 0.40])
    t_run = np.arange(n_frames - 5) * dt
    s_run = np.minimum(v_peak, np.maximum(1.2, accel * t_run))
    s = np.concatenate([s_idle, s_run])
    x = np.cumsum(s * dt)
    return pd.DataFrame({"time": times, "x": x, "y": np.zeros(n_frames), "s": s})


def test_attempt_kinematics_extracts_40yd_phases():
    df = _sprint_frames(v_peak=11.4, accel=3.6)
    rec = _attempt_kinematics(df, compute_phases=True)
    assert rec is not None
    assert rec["max_sm"] == pytest.approx(11.4, abs=0.15)
    assert rec["s_30_40_max"] > rec["s_0_10_max"]
    assert rec["s_20_40"] > rec["s_10_30"]
    assert rec["s_35yd"] == pytest.approx(11.4, abs=0.15)


def test_synthetic_end_to_end_audit_and_optout_bridge(tmp_path):
    rng = np.random.default_rng(501)
    n_wr = 24
    ids = [str(1000 + i) for i in range(n_wr)]
    years = [2023] * 8 + [2024] * 8 + [2025] * 8

    true_top = rng.normal(11.1, 0.35, n_wr)
    start_skill = rng.normal(0.0, 0.12, n_wr)
    forty = 4.46 - 0.18 * (true_top - 11.1) - 0.15 * start_skill
    ten_split = 1.53 - 0.08 * start_skill - 0.03 * (true_top - 11.1)

    players = pd.DataFrame({
        "nfl_id": ids,
        "display_name": [f"WR_{i}" for i in range(n_wr)],
        "nfl_position": ["WR"] * n_wr,
        "draft_year": years,
        "draft_overall_pick": np.arange(1, n_wr + 1) * 8.0,
    })
    players.to_csv(tmp_path / "players.csv", index=False)

    # Mark last 3 WRs as 40-yd opt-outs missing official forty & tracking
    forty_obs = forty.copy()
    ten_obs = ten_split.copy()
    forty_obs[-3:] = np.nan
    ten_obs[-3:] = np.nan
    pd.DataFrame({
        "nfl_id": ids,
        "draft_year": years,
        "combine_height": rng.normal(73, 2, n_wr),
        "combine_weight": rng.normal(200, 10, n_wr),
        "forty": forty_obs,
        "ten_yd_split": ten_obs,
        "vertical": rng.normal(36, 3, n_wr),
        "broad_jump": rng.normal(124, 5, n_wr),
    }).to_csv(tmp_path / "combine_results.csv", index=False)

    ct_rows = []
    for i, pid in enumerate(ids):
        yr = years[i]
        # 40-yard dash for non-opt-outs (attempt 1 & 2, plus quantized 2023 x-coords)
        if i < n_wr - 3:
            for att in (1, 2):
                f = _sprint_frames(v_peak=true_top[i] + rng.normal(0, 0.03))
                if yr == 2023:
                    f["x"] = np.round(f["x"] * 30.0) / 30.0
                f["nfl_id"] = pid
                f["event_id"] = f"f40_{i}_{att}"
                f["draft_year"] = yr
                f["entity_type"] = "PLAYER"
                f["drill_type"] = "FORTY_YARD_DASH"
                f["drill_name"] = "FORTY_YARD_DASH"
                ct_rows.append(f)

        # GO_ROUTE_RIGHT for ALL WRs (including opt-outs!)
        g = _sprint_frames(v_peak=0.92 * true_top[i] + rng.normal(0, 0.04), n_frames=40)
        if yr == 2023:
            g["x"] = np.round(g["x"] * 30.0) / 30.0
        g["nfl_id"] = pid
        g["event_id"] = f"go_{i}"
        g["draft_year"] = yr
        g["entity_type"] = "PLAYER"
        g["drill_type"] = "SKILL_DRILLS_WR"
        g["drill_name"] = "GO_ROUTE_RIGHT"
        ct_rows.append(g)

        # SLANT_ROUTE_LEFT drift (4.5s in 2023 vs 2.7s in 2025)
        sl_frames = 45 if yr == 2023 else 27
        sl = _sprint_frames(v_peak=8.5, n_frames=sl_frames)
        if yr == 2023:
            sl["x"] = np.round(sl["x"] * 30.0) / 30.0
        sl["nfl_id"] = pid
        sl["event_id"] = f"sl_{i}"
        sl["draft_year"] = yr
        sl["entity_type"] = "PLAYER"
        sl["drill_type"] = "SKILL_DRILLS_WR"
        sl["drill_name"] = "SLANT_ROUTE_LEFT"
        ct_rows.append(sl)

    # 2025-only BALL rows
    ball = _sprint_frames(v_peak=12.0, n_frames=15)
    ball["nfl_id"] = np.nan
    ball["event_id"] = "go_0"
    ball["draft_year"] = 2025
    ball["entity_type"] = "BALL"
    ball["drill_type"] = "SKILL_DRILLS_WR"
    ball["drill_name"] = "GO_ROUTE_RIGHT"
    ct_rows.append(ball)

    pd.concat(ct_rows, ignore_index=True).to_csv(tmp_path / "combine_tracking.csv", index=False)

    # Games & plays across 2023-2025 (25 GO + 20 SLANT routes per WR)
    pd.DataFrame([
        {"game_id": "g2023", "season": 2023, "season_type": "REG"},
        {"game_id": "g2024", "season": 2024, "season_type": "REG"},
        {"game_id": "g2025", "season": 2025, "season_type": "REG"},
    ]).to_csv(tmp_path / "games.csv", index=False)

    pp_rows = []
    gt_by_yr = {2023: [], 2024: [], 2025: []}
    play_counter = 1
    for i, pid in enumerate(ids):
        yr = years[i]
        gid = f"g{yr}"
        for k in range(25):
            pp_rows.append({
                "game_id": gid, "play_id": str(play_counter), "nfl_id": pid,
                "route_ran": "GO", "pass_length": 22.0, "target": "TRUE", "pass_result": "C",
                "rec_yards": 25.0, "yards_after_catch": 3.0, "expected_points_added": 0.4,
                "separation_at_pass_forward": 2.5, "play_nullified_by_penalty": "N",
            })
            # In-game peak speed scales cleanly with true_top!
            gt_by_yr[yr].append(pd.DataFrame({
                "game_id": [gid] * 26,
                "play_id": [str(play_counter)] * 26,
                "nfl_id": [pid] * 26,
                "s": np.linspace(2.0, 0.82 * true_top[i] + (0.02 if k > 20 else 0.0), 26),
            }))
            play_counter += 1
        for k in range(20):
            pp_rows.append({
                "game_id": gid, "play_id": str(play_counter), "nfl_id": pid,
                "route_ran": "SLANT", "pass_length": 6.0, "target": "FALSE", "pass_result": "",
                "rec_yards": np.nan, "yards_after_catch": np.nan, "expected_points_added": 0.0,
                "separation_at_pass_forward": np.nan, "play_nullified_by_penalty": "N",
            })
            gt_by_yr[yr].append(pd.DataFrame({
                "game_id": [gid] * 18,
                "play_id": [str(play_counter)] * 18,
                "nfl_id": [pid] * 18,
                "s": np.linspace(1.5, 7.8 + rng.normal(0, 0.1), 18),
            }))
            play_counter += 1

    pd.DataFrame(pp_rows).to_csv(tmp_path / "player_play.csv", index=False)
    for yr, dfs in gt_by_yr.items():
        pd.concat(dfs, ignore_index=True).to_csv(tmp_path / f"game_tracking_{yr}.csv", index=False)

    audit = audit_combine_telemetry(tmp_path)
    ball_map = dict(zip(audit["ball_by_year"]["draft_year"], audit["ball_by_year"]["ball_rows"]))
    assert ball_map[2023] == 0 and ball_map[2025] == 15
    q_map = dict(zip(audit["quantization_by_year"]["draft_year"], audit["quantization_by_year"]["dx_q01_yd"]))
    assert q_map[2023] > q_map[2025]
    d_map = dict(zip(audit["quantization_by_year"]["draft_year"], audit["quantization_by_year"]["median_raw_vs_s_diff"]))
    assert d_map[2023] > d_map[2025]

    comb = extract_combine_speed_dataset(tmp_path)
    assert len(comb["forty_pairs_all"]) == n_wr - 3
    ig = extract_ingame_vertical_dataset(tmp_path, comb["players"].index)
    joined = comb["players"].join(ig["player_summary"])
    assert len(joined) == n_wr
    assert joined["f40_max_sm"].isna().sum() == 3

    bridge = evaluate_optout_bridge(joined, n_splits=4, n_repeats=2)
    assert bridge["n_players"] == n_wr
    assert bridge["n_missing_f40"] == 3
    assert bridge["gain_over_ctrl"] > 0.02
    assert bridge["optout_gain_over_ctrl"] > 0.02

    resid = compute_oof_stopwatch_residual(joined)
    assert resid.notna().sum() == n_wr - 3

    rep40 = blind_repeatability_report(comb["forty_pairs_all"], ["max_sm", "s_20_40", "s_0_10_mean"])
    repgo = pd.DataFrame([{"metric": "max_sm", "spearman_r": 0.82}])
    j_res = evaluate_nfl_translation(joined.dropna(subset=["f40_max_sm_yrz", "go_max_sm_yrz"]), "vert_s_p90", ["f40_max_sm_yrz", "go_max_sm_yrz"], CONTROL_COLS, n_repeats=2, n_folds=3, n_permutations=19)
    phase_items = [
        {"label": "FORTY 0.3s Peak", "partial_r": 0.45, "perm_p": 0.01},
        {"label": "WR Horz Ctrl", "partial_r": 0.02, "perm_p": 0.45},
    ]
    fig_dir = tmp_path / "figs"
    plot_audit_and_phase_gradient(rep40, repgo, phase_items, fig_dir / "f1.png", show=False)
    plot_mirage_vs_fifth_gear(joined, fig_dir / "f2.png", show=False)
    plot_scouting_residuals_and_cv(joined, j_res, fig_dir / "f3.png", show=False)
    plot_optout_bridge(joined, bridge, fig_dir / "f4.png", show=False)
    for name in ("f1.png", "f2.png", "f3.png", "f4.png"):
        assert (fig_dir / name).stat().st_size > 5_000
