"""Engineering tests for modeling, feature extraction, and audit modules."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nfl_bdb.analysis import evaluate, features, outcomes, rookie_recovery
from nfl_bdb.speed_out_audit import agreement, measure


def _make_turn_trace(angle_deg=90.0, n_pre=10, n_post=10, speed_pre=6.0, speed_post=5.0, dt=0.1):
    """Build a synthetic 10 Hz trajectory with a clean turn in the middle."""
    times = pd.date_range("2025-03-01", periods=n_pre + n_post + 1, freq="100ms")
    theta = np.radians(angle_deg)
    xs, ys = [0.0], [0.0]
    for _ in range(n_pre):
        xs.append(xs[-1] + speed_pre * dt)
        ys.append(ys[-1])
    vx, vy = speed_post * np.cos(theta), speed_post * np.sin(theta)
    for _ in range(n_post):
        xs.append(xs[-1] + vx * dt)
        ys.append(ys[-1] + vy * dt)
    return pd.DataFrame({"time": times, "x": xs, "y": ys})


def test_outcomes_filters_laterals_penalties_and_untargeted(tmp_path):
    cohort = pd.DataFrame({"draft_year": [2023]}, index=pd.Index([10], name="nfl_id"))
    pd.DataFrame([
        {"game_id": 1, "season": 2023, "season_type": "REG"},
        {"game_id": 2, "season": 2023, "season_type": "POST"},
    ]).to_csv(tmp_path / "games.csv", index=False)
    pd.DataFrame([
        {"game_id": 1, "play_id": 1, "nfl_id": 10, "target": True, "pass_result": "C",
         "rec_yards": 12, "yards_after_catch": 4, "expected_yards_after_catch": 3.0,
         "play_nullified_by_penalty": "N", "play_description": "Pass complete", "route_ran": "OUT"},
        {"game_id": 1, "play_id": 2, "nfl_id": 10, "target": True, "pass_result": "C",
         "rec_yards": 10, "yards_after_catch": 2, "expected_yards_after_catch": 2.0,
         "play_nullified_by_penalty": "N", "play_description": "Pass complete then lateral to 11", "route_ran": "OUT"},
        {"game_id": 1, "play_id": 3, "nfl_id": 10, "target": False, "pass_result": "C",
         "rec_yards": 8, "yards_after_catch": 8, "expected_yards_after_catch": 2.0,
         "play_nullified_by_penalty": "N", "play_description": "Backward pass", "route_ran": "OUT"},
        {"game_id": 1, "play_id": 4, "nfl_id": 10, "target": True, "pass_result": "C",
         "rec_yards": 10, "yards_after_catch": 5, "expected_yards_after_catch": 2.0,
         "play_nullified_by_penalty": "Y", "play_description": "Penalty", "route_ran": "OUT"},
        {"game_id": 2, "play_id": 5, "nfl_id": 10, "target": True, "pass_result": "C",
         "rec_yards": 15, "yards_after_catch": 7, "expected_yards_after_catch": 3.0,
         "play_nullified_by_penalty": "N", "play_description": "Postseason catch", "route_ran": "OUT"},
    ]).to_csv(tmp_path / "player_play.csv", index=False)

    selected, counts = outcomes(tmp_path, cohort)
    assert len(selected) == 1
    assert selected["play_id"].tolist() == [1]
    assert bool(selected["rookie"].iloc[0]) is True
    assert counts["WR player plays"] == 5
    assert counts["2023–2025 regular season"] == 4
    assert counts["explicitly not nullified"] == 3
    assert counts["targeted"] == 2
    assert counts["no explicit lateral"] == 1


def test_features_extracts_sprint_and_turn_metrics(tmp_path):
    cohort = pd.DataFrame({"draft_year": [2025]}, index=pd.Index([10], name="nfl_id"))
    sprint_times = pd.date_range("2025-03-01", periods=20, freq="100ms")
    xs = np.cumsum(np.linspace(0.05, 0.95, 20))
    sprint = pd.DataFrame({
        "nfl_id": 10, "event_id": "sprint1", "draft_year": 2025, "entity_type": "PLAYER",
        "time": sprint_times, "drill_type": "FORTY_YARD_DASH", "drill_name": "FORTY_YARD_DASH",
        "attempt": 1, "x": xs, "y": np.zeros(20), "s": np.linspace(0.5, 9.5, 20),
    })
    turn1 = _make_turn_trace(angle_deg=90.0)
    turn1["nfl_id"] = 10
    turn1["event_id"] = "cut1"
    turn1["draft_year"] = 2025
    turn1["entity_type"] = "PLAYER"
    turn1["drill_type"] = "SKILL_DRILLS_WR"
    turn1["drill_name"] = "SPEED_OUT_LEFT"
    turn1["attempt"] = 1
    turn1["s"] = 5.0

    turn2 = _make_turn_trace(angle_deg=90.0)
    turn2["nfl_id"] = 10
    turn2["event_id"] = "cut2"
    turn2["draft_year"] = 2025
    turn2["entity_type"] = "PLAYER"
    turn2["drill_type"] = "SKILL_DRILLS_WR"
    turn2["drill_name"] = "SPEED_OUT_LEFT"
    turn2["attempt"] = 2
    turn2["s"] = 5.0

    pd.concat([sprint, turn1, turn2], ignore_index=True).to_csv(tmp_path / "combine_tracking.csv", index=False)
    agg, counts = features(tmp_path, cohort, angle_threshold=35, audit=True)
    assert counts["attempts"] == 3
    assert counts["accepted"] == 3
    assert counts["with_cut"] == 2
    assert agg.loc[10, "cut_angle"] == pytest.approx(90.0, abs=0.5)
    assert agg.loc[10, "sprint_peak"] > 5.0
    assert counts["repeatability"]["pairs"] == 1


def test_speed_out_audit_measure_detects_persistent_turn():
    trace = _make_turn_trace(angle_deg=90.0, n_pre=12, n_post=12)
    strongest, persistent, speed = measure(trace)
    assert strongest is not None
    assert persistent is not None
    assert len(speed) == len(trace) - 3
    res = agreement([(0.5, 0.5), (0.7, 0.6), (0.9, 0.8)])
    assert res["pairs"] == 3
    assert res["median_gap"] == pytest.approx(0.1)


def test_evaluate_and_rookie_recovery_run_without_leakage():
    rng = np.random.default_rng(501)
    n = 30
    table = pd.DataFrame({
        "yac": rng.normal(4.5, 1.0, n),
        "combine_height": rng.normal(73, 2, n),
        "combine_weight": rng.normal(200, 12, n),
        "forty": rng.normal(4.45, 0.08, n),
        "vertical": rng.normal(36, 3, n),
        "broad_jump": rng.normal(124, 5, n),
        "sprint_peak": rng.normal(9.5, 0.4, n),
        "sprint_acceleration": rng.normal(3.0, 0.5, n),
        "cut_angle": rng.normal(60, 15, n),
        "braking": rng.normal(1.2, 0.4, n),
        "recovery": rng.normal(0.6, 0.3, n),
    }, index=pd.Index(range(n), name="nfl_id"))
    err = evaluate(table)
    assert err.shape == (n, 4)
    assert np.isfinite(err.to_numpy()).all()

    cohort = pd.DataFrame({"draft_year": [2023] * 10 + [2024] * 10 + [2025] * 10}, index=table.index)
    plays = pd.DataFrame({
        "nfl_id": np.repeat(np.arange(n), 25),
        "rookie": True,
        "yards_after_catch": rng.normal(4.5, 2.0, n * 25),
        "expected_yards_after_catch": rng.normal(4.0, 1.0, n * 25),
    })
    res = rookie_recovery(plays, cohort, table.drop(columns=["yac"]))
    assert res["eligible_players_by_class"] == {2023: 10, 2024: 10, 2025: 10}
    assert len(res["by_class"]) == 6
