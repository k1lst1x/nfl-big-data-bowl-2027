"""Tests for the two-tier Scientific Judge."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nfl_bdb.judge import (
    blind_repeatability_report,
    blind_stability_and_redundancy,
    evaluate_nfl_translation,
)


def test_blind_repeatability_and_stability():
    rng = np.random.default_rng(7)
    n = 60
    x1 = rng.normal(5.0, 1.0, n)
    x2 = x1 + rng.normal(0.0, 0.1, n)
    noise1 = rng.normal(0.0, 1.0, n)
    noise2 = rng.normal(0.0, 1.0, n)
    pairs = pd.DataFrame({"sig_1": x1, "sig_2": x2, "noise_1": noise1, "noise_2": noise2})
    rep = blind_repeatability_report(pairs, ["sig", "noise"]).set_index("metric")
    assert rep.loc["sig", "spearman_r"] > 0.9
    assert abs(rep.loc["noise", "spearman_r"]) < 0.35

    players = pd.DataFrame({
        "draft_year": np.repeat([2023, 2024, 2025], 20),
        "combine_height": rng.normal(73, 2, n),
        "combine_weight": rng.normal(200, 10, n),
        "forty": rng.normal(4.45, 0.08, n),
        "ten_yd_split": rng.normal(1.55, 0.04, n),
        "vertical": rng.normal(36, 3, n),
        "broad_jump": rng.normal(124, 5, n),
        "draft_overall_pick": rng.integers(1, 250, n),
        "clean_feat": x1,
    })
    stab = blind_stability_and_redundancy(players, ["clean_feat"]).iloc[0]
    assert stab["n_players"] == 60
    assert stab["r2_from_trad"] < 0.2


def test_judge_detects_true_signal_and_rejects_pure_noise():
    rng = np.random.default_rng(42)
    n = 90
    df = pd.DataFrame({
        "draft_year": np.repeat([2023, 2024, 2025], 30),
        "combine_height": rng.normal(73, 2, n),
        "combine_weight": rng.normal(200, 10, n),
        "forty": rng.normal(4.45, 0.08, n),
        "ten_yd_split": rng.normal(1.55, 0.04, n),
        "vertical": rng.normal(36, 3, n),
        "broad_jump": rng.normal(124, 5, n),
        "draft_overall_pick": rng.integers(1, 250, n),
        "true_signal": rng.normal(0, 1, n),
        "pure_noise": rng.normal(0, 1, n),
    })
    df["outcome"] = 0.2 * (df["forty"] - 4.45) / 0.08 + 0.8 * df["true_signal"] + rng.normal(0, 0.2, n)

    sig_res = evaluate_nfl_translation(df, "outcome", ["true_signal"], n_repeats=2, n_folds=5, n_permutations=99, seed=501)
    noise_res = evaluate_nfl_translation(df, "outcome", ["pure_noise"], n_repeats=2, n_folds=5, n_permutations=99, seed=501)

    assert sig_res["gain_over_ctrl"] > 0.3
    assert sig_res["within_year_perm_p"] <= 0.05
    assert noise_res["gain_over_ctrl"] < 0.05
    assert noise_res["within_year_perm_p"] > 0.05

    no_ctrl = evaluate_nfl_translation(df, "outcome", ["true_signal"], control_cols=[], n_repeats=2, n_folds=5, n_permutations=19, seed=501)
    assert no_ctrl["n_players"] == n
    assert np.isnan(no_ctrl["within_year_perm_p"])
    assert no_ctrl["ctrl_mae"] == pytest.approx(no_ctrl["mean_mae"])
