"""Generate the self-contained Kaggle submission notebook from modular src/nfl_bdb code."""

from __future__ import annotations

import json
from pathlib import Path
import re
import uuid


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src" / "nfl_bdb"
OUT_NB = ROOT / "notebooks" / "06_fifteen_yard_crossover.ipynb"


def _strip_module_boilerplate(text: str) -> str:
    """Remove future/relative imports so modules inline cleanly into a standalone cell."""
    lines = []
    skip_block = False
    for line in text.splitlines():
        if line.startswith("from __future__ import"):
            continue
        if re.match(r"^from\s+\.\w+\s+import\s+\($", line):
            skip_block = True
            continue
        if skip_block:
            if line.strip() == ")":
                skip_block = False
            continue
        if re.match(r"^from\s+\.\w+\s+import\s+", line):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def build() -> Path:
    """Assemble notebooks/06_beyond_the_stopwatch.ipynb from src/nfl_bdb single-source modules."""
    module_chunks = []
    for mod in ("data.py", "judge.py", "speed_translation.py", "figures.py"):
        raw = (SRC_DIR / mod).read_text(encoding="utf-8")
        module_chunks.append(f"# === Module: nfl_bdb.{mod[:-3]} ===\n{_strip_module_boilerplate(raw)}")

    setup_code = f'''"""Standalone NFL Big Data Bowl 2027 pipeline built from src/nfl_bdb modules."""
from __future__ import annotations

import os
from pathlib import Path

from IPython.display import display

{chr(10).join(module_chunks)}


def resolve_data_dir() -> Path:
    """Find competition CSV directory across Kaggle, env vars, and standard local folders."""
    candidates = []
    if os.environ.get("NFL_DATA_DIR"):
        candidates.append(Path(os.environ["NFL_DATA_DIR"]).expanduser())
    candidates.extend([
        Path("/kaggle/input/nfl-big-data-bowl-2027"),
        Path("/kaggle/input/competitions/nfl-big-data-bowl-2027"),
        Path.home() / "Downloads" / "nfl-big-data-bowl-2027",
        Path("data"),
    ])
    for path in candidates:
        if (path / "combine_tracking.csv").is_file():
            return path
    kaggle_root = Path("/kaggle/input")
    if kaggle_root.is_dir():
        for match in kaggle_root.rglob("combine_tracking.csv"):
            return match.parent
    raise FileNotFoundError("Could not locate competition CSVs; set NFL_DATA_DIR or attach Kaggle input.")


DATA_DIR = resolve_data_dir()
FIG_DIR = (
    Path("../docs/figures") if Path("../docs").is_dir()
    else (Path("docs/figures") if Path("docs").is_dir() else Path("figures"))
)
FIG_DIR.mkdir(parents=True, exist_ok=True)
print(f"Using competition data at: {{DATA_DIR}}")
print(f"Saving generated figures to: {{FIG_DIR}}")
'''

    cell_audit = '''# 1. Telemetry & Blind Combine Reliability Audit (Zero NFL Outcome Access)
audit = audit_combine_telemetry(DATA_DIR)
print("=== BALL Tracking Coverage by Draft Year ===")
display(audit["ball_by_year"])
print("=== Coordinate Quantization & Step Error by Draft Year ===")
display(audit["quantization_by_year"].round(5))
print("=== Drill Layout Drift Across 2023-2025 ===")
display(audit["layout_drift"].round(2))

comb = extract_combine_speed_dataset(DATA_DIR, positions=("WR",))
rep_40 = blind_repeatability_report(
    comb["forty_pairs_all"],
    ["max_sm", "peak95", "s_20_40", "s_15_35", "s_10_30", "s_0_10_mean"],
)
rep_go = blind_repeatability_report(comb["go_pairs_cohort"], ["max_sm", "peak95"])
stab_wr = blind_stability_and_redundancy(
    comb["players"],
    ["f40_max_sm", "f40_s_20_40", "f40_s_10_30", "f40_s_0_10_mean", "go_max_sm"],
)
print("\\n=== Blind Tier-1: FORTY_YARD_DASH Paired Repeatability (All Positions) ===")
display(rep_40.round(4))
print("=== Blind Tier-1: GO_ROUTE_RIGHT Paired Repeatability (WR) ===")
display(rep_go.round(4))
print("=== Blind Tier-1: Cross-Year Stability (KW p) & Redundancy vs Traditional Combine (WR) ===")
display(stab_wr.round(4))'''

    cell_judge = '''# 2. Stream 2023-2025 NFL Game Tracking & Run Strict Tier-2 Scientific Judge (499 Permutations)
ig = extract_ingame_vertical_dataset(DATA_DIR, comb["players"].index)
wr_df = comb["players"].join(ig["player_summary"])
wr_v = wr_df[wr_df["n_vert"] >= 20].copy()
wr_h = wr_df[wr_df["n_horz"] >= 20].copy()

tests = [
    ("WR Vertical Speed <- f40_max_sm (raw yd/s)", wr_v, "vert_s_p90", ["f40_max_sm"], CONTROL_COLS),
    ("WR Vertical Speed <- f40_max_sm_yrz", wr_v, "vert_s_p90", ["f40_max_sm_yrz"], CONTROL_COLS),
    ("WR Vertical Speed <- f40_s_20_40_yrz (Flying 20)", wr_v, "vert_s_p90", ["f40_s_20_40_yrz"], CONTROL_COLS),
    ("WR Vertical Speed <- f40_s_15_35_yrz", wr_v, "vert_s_p90", ["f40_s_15_35_yrz"], CONTROL_COLS),
    ("WR Vertical Speed <- f40_s_10_30_yrz (Neg Phase)", wr_v, "vert_s_p90", ["f40_s_10_30_yrz"], CONTROL_COLS),
    ("WR Vertical Speed <- go_max_sm_yrz", wr_v, "vert_s_p90", ["go_max_sm_yrz"], CONTROL_COLS),
    ("WR Vertical Speed <- 40 + GO_ROUTE Combined", wr_v, "vert_s_p90", ["f40_max_sm_yrz", "go_max_sm_yrz"], CONTROL_COLS),
    ("WR Horizontal Routes <- f40_max_sm_yrz (Discriminant)", wr_h, "horz_s_p90", ["f40_max_sm_yrz"], CONTROL_COLS),
]

judge_rows = []
judge_map = {}
for label, sub, out_col, cols, ctrls in tests:
    res = evaluate_nfl_translation(sub, out_col, cols, ctrls, n_repeats=5, n_folds=5, n_permutations=499, seed=501)
    judge_map[label] = res
    main_col = cols[0]
    judge_rows.append({
        "Evaluation": label,
        "N": res["n_players"],
        "Mean MAE": res["mean_mae"],
        "Ctrl MAE": res["ctrl_mae"],
        "+Track MAE": res["ctrl_plus_track_mae"],
        "Gain": res["gain_over_ctrl"],
        "Within-Yr Perm p": res["within_year_perm_p"],
        "Partial Spearman r": res["partial_corrs"][main_col]["partial_spearman_r"],
        "Partial p": res["partial_corrs"][main_col]["partial_p"],
    })

judge_table = pd.DataFrame(judge_rows)
display(judge_table.round(4))

phase_items = [
    {"label": "WR Horz Routes (Neg Ctrl)", "partial_r": float(judge_map["WR Horizontal Routes <- f40_max_sm_yrz (Discriminant)"]["partial_corrs"]["f40_max_sm_yrz"]["partial_spearman_r"]), "perm_p": float(judge_map["WR Horizontal Routes <- f40_max_sm_yrz (Discriminant)"]["within_year_perm_p"])},
    {"label": "DB Man Speed p95 (F4)", "partial_r": 0.125, "perm_p": 0.215},
    {"label": "FORTY 10-30 yd (Neg)", "partial_r": float(judge_map["WR Vertical Speed <- f40_s_10_30_yrz (Neg Phase)"]["partial_corrs"]["f40_s_10_30_yrz"]["partial_spearman_r"]), "perm_p": float(judge_map["WR Vertical Speed <- f40_s_10_30_yrz (Neg Phase)"]["within_year_perm_p"])},
    {"label": "FORTY 15-35 yd", "partial_r": float(judge_map["WR Vertical Speed <- f40_s_15_35_yrz"]["partial_corrs"]["f40_s_15_35_yrz"]["partial_spearman_r"]), "perm_p": float(judge_map["WR Vertical Speed <- f40_s_15_35_yrz"]["within_year_perm_p"])},
    {"label": "FORTY 20-40 yd (Flying 20)", "partial_r": float(judge_map["WR Vertical Speed <- f40_s_20_40_yrz (Flying 20)"]["partial_corrs"]["f40_s_20_40_yrz"]["partial_spearman_r"]), "perm_p": float(judge_map["WR Vertical Speed <- f40_s_20_40_yrz (Flying 20)"]["within_year_perm_p"])},
    {"label": "GO_ROUTE_RIGHT Peak", "partial_r": float(judge_map["WR Vertical Speed <- go_max_sm_yrz"]["partial_corrs"]["go_max_sm_yrz"]["partial_spearman_r"]), "perm_p": float(judge_map["WR Vertical Speed <- go_max_sm_yrz"]["within_year_perm_p"])},
    {"label": "FORTY 0.3s Peak", "partial_r": float(judge_map["WR Vertical Speed <- f40_max_sm_yrz"]["partial_corrs"]["f40_max_sm_yrz"]["partial_spearman_r"]), "perm_p": float(judge_map["WR Vertical Speed <- f40_max_sm_yrz"]["within_year_perm_p"])},
]
plot_audit_and_phase_gradient(rep_40, rep_go, phase_items, FIG_DIR / "bdb_fig1_audit_and_phase_gradient.png", show=True)'''

    cell_mechanism = '''# 3. Biomechanical Mechanism: Velocity-vs-Distance Curves & Matched Scouting Cases
from scipy.stats import spearmanr

cc = wr_v.dropna(subset=["f40_max_sm", "forty", "ten_yd_split"]).copy()
cc["oof_resid_yds"] = compute_oof_stopwatch_residual(cc)
cc["oof_resid_mph"] = cc["oof_resid_yds"] * MPH_PER_YD_S
cc["q_resid"] = pd.qcut(cc["oof_resid_yds"], 4, labels=["Q1 (Mirage)", "Q2", "Q3", "Q4 (5th Gear)"])

mcols = [f"f40_s_{m}yd" for m in MILESTONE_YARDS]
print("=== Out-of-Fold Residual Quartile Profiles (Zero Target Leakage) ===")
display(cc.groupby("q_resid", observed=False)[["forty", "ten_yd_split", "f40_max_sm", "vert_s_p90", "vert_s_p90_mph"] + mcols].mean().round(3))

case_names = ["Isaiah Bond", "Ladd McConkey", "Jermaine Burton", "Rome Odunze", "Jalin Hyatt", "Jimmy Horn", "Jalen Brooks", "Derius Davis"]
print("=== Top Positive & Negative Top-Gear vs Stopwatch Examples ===")
display(
    cc[cc["display_name"].isin(case_names)][
        ["display_name", "draft_year", "draft_overall_pick", "forty", "ten_yd_split", "f40_max_sm", "oof_resid_yds", "vert_s_p90_mph", "n_vert"]
    ].sort_values("oof_resid_yds", ascending=False).round(3)
)

r_air, p_air = spearmanr(wr_v["vert_s_p90"], wr_v["vert_pass_len"])
print(f"Player-level vert_s_p90 vs vertical pass length (n={len(wr_v)}): Spearman r = {r_air:+.3f}, p = {p_air:.4f}")
print("=== Play-Level Vertical Route (>=2.5s) Context by Speed Tier ===")
display(ig["vertical_speed_tiers"].round(4))

plot_mirage_vs_fifth_gear(wr_df, FIG_DIR / "bdb_fig2_mirage_vs_fifth_gear.png", show=True)
plot_scouting_residuals_and_cv(wr_df, judge_map["WR Vertical Speed <- 40 + GO_ROUTE Combined"], FIG_DIR / "bdb_fig3_scouting_residuals.png", show=True)'''

    cell_optout = '''# 4. Practical Scouting Bridge: Rescuing 40-Yard Opt-Outs via GO_ROUTE_RIGHT
bridge_res = evaluate_optout_bridge(wr_v, outcome_col="vert_s_p90", control_cols=CONTROL_COLS, n_splits=5, n_repeats=5, seed=501)
print("=== Fold-Only GO_ROUTE_RIGHT Bridge Summary (No Leakage) ===")
for key in (
    "n_players", "n_missing_f40", "mean_mae", "ctrl_mae", "bridged_mae",
    "gain_over_ctrl", "optout_ctrl_mae", "optout_bridged_mae",
    "optout_gain_over_ctrl", "go_to_f40_oof_mae", "go_to_f40_oof_r"
):
    val = bridge_res[key]
    print(f"  {key:24s}: {val:.4f}" if isinstance(val, float) else f"  {key:24s}: {val}")

opt_view = wr_df[wr_df["f40_max_sm"].isna() & wr_df["go_max_sm"].notna() & (wr_df["n_vert"] >= 5)].copy()
print("\\n=== 40-Yard Opt-Outs / Missing-40 WRs Evaluated via GO_ROUTE_RIGHT ===")
display(
    opt_view[["display_name", "draft_year", "draft_overall_pick", "go_max_sm", "n_vert", "vert_s_p90", "vert_s_p90_mph"]]
    .sort_values("go_max_sm", ascending=False)
    .round(3)
)

# Secondary robustness check: WR + TE combined vertical pass-catchers
comb_rec = extract_combine_speed_dataset(DATA_DIR, positions=("WR", "TE"))
ig_rec = extract_ingame_vertical_dataset(DATA_DIR, comb_rec["players"].index)
rec_df = comb_rec["players"].join(ig_rec["player_summary"])
rec_df["is_te"] = rec_df["nfl_position"].eq("TE").astype(float)
res_rec = evaluate_nfl_translation(
    rec_df[rec_df["n_vert"] >= 15], "vert_s_p90", ["f40_max_sm"], CONTROL_COLS + ["is_te"],
    n_repeats=5, n_folds=5, n_permutations=499, seed=501
)
print(
    f"\\nSecondary Pass-Catcher Check (WR+TE, n_vert>=15, n={res_rec['n_players']}): "
    f"ctrl MAE={res_rec['ctrl_mae']:.4f} -> +track={res_rec['ctrl_plus_track_mae']:.4f} "
    f"(gain={res_rec['gain_over_ctrl']:+.4f}, perm_p={res_rec['within_year_perm_p']:.4f}, "
    f"partial_r={res_rec['partial_corrs']['f40_max_sm']['partial_spearman_r']:+.3f})"
)

plot_optout_bridge(wr_df, bridge_res, FIG_DIR / "bdb_fig4_optout_bridge.png", show=True)'''

    cells = [
        _md_cell("""# The 15-Yard Crossover: Top-Gear Vertical Speed Beyond the 40-Yard Stopwatch & Rescuing Opt-Outs

**NFL Big Data Bowl 2027** | Standalone reproducible notebook (`src/nfl_bdb`).

## Executive Summary
Most Combine telemetry studies stop at whole-clip averages or raw route-break proxies—and fail out-of-sample once cross-year coordinate quantization, drill layout drift, traditional Combine benchmarks, and `draft_overall_pick` are controlled. Using a strict **two-tier anti-p-hacking Scientific Judge** across 2023–2025 draft classes, we establish:

1. **Late-Phase Velocity Beats the Stopwatch:** Official 40-yard times weight the noisy `0–10 yd` drive phase (`34%` of total time). A `0.3s`-smoothed top-gear sensor metric (`f40_max_sm`) passes Blind Combine Gate (`Spearman r = 0.980`, `p = 0.96` cross-year stability) while retaining `36%` variance unseen by traditional Combine traits inside WRs. Controlling for `forty`, `ten_yd_split`, height, weight, jumps, and draft pick, `f40_max_sm_yrz` predicts NFL vertical-route speed (`GO`/`POST`/`CORNER`, `n = 62`, `partial r = +0.437, p = 0.0004`, `perm_p = 0.0080`), while horizontal routes (`perm_p = 0.430`) and the `10–30 yd` mid-dash (`perm_p = 0.140`) cleanly fail as discriminant controls.
2. **Matched-Stopwatch Mirage:** Comparing out-of-fold residual quartiles, WRs in the bottom (`4.43s`) vs top (`4.45s`) quartiles share identical `1.531s` 10-yd splits and cross at `15 yards`, before diverging to `+0.33 yd/s` peak Combine speed and `+0.44 mph` faster NFL vertical routes (`Isaiah Bond` `19.65 mph` vs `Ladd McConkey` `18.33 mph` despite identical `4.39s` stopwatches).
3. **Rescuing 40-Yard Opt-Outs:** Live `GO_ROUTE_RIGHT` sensor speed (`r = 0.468` OOF vs 40-yd peak) bridges the 10 WRs missing official 40s, cutting nested CV MAE by **`13.9%`** (`0.2811 -> 0.2420 yd/s`) on missing-40 WRs (including `#177` pick `Puka Nacua`) and reaching **`-11.8%` MAE (`perm_p = 0.0020`, positive in all 3 draft classes)** when combined with `FORTY_YARD_DASH`."""),
        _code_cell(setup_code),
        _md_cell("## 1. Telemetry Pitfalls & Blind Combine Reliability Gate\nBefore touching any NFL game outcome, we replicate the F0 audit (`BALL` 2025-only gap, `2023–2024` spatial quantization, and `SLANT`/`COMEBACK` drill drift) and check Blind Tier-1 attempt repeatability and cross-year stability."),
        _code_cell(cell_audit),
        _md_cell("## 2. Strict Two-Tier NFL Translation Judge & Phase Gradient\nStreaming `game_tracking_2023–2025.csv` in bounded chunks, we evaluate WR vertical routes (`GO`, `POST`, `CORNER`) vs horizontal discriminant controls under `5x5` player-grouped CV, Leave-One-Draft-Class-Out, and `499` within-year permutations."),
        _code_cell(cell_judge),
        _md_cell("## 3. Why Stopwatches Lie: 40-Yard Velocity Curves & Matched Case Studies\nGrouping WRs solely by out-of-fold `f40_max_sm` residuals above `(forty, ten_yd_split)` reveals the exact `15-yard` crossover where true fifth-gear threats separate from fast-start stopwatches."),
        _code_cell(cell_mechanism),
        _md_cell("## 4. Scouting Application: Bridging 40-Yard Opt-Outs via `GO_ROUTE_RIGHT`\nInside each CV fold, a Ridge bridge trained purely on complete pairs predicts `f40_max_sm` from `GO_ROUTE_RIGHT` for opt-outs and sensor dropouts, plus a secondary pass-catcher (`WR + TE`) generalizability check."),
        _code_cell(cell_optout),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    return OUT_NB


if __name__ == "__main__":
    path = build()
    print(f"Wrote standalone notebook to {path}")
