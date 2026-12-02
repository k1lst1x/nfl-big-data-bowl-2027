"""Beyond the Stopwatch: Combine Top-Gear Velocity & Opt-Out Bridge for WR Vertical Speed.

This module implements the Tier-1/Tier-2 verified NFL Big Data Bowl 2027 pipeline:
1. Audits 2023-2025 Combine telemetry pitfalls (quantization, BALL coverage, route drift).
2. Extracts 0.3s-smoothed top-gear velocity, 40-yard dash distance phases, and GO_ROUTE_RIGHT
   velocity strictly from Combine tracking (zero NFL outcome leakage).
3. Streams 2023-2025 NFL game tracking in bounded chunks to measure per-WR vertical-route
   speed (`GO`, `POST`, `CORNER`) vs horizontal-route discriminant controls.
4. Evaluates player-grouped out-of-sample translation and a fold-only GO_ROUTE_RIGHT opt-out
   imputation bridge without leakage.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import ID_COLUMNS, columns_for, csv_path, read_columns
from .judge import CONTROL_COLS

MPH_PER_YD_S = 3600.0 / 1760.0
VERTICAL_ROUTES = ("GO", "POST", "CORNER")
HORIZONTAL_ROUTES = ("SLANT", "IN", "OUT", "CURL", "HITCH", "CROSS")
MILESTONE_YARDS = (5, 10, 15, 20, 25, 30, 35, 39)
AUDITED_WR_DRILLS = (
    "FORTY_YARD_DASH",
    "GO_ROUTE_RIGHT",
    "GAUNTLET_DRILL",
    "DAGGER_ROUTE_LEFT",
    "CURL_ROUTE_RIGHT",
    "SLOT_STRIKE_ROUTE_LEFT",
)


def _interp_crossing_time(prog: np.ndarray, t: np.ndarray, target_dist: float) -> float:
    """Linearly interpolate the timestamp where sprint progression crosses `target_dist` yards."""
    idx = np.flatnonzero(prog >= target_dist)
    if not len(idx):
        return float("nan")
    k = int(idx[0])
    if k == 0 or prog[k] == prog[k - 1]:
        return float(t[k])
    frac = (target_dist - prog[k - 1]) / (prog[k] - prog[k - 1])
    return float(t[k - 1] + frac * (t[k] - t[k - 1]))


def _attempt_kinematics(group: pd.DataFrame, compute_phases: bool = False) -> dict | None:
    """Compute validated 10 Hz kinematics for a single Combine drill attempt.

    Uses a 0.3s (3-step) central trajectory difference to suppress 2023-2024 spatial
    quantization noise while preserving peak running velocity.
    """
    g = group.sort_values("time")
    if len(g) < 12:
        return None
    t = (g["time"] - g["time"].iloc[0]).dt.total_seconds().to_numpy()
    dt = np.diff(t)
    if not np.all((dt >= 0.075) & (dt <= 0.125)):
        return None

    xy = g[["x", "y"]].to_numpy(dtype=float)
    s = g["s"].to_numpy(dtype=float)
    dt3 = np.convolve(dt, np.ones(3), "valid")[:, None]
    spd_sm = np.linalg.norm((xy[3:] - xy[:-3]) / dt3, axis=1)
    max_sm = float(np.max(spd_sm))
    if max_sm > 13.0 or max_sm < 3.0:
        return None

    record = {
        "t_start": float(g["time"].iloc[0].timestamp()),
        "n_frames": int(len(g)),
        "peak95": float(np.quantile(s, 0.95)),
        "max_sm": max_sm,
    }
    if not compute_phases:
        return record

    act = np.flatnonzero(s >= 1.0)
    if len(act) < 20:
        return record

    i0 = int(act[0])
    i1 = min(len(xy) - 1, i0 + 35)
    axis_vec = xy[i1] - xy[i0]
    norm = float(np.linalg.norm(axis_vec))
    if norm < 15.0:
        return record

    unit = axis_vec / norm
    prog = (xy - xy[i0]) @ unit
    prog_mid = 0.5 * (prog[3:] + prog[:-3])

    t10 = _interp_crossing_time(prog, t, 10.0)
    t15 = _interp_crossing_time(prog, t, 15.0)
    t20 = _interp_crossing_time(prog, t, 20.0)
    t30 = _interp_crossing_time(prog, t, 30.0)
    t35 = _interp_crossing_time(prog, t, 35.0)
    t40 = _interp_crossing_time(prog, t, 40.0)

    in_0_10 = (prog >= 1.0) & (prog <= 10.0)
    in_10_20 = (prog > 10.0) & (prog <= 20.0)
    in_20_30 = (prog > 20.0) & (prog <= 30.0)
    in_30_40 = (prog > 30.0) & (prog <= 40.0)

    record.update({
        "s_0_10_max": float(np.max(s[in_0_10])) if in_0_10.any() else np.nan,
        "s_10_20_max": float(np.max(s[in_10_20])) if in_10_20.any() else np.nan,
        "s_20_30_max": float(np.max(s[in_20_30])) if in_20_30.any() else np.nan,
        "s_30_40_max": float(np.max(s[in_30_40])) if in_30_40.any() else np.nan,
        "s_0_10_mean": float(np.mean(s[in_0_10])) if in_0_10.any() else np.nan,
        "s_10_30": float(20.0 / (t30 - t10)) if np.isfinite(t30) and np.isfinite(t10) and t30 > t10 else np.nan,
        "s_15_35": float(20.0 / (t35 - t15)) if np.isfinite(t35) and np.isfinite(t15) and t35 > t15 else np.nan,
        "s_20_40": float(20.0 / (t40 - t20)) if np.isfinite(t40) and np.isfinite(t20) and t40 > t20 else np.nan,
    })
    for yd in MILESTONE_YARDS:
        val = float(np.interp(yd, prog_mid, spd_sm)) if prog_mid.min() <= yd <= prog_mid.max() else np.nan
        record[f"s_{yd}yd"] = val
    return record


def audit_combine_telemetry(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Reproduce the F0 Combine telemetry pitfalls (quantization, BALL coverage, layout drift)."""
    root = Path(data_dir)
    avail = columns_for(root, "combine_tracking.csv")
    drill_col = "drill_name" if "drill_name" in avail else "drill_type"
    cols = ["nfl_id", "event_id", "draft_year", "entity_type", drill_col, "time", "x", "y", "s"]
    ct = read_columns(root, "combine_tracking.csv", cols)
    if drill_col != "drill_name":
        ct["drill_name"] = ct[drill_col]

    # 1. BALL tracking rows by draft_year
    ball = ct[ct["entity_type"].eq("BALL")].groupby("draft_year").size().reindex([2023, 2024, 2025], fill_value=0)
    ball_df = ball.reset_index(name="ball_rows")

    # 2. Coordinate quantization & finite-diff vs reported speed by draft_year
    p = ct[ct["entity_type"].eq("PLAYER")].sort_values(["draft_year", "event_id", "time"]).copy()
    p["time"] = pd.to_datetime(p["time"])
    same_ev = p["event_id"].eq(p["event_id"].shift(1))
    dt = p["time"].diff().dt.total_seconds()
    valid_step = same_ev & dt.between(0.075, 0.125)
    dx = np.abs(p["x"].diff())[valid_step]
    raw_spd = np.hypot(p["x"].diff(), p["y"].diff())[valid_step] / dt[valid_step]
    spd_err = np.abs(raw_spd - p["s"][valid_step])
    yr_step = p["draft_year"][valid_step]

    q_rows = []
    for yr in sorted(p["draft_year"].dropna().unique()):
        m = yr_step.eq(yr)
        nz_dx = dx[m & (dx > 0)]
        q_rows.append({
            "draft_year": int(yr),
            "dx_q01_yd": float(nz_dx.quantile(0.01)) if len(nz_dx) else np.nan,
            "median_raw_vs_s_diff": float(spd_err[m].median()) if m.any() else np.nan,
        })

    # 3. Cross-year drill layout consistency summary
    drift_drills = (
        "SLANT_ROUTE_LEFT",
        "COMEBACK_ROUTE_RIGHT",
        "GO_ROUTE_RIGHT",
        "FORTY_YARD_DASH",
        "GAUNTLET_DRILL",
    )
    sub = p[p["drill_name"].isin(drift_drills)]
    ev_stats = (
        sub.groupby(["drill_name", "draft_year", "event_id"], as_index=False)
        .agg(
            t_min=("time", "min"),
            t_max=("time", "max"),
            x_span=("x", lambda v: float(v.max() - v.min())),
            y_span=("y", lambda v: float(v.max() - v.min())),
        )
    )
    ev_stats["duration_s"] = (ev_stats["t_max"] - ev_stats["t_min"]).dt.total_seconds()
    drift_df = (
        ev_stats.groupby(["drill_name", "draft_year"], as_index=False)[["duration_s", "x_span", "y_span"]]
        .median()
    )
    return {
        "ball_by_year": ball_df,
        "quantization_by_year": pd.DataFrame(q_rows),
        "layout_drift": drift_df,
    }


def extract_combine_speed_dataset(
    data_dir: str | Path,
    positions: tuple[str, ...] = ("WR",),
    drills: tuple[str, ...] = AUDITED_WR_DRILLS,
) -> dict[str, pd.DataFrame]:
    """Build Blind-Gate Combine attempts, paired-repeatability table, and player features.

    All standardization within (drill_name, draft_year) uses only Combine data without
    touching NFL game outcomes.
    """
    root = Path(data_dir)
    players_raw = read_columns(root, "players.csv", ["nfl_id", "display_name", "nfl_position", "draft_year", "draft_overall_pick"])
    comb_avail = columns_for(root, "combine_results.csv")
    trad_cols = [
        c for c in ("combine_height", "combine_weight", "forty", "ten_yd_split", "vertical", "broad_jump", "three_cone", "short_shuttle")
        if c in comb_avail
    ]
    combine_raw = read_columns(root, "combine_results.csv", ["nfl_id", *trad_cols])

    cohort = (
        players_raw[players_raw["nfl_position"].isin(positions) & players_raw["draft_year"].between(2023, 2025)]
        .merge(combine_raw, on="nfl_id", how="left", validate="one_to_one")
        .set_index("nfl_id")
    )

    avail = columns_for(root, "combine_tracking.csv")
    drill_col = "drill_name" if "drill_name" in avail else "drill_type"
    ct = read_columns(root, "combine_tracking.csv", ["nfl_id", "event_id", "draft_year", "entity_type", drill_col, "time", "x", "y", "s"])
    if drill_col != "drill_name":
        ct["drill_name"] = ct[drill_col]

    # Compute FORTY_YARD_DASH pairs across ALL positions too (for global Tier-1 repeatability check)
    # alongside full target-position drill features.
    keep_ct = ct[
        ct["entity_type"].eq("PLAYER")
        & ((ct["nfl_id"].isin(cohort.index) & ct["drill_name"].isin(drills)) | ct["drill_name"].eq("FORTY_YARD_DASH"))
    ].copy()
    keep_ct["time"] = pd.to_datetime(keep_ct["time"])

    att_rows = []
    for (dname, yr, pid, ev), g in keep_ct.groupby(["drill_name", "draft_year", "nfl_id", "event_id"]):
        rec = _attempt_kinematics(g, compute_phases=(dname == "FORTY_YARD_DASH"))
        if rec is None:
            continue
        rec.update({"drill_name": dname, "draft_year": int(yr), "nfl_id": pid, "event_id": ev})
        att_rows.append(rec)

    attempts = pd.DataFrame(att_rows).sort_values(["drill_name", "nfl_id", "t_start"]).reset_index(drop=True)
    attempts["att"] = attempts.groupby(["drill_name", "nfl_id"]).cumcount() + 1

    # Within-(drill_name, draft_year) z-scores inside cohort only for downstream WR/TE features
    in_cohort = attempts[attempts["nfl_id"].isin(cohort.index)].copy()
    for col in ("max_sm", "peak95", "s_10_30", "s_15_35", "s_20_40"):
        in_cohort[f"{col}_yrz"] = (
            in_cohort.groupby(["drill_name", "draft_year"])[col]
            .transform(lambda x: (x - x.mean()) / x.std(ddof=0) if x.std(ddof=0) > 0 else np.nan)
        )

    # Aggregate median across attempts for target cohort
    agg_cols = [c for c in in_cohort.columns if c not in {"drill_name", "draft_year", "nfl_id", "event_id", "t_start", "n_frames", "att"}]
    med = in_cohort.groupby(["nfl_id", "drill_name"])[agg_cols].median()

    merged = cohort.copy()
    prefix_map = {
        "FORTY_YARD_DASH": "f40",
        "GO_ROUTE_RIGHT": "go",
        "GAUNTLET_DRILL": "gauntlet",
        "DAGGER_ROUTE_LEFT": "dagger",
        "CURL_ROUTE_RIGHT": "curl",
        "SLOT_STRIKE_ROUTE_LEFT": "slot",
    }
    present_drills = set(med.index.get_level_values("drill_name"))
    for dname, pref in prefix_map.items():
        if dname not in present_drills:
            continue
        sub = med.xs(dname, level="drill_name")
        non_empty = [c for c in sub.columns if sub[c].notna().any()]
        merged = merged.join(sub[non_empty].add_prefix(f"{pref}_"))

    # Paired attempt datasets for Blind Tier-1 repeatability checks
    forty_all = attempts[attempts["drill_name"].eq("FORTY_YARD_DASH")]
    p1 = forty_all[forty_all["att"] == 1].set_index("nfl_id")
    p2 = forty_all[forty_all["att"] == 2].set_index("nfl_id")
    common_40 = p1.index.intersection(p2.index)
    forty_pairs = pd.concat([p1.loc[common_40].add_suffix("_1"), p2.loc[common_40].add_suffix("_2")], axis=1)

    go_cohort = in_cohort[in_cohort["drill_name"].eq("GO_ROUTE_RIGHT")]
    gp1 = go_cohort[go_cohort["att"] == 1].set_index("nfl_id")
    gp2 = go_cohort[go_cohort["att"] == 2].set_index("nfl_id")
    common_go = gp1.index.intersection(gp2.index)
    go_pairs = pd.concat([gp1.loc[common_go].add_suffix("_1"), gp2.loc[common_go].add_suffix("_2")], axis=1)

    return {
        "players": merged,
        "attempts": in_cohort,
        "forty_pairs_all": forty_pairs,
        "go_pairs_cohort": go_pairs,
    }


def extract_ingame_vertical_dataset(
    data_dir: str | Path,
    player_ids: set[str] | pd.Index,
    chunksize: int = 500_000,
) -> dict[str, pd.DataFrame]:
    """Stream 2023-2025 game tracking and summarize vertical vs horizontal route speeds."""
    root = Path(data_dir)
    pid_set = {str(p) for p in player_ids}

    games = read_columns(root, "games.csv", ["game_id", "season", "season_type"])
    pp_cols = [
        "game_id", "play_id", "nfl_id", "route_ran", "pass_length", "target",
        "pass_result", "rec_yards", "expected_points_added",
        "separation_at_pass_forward", "play_nullified_by_penalty",
    ]
    plays = read_columns(root, "player_play.csv", pp_cols).merge(games, on="game_id", how="left", validate="many_to_one")
    reg = plays[
        plays["nfl_id"].isin(pid_set)
        & plays["season_type"].eq("REG")
        & plays["season"].between(2023, 2025)
        & plays["play_nullified_by_penalty"].eq("N")
    ].copy()

    # Stream game_tracking_{yr}.csv in bounded memory, keeping per-(game_id, play_id, nfl_id) max speed & frames
    gt_parts = []
    for yr in (2023, 2024, 2025):
        fname = f"game_tracking_{yr}.csv"
        columns_for(root, fname)
        for chunk in pd.read_csv(
            csv_path(root, fname),
            usecols=["game_id", "play_id", "nfl_id", "s"],
            dtype={c: "string" for c in ("game_id", "play_id", "nfl_id") if c in ID_COLUMNS},
            chunksize=chunksize,
        ):
            sub = chunk[chunk["nfl_id"].isin(pid_set)]
            if sub.empty:
                continue
            gt_parts.append(
                sub.groupby(["game_id", "play_id", "nfl_id"]).agg(
                    play_max_s=("s", "max"),
                    n_frames=("s", "size"),
                )
            )

    if not gt_parts:
        raise ValueError("No matching player frames found across 2023-2025 game tracking files.")

    play_max = pd.concat(gt_parts)
    if play_max.index.has_duplicates:
        play_max = play_max.groupby(level=[0, 1, 2]).agg(play_max_s=("play_max_s", "max"), n_frames=("n_frames", "sum"))
    play_max = play_max.reset_index()

    routes = reg[reg["route_ran"].notna()].merge(play_max, on=["game_id", "play_id", "nfl_id"], how="inner")

    all_g = routes.groupby("nfl_id").agg(
        n_routes=("play_max_s", "size"),
        all_s_p90=("play_max_s", lambda x: float(np.quantile(x, 0.90))),
        all_s_p95=("play_max_s", lambda x: float(np.quantile(x, 0.95))),
        pct_vert=("route_ran", lambda s: float(s.isin(VERTICAL_ROUTES).mean())),
    )
    vert = routes[routes["route_ran"].isin(VERTICAL_ROUTES)].groupby("nfl_id").agg(
        n_vert=("play_max_s", "size"),
        vert_s_p90=("play_max_s", lambda x: float(np.quantile(x, 0.90))),
        vert_pass_len=("pass_length", "mean"),
        vert_tgt_rate=("target", lambda s: float(s.astype("string").str.upper().eq("TRUE").mean())),
        vert_epa_per_route=("expected_points_added", "mean"),
        vert_sep=("separation_at_pass_forward", "mean"),
    )
    horz = routes[routes["route_ran"].isin(HORIZONTAL_ROUTES)].groupby("nfl_id").agg(
        n_horz=("play_max_s", "size"),
        horz_s_p90=("play_max_s", lambda x: float(np.quantile(x, 0.90))),
    )
    summary = all_g.join([vert, horz])
    summary["vert_s_p90_mph"] = summary["vert_s_p90"] * MPH_PER_YD_S

    # Context comparison: plays >= 2.5s on vertical routes vs speed tier
    vert_long = routes[routes["route_ran"].isin(VERTICAL_ROUTES) & (routes["n_frames"] >= 25)].copy()
    vert_long["is_tgt"] = vert_long["target"].astype("string").str.upper().eq("TRUE").astype(float)
    vert_long["is_catch"] = vert_long["pass_result"].eq("C").astype(float)
    vert_long["spd_tier"] = pd.cut(vert_long["play_max_s"], [0.0, 8.5, 9.5, 15.0], labels=["<8.5 yd/s", "8.5-9.5 yd/s", ">=9.5 yd/s"])
    tier_summary = vert_long.groupby("spd_tier", observed=False).agg(
        plays=("play_max_s", "size"),
        avg_frames=("n_frames", "mean"),
        tgt_rate=("is_tgt", "mean"),
        mean_pass_len=("pass_length", "mean"),
        mean_epa=("expected_points_added", "mean"),
        catch_rate=("is_catch", "mean"),
    )

    return {
        "player_summary": summary,
        "vertical_speed_tiers": tier_summary,
    }


def evaluate_optout_bridge(
    player_df: pd.DataFrame,
    outcome_col: str = "vert_s_p90",
    control_cols: list[str] | None = None,
    n_splits: int = 5,
    n_repeats: int = 5,
    seed: int = 501,
) -> dict:
    """Evaluate leak-free nested GO_ROUTE_RIGHT imputation for WRs missing 40-yd tracking."""
    controls = [c for c in (CONTROL_COLS if control_cols is None else control_cols) if c in player_df.columns]
    sub = player_df[
        player_df[outcome_col].notna()
        & (player_df["f40_max_sm"].notna() | player_df["go_max_sm"].notna())
    ].sort_index().copy()
    n = len(sub)
    if n < 15:
        return {"n_players": n, "status": "INSUFFICIENT_SAMPLE"}

    y = sub[outcome_col].to_numpy(dtype=float)
    e_mean = np.zeros(n)
    e_ctrl = np.zeros(n)
    e_bridged = np.zeros(n)
    vis = np.zeros(n)
    oof_pred = np.zeros(n)

    for tr, te in RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(sub):
        vis[te] += 1
        tr_df = sub.iloc[tr].copy()
        te_df = sub.iloc[te].copy()

        bridge_tr = tr_df.dropna(subset=["f40_max_sm", "go_max_sm"])
        if len(bridge_tr) >= 2:
            bridge = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
            bridge.fit(bridge_tr[["go_max_sm"]], bridge_tr["f40_max_sm"])
            fallback_f40 = float(bridge_tr["f40_max_sm"].median())
        else:
            bridge = None
            fallback_f40 = float(tr_df["f40_max_sm"].median())

        for part in (tr_df, te_df):
            need = part["f40_max_sm"].isna() & part["go_max_sm"].notna()
            part["f40_bridged"] = part["f40_max_sm"].copy()
            if need.any():
                part.loc[need, "f40_bridged"] = bridge.predict(part.loc[need, ["go_max_sm"]]) if bridge is not None else fallback_f40

        e_mean[te] += np.abs(y[te] - y[tr].mean())

        if controls:
            pipe_c = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=10.0))
            pipe_c.fit(tr_df[controls], y[tr])
            e_ctrl[te] += np.abs(y[te] - pipe_c.predict(te_df[controls]))
        else:
            e_ctrl[te] += np.abs(y[te] - y[tr].mean())

        track_cols = [*controls, "f40_bridged", "go_max_sm"]
        pipe_b = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=10.0))
        pipe_b.fit(tr_df[track_cols], y[tr])
        preds = pipe_b.predict(te_df[track_cols])
        e_bridged[te] += np.abs(y[te] - preds)
        oof_pred[te] += preds

    safe_vis = np.where(vis > 0, vis, 1.0)
    err_m = e_mean / safe_vis
    err_c = e_ctrl / safe_vis
    err_b = e_bridged / safe_vis
    miss_mask = sub["f40_max_sm"].isna().to_numpy()

    # Standalone GO_ROUTE_RIGHT -> FORTY_YARD_DASH OOF bridge accuracy on paired complete WRs
    paired = player_df.dropna(subset=["f40_max_sm", "go_max_sm"]).sort_index()
    bridge_preds = np.zeros(len(paired))
    bridge_vis = np.zeros(len(paired))
    for tr, te in RepeatedKFold(n_splits=n_splits, n_repeats=1, random_state=seed).split(paired):
        bridge_vis[te] += 1
        m = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
        m.fit(paired.iloc[tr][["go_max_sm"]], paired.iloc[tr]["f40_max_sm"])
        bridge_preds[te] += m.predict(paired.iloc[te][["go_max_sm"]])
    bridge_preds /= np.where(bridge_vis > 0, bridge_vis, 1.0)

    return {
        "n_players": n,
        "n_missing_f40": int(miss_mask.sum()),
        "mean_mae": float(err_m.mean()),
        "ctrl_mae": float(err_c.mean()),
        "bridged_mae": float(err_b.mean()),
        "gain_over_ctrl": float((err_c - err_b).mean()),
        "optout_ctrl_mae": float(err_c[miss_mask].mean()) if miss_mask.any() else np.nan,
        "optout_bridged_mae": float(err_b[miss_mask].mean()) if miss_mask.any() else np.nan,
        "optout_gain_over_ctrl": float((err_c[miss_mask] - err_b[miss_mask]).mean()) if miss_mask.any() else np.nan,
        "go_to_f40_oof_mae": float(np.mean(np.abs(paired["f40_max_sm"].to_numpy() - bridge_preds))),
        "go_to_f40_oof_r": float(np.corrcoef(paired["f40_max_sm"].to_numpy(), bridge_preds)[0, 1]),
        "oof_predictions": sub[["display_name", "draft_year", "draft_overall_pick", "forty", "f40_max_sm", "go_max_sm", outcome_col]].assign(pred_bridged=oof_pred / safe_vis),
    }


def compute_oof_stopwatch_residual(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 501,
) -> pd.Series:
    """Compute out-of-fold residual of `f40_max_sm` given stopwatch `forty` & `ten_yd_split`."""
    cc = df.dropna(subset=["f40_max_sm", "forty", "ten_yd_split"]).sort_index()
    resid = pd.Series(np.nan, index=df.index, dtype=float)
    preds = np.zeros(len(cc))
    for tr, te in RepeatedKFold(n_splits=n_splits, n_repeats=1, random_state=seed).split(cc):
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        m.fit(cc.iloc[tr][["forty", "ten_yd_split"]], cc.iloc[tr]["f40_max_sm"])
        preds[te] = m.predict(cc.iloc[te][["forty", "ten_yd_split"]])
    resid.loc[cc.index] = cc["f40_max_sm"].to_numpy() - preds
    return resid
