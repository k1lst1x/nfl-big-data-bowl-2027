"""Evaluate the incremental predictive value of Combine tracking for WR YAC."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAD = ["combine_height", "combine_weight", "forty", "vertical", "broad_jump"]
TRACK = ["sprint_peak", "sprint_acceleration", "cut_angle", "braking", "recovery"]


def outcomes(root, cohort):
    keys = ["game_id", "play_id", "nfl_id"]
    plays = pd.read_csv(root / "player_play.csv", usecols=keys + [
        "target", "pass_result", "rec_yards", "yards_after_catch", "expected_yards_after_catch",
        "play_nullified_by_penalty", "play_description", "route_ran",
    ])
    games = pd.read_csv(root / "games.csv", usecols=["game_id", "season", "season_type"])
    if plays[keys].isna().any().any() or plays.duplicated(keys).any():
        raise ValueError("Invalid player-play keys")
    joined = plays.merge(games, on="game_id", how="left", validate="many_to_one")
    if joined.season.isna().any():
        raise ValueError("Player play without a matched season")
    joined = joined[joined.nfl_id.isin(cohort.index)]
    stages = {
        "WR player plays": pd.Series(True, index=joined.index),
        "2023–2025 regular season": joined.season.between(2023, 2025) & joined.season_type.eq("REG"),
        "complete": joined.pass_result.eq("C"),
        "explicitly not nullified": joined.play_nullified_by_penalty.eq("N"),
        "finite receiving yards and YAC": np.isfinite(joined.rec_yards) & np.isfinite(joined.yards_after_catch),
        "targeted": joined.target.astype("string").str.upper().eq("TRUE"),
        "no explicit lateral": ~joined.play_description.str.contains(r"\blateral\b|\blaterals\b|\blateraled\b", case=False, na=False),
    }
    keep = pd.Series(True, index=joined.index)
    counts = {}
    for name, condition in stages.items():
        keep &= condition.fillna(False)
        counts[name] = int(keep.sum())
    selected = joined[keep].copy()
    selected["rookie"] = selected.season.eq(selected.nfl_id.map(cohort.draft_year))
    return selected, counts


def features(root, cohort, angle_threshold, audit=False, drills=None):
    frames = pd.read_csv(root / "combine_tracking.csv", usecols=[
        "nfl_id", "event_id", "draft_year", "entity_type", "time", "drill_type",
        "drill_name", "attempt", "x", "y", "s"])
    frames = frames[frames.nfl_id.isin(cohort.index) & frames.entity_type.eq("PLAYER")
                    & frames.drill_type.isin(["FORTY_YARD_DASH", "SKILL_DRILLS_WR"])]
    frames = frames[frames.draft_year.eq(frames.nfl_id.map(cohort.draft_year))]
    if drills is not None:
        frames = frames[frames.drill_name.isin(drills)]
    frames["time"] = pd.to_datetime(frames.time, errors="coerce")
    records = []
    repeat_attempts = []
    counts = {"attempts": 0, "accepted": 0, "with_cut": 0}
    for (player, event), group in frames.groupby(["nfl_id", "event_id"]):
        counts["attempts"] += 1
        group = group.sort_values("time")
        xy = group[["x", "y"]].to_numpy()
        dt = group.time.diff().dt.total_seconds().to_numpy()[1:]
        if len(group) < 12 or not np.isfinite(xy).all() or not np.all((dt >= .075) & (dt <= .125)):
            continue
        velocity = (xy[3:] - xy[:-3]) / np.convolve(dt, np.ones(3), "valid")[:, None]
        speed = np.linalg.norm(velocity, axis=1)
        if speed.max() > 13 or speed.max() < 3:
            continue
        counts["accepted"] += 1
        record = {"nfl_id": player}
        if group.drill_type.iloc[0] == "FORTY_YARD_DASH":
            record["sprint_peak"] = np.quantile(speed, .95)
            starts = np.flatnonzero(speed >= 2)
            start = starts[0]
            if start + 5 < len(speed) and speed[0] < 2:
                centers = (group.time - group.time.iloc[0]).dt.total_seconds().to_numpy()
                midpoints = (centers[3:] + centers[:-3]) / 2
                elapsed = midpoints[start + 5] - midpoints[start]
                record["sprint_acceleration"] = (speed[start + 5] - speed[start]) / elapsed
        else:
            pre, post = velocity[:-6], velocity[6:]
            denom = np.linalg.norm(pre, axis=1) * np.linalg.norm(post, axis=1)
            turns = np.degrees(np.arccos(np.clip(
                (pre * post).sum(axis=1) / np.maximum(denom, 1e-9), -1, 1)))
            candidates = np.flatnonzero((turns >= angle_threshold) & (speed[:-6] >= 3)
                                        & (speed[6:] >= 3))
            if len(candidates):
                i = candidates[np.argmax(turns[candidates])]
                minimum = speed[i:i + 7].min()
                record.update(cut_angle=turns[i], braking=speed[i] - minimum,
                              recovery=speed[i + 6] - minimum)
                counts["with_cut"] += 1
                if audit and group.drill_name.notna().all() and group.attempt.notna().all():
                    seconds = (group.time - group.time.iloc[0]).dt.total_seconds().to_numpy()
                    midpoint = (seconds[3:] + seconds[:-3]) / 2
                    repeat_attempts.append(dict(
                        player=player, drill=group.drill_name.iloc[0],
                        attempt=group.attempt.iloc[0], event=event,
                        recovery=record["recovery"], xy=xy.tolist(), cut_frame=int(i + 5),
                        seconds=seconds.tolist(), speed=speed.tolist(),
                        speed_time=midpoint.tolist(), window_start=int(i),
                        candidate_frames=(candidates + 5).tolist()))
        records.append(record)
    attempts = pd.DataFrame(records).reindex(columns=["nfl_id", *TRACK])
    if audit:
        counts["repeatability"] = recovery_repeatability(repeat_attempts)
    return attempts.groupby("nfl_id").median(), counts


def recovery_repeatability(records):
    """Use the first two distinct accepted attempts of the same named drill."""
    frame = pd.DataFrame(records)
    if frame.empty:
        return {"pairs": 0, "players": 0, "by_drill": [], "example": [],
                "gauntlet_phase": gauntlet_phase_audit([])}
    frame = frame.sort_values(["attempt", "event"]).drop_duplicates(
        ["player", "drill", "attempt"])
    pairs = []
    for (_, drill), group in frame.groupby(["player", "drill"]):
        if len(group) >= 2:
            first, second = group.iloc[:2].to_dict("records")
            pairs.append(dict(player=int(first["player"]), drill=drill,
                              first=first, second=second))
    if not pairs:
        return {"pairs": 0, "players": 0, "by_drill": [], "example": [],
                "gauntlet_phase": gauntlet_phase_audit([])}
    rows = []
    for drill, group in pd.DataFrame(pairs).groupby("drill"):
        a = group["first"].map(lambda rep: rep["recovery"]).to_numpy()
        b = group["second"].map(lambda rep: rep["recovery"]).to_numpy()
        correlation = (float(np.corrcoef(a, b)[0, 1])
                       if len(a) >= 10 and min(a.std(), b.std()) > 0 else None)
        rows.append(dict(drill=drill, pairs=len(a), pearson_r=correlation,
                         median_abs_difference=float(np.median(abs(a - b)))))
    rows.sort(key=lambda row: (-row["pairs"], row["drill"]))
    common = [pair for pair in pairs if pair["drill"] == rows[0]["drill"]]
    median = rows[0]["median_abs_difference"]
    example = min(common, key=lambda pair: (
        abs(abs(pair["first"]["recovery"] - pair["second"]["recovery"]) - median), pair["player"]))
    return dict(pairs=len(pairs), players=len({pair["player"] for pair in pairs}),
                by_drill=rows, example=[example["first"], example["second"]],
                gauntlet_phase=gauntlet_phase_audit(pairs))


def gauntlet_phase_audit(pairs):
    """Compare the phase of selected windows using thirds of recorded duration."""
    rows = []
    for pair in pairs:
        if pair["drill"] != "GAUNTLET_DRILL":
            continue
        reps = [pair["first"], pair["second"]]
        progress = []
        for rep in reps:
            start = rep["window_start"]
            center = (rep["speed_time"][start] + rep["speed_time"][start + 6]) / 2
            progress.append(center / rep["seconds"][-1])
        phases = tuple(min(int(value * 3), 2) for value in progress)
        rows.append((phases, reps, abs(progress[0] - progress[1])))
    # Estimate the running axis before the late turn, independent of YAC.
    forward_progress = []
    interior_counts = {"attempts": 0, "both_attempts": 0, "pairs_evaluable": 0}
    for _, reps, _ in rows:
        interior = []
        for rep in reps:
            xy = np.asarray(rep["xy"])
            seconds = np.asarray(rep["seconds"])
            early_xy = np.column_stack([np.interp([2, 5], seconds, axis) for axis in xy.T])
            direction = early_xy[1] - early_xy[0]
            if seconds[-1] < 5 or np.linalg.norm(direction) == 0:
                continue
            projection = (xy - xy[0]) @ direction
            if projection.max() > 0:
                progress = projection / projection.max()
                forward_progress.append(float(progress[rep["cut_frame"]]))
                interior.append(bool(np.any(progress[rep["candidate_frames"]] < 0.9)))
        if len(interior) == 2:
            interior_counts["pairs_evaluable"] += 1
            interior_counts["both_attempts"] += int(all(interior))
        interior_counts["attempts"] += sum(interior)
    matrix = np.zeros((3, 3), dtype=int)
    for phases, _, _ in rows:
        matrix[phases] += 1
    same = [reps for phases, reps, _ in rows if phases[0] == phases[1]]
    values = np.asarray([[r["recovery"] for r in reps] for reps in same])
    correlation = (float(np.corrcoef(values.T)[0, 1])
                   if len(values) >= 10 and min(values.std(axis=0)) > 0 else None)
    examples = sorted(rows, key=lambda row: -row[2])
    return dict(pairs=len(rows), same_third=len(same), phase_counts=matrix.tolist(),
                pearson_same_third=correlation,
                forward_windows=len(forward_progress), interior_candidates=interior_counts,
                near_forward_end={str(threshold): sum(value >= threshold for value in forward_progress)
                                  for threshold in (0.85, 0.9, 0.95)},
                median_gap_same_third=float(np.median(abs(values[:, 0] - values[:, 1]))) if same else None,
                example=examples[0][1] if examples else [])


def evaluate(table):
    if len(table) < 10:
        raise ValueError("At least 10 eligible players are needed for nested CV")
    y = table.yac.to_numpy()
    errors = np.zeros((len(table), 4))
    visits = np.zeros(len(table))
    for train, test in RepeatedKFold(n_splits=5, n_repeats=10, random_state=501).split(table):
        visits[test] += 1
        errors[test, 0] += abs(y[test] - y[train].mean())
        for index, columns in enumerate([TRAD, TRAD + TRACK, TRACK], 1):
            pipeline = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                     StandardScaler(), Ridge())
            search = GridSearchCV(pipeline, {"ridge__alpha": [.1, 1, 10, 100]},
                                  cv=KFold(4, shuffle=True, random_state=501),
                                  scoring="neg_mean_absolute_error")
            search.fit(table.iloc[train][columns], y[train])
            errors[test, index] += abs(y[test] - search.predict(table.iloc[test][columns]))
    assert np.all(visits == 10)
    result = pd.DataFrame(errors / visits[:, None], index=table.index,
                          columns=["mean_baseline", "traditional_ridge", "tracking_ridge",
                                   "tracking_only_ridge"])
    return result


def rookie_recovery(plays, cohort, predictors, min_catches=20, forward_only=False):
    """Hold out entire draft classes on a common rookie-year sample."""
    eligible = plays[plays.rookie & np.isfinite(plays.expected_yards_after_catch)].copy()
    eligible["excess"] = eligible.yards_after_catch - eligible.expected_yards_after_catch
    players = eligible.groupby("nfl_id").agg(
        catches=("excess", "size"), excess=("excess", "mean"),
        raw=("yards_after_catch", "mean"))
    players = players.join(cohort[["draft_year"]], validate="one_to_one")
    players = players.join(predictors, validate="one_to_one")
    players = players[players.catches.ge(min_catches) & players.recovery.notna()].sort_index()
    rows = []
    for year in sorted(players.draft_year.unique()):
        if forward_only and year != 2025:
            continue
        train = players[players.draft_year.lt(year) if forward_only else players.draft_year.ne(year)]
        test = players[players.draft_year.eq(year)]
        if len(train) < 8 or len(test) < 5:
            continue
        for label in ("excess", "raw"):
            row = dict(draft_year=int(year), outcome=label, players=len(test),
                       catches=int(test.catches.sum()))
            errors = {"training_mean": abs(test[label] - train[label].mean())}
            for name, columns in [("traditional", TRAD), ("with_recovery", TRAD + ["recovery"])]:
                model = GridSearchCV(
                    make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler(), Ridge()),
                    {"ridge__alpha": [.1, 1, 10, 100]},
                    cv=KFold(4, shuffle=True, random_state=501), scoring="neg_mean_absolute_error")
                model.fit(train[columns], train[label])
                errors[name] = abs(test[label] - model.predict(test[columns]))
            row.update({name: float(err.mean()) for name, err in errors.items()})
            if year == 2025:
                row["training_players"] = len(train)
                row["omit_one_test_player"] = {}
                for name, gain in {
                    "traditional_vs_mean": errors["training_mean"] - errors["traditional"],
                    "recovery_vs_traditional": errors["traditional"] - errors["with_recovery"],
                }.items():
                    omitted = (gain.sum() - gain) / (len(gain) - 1)
                    row["omit_one_test_player"][name] = [float(omitted.min()), float(omitted.max())]
            rows.append(row)
    return {"rookie_plays_with_xyac": len(eligible),
            "eligible_players_by_class": {int(k): int(v) for k, v in players.groupby("draft_year").size().items()},
            "by_class": rows}


def run(root):
    players = pd.read_csv(root / "players.csv").set_index("nfl_id", verify_integrity=True)
    cohort = players[players.nfl_position.eq("WR") & players.draft_year.between(2023, 2025)]
    combine = pd.read_csv(root / "combine_results.csv").set_index("nfl_id", verify_integrity=True)
    if not cohort.draft_year.eq(combine.draft_year.reindex(cohort.index)).all():
        raise ValueError("Missing Combine matches or inconsistent draft years")
    plays, counts = outcomes(root, cohort)
    summaries, audits, coverage = [], {}, {}
    for angle in [25, 35, 45]:
        movement, audits[angle] = features(root, cohort, angle, audit=angle == 35)
        x = combine[TRAD].join(movement, validate="one_to_one")
        if angle == 35:
            recovery_check = rookie_recovery(plays, cohort, x)
            out_plays = plays[plays.route_ran.astype("string").str.strip().str.upper().eq("OUT")]
            route_check = rookie_recovery(out_plays, cohort, x, min_catches=5, forward_only=True)
            speed_out, _ = features(root, cohort, 35, drills={
                "SPEED_OUT_ROUTE_LEFT", "SPEED_OUT_ROUTE_RIGHT", "SPEED_OUT_LEFT", "SPEED_OUT_RIGHT"
            })
            route_check["matched_drill"] = rookie_recovery(
                out_plays, cohort, combine[TRAD].join(speed_out), min_catches=5, forward_only=True)
        coverage[angle] = x.loc[cohort.index, TRACK].notna().sum().to_dict()
        for window in ["all", "rookie"] if angle == 35 else ["all"]:
            sample = plays if window == "all" else plays[plays.rookie]
            stats = sample.groupby("nfl_id").yards_after_catch.agg(receptions="size", yac="mean")
            for threshold in [10, 20, 30] if angle == 35 else [20]:
                table = stats[stats.receptions.ge(threshold)].join(x, validate="one_to_one").sort_index()
                error = evaluate(table)
                gain = error.traditional_ridge - error.tracking_ridge
                # Descriptive resampling of fixed out-of-fold player errors.
                rng = np.random.default_rng(501)
                samples = rng.choice(gain.to_numpy(), (4000, len(gain)), replace=True).mean(axis=1)
                summaries.append(dict(window=window, threshold=threshold, angle=angle,
                                      players=len(table), receptions=int(table.receptions.sum()),
                                      **error.mean().to_dict(), gain=float(gain.mean()),
                                      descriptive_interval=np.quantile(samples, [.025, .975]).tolist()))
    return dict(cohort=len(cohort), outcome_flow=counts, tracking_audit=audits,
                coverage=coverage, comparisons=summaries, recovery_check=recovery_check,
                route_check=route_check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = run(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
