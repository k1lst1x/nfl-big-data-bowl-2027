"""Evaluate the frozen external-season raw YAC protocol."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nfl_bdb.analysis import TRAD, features, outcomes


def player_table(plays, predictors):
    table = plays.groupby("nfl_id").yards_after_catch.agg(catches="size", yac="mean")
    table = table.join(predictors, validate="one_to_one")
    return table[table.catches.ge(20) & table.recovery.notna()].sort_index()


def score(train, test):
    errors = {"mean_baseline": (test.yac - train.yac.mean()).abs()}
    alphas = {}
    for name, columns in [("traditional", TRAD), ("with_recovery", TRAD + ["recovery"])]:
        pipeline = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                 StandardScaler(), Ridge())
        fit = GridSearchCV(pipeline, {"ridge__alpha": [.1, 1, 10, 100]},
                           cv=KFold(4, shuffle=True, random_state=501),
                           scoring="neg_mean_absolute_error").fit(train[columns], train.yac)
        errors[name] = (test.yac - fit.predict(test[columns])).abs()
        alphas[name] = fit.best_params_["ridge__alpha"]
    gain = errors["traditional"] - errors["with_recovery"]
    omitted = (gain.sum() - gain) / (len(gain) - 1)
    return dict(training_players=len(train), training_catches=int(train.catches.sum()),
                overlap=len(train.index.intersection(test.index)),
                mae={k: float(err.mean()) for k, err in errors.items()}, alpha=alphas,
                recovery_gain=float(gain.mean()),
                omit_one_range=[float(omitted.min()), float(omitted.max())])


def run(root, player_ids, pbp):
    pbp_sha256 = hashlib.sha256(pbp.read_bytes()).hexdigest()
    ids_sha256 = hashlib.sha256(player_ids.read_bytes()).hexdigest()
    if pbp_sha256 != "a1ac625b5bc388f495837f4dd2b55e8479e2f1d4a50ba5fd26153c25476f8f5a":
        raise ValueError("Play-by-play file does not match the frozen 2026 snapshot")
    if ids_sha256 != "6b833d40d9518a5cf5cf94b5c462a83c2aca519528740ba2956a8de9823551f0":
        raise ValueError("Player ID file does not match the frozen 2026 snapshot")
    players = pd.read_csv(root / "players.csv").set_index("nfl_id", verify_integrity=True)
    cohort = players[players.nfl_position.eq("WR") & players.draft_year.between(2023, 2025)]
    ids = pd.read_parquet(player_ids, columns=["nfl_id", "gsis_id"]).dropna().drop_duplicates()
    ids["nfl_id"] = pd.to_numeric(ids.nfl_id, errors="coerce")
    ids = ids[ids.nfl_id.isin(cohort.index)]
    if len(ids) != len(cohort) or not (ids.nfl_id.is_unique and ids.gsis_id.is_unique):
        raise ValueError("Expected a complete one-to-one cohort ID mapping")
    columns = ["season", "week", "season_type", "game_id", "play_id", "receiver_player_id",
               "complete_pass", "play_type", "lateral_reception", "desc", "yards_after_catch"]
    future = pd.read_parquet(pbp, columns=columns)
    future = future[future.season.eq(2026) & future.week.between(1, 12)
                    & future.season_type.eq("REG") & future.complete_pass.eq(1)
                    & future.play_type.eq("pass") & future.lateral_reception.eq(0)
                    & ~future.desc.str.contains(r"\blateral(?:s|ed)?\b", case=False, na=False)
                    & np.isfinite(future.yards_after_catch)]
    future = future.merge(ids, left_on="receiver_player_id", right_on="gsis_id", validate="many_to_one")
    if future.duplicated(["game_id", "play_id", "nfl_id"]).any():
        raise ValueError("Duplicate 2026 reception keys")
    historical, _ = outcomes(root, cohort)
    movement, _ = features(root, cohort, 35)
    combine = pd.read_csv(root / "combine_results.csv").set_index("nfl_id", verify_integrity=True)
    predictors = combine[TRAD].join(movement[["recovery"]], validate="one_to_one")
    train, test = player_table(historical, predictors), player_table(future, predictors)
    if (len(test), int(test.catches.sum())) != (20, 770):
        raise ValueError("The 2026 snapshot differs from the frozen coverage audit")
    return dict(test_players=len(test), test_catches=int(test.catches.sum()),
                pbp_sha256=pbp_sha256, ids_sha256=ids_sha256,
                primary=score(train, test), player_disjoint=score(train.drop(test.index, errors="ignore"), test))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data-dir", "player-ids", "pbp"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.data_dir, args.player_ids, args.pbp), indent=2))
