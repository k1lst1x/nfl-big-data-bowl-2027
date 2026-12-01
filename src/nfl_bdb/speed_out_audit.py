"""Audit same-player Speed Out repeatability using only Combine tracking."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def measure(group):
    group = group.sort_values("time")
    xy = group[["x", "y"]].to_numpy()
    dt = group.time.diff().dt.total_seconds().to_numpy()[1:]
    if len(group) < 12 or not np.isfinite(xy).all() or not np.all((dt >= .075) & (dt <= .125)):
        return None
    velocity = (xy[3:] - xy[:-3]) / np.convolve(dt, np.ones(3), "valid")[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    if speed.max() > 13 or speed.max() < 3:
        return None
    before, after = velocity[:-6], velocity[6:]
    cosine = (before * after).sum(axis=1) / np.maximum(speed[:-6] * speed[6:], 1e-9)
    angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    eligible = (angles >= 35) & (speed[:-6] >= 3) & (speed[6:] >= 3)
    if not eligible.any():
        return None
    strongest = np.argmax(np.where(eligible, angles, -np.inf))
    persistent = np.flatnonzero(np.convolve(eligible.astype(int), np.ones(3), "valid") == 3) if len(eligible) >= 3 else []
    if len(persistent) == 0:
        return strongest, None, speed
    return strongest, persistent[0] + 1, speed


def agreement(values):
    if not values:
        return None
    first, second = np.asarray(values).T
    gaps = abs(first - second)
    leave_one_out = [float(np.median(np.delete(gaps, i))) for i in range(len(gaps))] if len(gaps) > 1 else []
    return dict(pairs=len(first), median_gap=float(np.median(gaps)),
                omit_one_median_gap_range=[min(leave_one_out), max(leave_one_out)] if leave_one_out else None,
                pearson=float(np.corrcoef(first, second)[0, 1])
                if len(first) >= 3 and min(first.std(), second.std()) > 0 else None)


def run(root):
    players = pd.read_csv(root / "players.csv")
    wr = players[players.nfl_position.eq("WR") & players.draft_year.between(2023, 2025)]
    frames = pd.read_csv(root / "combine_tracking.csv",
                         usecols=["nfl_id", "event_id", "draft_year", "entity_type",
                                  "drill_name", "attempt", "time", "x", "y"])
    frames = frames[frames.nfl_id.isin(wr.nfl_id) & frames.entity_type.eq("PLAYER")
                    & frames.drill_name.isin(["SPEED_OUT_LEFT", "SPEED_OUT_ROUTE_LEFT",
                                              "SPEED_OUT_RIGHT", "SPEED_OUT_ROUTE_RIGHT"])]
    frames = frames[frames.draft_year.eq(frames.nfl_id.map(wr.set_index("nfl_id").draft_year))]
    frames["time"] = pd.to_datetime(frames.time, errors="coerce")
    results = []
    for drill, subset in frames.groupby("drill_name"):
        raw_pairs, matched, original = 0, [], []
        for _, player in subset.groupby("nfl_id"):
            attempts = player[["attempt", "event_id"]].dropna().drop_duplicates()
            attempts = attempts.sort_values(["attempt", "event_id"]).drop_duplicates("attempt")
            if len(attempts) < 2:
                continue
            raw_pairs += 1
            reps = [measure(player[player.event_id.eq(event)]) for event in attempts.event_id.iloc[:2]]
            if any(rep is None or rep[1] is None for rep in reps):
                continue
            for column, pairs in [(0, original), (1, matched)]:
                pair = []
                for rep in reps:
                    start, speed = rep[column], rep[2]
                    pair.append(speed[start + 6] - speed[start:start + 7].min())
                pairs.append(pair)
        results.append(dict(drill=drill, available_pairs=raw_pairs,
                            strongest_turn=agreement(original), first_sustained_turn=agreement(matched)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    print(json.dumps(run(parser.parse_args().data_dir), indent=2))
