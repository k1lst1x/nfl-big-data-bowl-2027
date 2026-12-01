# External-season YAC validation results

Protocol frozen at commit `78ef3ee` before scoring. The test covers weeks 1–12 of 2026 and includes 20 players and 770 catches. Both variants use exactly the same test players.

| Training set | Players | Catches | Test identity overlap | Mean baseline MAE | Traditional MAE | With recovery MAE | Recovery gain | Omit-one test-player range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical pooled | 45 | 3,764 | 20 | 1.158696 | 1.124281 | 1.108409 | 0.015872 | 0.011235 to 0.022115 |
| Player-disjoint | 25 | 1,669 | 0 | 1.174061 | 1.189873 | 1.178963 | 0.010910 | 0.008283 to 0.015338 |

All errors and gains are yards per catch, averaged equally over players. Both Ridge variants chose alpha 100 in both training sets. The omission range holds fitted forecasts fixed. The primary gain is below the protocol's 0.05 threshold. In the player-disjoint analysis, the mean baseline had the lowest MAE.

## Reproduce

Use the official competition files and the exact nflverse snapshots recorded below. The upstream release URLs may serve revised files.

```bash
PYTHONPATH=src python -m nfl_bdb.external_2026 \
  --data-dir /path/to/official/csvs \
  --player-ids /path/to/players.parquet \
  --pbp /path/to/play_by_play_2026.parquet
```

- [2026 play-by-play release](https://github.com/nflverse/nflverse-data/releases/tag/pbp), snapshot updated 2026-12-01 10:01:49 UTC. SHA-256 `a1ac625b5bc388f495837f4dd2b55e8479e2f1d4a50ba5fd26153c25476f8f5a`.
- [Player ID mapping release](https://github.com/nflverse/nflverse-data/releases/tag/players). SHA-256 `6b833d40d9518a5cf5cf94b5c462a83c2aca519528740ba2956a8de9823551f0`.

The inputs were kept outside Git. The official-data Kaggle notebook remains the primary analysis. The external check runs separately with the snapshots above.
