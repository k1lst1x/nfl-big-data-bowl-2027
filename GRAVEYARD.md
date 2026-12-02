# Graveyard — Refuted Hypotheses, Artifacts, and Closed Branches

Entries here failed the Blind Gate or Scientific Judge and must **not** be re-proposed unless the underlying measurement flaw is explicitly fixed.

## 1. Whole-Clip Pooled `SKILL_DRILLS_WR` Median `recovery` -> Raw YAC (`main` baseline)
- **Status:** `DEAD_END` (documented negative result)
- **Why it failed:**
  1. `analysis.py:features()` pooled 15 mechanically unrelated WR drills (`GO_ROUTE_RIGHT`, `GAUNTLET_DRILL`, `COMEBACK_ROUTE_RIGHT`, `CURL_ROUTE_RIGHT`, `SLANT_ROUTE_LEFT`, etc.) into a single player median.
  2. In `GAUNTLET_DRILL` (51 of 78 repeatability pairs), `argmax(turns)` fired at `>= 90%` forward progress (99/102 attempts `>= 95%`), capturing post-catch exit/jog-off rather than a route break (`r = 0.16` between attempts).
  3. On `45` WRs (`3,764` receptions), adding tracking worsened pooled 10×5-fold CV raw YAC MAE (`1.248 -> 1.255`, training mean `1.244`). On `34` rookie WRs (`1,406` receptions) for `YAC - xYAC`, recovery improved 2025 MAE by `< 0.001` (`0.533 -> 0.532`) and worsened 2023 and 2024; 2026 nflverse gain (`+0.016`) stayed below the `0.05` threshold and lost to mean baseline (`1.174` vs `1.179`) when player overlap was removed.

## 2. Combine Telemetry Pitfalls Identified in Audit (`F0`)
- **2023–2024 Spatial Quantization vs 2025 Precision:** In `combine_tracking.csv`, `x, y` in 2023 and 2024 are quantized to `1/30`–`0.1` yd steps (`dx_q01 = 0.03333`), whereas 2025 has smooth float coordinates (`dx_q01 = 0.00185`). Naive frame-to-frame finite differences have ~2× larger step error in 2023–2024 (`median |raw_speed - s| = 0.120–0.124` vs `0.067` in 2025). Never use unsmoothed 1-frame acceleration or jerk across years without within-year normalization and permutation checking.
- **`BALL` Tracking Coverage Trap:** `entity_type == "BALL"` (`32,095` rows) exists **only in 2025** (`0` rows in 2023 and 2024) and has `0` rows in `GAUNTLET_DRILL`, `POST_CORNER_ROUTE_LEFT`, and `SPEED_OUT_LEFT`. Do not build a cross-year 2023–2025 segmentation pipeline that depends on `BALL` rows.
- **Cross-Year Drill Layout Drift:**
  - `SLANT_ROUTE_LEFT` shrinks from `4.5s / 20.9yd` (2023) and `4.2s / 20.7yd` (2024) to `2.7s / 10.6yd` (2025).
  - `COMEBACK_ROUTE_RIGHT` expands from `5.0–5.2s / ~18.2yd` (2023–2024) to `6.9s / 25.6yd` (2025).
  - `SPEED_OUT_LEFT` (2024 only) vs `SPEED_OUT_ROUTE_LEFT` (2023 & 2025).
  - Consistent 2023–2025 WR route layouts (`dur`, `x_span`, `y_span`, `s_end`): `DAGGER_ROUTE_LEFT`, `SLOT_STRIKE_ROUTE_LEFT`, `SLOT_SAIL_ROUTE_RIGHT`, `CURL_ROUTE_RIGHT` (minor 2024 x_span shift), `GAUNTLET_DRILL`, `GO_ROUTE_RIGHT`.

## 3. Blind-Gate Measurement Artifacts & Non-Repeatable Drill Metrics (`F1`)
- **`GAUNTLET_DRILL` `core_max_ang`:** Raw cross-year Spearman `r = +0.502` collapsed to **`r = -0.054` within-year** once 2023–2024 quantization vs 2025 precision was removed (`n = 93` paired attempts).
- **`DB BACK_PEDAL` `core_peak_a`:** Raw Spearman `r = +0.711` collapsed to **`r = +0.037` within-year** (`n = 119` pairs).
- **`OL PASS_RUSH_DROP` `full_peak_s`:** Full-clip peak (`r = +0.574`) captured post-drill jog-off; core active phase fell to `r = +0.198` (`core_mean_s` `r = +0.036`, `n = 118` pairs).
- **`FORTY_YARD_DASH` `s_10` vs Top Gear:** `s_10` repeatability (`r = 0.673`, median gap `0.253 yd/s`) and `s_0_10_mean` (`r = 0.814`, Kruskal–Wallis year drift `p < 0.001`) are far noisier than flying/top-gear velocity (`s_peak95_40` `r = 0.981`, `s_20_40` `r = 0.985`, `r_pearson = 0.992`).
- **WR Route-Break Cross-Drill Convergence:** After within-`(drill_name, draft_year)` z-scoring across `CURL`, `COMEBACK`, `DAGGER`, and `SLOT_STRIKE`, `braking_drop`, `speed_retention`, `exit_accel`, and `peak_ang_rate` dropped to `~ -0.25..+0.15`. Only pre-break **`stem_peak`** transferred across drills (`CURL–COMEBACK r = +0.390`, `CURL–SLOT r = +0.376`, `CURL–DAGGER r = +0.369`, all `p < 0.001`).

## 4. Refuted WR Combine -> Box-Score, Separation, and Playing-Time Hypotheses (`F2` & `F3`)
- **Route-Break Metrics (`CURL`, `COMEBACK`, `DAGGER`, `SLOT_STRIKE`, `GAUNTLET`) -> Separation & Excess YAC:** Controlling for context-only Separation Over Expected (`SOE`, OOF `R² = 0.2673` on `30,566` routes), `man_soe`, `brk_soe`, and `excess_yac`, all Tier-2 Judge checks failed (`perm_p = 0.125–0.830`, `gain = -0.0056..+0.0028`).
- **Route-Break Metrics -> Post-Catch Burst:** On cached WR game tracking (`82` WRs, `3,353,585` frames), `post_catch_burst` (`perm_p = 0.335`) and `s_post_1s_max` (`perm_p = 0.215`) failed the Judge. Note also that `ingame_max_s_p90` did not correlate with `raw_yac` (`r = +0.145, p = 0.341`) or `excess_yac` (`r = -0.080, p = 0.599`).
- **`FORTY_YARD_DASH_peak_z` -> WR Target Rate, Cushions, & Box-Score Yards:** All failed Tier-2 Judge (`avg_cushion` `perm_p = 0.180`, `go_cushion` `0.695`, `go_sep` `0.215`, `man_vert_sep` `0.325`, `deep_tgt_rate` `0.285`, `explosive_rate` `0.540`, `avg_pass_len` `0.175`, `mean_rec_yds` `0.215`, `target_rate` `0.260`, `career_offensive_snaps` `0.775`, `rookie_routes` `0.530`).
- **Exposure Artifact Caught (`go_peak_z + gauntlet_mean_z` -> Career Snaps):** Without `draft_year` controls, `career_offensive_snaps` gave `perm_p = 0.025`. Adding `draft_year` controls (`n = 97`) flipped `gain` negative/null: `career_offensive_snaps` `gain = -4.7552` (`perm_p = 0.0650`), `career_snaps_yr_z` `gain = +0.0010` (`perm_p = 0.0700`), `rookie_routes` `gain = -0.3847` (`perm_p = 0.0850`). Closed!

## 5. Refuted Non-WR Positional Fronts (`F4`)
- **DL `PASS_RUSH_DRILL` -> `get_off` / `pressure_rate`:** Both all-DL (`n = 82`) and EDGE (`n = 45`) failed (`perm_p = 0.515–0.970`).
- **DL `RUN_THE_HOOP_DRILL` -> `get_off` / `pressure_rate` / `career_defensive_snaps`:** All failed (`n = 45–109`, `perm_p = 0.715–0.930`).
- **OL `PASS_RUSH_DROP` -> `pressure_allowed_rate`:** Failed (`n = 74`, `perm_p = 0.650`).
- **DB `BACK_PEDAL` -> `ingame_s_p90` / `db_cushion`:** Failed (`n = 74–76`, `perm_p = 0.965` / `0.240`).
- **DB `FORTY_YARD_DASH` `f40_peak95_yrz` -> Top-5% Game Speed & Man-Coverage Speed:** Failed (`DB s_p95` `n = 58`, `perm_p = 0.2400`, `partial_r = +0.083, p = 0.537`; `DB man_s_p95` `n = 57`, `perm_p = 0.2150`, `partial_r = +0.125, p = 0.354`). Reactive defensive coverage speed is scheme- and matchup-driven rather than top-gear Combine limited.
- **WR Horizontal/Short-Break Routes & 10–30 yd Phase (Discriminant Negative Controls):** On WRs, `f40_peak95_yrz` fails on horizontal routes (`SLANT`/`IN`/`OUT`/`CURL`/`HITCH`/`CROSS`, `n = 64`, `gain = +0.0001`, `perm_p = 0.3550`), and the mid-dash `10–30 yd` split (`f40_s10_30_yrz`, `n = 62`) fails on vertical routes (`gain = -0.0006`, `perm_p = 0.1950`, `partial_r = +0.180, p = 0.1608`).
- **Isolated TE (`n = 24`, `n_vert >= 10`):** Positive direction (`gain = +0.0086`, `partial_r = +0.154`), but non-significant standalone (`perm_p = 0.1640`, `partial_p = 0.473`). Primary study focuses cleanly on Wide Receivers (`WR`) while reporting `WR + TE` pooling (`n = 87`, `perm_p = 0.0040`) transparently as a secondary robustness check.

