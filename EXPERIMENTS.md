# Experiments Map — NFL Big Data Bowl 2027 (Research Evolution)

Research log for NFL Big Data Bowl 2027 (`cs501-baseline` preserved at `4b70abe`).

## Protocol & Anti-p-Hacking Judge Rules
Every candidate front must pass **two independent tiers**:
1. **Tier 1 — Blind Combine Measurement Gate (no NFL outcomes accessed):**
   - Telemetry sanity (sampling rate `0.075–0.125s`, year-by-year coordinate quantization check for 2023–2024 vs 2025, `BALL` coverage check, drill layout consistency across 2023–2025).
   - Phase segmentation (`core` route/drill execution separated from initial stand/setup and post-drill jog-off).
   - Within-drill **test–retest reliability** (Spearman $\rho$ and Pearson $r$ across paired attempts where available) AND **non-redundancy** against traditional stopwatch times (`forty`, `ten_yd_split`, `vertical`, `broad_jump`, `height`, `weight`).
2. **Tier 2 — Strict NFL Translation Judge:**
   - Must evaluate on **player-grouped** validation (`GroupKFold` / leave-one-draft-class-out + chronological `2023–2024 -> 2025`).
   - Must compare **Baseline (mean / context-only)**, **Traditional Combine + `draft_overall_pick`**, and **Traditional + `draft_overall_pick` + Tracking** on identical player samples.
   - Must pass **within-year permutation test** (500 shuffles of tracking features within `draft_year`) to rule out 2023/2024 vs 2025 quantization/layout artifacts.
   - Must verify practical, visualizable football meaning (not post-drill jog-off or draft-capital proxy).

---

## Active Research Fronts

| ID | Front | Status | Key Question & Verified Verdict |
|---|---|---|---|
| **F0** | Codebase & Telemetry Audit | `VERIFIED` | `tests/test_analysis.py` added; discovered 2023–2024 spatial quantization (`dx_q01=0.03333` vs `0.00185`), 2025-only `BALL` rows (`32,095` rows), and `SLANT`/`COMEBACK`/`SPEED_OUT` layout drift. |
| **F1** | Blind Combine Core-Phase Reliability (All WR drills + Cross-Position Scan) | `VERIFIED` | Only `FORTY_YARD_DASH` smoothed peak / flying `20–40 yd` (`r = 0.980–0.985`, `kw_year_p = 0.78–0.96`, `R²_trad = 0.62–0.64` within WRs) and `GO_ROUTE_RIGHT` (`r = 0.821`, `kw_year_p = 0.241`) pass Tier-1 reliability without year artifacts. |
| **F2** | WR In-Game Tracking (`game_tracking_2023..2025.csv`) + YAC/Post-Catch Burst | `REFUTED` | Route-break Combine metrics fail on `excess_yac`, `post_catch_burst` (`perm_p = 0.335`), and `s_post_1s_max` (`perm_p = 0.215`). Logged in `GRAVEYARD.md`. |
| **F3** | WR Separation & Man Coverage (`37,525` routes, 105 WRs) | `REFUTED` | Clean Combine route-break traits fail on `SOE`, `man_soe`, `brk_soe`, `go_sep`, and `man_vert_sep` (`perm_p = 0.125–0.830`). Logged in `GRAVEYARD.md`. |
| **F4** | Cross-Position High-Signal Scan (DL, OL, DB, TE) | `REFUTED` | `DL`, `OL`, `DB` (`s_p95` `perm_p = 0.240`, `man_s_p95` `perm_p = 0.215`, `BACK_PEDAL` `perm_p = 0.965`), and isolated `TE` (`n = 24`, `perm_p = 0.164`) fail standalone Tier-2 thresholds; WR+TE pass-catcher pooling (`n = 87`, `perm_p = 0.004`) is carried primarily by WRs (`partial_r = +0.392–+0.424`). |
| **F5** | **Beyond the Stopwatch:** 40-Yd Top Gear & Go-Route Opt-Out Bridge -> NFL Vertical Speed | `VERIFIED` | Controlling for `forty`, `ten_yd_split`, size, jumps, & `draft_overall_pick`, `f40_max_sm_yrz` predicts WR `vert_s_p90` (`n = 62`, `gain = +0.0169`, `perm_p = 0.0080`, `partial_r = +0.437, p = 0.0004`); combining `40 + GO_ROUTE_RIGHT` (`n = 55`) hits `gain = +0.0285` (`-11.8%` MAE, `perm_p = 0.0020`, positive in 2023/2024/2025); `GO_ROUTE_RIGHT` bridges 40-yd opt-outs (`n = 6` missing-40 `gain = +0.0391`, `-13.9%`). |
