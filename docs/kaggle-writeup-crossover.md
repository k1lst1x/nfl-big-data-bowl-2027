# The 15-Yard Crossover: Top-Gear Vertical Speed Beyond the 40-Yard Stopwatch & Rescuing Opt-Outs

**Competition Track:** NFL Big Data Bowl 2027 | **Cohort:** 2023–2025 NFL Draft Classes (`106` WRs, `34,889` regular-season route plays)

## 1. Scouting Problem: Why 40-Yard Stopwatches Misread Vertical Speed
Every spring, wide receivers leave the NFL Scouting Combine stamped by a single stopwatch time. Yet a `4.45s` or `4.39s` 40-yard dash sums two distinct physical phases: stance reaction and early drive (`0–10` yards, ~`34%` of total dash time) versus true peak velocity (`20–40` yards downfield). On NFL vertical routes (`GO`, `POST`, `CORNER`)—where targets average `24.27` air yards and `+0.295` EPA/target (`n = 1,569`) versus `6.72` yards and `+0.123` EPA/target on non-vertical targets (`n = 4,864`)—only top-end speed challenges coverage vertically. Complicating evaluation further, `10` of `106` draft-eligible WRs opted out of the official 40-yard dash (`Jaxon Smith-Njigba`, `Quentin Johnston`, `Puka Nacua`, `Jack Bech`, `Tahj Washington`, `Jake Bobo`, etc.), and `3` more (`Tyler Scott`, `Jalen Wayne`, `Anthony Gould`) lost 40-yard tracking rows.

Rather than pooling drills or mining route-break proxies, we enforced a **two-tier anti-p-hacking Scientific Judge** across 2023–2025 draft classes (`WR`, `TE`, `DB`, `OL`, `DL`). After rejecting `15+` unviable branches, two Combine tracking signals survived strict player-grouped CV, draft-capital controls, and `499` within-year permutations:
1. **Late-Phase 10 Hz Peak Velocity (`f40_max_sm`):** A `0.3s`-smoothed trajectory peak speed cleanly outperforms `forty` + `ten_yd_split` at predicting NFL vertical-route speed (`vert_s_p90` on `GO`/`POST`/`CORNER`; `partial r = +0.437, p = 0.0004, perm_p = 0.0080`).
2. **`GO_ROUTE_RIGHT` Opt-Out Bridge (`go_max_sm`):** Live football route speed correlates directly with 40-yd peak velocity (`OOF r = 0.4677`), reduces nested CV MAE by **`13.9%`** on WRs missing 40-yd tracking, and reaches **`-11.8%` MAE (`perm_p = 0.0020`)** with positive gains in all three held-out draft classes when combined with `FORTY_YARD_DASH`.

---

## 2. Two-Tier Scientific Judge & Combine Telemetry Audit
In **Tier 1 (Blind Combine Gate)**, conducted before touching NFL game files, three measurement pitfalls invalidated naive multi-year analyses:
- **Spatial Quantization Drift (`2023–2024` vs. `2025`):** Coordinate precision steps in `0.03333 yd` increments during `2023–2024` (`dx_q01`) versus smooth `0.00185 yd` floats in `2025`. Single-frame differences inflate speed error (`0.1200–0.1235 yd/s` vs `0.0671`), faking cross-year angular/acceleration repeatability (`GAUNTLET core_max_ang`: `+0.502` raw -> **`-0.054` within-year**; `DB BACK_PEDAL core_peak_a`: `+0.711` -> **`+0.037`**).
- **`BALL` Coverage & Route Drift:** All `32,095` `BALL` frames exist only in `2025` (`0` in `2023–2024`), while `SLANT_ROUTE_LEFT` shrinks `4.50s / 20.93 yd` (`2023`) to `2.70s / 10.57 yd` (`2025`) and `COMEBACK_ROUTE_RIGHT` expands (`5.20s` -> `6.90s`). Only `FORTY_YARD_DASH`, `GO_ROUTE_RIGHT`, and `GAUNTLET_DRILL` retain uniform `2023–2025` layout.

A **`0.3s` central velocity smoother** eliminates quantization noise (`f40_max_sm` WR medians: `11.112`, `11.112`, `11.106 yd/s`, Kruskal–Wallis `p = 0.9606`) while isolating `36.3%` variance unseen by traditional Combine metrics (`R² = 0.6370` within WRs):

| Tier-1 Combine Feature | Attempt Pairs | Spearman `r` | Year Drift `KW p` | Trad `R²` (WR) | Blind Gate Verdict |
|---|---|---|---|---|---|
| `GAUNTLET` `core_max_ang` (within-yr) | `93` | `-0.054` | artifact | — | **Fail (Quantization artifact)** |
| `DB BACK_PEDAL` `core_peak_a` (within-yr) | `119` | `+0.037` | artifact | — | **Fail (Quantization artifact)** |
| `FORTY` `s_0_10_mean` (`0–10 yd`) | `373` | `+0.732` | `<0.0001` | `-0.097` | **Fail (Start-phase year drift)** |
| `GO_ROUTE_RIGHT` `max_sm` (WR) | `7` | **`+0.821`** | `0.2412` | `0.061` | **Pass (Unseen opt-out signal)** |
| `FORTY` `max_sm` (`0.3s` peak) | `375` | **`+0.980`** | **`0.9606`** | `0.637` | **Pass (`36%` unseen variance)** |
| `FORTY` `s_20_40` (Flying `20–40 yd`) | `212` | **`+0.985`** | `0.7833` | `0.719` | **Pass (Top-end cruise speed)** |

*Table 1: Blind Tier-1 Combine audit conducted strictly without NFL game outcomes.*

![Figure 1: Blind Combine Gate and Late-Phase Gradient](figures/bdb_fig1_audit_and_phase_gradient.png)

In **Tier 2 (Strict NFL Judge)**, each feature must improve `5x5` repeated player-CV MAE over a Control Ridge baseline (`combine_height`, `combine_weight`, `forty`, `ten_yd_split`, `vertical`, `broad_jump`, `draft_overall_pick`, plus `draft_year`) across Leave-One-Draft-Class-Out and `499` within-year permutations:

| Evaluation Model / Discriminant Check | `N` | Ctrl MAE | +Track MAE | MAE Gain | Perm `p` | Partial `r` (`p`) | Verdict |
|---|---|---|---|---|---|---|---|
| WR Vertical Speed `<- f40_s_10_30_yrz` (`10–30 yd`) | `62` | `0.2226` | `0.2228` | `-0.0002` | `0.140` | `+0.184` (`0.153`) | **Discriminant Fail** |
| WR Horizontal Routes `<- f40_max_sm_yrz` | `64` | `0.2256` | `0.2267` | `-0.0011` | `0.430` | `+0.039` (`0.758`) | **Discriminant Fail** |
| WR Vertical Speed `<- f40_s_15_35_yrz` (`15–35 yd`) | `62` | `0.2226` | `0.2166` | `+0.0060` | **`0.022`** | `+0.305` (`0.016`) | **Pass** |
| WR Vertical Speed `<- f40_s_20_40_yrz` (`20–40 yd`) | `60` | `0.2353` | `0.2239` | **`+0.0114`** | **`0.018`** | `+0.312` (`0.015`) | **Pass** |
| WR Vertical Speed `<- f40_max_sm` (Raw `yd/s`) | `62` | `0.2226` | `0.2104` | **`+0.0122`** | **`0.016`** | `+0.392` (`0.0016`) | **Pass** |
| WR Vertical Speed `<- f40_max_sm_yrz` | `62` | `0.2226` | `0.2056` | **`+0.0169`** | **`0.008`** | **`+0.437` (`0.0004`)** | **Pass** |
| WR Vertical Speed `<- go_max_sm_yrz` | `61` | `0.2488` | `0.2433` | `+0.0055` | **`0.028`** | `+0.262` (`0.042`) | **Pass (All 3 classes +)** |
| **WR Vertical Speed `<- 40 + GO_ROUTE` Combined** | **`55`** | **`0.2413`** | **`0.2128`** | **`+0.0285`** | **`0.002`** | — | **Pass (`-11.8%` MAE)** |
| Pass-Catchers (`WR + TE`, `n_vert >= 15`) `<- f40_max_sm` | `87` | `0.2178` | `0.2053` | `+0.0124` | **`0.004`** | `+0.298` (`0.005`) | Secondary Robustness |

*Table 2: Tier-2 NFL Translation Judge (`vert_s_p90` in `yd/s` on `>= 20` vertical routes for WRs; mean baseline `0.2737` for `n=62` and `0.2845` for `n=55`).*

**Figure 1B** demonstrates exact **biomechanical specificity**: predictive power climbs monotonically down the dash (`10–30 yd` `p = 0.140` -> `15–35 yd` `p = 0.022` -> `20–40 yd` `p = 0.018` -> peak `p = 0.008`), whereas short/horizontal routes (`SLANT`, `IN`, `OUT`, `CURL`, `HITCH`, `CROSS`, `n = 64`) show zero gain (`perm_p = 0.430`). In games, faster WR vertical speed (`vert_s_p90`) directly matches deeper vertical target depth (`Spearman r = +0.327, p = 0.0061`, `n = 69`).

---

## 3. Biomechanical Mechanism: The 15-Yard Crossover
To isolate mechanism without target leakage, we split complete WRs (`n = 62`) into quartiles using **out-of-fold Combine peak residuals** (`f40_max_sm` minus Ridge prediction from `forty` and `ten_yd_split`).

![Figure 2: Velocity Profiles by Residual Quartile and Case Studies](figures/bdb_fig2_mirage_vs_fifth_gear.png)

- **The 15-Yard Crossover (Figure 2A):** `Q1 (Stopwatch Mirage)` averages a *faster* official 40 (`4.434s` vs `Q4`'s `4.452s`) and identical `10`-yard split (`1.531s` vs `1.531s`), actually leading at `5` (`7.337` vs `7.236 yd/s`) and `10 yards` (`9.108` vs `8.998 yd/s`). Both curves cross at `15 yards` (`9.833` vs `9.843 yd/s`), after which `Q4` accelerates away (`11.347` vs `11.018 yd/s` peak) and plays NFL vertical routes **`+0.44 mph` faster (`18.94` vs `18.51 mph`)**.
- **Same Stopwatch, Different Player (Figure 2B & Figure 3A):**
  - Both ran `4.39s` (`1.51s` vs `1.52s` splits): `Isaiah Bond` (`+0.459 yd/s` OOF residual) climbs to `11.784 yd/s` and plays vertical stems at **`19.65 mph`** (`168` routes); `Ladd McConkey` (`-0.319 yd/s`) wins early acceleration (`9.301` at `10 yd` vs Bond's `8.976`) before plateauing at `11.001 yd/s` (**`18.33 mph`**, `208` routes).
  - Both ran `4.45s`: `Jermaine Burton` (`+0.243 yd/s`) hits `11.389 yd/s` (**`19.57 mph`** NFL) while `Rome Odunze` (`-0.265 yd/s`) tops out early at `10.889 yd/s` (**`18.09 mph`** NFL). Meanwhile, late-round `Jalen Brooks` (`4.69s`, `#244`, `+0.287 yd/s` OOF residual) translates to **`19.13 mph`**.

![Figure 3: Scouting Map and Draft-Class Holdout Generalization](figures/bdb_fig3_scouting_residuals.png)

Adding both `f40_max_sm_yrz` and `go_max_sm_yrz` (`Figure 3B`, `n = 55`) reduces nested MAE by `11.8%` over controls (`0.2413 -> 0.2128 yd/s`, `perm_p = 0.0020`) and improves held-out error in **every draft class** (`2023: +0.0011`, `2024: +0.0674`, `2025: +0.0312 yd/s`).

---

## 4. Rescuing 40-Yard Opt-Outs & Audited Dead Ends
Of the `10` WRs missing official 40-yard times, `9` ran `GO_ROUTE_RIGHT`—the sole on-field WR drill tracking top-gear sprint speed (`Spearman r = +0.444, p < 0.0001`; Ridge OOF `r = 0.4677`, `MAE = 0.2080 yd/s`, `n = 85`). By contrast, `DAGGER`, `CURL`, and `SLOT_STRIKE` peaks are unrelated to 40 speed (`r = -0.101` to `+0.080`).

![Figure 4: Opt-Out Bridge via GO_ROUTE_RIGHT](figures/bdb_fig4_optout_bridge.png)

Training the `GO_ROUTE_RIGHT -> f40_max_sm` bridge strictly inside each CV fold (**Figure 4**) expands evaluation to `n = 68` WRs (`0.2260 -> 0.2083 yd/s`) and **cuts MAE by `13.9%` (`0.2811 -> 0.2420 yd/s`)** on the `n = 6` WRs missing 40-yd tracking:
- **`Puka Nacua` (`2023`, `#177`):** Opted out of the 40, posted `10.565 yd/s` on `GO_ROUTE_RIGHT` (**1st** among official 40-yd opt-outs, **2nd** overall missing tracking behind `Tyler Scott`'s `10.571`), and averaged `18.53 mph` over `311` NFL vertical routes.
- **`Quentin Johnston` (`#21`) & `Tahj Washington` (`#241`):** Posted `10.450` and `10.150 yd/s` on `GO_ROUTE_RIGHT` and ran `19.23` and `19.37 mph` in NFL games, whereas **`Jack Bech` (`#58`, `9.914 yd/s`)** and **`Jake Bobo` (UDFA, `9.352 yd/s`)** trailed at `17.17` and `17.66 mph`.

| Audited Refuted Branch (`GRAVEYARD.md`) | Scope (`N`) | Judge Result | Why Closed |
|---|---|---|---|
| Whole-clip `SKILL_DRILLS_WR` recovery -> YAC | `45` WRs | Worsened CV (`1.248 -> 1.255`) | Mixed `15` unrelated drills; `GAUNTLET` turn fired during post-catch jog-off (`>=95%`). |
| WR Route Breaks -> `SOE` / `excess_yac` / Burst | `50–82` WRs | `perm_p = 0.125–0.830` | `braking`/`exit_accel` lacked Tier-1 cross-drill consistency once year drift was removed. |
| `GO` + `GAUNTLET` -> Career Snaps / Rookie Routes | `97` WRs | `gain = -4.76` (`p = 0.065`) | Raw snap link (`p = 0.025`) collapsed immediately once `draft_year` exposure was added. |
| `DL`, `OL`, & `DB` (`PASS_RUSH`, `BACK_PEDAL`, `40`) | `45–109` | `perm_p = 0.215–0.970` | Defensive/trench speeds reflect alignment, leverage, and reaction, not Combine top speed. |

*Table 3: Full log of refuted branches under the two-tier Scientific Judge.*

---

## 5. Actionable Recommendations for NFL Teams
1. **Score Fifth-Gear Residuals Over Stopwatch Labels:** Filter `FORTY_YARD_DASH` through `0.3s`-smoothed peak velocity (`f40_max_sm`) residualized on `(forty, ten_yd_split)` to separate vertical field stretchers (`Bond`, `Hyatt`, `Brooks`, `Horn`) from quick-start horizontal movers (`McConkey`, `Odunze` profiles).
2. **Rescue 40-Yard Opt-Outs via `GO_ROUTE_RIGHT`:** Replace missing-40 scouting blind spots with `go_max_sm`, capturing overlooked vertical speed on Day-3 bargains (`Nacua`) while flagging slower Day-2 profiles (`Bech`).
3. **Align Route Usage & Speed Training:** Deploy `Q4` top-gear athletes on high-value deep stems (`+0.295` EPA/target, `r = +0.327` air-yard link), keep `Q1` quick starters in short/intermediate concepts where 40 top gear has zero effect (`perm_p = 0.430`), and train top-end mechanics past `15 yards`.

*Reproducibility:* Self-contained pipeline in `notebooks/06_fifteen_yard_crossover.ipynb` (assembled from `src/nfl_bdb/{data,judge,speed_translation,figures}.py` and covered by unit tests in `tests/`), using official `2023–2025` competition files without external leakage.
