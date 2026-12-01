# Does Combine tracking improve wide receiver YAC forecasts?

## Result

For the primary comparison (45 receivers, 3,764 retained receptions, minimum 20 per player), held-out MAE was **1.244** for the training mean, **1.248** for traditional Ridge, and **1.255** for combined Ridge, in yards per reception. Adding tracking changed traditional-minus-combined MAE by **−0.0075**. A descriptive player resampling interval was **[−0.057, +0.043]**. This resamples fixed out-of-fold errors and does not account for model refitting or shared training folds.

The conclusion is modest. In this cohort the selected tracking features did not consistently improve prediction of raw average YAC. Do not add these measurements to a scouting grade on this result alone. Use the drill trajectories for film review and test a role-adjusted outcome on an independent draft class before making player decisions.

| Comparison | WRs | Training mean | Traditional Ridge | Combined Ridge |
|---|---:|---:|---:|---:|
| Pooled seasons, 10 receptions | 58 | 1.293 | 1.314 | 1.356 |
| Pooled seasons, 20 receptions | 45 | 1.244 | 1.248 | 1.255 |
| Pooled seasons, 30 receptions | 39 | 1.352 | 1.362 | 1.418 |
| Rookie season only, 20 receptions | 34 | 1.341 | 1.389 | 1.428 |

Tracking-only Ridge scored 1.277 in the primary comparison. At 25° and 45° the combined MAEs at the primary reception threshold were 1.251 and 1.243, respectively. The direction of the incremental difference changes across angle settings. The 45° tracking-only score of 1.230 is exploratory because all angle settings were evaluated on the same cohort. Results were also produced for rookie thresholds of 10 and 30.

## Reproduce

The follow-up uses a common set of 34 receivers and 1,406 rookie catches with finite xYAC and at least 20 retained catches per player. Each outer test fold holds out a draft class. The model adds only the recovery feature to the traditional inputs. The raw-YAC control uses exactly the same catches and players. See the Kaggle writeup for class-specific errors. Use both outcome definitions in the presentation to illustrate how the evaluation target changes the baseline comparison.

The 2025 forward test also reports the minimum and maximum paired MAE gain after removing one held-out receiver at a time. It keeps all predictions fixed, so these bounds measure dependence on the test composition. The route feasibility check uses only OUT catches and reports counts for pooled recovery and recovery calculated only from named Speed Out drills. Both require five catches per player. Forward model scoring requires at least eight training and five test players.

```bash
PYTHONPATH=src python -m nfl_bdb.analysis --data-dir /path/to/official/csvs --output outputs/final/results.json
python build_kaggle_notebook.py
```

The builder creates the standalone Kaggle notebook at `notebooks/05_ridge_analysis.ipynb`. Attach the official competition data and run all cells. The notebook reports the filter flow, feature coverage, model comparisons, sensitivity runs and the two-attempt audit. For the writeup, use `docs/kaggle-writeup.md` and embed the two figures in `docs/figures/`. Raw files and downloaded reference notebooks are local ignored outputs.

## Data and analytical decisions

- Join player-play records to games with a many-to-one key and reject duplicate player-play keys. Filter the official 106-player cohort to 2023–2025 regular-season completions, explicit non-nullification and finite receiving yards/YAC. Retain true targets and remove plays with explicit lateral wording. Counts move from 4,034 finite candidate rows to 4,032 targeted rows to 4,019 primary rows. Manual inspection shows that the extra 13 exclusions include original catches followed by a lateral. The rule deliberately removes the entire play because yard attribution can be ambiguous. Zero and negative outcomes are retained.
- The outcome is each player's arithmetic mean of supplied YAC across retained receptions, with equal weight per player in scoring. The threshold conditions on NFL opportunity. Pooled seasons give older draft classes longer follow-up. Rookie-year sensitivity reduces that asymmetry but also reduces sample size. Coverage, routes, catch location, quarterback, and team role can drive observed YAC.
- Group PLAYER frames by player and event. Sort by time and require at least 12 finite coordinate frames, intervals within 75–125 ms, and a peak derived speed of 3–13 yards/s. Derive velocity from coordinate displacement over three intervals. Sprint peak is the 95th percentile of derived speed. Early acceleration is the change in speed over five velocity steps after crossing 2 yards/s, divided by elapsed center time when the recording begins below that speed. It measures acceleration from a recorded threshold and does not estimate acceleration from the official start.
- On WR skill drills, compare headings of velocity windows six samples apart. Select the largest qualifying turn with entry and exit speed at least 3 yards/s. Measure angle in degrees and braking/recovery as speed drops/gains relative to minimum speed between the windows, in yards/s. These are trajectory proxies that can include drill turns besides conventional route breaks. Take the median across available attempts. The primary 35° setting yields peak speed for 93 WRs, acceleration for 92, and cut features for 106. Availability is separate from repeatability.
- Traditional inputs are height (in), weight (lb), official forty (s), vertical (in), and broad jump (in). Identical five-fold player splits repeated ten times compare the training mean and Ridge variants. Each outer training split tunes alpha over 0.1, 1, 10 and 100 with four inner folds. Imputation and scaling are fitted inside the model pipeline on training players. No outcome columns enter the predictor matrix.
- Group sorting costs at most O(T log T) for T tracking rows. With hash joins the reception scan and aggregation take expected O(R + G) for R player plays and G games. Under dense primal Ridge with n players and d features, Q outer splits and k inner folds over a alpha values cost O(Q(ka+1)(nd²+d³)). Batch memory is O(T + R + G + nd + d²) for the analysis, including materialized input tables. The implementation repeats feature extraction for three angle settings.

## Presentation

The within-drill audit used the first two distinct accepted attempts with detected turns, ordered by attempt number and then event ID. It found 78 pairs across 63 WRs. The Gauntlet had 51 pairs (Pearson r = 0.160, median absolute gap = 0.133 yards/s). All other drills had fewer than ten pairs each. The trajectory illustration uses the pair closest to the Gauntlet median gap. Its markers mark the center of the detected turn window.

A separate timing audit assigned each window midpoint to one of three equal thirds of its recording. All 51 pairs fell in the final-third/final-third cell. Within this subset, Pearson r remained 0.160 and the median absolute recovery gap remained 0.133 yards/s. These bins measure recording time. Matching the same movement across attempts requires drill-phase labels. The trajectory and speed illustration uses the largest normalized timing difference.

We also checked where the windows fall along the running line. We estimated the forward axis from displacement between seconds 2 and 5, then projected each trajectory onto that axis. The selected turn centers were beyond 90% of the maximum recorded forward displacement in all 102 attempts, and beyond 95% in 99. This exploratory check uses trajectory geometry and cannot identify the last catch or the official drill boundary. For film review, mark that boundary first, then show whether the selected window falls inside the intended segment before comparing receivers' recovery values.

Could we keep the same detector and simply mask out the end of the recording? We checked every candidate meeting the original 35° turn and 3 yd/s speed gates. None of the 102 paired attempts had a qualifying center before 90% of recorded forward progress. The supplied Gauntlet tracking has player rows and no ball tracks or catch markers. An end mask would therefore leave zero paired measurements under this detector, and the recording cannot identify which turns occur after the last catch. For a comparable recovery measure, coaches would need to tag a specific cut on film or use a drill with a defined cut and check its repeatability before grading players.

![Gauntlet turn window timing audit](figures/wr_gauntlet_phase_audit.png)

A spot check of 10 retained plays sampled with seed 501 found a completed pass to the attributed receiver in every supplied description, including examples with zero and negative YAC. The descriptions corroborate reception attribution; they do not independently reconstruct catch coordinates or verify exact YAC distance.

1. Question — can Combine movement improve YAC forecasts beyond traditional measures?
2. Funnel — 106 WRs → 78 with initial candidate YAC → 45 with 20 retained receptions. Show 3,764 receptions in the primary model comparison.
3. Method — derive sprint and route-turn features from 10 Hz positions. Compare models on the same held-out players.
4. Main chart — report the three primary MAEs. Lower is better. Report the near-zero gain and explain the threshold and rookie-season checks.
5. Recommendation — keep the measurements for drill review and validate on a future cohort with route context before using them for prediction.

## Kaggle notebooks reviewed

The downloaded sources were screened for relevance to WR measurement, outcome construction, evaluation, and presentation. The pipeline implements its own feature and evaluation code.

| Notebook | What carries over to this project |
|---|---|
| [mpwolke](https://www.kaggle.com/code/mpwolke/nfl-big-data-bowl-2027) | File-loading and data-inspection reference. |
| [Dariush Afshar, tracking audit](https://www.kaggle.com/code/dariushafshar/combine-tracking-audit-speed-r-0-95-start-r-0-28) | Treat peak speed and start acceleration as different measurement problems. Cross-check acceleration timing before interpreting it. |
| [Avik Das](https://www.kaggle.com/code/avikdas567/kinematic-translation-of-combine-sensor-dynamics) | Kinematic features should describe drill mechanics. Its specialized curve and geometry models would introduce extra fitting choices for our sample. |
| [Haydon Nazar](https://www.kaggle.com/code/haydonnazar/the-deceleration-weapon-wr-braking-vs-db-recovery) | WR braking motivates examining speed through a turn. Its DB recovery comparison addresses a different outcome. |
| [Jek Iwan Taufik](https://www.kaggle.com/code/jek1wantaufik/combine-movement-to-nfl-performance) | Player-level joins, position audit and expected YAC offer useful follow-up checks. |
| [Nathan Jacob, starter](https://www.kaggle.com/code/nathanjacob/nfl-bdb-2027-starter-combine-to-nfl) | Useful reference for source table relationships and receiving context. |
| [Yume Kohata](https://www.kaggle.com/code/yumekohata/db-drills-decoded-cb-s-tracking-2024-data-trap) | Drill geometry and coverage can vary by year. Transfer the audit question to WRs, while keeping DB measurements separate. |
| [Subhanjan](https://www.kaggle.com/code/subhanjan33/nfl-scouts-storybook-visual-experience) | An audience-facing example can explain a drill metric alongside the aggregate result. |
| [Juan Manuel Oliver](https://www.kaggle.com/code/juanmaoliver/football-101-a-visual-starter-for-bdb-2027) | Explain football terminology for mixed audiences. |
| [Dariush Afshar, rookie outcomes](https://www.kaggle.com/code/dariushafshar/who-beat-their-combine-2023-25-rookies) | Comparable observation windows matter. The rookie-only rerun addresses that in our cohort. |
| [Nathan Jacob, OL](https://www.kaggle.com/code/nathanjacob/nfl-bdb-2027-beyond-the-40-ol-pass-protection) | Position-specific drills exemplify the same research design, with OL pass protection outside our scope. |
| [Abiram Bharathisa](https://www.kaggle.com/code/abirambharathisa/nfl-big-data-bowl-2027) | Braking analysis and sensor stress tests are directly relevant. The separation-over-expected outcome differs from raw YAC. |
| [Busya Prime](https://www.kaggle.com/code/busyaprime/40-yard-dash-vs-85-yard-td-animate-any-rookie) | Trajectory examples help explain feature windows. Animation is optional for this report. |
| [Agile Team](https://www.kaggle.com/code/agileteam/bend-before-sacks-dl-combine-tracking) | A position-specific motion-to-outcome comparison. Pass-rush constructs are outside WR YAC. |
| [DataSciKhan](https://www.kaggle.com/code/datascikhan/combine2gridiron-10hz-nfl-stardom) | Broad movement feature engineering shows other possible outcomes. Keep this analysis centered on WR YAC. |
| [Karel](https://www.kaggle.com/code/karel22/before-you-grade-game-speed) | Measurement repeatability and stopwatch overlap should precede scouting claims. |
| [Chovy Xu](https://www.kaggle.com/code/chovyxu/nfl-bdb-2027-visual-guide) | Declare frame, attempt, and player grain before joins and show missingness explicitly. |
| [Zhenwu Wang](https://www.kaggle.com/code/zhenwucwang/combine-slant-curvature-and-rookie-receiving-space) | Slant curvature and receiving space showed little pooled linear association. This motivates separating the metric, drill family and outcome before drawing a scouting conclusion. |
| [Muse-Miu](https://www.kaggle.com/code/musemiu/brake-and-burst-combine-drills-vs-nfl-separation) | Its braking and burst index had little association with in-game separation. Our paired outcome comparison addresses what happens after the catch and tests entire held-out classes. |
| [Vacucity](https://www.kaggle.com/code/wcj030728/same-drill-different-year-combine-tracking-trap) | A drill label can hide layout changes across years. Our within-player audit controls the drill name and player, and our pooled feature study still depends on comparability across drill layouts. |
