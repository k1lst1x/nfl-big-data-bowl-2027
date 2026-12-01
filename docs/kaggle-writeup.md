# Can Combine recovery speed improve rookie YAC forecasts?

Team 3 · NFL Big Data Bowl 2027

**Scouting takeaway.** Tag the cut before using Combine tracking to grade recovery. In 102 paired Gauntlet attempts, our detector found qualifying turns only near the end of recorded forward progress. Recovery added no consistent accuracy to rookie YAC forecasts. For NFL production, compare raw YAC with YAC above expected before drawing conclusions about a receiver.

Scouts can see how quickly a receiver changes direction during a Combine drill. We asked whether that information improves forecasts of average regular-season yards after catch (YAC) beyond conventional Combine measurements.

## The draft-class test

We isolated one candidate scouting measure, the speed a receiver regains after a turn. We tested it on rookie-season catches with a recorded expected YAC (xYAC), holding out an entire draft class at a time. All models used the same 34 receivers and 1,406 catches. Each receiver had at least 20 eligible rookie catches. The target was the player's average actual YAC minus xYAC. We also scored raw YAC on those same catches to see whether the choice of outcome mattered. xYAC enters only the outcome and is never a Combine predictor.

| Held-out class | WRs | Training mean | Traditional Ridge | Traditional + recovery |
|---|---:|---:|---:|---:|
| 2023 | 14 | 0.882 | 0.819 | 0.822 |
| 2024 | 12 | 0.807 | 0.669 | 0.678 |
| 2025 | 8 | 0.581 | 0.533 | 0.532 |

Values are MAE in yards per catch for YAC above expected. Traditional Ridge beat the training mean in each held-out class for this outcome. On raw YAC from the same catches, the training mean beat traditional Ridge in all three classes. The change in outcome was more consequential than adding recovery. Recovery improved residual MAE by less than 0.001 yards in 2025 and worsened it in 2023 and 2024. With three small classes, treat this as an exploratory result. The holdouts evaluate generalization across classes, including training on later years when testing earlier classes.

![Held-out MAE improvement from traditional Combine measurements for raw and above-expected YAC](figures/wr_outcome_comparison.png)

### Chronological check: train on 2023–2024, test on 2025

The 2025 split is the forward-in-time check in the class comparison above. We trained and tuned on 26 receivers from the 2023–2024 classes and evaluated eight 2025 rookies on 265 catches. Both outcomes used the same test catches. MAE is in yards per reception.

| 2025 outcome | Training mean | Traditional Ridge | Traditional + recovery |
|---|---:|---:|---:|
| Raw YAC | 1.145 | 1.149 | 1.158 |
| YAC above expected | 0.581 | 0.533 | 0.532 |

On above-expected YAC, traditional Ridge reduced MAE by 0.049 yards per catch compared with the training mean. Recovery reduced it by just 0.00023 beyond traditional Ridge. On raw YAC, adding recovery increased MAE by 0.00875. This previously examined, eight-player holdout supports a follow-up on a new class with the feature and model choices frozen in advance.

We also recomputed the paired MAE gains after dropping each 2025 test receiver in turn, holding the forecasts fixed. Traditional Ridge's gain for YAC above expected ranged from −0.0012 to +0.0789 yd/catch. Adding recovery ranged from −0.00007 to +0.00062 on that outcome and was worse than traditional Ridge across all eight omissions for raw YAC. These ranges describe sensitivity to sample composition.

![Forward-test sensitivity to omitting one receiver](figures/wr_2025_player_sensitivity.png)

### Drill-to-route feasibility

We tested the coverage of a closer football comparison: recovery from named Combine Speed Out drills and rookie catches tagged OUT in NFL games. There were 267 OUT catches with finite xYAC before applying player-level thresholds. Requiring five such catches and observed Speed Out recovery left nine eligible receivers in 2023, ten in 2024 and four in 2025. The 2025 count fell below our five-player minimum for reporting a model comparison. The OUT label is a coarse match for the Combine drill.

## Does recovery repeat within a drill?

At the 35° setting we paired each player's first two distinct attempts with eligible turns in the same named drill. This yielded 78 player-drill pairs across 63 receivers. The Gauntlet supplied 51 pairs. Recovery values across those two attempts had Pearson r = 0.16 and a median absolute difference of 0.13 yards/s. The absolute difference describes agreement in units of speed. The weak correlation suggests limited consistency in ranking players across the paired attempts. No other named drill had ten pairs.

The trajectory figure shows a Gauntlet pair selected because its recovery gap is closest to that drill's median. The detected windows give 0.72 and 0.59 yards/s for the two attempts. These are turns selected by the algorithm. The windows can capture different parts of the drill. The audit covers accepted attempts with qualifying turns and does not establish why recovery added little to the YAC forecast.

![Two Gauntlet trajectories for the same player, showing the detected turn windows](figures/wr_recovery_attempts.png)

As a timing check, we divided each recording into equal thirds and assigned the selected turn window by its midpoint. Both windows were in the final third for all 51 pairs, so restricting the analysis to same-third pairs leaves Pearson r = 0.16 and the median absolute gap at 0.13 yards/s. These bins describe relative recording time. Identifying matching football movements would require drill-phase annotations. The figure shows the pair with the largest difference in normalized window timing.

We also checked where the windows fall along the running line. We estimated the forward axis from displacement between seconds 2 and 5, then projected each trajectory onto that axis. The selected turn centers were beyond 90% of the maximum recorded forward displacement in all 102 attempts, and beyond 95% in 99. This exploratory check uses trajectory geometry and cannot identify the last catch or the official drill boundary. For film review, mark that boundary first, then show whether the selected window falls inside the intended segment before comparing receivers' recovery values.

Could we keep the same detector and simply mask out the end of the recording? We checked every candidate meeting the original 35° turn and 3 yd/s speed gates. None of the 102 paired attempts had a qualifying center before 90% of recorded forward progress. The supplied Gauntlet tracking has player rows and no ball tracks or catch markers. An end mask would therefore leave zero paired measurements under this detector, and the recording cannot identify which turns occur after the last catch. For a comparable recovery measure, coaches would need to tag a specific cut on film or use a drill with a defined cut and check its repeatability before grading players.

![Gauntlet trajectories and speed traces for the pair with the largest normalized timing difference](figures/wr_gauntlet_phase_audit.png)

## A Speed Out follow-up

Before using any NFL outcomes for this follow-up, we compared the largest qualifying turn with the first sustained turn in each named Speed Out drill. The sustained rule uses the middle of the first three consecutive windows that each meet the original 35° turn and 3 yd/s speed thresholds. We used the same first two distinct attempts per receiver for both methods and compared only pairs measurable by both.

There were six available pairs in Speed Out Left and 11 in Speed Out Route Left. Four pairs in each drill qualified for the comparison. The median absolute between-attempt recovery gap fell from 0.160 to 0.051 yd/s in Speed Out Left and from 0.165 to 0.055 yd/s in Speed Out Route Left. Dropping any one pair preserved the smaller gap in Speed Out Left. In Speed Out Route Left the result depended on which pair was omitted. This exploratory result supports testing the proposed window on a larger sample with independently tagged cuts. These trajectories provide no labeled cut and this comparison does not measure YAC forecast improvement.

## Broader check on raw YAC

Our source cohort included 106 wide receivers from the 2023–2025 draft classes. We matched player-play records to game seasons and retained regular-season completions with a targeted receiver, finite receiving yards and YAC, and explicit confirmation that the play was not nullified. We removed plays whose descriptions explicitly mentioned a lateral because the yard attribution can span several players. The filters retained 4,019 rows from 4,034 initial candidates. The primary analysis included 45 receivers with at least 20 retained receptions each, totaling 3,764 receptions.

We estimated motion from changes in the 10 Hz position samples. From 40-yard dash attempts we extracted sprint speed and acceleration after crossing a recorded speed threshold. From WR skill drills we measured the angle of a qualifying turn and the speed lost and regained around it. We aggregated attempts by player. Sprint speed, acceleration and turn measures were available for 93, 92 and 106 players respectively in the source cohort.

## Forecasting results

All methods used the same held-out players. The baseline predicted the training players' mean YAC per reception. Traditional Ridge used body size and conventional Combine measurements. Combined Ridge added the tracking features. A fourth diagnostic used tracking alone. We fitted imputation, scaling and penalty selection inside the training folds.

| Predictor set | Held-out MAE, yards per reception |
|---|---:|
| Training mean | 1.244 |
| Traditional Ridge | 1.248 |
| Traditional + tracking Ridge | 1.255 |
| Tracking-only Ridge | 1.277 |

Adding tracking increased primary MAE by 0.0075 yards per reception. The paired descriptive resampling interval for traditional-minus-combined MAE was −0.057 to +0.043. This interval uses fixed held-out errors and is descriptive because the fits share players across training folds.

The pooled 10- and 30-reception samples also favored the training mean. At a 45° turn threshold the combined model narrowly beat traditional Ridge, reversing the result at 35°. Rookie-season-only evaluation at 20 receptions kept 34 players and placed the combined model behind the mean baseline again. The direction and magnitude of the difference varied with the feature definition and sample.

## What scouts can do with this

For a scouting comparison, report raw YAC alongside YAC above expected and check whether conclusions agree. The results support keeping Combine recovery as a film-review measure while withholding a numerical scouting adjustment. A future test could standardize the drill and route family, then check the recovery measure on a new draft class. xYAC partially adjusts for catch context and still leaves differences in role and opportunity.

This study scores eligible receivers with observed NFL opportunities. Role, throw location, coverage and unequal exposure influence raw YAC. Our turning metric can also capture drill geometry rather than a game-like break. Those limits matter when applying the results to a new prospect.

The attached notebook regenerates the filtering counts, the player-level comparisons, the sensitivity results and the MAE figure from the official data. Related work used for methodological context includes [the Combine tracking measurement audit](https://www.kaggle.com/code/dariushafshar/combine-tracking-audit-speed-r-0-95-start-r-0-28), [Signal or Sensor?](https://www.kaggle.com/code/abirambharathisa/nfl-big-data-bowl-2027) and [the WR braking/DB recovery study](https://www.kaggle.com/code/haydonnazar/the-deceleration-weapon-wr-braking-vs-db-recovery).

Data source: Michael Lopez, Ally Blake, Tom Bliss, Addison Howard and Paul Mooney. [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027), 2026, Kaggle.
