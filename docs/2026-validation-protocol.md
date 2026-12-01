# 2026 external-season validation protocol

Coverage and source compatibility were inspected before scoring any 2026 forecasts. This is an external-season test for known Combine participants from the 2023–2025 draft classes.

## Coverage audit

Sources: [nflverse player IDs](https://github.com/nflverse/nflverse-data/releases/tag/players), [nflverse play-by-play](https://github.com/nflverse/nflverse-data/releases/tag/pbp), and the official competition files. The 2026 play-by-play snapshot was updated 2026-12-01 at 10:01:49 UTC and covers weeks 1–12. The NFL ID to GSIS ID mapping was one-to-one for all 106 cohort players.

The audit kept regular-season completed pass plays with finite YAC and excluded flagged laterals and explicit lateral wording. The 20-catch threshold leaves 20 players and 770 receptions with observed Combine recovery. The test sample includes eight 2023, eight 2024 and four 2025 draftees. Counts at 10 and 30 catches are 35 and 13 players, respectively.

Joining common 2025 receptions by game ID, play ID and receiver, raw YAC agreed on all 1,121 matched rows. On 1,045 rows with both expected values, none agreed within 1e-8 yards and the median absolute difference was 2.603 yards. Any future residual-YAC comparison should calculate the outcome from one source throughout. The 2026 play-by-play file lacks route labels.

## Proposed scoring, frozen before the first 2026 fit evaluation

- Primary target: each qualifying receiver's mean raw YAC on retained 2026 receptions through week 12. Use the existing 20-catch rule plus observed recovery. Use precisely the same players for all models.
- Compare a historical training-mean baseline, Ridge on the five traditional Combine inputs, and Ridge on those inputs plus the previously defined 35-degree recovery measure. Train on per-player mean YAC pooled over official 2023–2025 regular seasons using the existing reception filter, at least 20 retained catches and observed recovery. Select alpha from 0.1, 1, 10 and 100 using four shuffled training-only folds seeded with 501. Fit imputation and scaling inside the pipeline.
- Score player-weighted MAE and paired traditional-minus-combined MAE in yards per reception. Report the leave-one-test-player-out range and treat a change below 0.05 yards per reception as a small effect for this exploratory check. This cutoff is an analytical convention, independent of the 2026 model scores.
- Report training/test identity overlap. If a supplemental player-disjoint test is attempted, exclude all 2026 test identities from training and show the remaining training size. It is a separate question from season transfer.
- Keep the official competition analysis as the main submission. The external check applies to returning players with opportunities to catch passes. It cannot establish transfer to the 2026 rookie class or to OUT routes specifically.
