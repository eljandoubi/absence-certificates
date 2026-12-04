# Pre-registered hypotheses

This file was committed before any evaluation script was run. Thresholds and
verdict rules are fixed. A later change would be a dated line at the end, with
the old text kept.

## Common setup

- Every model is a `SpaceTimeNet` (65,109 parameters) trained by `scripts/train.py`
  with the step budget in `src/absentcert/runs.py`, on N videos of the stream
  `train0`, `train1` or `train2` (one stream per seed).
- Two pilot runs on the `val` stream (N = 1,000, 500 steps, seed 0) checked that
  training runs and how long a step takes. Nothing was tuned on `pool`, `calib`,
  `test` or `unlabelled`.
- `pool`: 4,000 videos, used for H1 to H4. `test`: 2,000 videos, used for H5.
  `calib`: 800 videos, used to set the threshold of the first-stage detector in H5.
- Score of a video: the logit of the clip classifier, or the maximum window logit of
  the window detector. The default threshold of 0.5 on the probability is a logit of 0.
- Duration bins: 1, 2, 3 to 4, 5 to 8 frames. Occluded-fraction bins: exactly 0,
  (0, 0.15], (0.15, 0.30], (0.30, 0.50], (0.50, 1], where the fraction is the share
  of frames that the truth rule calls unobservable.
- Verdicts are judged per training seed; "every seed" means seeds 0, 1 and 2.

## H1: the plain classifier misses short events

- Claim: the plain clip classifier trained on 1,000 videos has a false-absence rate
  above 0.20 for events of at most 2 frames.
- Measure: share of pool events with duration 1 or 2 whose clip logit is at most 0,
  with the exact Clopper-Pearson 95 percent interval.
- Supported: in every seed the lower end of the interval is above 0.20.
  Contradicted: in every seed the upper end is below 0.20. Otherwise inconclusive.

## H2: the risk guarantee holds in expectation over splits

- Claim: over 200 random re-splits of the pool, the mean test risk is at most alpha
  for each alpha in {0.01, 0.05, 0.10}. The share of re-splits above alpha is reported.
- Setup: window detector trained on 1,000 videos. Each re-split puts 40 percent of the
  pool in calibration (its events set the threshold) and 60 percent in test. The test
  risk is the share of test events certified absent.
- Supported: the mean is at most alpha in all nine (seed, alpha) cells.
  Contradicted: in some cell the mean exceeds alpha by more than two standard errors
  (the standard deviation over re-splits divided by the square root of 200).
  Otherwise inconclusive.

## H3: the guarantee is marginal, not per duration

- Claim: at alpha = 0.05 the risk of the shortest duration bin (1 frame) exceeds alpha.
- Measure: mean over the 200 re-splits of the share of test events with duration 1
  that are certified absent.
- Supported: in every seed the mean exceeds 0.05 by more than two standard errors.
  Contradicted: in every seed the mean is at most 0.05. Otherwise inconclusive.

## H4: occlusion drives the undecided share

- Claim: the share of videos left undecided grows with the occluded fraction.
- Measure: at alpha = 0.05, mean over re-splits of the share of test videos that end
  as "cannot conclude", in the five occluded-fraction bins; Spearman correlation
  between the bin index and that share.
- Supported: correlation of at least 0.8 in every seed.
  Contradicted: below 0.8 in every seed. Otherwise inconclusive.

## H5: certified negatives save labels

- Claim: adding clips certified absent at alpha = 0.05 (from 5,000 unlabelled videos)
  as extra negatives raises the window-level AUC of a detector trained on 100 labelled
  videos by at least 0.02.
- Measure: paired difference (with extras minus without) of the window AUC on the 2,000
  `test` videos, over seeds 0 to 2, with a 95 percent percentile bootstrap interval
  (2,000 replicates resampling test videos and seeds). The threshold of the first-stage
  detector comes from the `calib` stream, whose labels are not counted in N.
- Supported: mean difference of at least 0.02 and interval lower end above 0.
  Contradicted: interval upper end below 0.02. Otherwise inconclusive.
- Secondary, not a hypothesis: the same difference for N = 300 and N = 1,000, and the
  false-absence rate at an undecided share of 0.10.

## Changes after registration

- 2026-12-02, after a smoke run of the evaluation on the N = 100 models and before the
  final evaluation: the report also lists the share of videos flagged as happened by
  occluded fraction, to read H4. It does not change H4, its measure or its threshold.
- 2026-12-02, after the final evaluation: the H4 correlation is taken over the bins
  that hold at least 20 test videos on average (`MIN_BIN_VIDEOS` in `analysis.py`,
  already in the code at registration). All five bins qualified; the smallest has
  178.7 test videos on average. The verdict rules are unchanged.
- 2026-12-02, after the N = 100 runs of H5 gave a lower AUC with the extras: an
  exploratory control is added. The N = 100 runs are repeated with the certified
  videos that hold an event removed, read from the simulator labels
  (`efficiency.py --clean`). It is not a hypothesis, has no threshold and leaves H5
  and its verdict rule unchanged.
- 2026-12-02, after the first review: the standard error in the rules of H2 and H3
  is the standard deviation over the 200 re-splits divided by the square root of
  200. The re-splits overlap and reuse one pool and one model, so it is a Monte
  Carlo standard error of the re-split average, conditional on that pool and that
  model, and not a sampling standard error of the risk. The code now calls it
  `risk_resplit_mc_se` and `resplit_mc_se` (earlier `risk_se` and `se`). The rules
  of H2 and H3 above are unchanged. The report also prints what H2 reads with no
  tolerance, where any mean above alpha contradicts it: contradicted, because the
  mean of seed 1 at alpha = 0.05 is 5.01 percent against 5.00.
- 2026-12-02, after the second review: the bootstrap of the window AUC
  difference counted the windows by their first frame and not by their video,
  so it resampled 17 start offsets in place of the 2,000 test videos. It now
  resamples the test videos, each with all its windows, and the seeds. The nets
  were retrained and the scores regenerated, and every stored count and AUC
  was reproduced. The interval of H5 moved from -0.0563 to -0.0141 to -0.0565
  to -0.0146. The rule of H5, its threshold of 0.02 and its verdict
  (contradicted) are unchanged.
- 2026-12-02, after the third review: the standard error of a duration bin in
  `summarise` divides the standard deviation by the root of the number of
  re-splits that measure the bin, which is 200 in every stored cell (the emptiest
  bin of any of the 200 test splits still holds 117 events), so no stored number
  changes. The rules of H2 and H3 are unchanged.
- 2026-12-02, after the third review: a diagnostic is added, `scripts/shortcut.py`.
  The generator draws the speed of the sprites from a range that depends on the
  kind of video, so motion alone may separate events from absent videos. The
  script scores the event label from the motion of the sprites in the first three
  frames, with a logistic model fitted on 2,000 `val` videos, on the 2,000 `test`
  videos. It is not a hypothesis, has no threshold and leaves H1 to H5 and their
  verdicts unchanged. A probe of the review, the displacement of the blue centroid
  on two subsets of 100 test videos, gave AUCs of 0.66 and 0.65 before the script
  was run.
- 2026-12-04, after the third review: the table of the extra windows lists the
  negative windows of the labelled videos (`negative_windows` in
  `results/grey_windows.json`) and the share of the drawn negatives that they make
  at N = 100, in the main runs and in the control. It is descriptive, has no
  threshold and leaves H5 and its verdict unchanged.
