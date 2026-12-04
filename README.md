# absence-certificates

A plain classifier that says "the event did not happen" can be wrong, and the error is hard to see when the event is short or partly hidden. This repository measures that error on synthetic videos. It then tests a certificate for absence: a windowed detector whose threshold comes from conformal risk control, so that the share of events declared absent stays at or below a chosen alpha on average. Two more questions follow: how many clips the guarantee leaves undecided, and whether the clips certified as absent help a detector reach the same quality with fewer labelled videos.

The videos are 32 by 32 clips of 16 to 24 frames. A red square and a blue circle move on straight lines and bounce off the walls, one to three distractors move around them, and sometimes a grey rectangle hides part of the scene. The event is "the square touches the circle": the two share a pixel in some frame, for 1 to 8 frames. The simulator knows whether the event happened and whether the frames could have shown it, so every guarantee is checked against the truth. There is no external data and no download.

## Results

The tables below are copied from `results/` by `scripts/report.py`, and the numbers in the text are read from the same files. Each training size N (100, 300 or 1,000 labelled videos) has three seeds, and each seed has its own training videos and initialisation. Every model scores one pool of 4,000 videos, with 1,944 events and 2,056 absent videos. Calibration and test sets for the certificate come from 200 random re-splits of that pool. A video's occluded fraction is the share of its frames in which a grey rectangle hides at least 20 percent of the area around the two sprites. Method notes define the columns of the tables.

### Summary

- The plain clip classifier trained on 1,000 videos calls 12.3 percent of the events absent, and 19.4 percent of those that last one or two frames.
- Conformal risk control keeps the mean risk near alpha (4.90 to 5.01 percent at alpha 0.05; H2 inconclusive). A single split ends above alpha in 36 to 50 percent of the cases across the three alphas, and in 42 to 50 percent at alpha 0.05. One-frame events carry a risk of 26.2 to 28.2 percent.
- At alpha 0.05 the certificate declares absent 38.8 to 39.0 percent of the absent videos and leaves 59.9 to 60.7 percent undecided. Only videos with no occluded frame can be certified.
- The certified clips did not help as extra negatives: the window AUC at N = 100 falls by 0.0335, and on average 11.70 to 12.79 percent of the certified clips hold an event. Without those clips, in a control that reads the simulator labels, the AUC rises by 0.0158. That is consistent with those clips contributing to the loss, but the control also changes the size and the composition of the extras, and with them how often the labelled negatives are drawn.
- The generator draws the speed of the sprites from a range that depends on the kind of video, so motion alone separates the classes to some extent. A logistic model that sees only the motion in the first three frames scores a clip AUC of 0.665 (95% interval 0.636 to 0.693) on the clips with no contact or grey in those frames, and 0.674 on all clips. The study therefore does not isolate whether the detectors use contact.

### Verdicts

The five hypotheses and the rule that turns each table into a verdict were committed in `docs/hypotheses.md` before any evaluation script ran. "Inconclusive" means that the rule gives neither verdict. The evidence column is in percent, except for H4 (a correlation) and H5 (a difference of AUC).

<!-- table:verdicts -->
| id | claim | verdict | evidence |
|---|---|---|---|
| H1 | plain classifier misses above 20% of events of 1 or 2 frames (N = 1,000) | inconclusive | seed 0: 17.7 [14.4, 21.5]; seed 1: 21.4 [17.7, 25.4]; seed 2: 19.2 [15.8, 23.1] |
| H2 | mean test risk is at most alpha over 200 re-splits, each alpha | inconclusive | s0 alpha 0.01: 0.94; s0 alpha 0.05: 4.93; s0 alpha 0.1: 9.94; s1 alpha 0.01: 0.92; s1 alpha 0.05: 5.01; s1 alpha 0.1: 9.92; s2 alpha 0.01: 0.91; s2 alpha 0.05: 4.90; s2 alpha 0.1: 9.95 |
| H2, no tolerance | H2 with no tolerance: a mean above alpha contradicts it | contradicted | s1 alpha 0.05: 5.01 against 5.00 |
| H3 | risk of the 1-frame bin exceeds alpha = 0.05 | supported | seed 0: 26.2 (re-split se 0.23); seed 1: 27.6 (re-split se 0.25); seed 2: 28.2 (re-split se 0.30) |
| H4 | undecided share grows with occluded fraction (Spearman at least 0.8) | inconclusive | seed 0: 0.90; seed 1: 0.60; seed 2: 0.70 |
| H5 | extra certified negatives raise window AUC at N = 100 by at least 0.02 | contradicted | -0.0335 [-0.0565, -0.0146] |
<!-- end:verdicts -->

- H1: the clip classifier calls 17.7, 21.4 and 19.2 percent of the events of one or two frames absent, and every interval contains 0.20.
- H2: the mean test risk is at most alpha in eight of the nine cells. The ninth is 5.01 against 5.00 (seed 1, alpha 0.05). The excess of 0.01 points is below two re-split standard errors (0.14 points), so the registered rule gives no verdict. The second H2 row is not a hypothesis: it reads the same cells with no tolerance, and then that one cell makes the claim contradicted. The standard error comes from 200 overlapping re-splits of one pool and one model, so it measures the Monte Carlo error of the re-split average and not a sampling error.
- H3: one-frame events carry a risk of 26.2 to 28.2 percent at alpha 0.05, more than five times the nominal level.
- H4: the correlation is 0.90 for seed 0 and 0.60 and 0.70 for the others; the occlusion section shows why.
- H5: the extra negatives lower the window AUC at N = 100 by 0.0335 (interval from -0.0565 to -0.0146), so the claim of a gain of at least 0.02 is contradicted.

### Plain classifier

The models score the pool at the default threshold, a probability of 0.5. The miss rate is the share of events called absent, and false presence is the share of absent videos called present.

<!-- table:plain -->
| model | N | seeds | video AUC | miss 1-2 frames (%) | miss 3-4 (%) | miss 5-8 (%) | miss all (%) | false presence (%) |
|---|---|---|---|---|---|---|---|---|
| clip | 100 | 3 | 0.761 | 33.1 | 32.5 | 28.9 | 30.9 | 30.1 |
| clip | 300 | 3 | 0.813 | 30.3 | 26.6 | 21.5 | 24.9 | 24.2 |
| clip | 1000 | 3 | 0.946 | 19.4 | 14.2 | 7.9 | 12.3 | 11.4 |
| window | 100 | 3 | 0.903 | 16.2 | 11.0 | 3.9 | 8.7 | 30.1 |
| window | 300 | 3 | 0.967 | 7.8 | 3.4 | 0.2 | 2.8 | 21.2 |
| window | 1000 | 3 | 0.983 | 7.8 | 2.0 | 0.2 | 2.5 | 15.2 |
<!-- end:plain -->

At N = 1,000 the clip classifier misses 12.3 percent of the events, 19.4 percent of those that last one or two frames and 7.9 percent of those that last five to eight. With 100 labelled videos it misses 30.9 percent, and its video AUC is 0.761 on average. The three seeds differ widely at that size: the miss rate runs from 10.7 to 58.6 percent and the video AUC from 0.570 to 0.858. At that size the training loss of the clip classifier over its last 50 steps is between 0.0003 and 0.0012, so it fits its 100 videos almost exactly, and no checkpoint is picked on validation videos. The window detector is trained on the exact label of each window. It misses 2.5 percent of the events at N = 1,000 and calls 15.2 percent of the absent videos present, against 11.4 percent for the clip classifier.

The next tables pool the three seeds at N = 1,000. Because all three models score the same events, one event can be missed by one, two or all three of them. Each interval is a 95 percent bootstrap interval that resamples the events of a bin and keeps the three outcomes of each event together. It covers the choice of events and not the variation between training runs, which three seeds sample only coarsely.

<!-- table:plain_duration -->
clip, N = 1,000: miss rate (%) by duration, seeds pooled

| frames | rate [95% interval] |
|---|---|
| 1 | 19.4 [15.5, 23.4] |
| 2 | 19.5 [15.4, 23.7] |
| 3-4 | 14.2 [11.8, 16.8] |
| 5-8 | 7.9 [6.6, 9.4] |

window, N = 1,000: miss rate (%) by duration, seeds pooled

| frames | rate [95% interval] |
|---|---|
| 1 | 11.0 [8.2, 14.2] |
| 2 | 4.5 [2.6, 6.6] |
| 3-4 | 2.0 [1.1, 3.0] |
| 5-8 | 0.2 [0.1, 0.4] |
<!-- end:plain_duration -->

<!-- table:plain_occlusion -->
clip, N = 1,000: miss rate (%) by occluded fraction, seeds pooled

| occluded fraction | rate [95% interval] |
|---|---|
| 0 | 2.9 [2.1, 3.8] |
| (0,0.15] | 8.1 [4.7, 12.1] |
| (0.15,0.30] | 13.4 [10.4, 16.6] |
| (0.30,0.50] | 21.3 [18.4, 24.4] |
| (0.50,1] | 31.9 [26.7, 37.2] |

window, N = 1,000: miss rate (%) by occluded fraction, seeds pooled

| occluded fraction | rate [95% interval] |
|---|---|
| 0 | 1.1 [0.7, 1.7] |
| (0,0.15] | 4.7 [2.0, 7.7] |
| (0.15,0.30] | 4.8 [2.9, 7.0] |
| (0.30,0.50] | 2.7 [1.8, 3.7] |
| (0.50,1] | 2.7 [1.1, 4.5] |
<!-- end:plain_occlusion -->

The clip classifier misses more as the event gets shorter, except that its rates for one and two frames are close in this pool (19.4 and 19.5 percent); no equivalence test was run. It also misses more as more frames are hidden: the rate grows from 2.9 percent when no frame is occluded to 31.9 percent when more than half of the frames are, and the two intervals do not overlap. The window detector stays between 1.1 and 4.8 percent in every occlusion bin, and its misses concentrate on the one-frame events (11.0 percent).

### Risk control

The window detector trained on 1,000 videos is calibrated on 40 percent of the pool and tested on the other 60 percent, 200 times for each alpha. The test risk is the share of test events that the certificate declares absent.

<!-- table:conformal_risk -->
| seed | alpha | test risk (%), mean and 5th to 95th | splits above alpha (%) | upper bound above alpha (%) | absent certified (%) | absent flagged (%) | absent undecided (%) | events detected (%) | events undecided (%) | certified, not determinable (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.01 | 0.94 (0.34 to 1.75) | 38 | 85 | 37.9 | 7.2 | 54.8 | 93.9 | 5.2 | 0.00 |
| 0 | 0.05 | 4.93 (3.50 to 6.47) | 46 | 86 | 39.0 | 0.4 | 60.7 | 71.6 | 23.5 | 0.00 |
| 0 | 0.1 | 9.94 (7.99 to 11.96) | 48 | 86 | 39.0 | 0.1 | 60.9 | 56.8 | 33.3 | 0.00 |
| 1 | 0.01 | 0.92 (0.34 to 1.65) | 39 | 86 | 36.4 | 12.9 | 50.7 | 96.0 | 3.1 | 0.00 |
| 1 | 0.05 | 5.01 (3.43 to 6.64) | 50 | 88 | 38.8 | 1.3 | 59.9 | 76.8 | 18.2 | 0.00 |
| 1 | 0.1 | 9.92 (7.91 to 11.99) | 43 | 86 | 39.0 | 0.4 | 60.7 | 61.1 | 28.9 | 0.00 |
| 2 | 0.01 | 0.91 (0.34 to 1.65) | 36 | 86 | 37.6 | 6.4 | 56.0 | 92.1 | 7.0 | 0.00 |
| 2 | 0.05 | 4.90 (3.42 to 6.51) | 42 | 83 | 38.9 | 0.6 | 60.5 | 73.8 | 21.3 | 0.00 |
| 2 | 0.1 | 9.95 (7.76 to 12.39) | 44 | 87 | 39.0 | 0.0 | 60.9 | 59.9 | 30.1 | 0.00 |
<!-- end:conformal_risk -->

The mean risk is 0.91 to 0.94 percent at alpha 0.01, 4.90 to 5.01 percent at 0.05 and 9.92 to 9.95 percent at 0.10. A single split can still end above alpha: 36 to 50 percent of the 200 re-splits do across the three alphas and seeds, and 42 to 50 percent at alpha 0.05, which a guarantee in expectation allows. The last column is 0.00 in every row, so the pixel rule never certified a video that the truth rule calls not determinable.

![Test risk by alpha](results/risk_by_alpha.png)

### Undecided clips

At alpha 0.05 the certificate declares absent 38.8 to 39.0 percent of the absent test videos, flags 0.4 to 1.3 percent of them as happened and leaves 59.9 to 60.7 percent undecided. At alpha 0.10 the certified share is 39.0 percent in every seed, so a larger alpha adds nothing. The ceiling is the 39.1 percent of absent videos in the pool whose every window is observable by the pixel rule.

<!-- table:pool -->
| pool | value |
|---|---|
| videos | 4000 |
| events | 1944 |
| absent videos | 2056 |
| events by duration, 1 / 2 / 3-4 / 5-8 | 239 / 229 / 507 / 969 |
| absent by closest gap, 0-1 / 2-3 / 4-6 / 7+ | 448 / 445 / 689 / 474 |
| videos by occluded fraction, 5 bins | 1817 / 297 / 653 / 810 / 423 |
| every window observable (%) | 38.7 |
| every window observable, events (%) | 38.3 |
| every window observable, absent (%) | 39.1 |
| determinable, absent (%) | 72.5 |
| absent, observable by pixels but not determinable | 0 |
| absent, determinable but not observable by pixels | 687 |
| of those, with an occluded frame | 501 |
| of those, without an occluded frame | 186 |
<!-- end:pool -->

Among the events, 71.6 to 76.8 percent are flagged as happened at alpha 0.05 and 18.2 to 23.5 percent are left undecided. The same procedure applied to the score of the clip classifier gives the same risk and a lower certified share when the model is trained on few videos.

<!-- table:conformal_models -->
| model | N | seeds | absent certified (%) | absent flagged (%) | absent undecided (%) | events detected (%) | test risk (%) |
|---|---|---|---|---|---|---|---|
| window | 100 | 3 | 34.2 | 24.4 | 41.4 | 88.2 | 4.94 |
| window | 300 | 3 | 37.6 | 5.4 | 57.0 | 81.3 | 5.00 |
| window | 1000 | 3 | 38.9 | 0.8 | 60.3 | 74.0 | 4.95 |
| clip | 100 | 3 | 23.4 | 46.1 | 30.5 | 85.4 | 4.94 |
| clip | 300 | 3 | 26.1 | 33.7 | 40.2 | 80.6 | 4.90 |
| clip | 1000 | 3 | 37.0 | 4.7 | 58.3 | 73.5 | 4.93 |
<!-- end:conformal_models -->

With 100 labelled videos the clip classifier certifies 23.4 percent of the absent videos and flags 46.1 percent as happened, against 34.2 and 24.4 percent for the window detector. At N = 1,000 the certified shares are 37.0 and 38.9 percent.

### Occlusion

Only videos with no occluded frame are certified: 80.7 to 81.0 percent of the absent videos in that bin, and none in the other four. This follows from the rules for the single rectangular occluder of the simulator, since a frame the pixel rule accepts is then also observable under the truth rule.

<!-- table:conformal_occlusion -->
undecided share (%) at alpha = 0.05, by occluded fraction

| seed | 0 | (0,0.15] | (0.15,0.30] | (0.30,0.50] | (0.50,1] | Spearman |
|---|---|---|---|---|---|---|
| 0 | 10.8 | 66.7 | 65.1 | 66.9 | 80.8 | 0.90 |
| 1 | 10.9 | 64.0 | 61.3 | 61.2 | 71.1 | 0.60 |
| 2 | 10.8 | 65.6 | 63.6 | 64.5 | 77.5 | 0.70 |

flagged as happened (%), by occluded fraction

| seed | 0 | (0,0.15] | (0.15,0.30] | (0.30,0.50] | (0.50,1] |
|---|---|---|---|---|---|
| 0 | 39.8 | 33.3 | 34.9 | 33.1 | 19.2 |
| 1 | 39.8 | 36.0 | 38.7 | 38.8 | 28.9 |
| 2 | 39.9 | 34.4 | 36.4 | 35.5 | 22.5 |

absent videos certified (%), by occluded fraction

| seed | 0 | (0,0.15] | (0.15,0.30] | (0.30,0.50] | (0.50,1] |
|---|---|---|---|---|---|
| 0 | 81.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 1 | 80.7 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 | 80.9 | 0.0 | 0.0 | 0.0 | 0.0 |
<!-- end:conformal_occlusion -->

The undecided share is 10.8 to 10.9 percent with no occluded frame, 61.2 to 66.9 percent in the next three bins and 71.1 to 80.8 percent above 0.50. It does not grow steadily: it jumps as soon as one frame is occluded and stays flat until the last bin, where fewer videos are flagged as happened (19.2 to 28.9 percent, against 33.1 to 39.9 percent in the other bins).

![Decisions by occluded fraction](results/decisions_by_occlusion.png)

### Duration and closest approach

The risk by event duration is the share of events of that duration that the certificate declares absent. The last column gives the shortest duration from which the mean risk of every longer bin, averaged over the 200 re-splits, is at most alpha. It is a bin picked from observed means and not a bound for events of that duration on new data. A bin that no re-split measures is never counted as safe and stops the scan. Here every bin holds events in every re-split.

<!-- table:conformal_duration -->
| seed | alpha | 1 frames | 2 frames | 3-4 frames | 5-8 frames | shortest duration at or below alpha (observed means) |
|---|---|---|---|---|---|---|
| 0 | 0.01 | 6.8 | 0.9 | 0.0 | 0.0 | 2 |
| 0 | 0.05 | 26.2 | 8.5 | 1.9 | 0.5 | 3-4 |
| 0 | 0.1 | 36.2 | 16.8 | 8.5 | 2.6 | 3-4 |
| 1 | 0.01 | 6.6 | 0.9 | 0.0 | 0.0 | 2 |
| 1 | 0.05 | 27.6 | 8.1 | 2.2 | 0.2 | 3-4 |
| 1 | 0.1 | 35.5 | 21.4 | 8.9 | 1.5 | 3-4 |
| 2 | 0.01 | 6.3 | 1.2 | 0.0 | 0.0 | 3-4 |
| 2 | 0.05 | 28.2 | 7.5 | 2.1 | 0.0 | 3-4 |
| 2 | 0.1 | 36.2 | 18.0 | 9.6 | 1.8 | 3-4 |
<!-- end:conformal_duration -->

At alpha 0.05 the one-frame bin has a risk of 26.2 to 28.2 percent and the two-frame bin 7.5 to 8.5 percent. Events of 3 to 4 frames stay at 1.9 to 2.2 percent and those of 5 to 8 frames at 0.0 to 0.5 percent. The shortest duration by that criterion is 3 to 4 frames in all three seeds. Overall the guarantee covers the events as a whole, and the short ones use up most of the budget.

The share of absent videos that are certified varies little with the closest approach of the sprites (alpha 0.05):

<!-- table:conformal_gap -->
| seed | 0-1 | 2-3 | 4-6 | 7+ |
|---|---|---|---|---|
| 0 | 42.9 | 38.0 | 36.4 | 39.8 |
| 1 | 42.3 | 38.0 | 36.4 | 39.8 |
| 2 | 42.8 | 38.0 | 36.4 | 39.8 |
<!-- end:conformal_gap -->

### Data efficiency

A first-stage window detector trained on N labelled videos is calibrated at alpha 0.05 and certifies clips of 5,000 unlabelled videos. A second detector with the same seed and step budget trains on the N labelled videos plus every window of the certified videos as negatives. Both are scored on 2,000 test videos. The table gives means over three seeds, and the intervals come from a paired bootstrap over test videos and seeds.

<!-- table:efficiency -->
| N | window AUC without | with extras | difference [95% interval] | miss at 10% undecided (%), without to with | difference in points [95% interval] | extra videos | extras holding an event (%) | extra windows with contact |
|---|---|---|---|---|---|---|---|---|
| 100 | 0.8614 | 0.8280 | -0.0335 [-0.0565, -0.0146] | 0.4 to 5.5 | +5.1 [+3.0, +7.8] | 1002 | 12.12 | 415 |
| 300 | 0.9326 | 0.9178 | -0.0148 [-0.0208, -0.0088] | 0.0 to 0.4 | +0.4 [+0.0, +0.9] | 1118 | 12.79 | 457 |
| 1000 | 0.9723 | 0.9669 | -0.0054 [-0.0098, -0.0004] | 0.0 to 0.1 | +0.1 [+0.0, +0.3] | 1130 | 11.70 | 371 |
<!-- end:efficiency -->

The extra negatives lower the window AUC at every N: by 0.0335 at N = 100, the setting of H5, by 0.0148 at N = 300 and by 0.0054 at N = 1,000. Every interval lies below zero, and the upper end at N = 1,000 is -0.0004. At 10 percent undecided, the share of test events declared absent at N = 100 goes from 0.4 to 5.5 percent.

The guarantee bounds the share of events that get certified. It says nothing about the share of events among the certified videos, and on average 11.70 to 12.79 percent of them hold an event (the mean of the three seeds at each N). On average 371 to 457 of the extra windows contain contact and are labelled as negatives; at N = 100 the three runs have 341, 411 and 493. The certified videos are also the ones that the first detector scores low and whose every window is observable, so most of them are easy negatives.

The control repeats the N = 100 runs after removing the certified videos that hold an event. It uses the simulator labels, which a real pipeline does not have.

<!-- table:efficiency_clean -->
| N | window AUC without | with extras | difference [95% interval] | miss at 10% undecided (%), without to with | difference in points [95% interval] | extra videos | extras holding an event (%) | extra windows with contact |
|---|---|---|---|---|---|---|---|---|
| 100 | 0.8614 | 0.8773 | +0.0158 [+0.0037, +0.0282] | 0.4 to 0.9 | +0.6 [+0.0, +1.3] | 882 | 0.00 | 0 |
<!-- end:efficiency_clean -->

With those videos removed, the extras raise the window AUC by 0.0158 (interval from 0.0037 to 0.0282), a mean gain below the 0.02 of H5. The share of test events declared absent at 10 percent undecided still rises, from 0.4 to 0.9 percent. This is consistent with the certified videos that hold an event contributing to the loss in the main table, but the control changes more than that. It also makes the set of extras smaller and changes its composition: the table gives the videos and the windows of both runs, and the windows with contact, which the main runs label as negatives, are all gone. The extras also differ from the labelled videos in the occluder. Grey shows in 7.5 percent of the windows of the unlabelled videos that the pixel rule accepts, which is the pool the extras come from, and in 50.0 to 60.6 percent of the positive windows of the labelled videos at N = 100. The second detector can use that as a cue for contact.

<!-- table:efficiency_extras -->
| seed | extra videos, main | extra videos, control | extra windows, main | extra windows, control | windows with contact, main | windows with contact, control | labelled negative windows | labelled share of the drawn negatives, main (%) | labelled share of the drawn negatives, control (%) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1056 | 928 | 7414 | 6542 | 411 | 0 | 470 | 6.0 | 6.7 |
| 1 | 891 | 760 | 6257 | 5357 | 493 | 0 | 553 | 8.1 | 9.4 |
| 2 | 1060 | 959 | 7492 | 6784 | 341 | 0 | 419 | 5.3 | 5.8 |
<!-- end:efficiency_extras -->

At N = 100 the extras also dilute the labelled negatives. A negative window is drawn uniformly from the windows without contact of the labelled videos and from every window of the extras. The labelled videos give 419 to 553 of them (`negative_windows` in `results/grey_windows.json`) against 6,257 to 7,492 extra windows in the main runs (`extra_windows` in the run logs). A drawn negative is therefore a labelled one 5.3 to 8.1 percent of the time, against every time without the extras, and 5.8 to 9.4 percent of the time in the control. The last columns of the table give these shares: the labelled windows over those plus the extra windows. Both runs differ from the baseline in how often the labelled negatives are drawn as well as in what the extras contain, and the study does not separate the two.

A control that removes the same number of videos at random, instead of the ones that hold an event, was not run, so the data do not separate the effect of the contaminated videos from the effect of a smaller and different set of extras. A stricter alpha would certify fewer such videos; it was not run either.

## What is in the repo

- `src/absentcert/sim.py`: the seeded video generator and the exact labels. `geometry.py` holds the pixel gap table and the wall bounce, `canvas.py` the drawing, `observe.py` the two observability rules, `windows.py` the windows of 8 frames, `dataset.py` the video sets.
- `src/absentcert/stats.py`: Clopper-Pearson intervals, the risk control threshold, the three-way decision, AUC, the paired bootstrap and the rate with an event-resampling interval. `analysis.py` bins the results and runs the 200 re-splits, `verdicts.py` turns the tables into verdicts.
- `src/absentcert/models.py`, `training.py` and `runs.py`: the network (65,109 parameters), the two training loops and the step budget of each run.
- `scripts/`: `grid.sh` and `train.py` train the models, `evaluate.py` scores the pool, `pooled_intervals.py` gives the intervals of the pooled miss rates, `calibrate.py` runs the re-splits, `efficiency.py` runs the data efficiency experiment, `grey_windows.py` counts the windows that show a grey pixel, `shortcut.py` scores the event label from the motion of the first three frames, `report.py` prints and fills the tables, `figures.py` draws the figures, `mutants.py` applies hand-made faults to a copy of the code.
- `docs/hypotheses.md`: the five hypotheses, committed before any evaluation script ran.
- `results/`: the JSON files, the figures and the mutation check behind every number above.
- `tests/`: hand-calculated expectations for the geometry, the rules, the threshold, the intervals and the report, and tests of when the scripts run a job, skip it or stop.

## Reproduce

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q
WORK=/tmp/absentcert
SIZES="100 300 1000" PYTHON=python sh scripts/grid.sh $WORK
python scripts/evaluate.py --work $WORK --sizes 100 300 1000
python scripts/calibrate.py --work $WORK --sizes 100 300 1000
python scripts/pooled_intervals.py --work $WORK
python scripts/efficiency.py all --work $WORK
for s in 0 1 2; do python scripts/efficiency.py run --work $WORK --clean --n 100 --seed $s; done
python scripts/efficiency.py aggregate --work $WORK --clean
python scripts/grey_windows.py
python scripts/shortcut.py
python scripts/figures.py
python scripts/report.py --readme README.md
python scripts/mutants.py
```

Videos are generated on the fly from a seed and are never written to disk; `$WORK` only holds weights and scores. The grid trains 18 models and the efficiency experiment 9 more, and the control 3 more. The seconds per run and the load average at the time are in `results/train/` and `results/efficiency/`.

`scripts/grid.sh` trains a model only when its checkpoint is not in `$WORK` yet, and `FORCE=1` trains every model again. `efficiency.py all` runs a pair of N and seed unless its log in `results/efficiency/` and its scores in `$WORK` carry the same run identity, a hash of the configuration and the seed. Aggregation stops on any other pair and lists the identities in the summary. Logs and summaries committed in `results/` predate the identity, so `report.py` checks instead that the gain of each seed in the logs, for the AUC and for the miss rate, equals the one in the summary within 1e-9, and stops when it does not. So the committed files never make a clean run skip a job, and each command writes its outputs to `results/`, which replaces the committed ones.

## Method notes

**Videos.** Frames are stored as palette indices (background, red, blue, green, yellow, grey) and expanded to RGB when a network reads them, so a colour is matched exactly. The square has side 5 and the circle radius 3. Each sprite moves on a straight line that is folded between the walls, so a bounce is exact. A pair of paths is drawn by rejection sampling on the exact per-frame gap until the requested duration (1 to 8 contact frames in one run) or the requested closest approach (0 to 6 empty pixels, no contact) is met. Half of the videos hold the event, three quarters of the others are near misses and the rest keep the sprites at least 7 pixels apart. Their relative speed is drawn between 0.3 and 6 pixels per frame for an event, 4 for a near miss and 2 for the rest. Proposals are drawn until one fits the target, so the motion depends on the kind of video. The grey occluder is absent from 35 percent of the videos, aimed at the middle contact frame or at the closest approach in 40 percent, and placed at random in 25 percent. Its length is drawn from 3 frames up to the length of the clip, and an aimed occluder that starts near the end of the clip is cut off there, so a few videos show it for only 1 or 2 frames. It is opaque and it is drawn last, so the grey pixels are exactly the occluder.

**Labels.** The two sprites are in contact when their masks share a pixel. The gap is the Chebyshev distance between the closest pixels minus one, so 0 means touching without overlap; it is read from one 63 by 63 table built from the masks. The duration is the number of contact frames.

**Two observability rules.** A frame is observable when the occluder covers less than 20 percent of the union of the two sprite bounding boxes, each grown by 2 pixels. Under the truth rule the boxes are the true ones, and a video is determinable when every frame whose gap is at most 4 pixels is observable. A video's occluded fraction is the share of its frames that the truth rule calls unobservable. The certificate uses the pixel rule: it sees colours only, takes the boxes of the visible red and blue pixels, and also needs both sprites visible and no grey pixel next to a sprite, because a half hidden sprite has a smaller visible box. A window is observable when all its frames are, and a video when all its windows are. Clip lengths are 16, 18, 20, 22 or 24 frames, so the windows tile the clip and this means every frame. A test checks on 300 videos that a frame the pixel rule accepts is also observable under the truth rule.

**Models.** One network class serves both models: a 2 by 2 patch embedding, a per-frame 3 by 3 convolution, two 3 by 3 by 3 convolutions and a global max pool, 65,109 parameters. The clip classifier reads a whole clip and gets one label per video. The window detector reads windows of 8 frames with stride 2 and gets the exact label of each window (any contact frame inside); a clip's score is its largest window logit. So the window detector has localised labels that the clip classifier lacks, and the comparison is between two training recipes. Both use Adam with a cosine schedule from 0.002, class balanced batches (32 windows or 16 clips), and a fixed number of steps per N (600, 900 and 1,500 for N of 100, 300 and 1,000). Positive windows are drawn by video, so a one-frame event is as likely to be drawn as an eight-frame one.

**Certificate.** A video is certified absent when its score is at most $\lambda$ and every window is observable by the pixel rule. A score above $\lambda$ means happened. Every other video is cannot conclude. When the calibration holds too few events to set a threshold (fewer than 19 at alpha 0.05), no video is decided and every video is cannot conclude. The loss of a calibration event is 1 when the rule certifies it, which does not decrease with $\lambda$. Let $\hat R_n(\lambda)$ be the share of the $n$ calibration events that the rule certifies. The threshold is $\hat\lambda = \max\{\lambda : \tfrac{n}{n+1}\hat R_n(\lambda) + \tfrac{1}{n+1} \le \alpha\}$, the finite-sample rule of conformal risk control for a loss bounded by 1. The guarantee is $\mathbb{E}[\text{risk}] \le \alpha$ over the calibration draw and a new event, and a single draw can exceed $\alpha$.

**Re-splits.** The pool of 4,000 videos is split 200 times: 40 percent of the videos calibrate (only their events are used) and 60 percent test. The same 200 splits are used for every model. All 200 splits of a model use the same pool and the same trained network, so they are not independent draws. The standard errors of H2 and H3 are the standard deviation over the 200 re-splits divided by $\sqrt{200}$. They measure the Monte Carlo error of the re-split average on this pool and this model, and say nothing about another pool or another training run.

**Columns.** Test risk is the share of test events declared absent, with its mean and 5th to 95th percentile over the re-splits. "Splits above alpha" is the share of re-splits whose test risk is above alpha, and "upper bound above alpha" the share whose one-sided 95 percent Clopper-Pearson upper bound is. Absent certified, flagged and undecided are shares of the absent test videos. Events detected and events undecided are shares of the test events that end as happened or cannot conclude. "Certified, not determinable" is the share of the certified absent videos that the truth rule calls not determinable. Occluded fraction bins are 0, (0, 0.15], (0.15, 0.30], (0.30, 0.50] and (0.50, 1]; closest gap bins are 0 to 1, 2 to 3, 4 to 6 and 7 or more pixels. The H4 correlation uses the bins with at least 20 test videos on average.

**Pooled intervals.** For one bin of the pool, each event has three outcomes, missed or not, one per seed. The pooled rate is the number of misses over three times the number of events. Its interval resamples the events of the bin with replacement, keeps the three outcomes of a drawn event together and takes the 2.5th and 97.5th percentiles of the pooled rate over 2,000 replicates (`scripts/pooled_intervals.py`, generator seed 0). An exact binomial interval on the pooled counts would treat the three outcomes of an event as three independent trials and come out too narrow. The interval does not cover the variation between training runs. H1 uses one exact Clopper-Pearson interval per seed, which treats the events of that seed as independent trials for the trained network.

**Data efficiency.** A first-stage window detector trained on N labelled videos is calibrated at $\alpha = 0.05$ on 800 other labelled videos (the `calib` stream, whose labels are not counted in N). It certifies clips of 5,000 unlabelled videos, at most 3,000 of which are kept. A second detector with the same seed and step budget trains on the N labelled videos plus every window of the kept videos as negatives. Both detectors are scored on 2,000 test videos. The paired differences come with a bootstrap that resamples the 2,000 test videos, each with all its windows for the window AUC, and the seeds (2,000 replicates). A draw in which a metric is not defined, because it holds no event or one class of windows, is skipped, and the summary counts the skipped draws of each interval (`auc_difference_skipped_draws` and `false_absence_difference_skipped_draws`). The summaries committed in `results/` predate that count; with 995 events among the 2,000 test videos, a draw without one is not a practical case. "Miss at 10 percent undecided" is the share of test events declared absent at the largest threshold that leaves at most 10 percent of the test videos undecided. The control, added after the first N = 100 runs and noted in `docs/hypotheses.md`, repeats the N = 100 runs with the certified videos that hold an event removed. It reads the simulator labels, which no real pipeline has.

**Motion-only predictor.** Because the speed of the sprites depends on the kind of video (see Videos), a detector can score above chance without seeing contact. `scripts/shortcut.py` measures how far motion alone goes. For each clip, and for each window, it takes the first three frames and computes two features: the mean displacement of the blue centroid per frame, and the mean displacement per frame of the offset between the blue and red centroids. A ridge logistic regression on the two standardised features, fitted on 2,000 videos of the `val` stream, scores the 2,000 test videos against the event label of the clip or the contact label of the window. Its loss is the mean log loss plus 0.001 times the sum of the squared weights. A feature with no known step takes the mean of the fitted rows. The fit keeps the same kind of rows as the scoring, so each row of the table has its own fit. Rows marked no contact or grey keep the clips or windows whose first three frames hold neither, where both sprites are fully visible and the features are pure motion. Rows marked all keep every clip or window, where a covered or hidden sprite also moves its visible centroid. Intervals resample test videos with all their windows (2,000 replicates, generator seed 0).

<!-- table:shortcut -->
AUC of a model that sees only the motion of the first three frames

| scored | rows | positive | AUC of the model [95% interval] | AUC of the blue displacement alone |
|---|---|---|---|---|
| clips, no contact or grey in the first 3 frames | 1375 | 681 | 0.665 [0.636, 0.693] | 0.670 |
| clips, all | 2000 | 995 | 0.674 [0.650, 0.698] | 0.677 |
| windows, no contact or grey in the first 3 frames | 6839 | 1186 | 0.633 [0.609, 0.657] | 0.629 |
| windows, all | 14013 | 4599 | 0.626 [0.609, 0.643] | 0.616 |

mean displacement of the blue centroid per frame in the first three frames, clips with no contact or grey there

| kind | clips | mean pixels per frame |
|---|---|---|
| event | 681 | 2.51 |
| near miss | 546 | 1.88 |
| far | 148 | 1.41 |
<!-- end:shortcut -->

A model that sees only the first three frames scores a clip AUC of 0.665 on the clips with no contact or grey in them, and 0.674 on all clips. The trained detectors score 0.761 to 0.983 on clips (video AUC, plain classifier table) and 0.8614 to 0.9723 on windows (window AUC without extras, data efficiency table). They see the whole clip, so their AUCs do not bound what they take from motion. The study does not isolate whether the detectors use contact. They can use motion, and they can use the occluder, which in 40 percent of the videos is aimed at the middle contact frame of an event or at the closest approach of an absent video.

**Mutation check.** `scripts/mutants.py` applies 118 hand-made faults, one at a time, to the package or to a script in a copy of the repository without its history, and runs the tests on the copy until one fails. The copy is run once without a fault first and has to pass. One test, which checks that each fault text occurs once in the source, reads the changed copy and is skipped. `results/mutants.txt` lists the failing test of each fault.

## Limits

- The videos are synthetic, with two sprites, one event type and one kind of occluder. The numbers describe this simulator.
- The window detector gets the exact label of each window and the clip classifier one label per video, so the comparison mixes two decision rules with two amounts of supervision. A third model that trains the window network on the video label alone, with the largest window logit as its score, would separate the two and was not run.
- The pixel rule is much stricter than the truth rule: 687 of the 2,056 absent videos are determinable and can never be certified. In 501 of them some frame is occluded, but only where the sprites are more than 4 pixels apart, and the certificate asks every window to be observable. The other 186 have no occluded frame, but in each of them a grey pixel touches a sprite in some frame, which the pixel rule refuses.
- The guarantee is on the share of events declared absent, in expectation over the calibration draw. It does not bound the share of events among the certified videos, and the 200 re-splits reuse one pool and one model, so they are not independent draws and their standard errors are not sampling errors.
- The efficiency experiment tests one way to use the certified videos: all their windows as negatives, with the same step budget. A smaller share of extras, a lower weight or a stricter alpha were not run. The 800 calibration videos of the first stage are labelled and are not counted in N. The control reads simulator labels, which no real pipeline has.
- Three seeds per size and one network size; N = 3,000 was not trained. The pooled intervals resample events with their three scores, so they leave out the variation between training runs, which three seeds estimate poorly. The timings in `results/` were taken on a busy machine and say nothing about speed.
- The speed of the sprites is drawn from a range that depends on the kind of video, and the occluder is aimed, in 40 percent of the videos, at the middle contact frame of an event or at the closest approach of an absent video. A model that sees only the first three frames, with no contact or grey in them, scores a clip AUC of 0.665 and a window AUC of 0.633, so the AUCs of the detectors do not show that they see contact, and the study does not isolate it. A generator with one speed range for every kind of video, and a comparison on the first frames of each clip, were not run.

## License

Apache-2.0.

