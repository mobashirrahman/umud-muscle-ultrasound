# D01 — Five automated UMUD candidates, 12 November 2026

User explicitly authorized five submissions today. Live competition metadata reports zero prior submissions, daily limit five, deadline 14 November 2026 23:00 UTC. User instructions override copied CASMI-specific submission prohibition; irrelevant CASMI paths/data/metrics are not used. Limit local CPU to two threads and approximately6GB RAM. Use free private Kaggle GPU for raw-image inference; no local or remote shared GPU is assigned.

## Evidence and decision fixed before results

scoreDescending was the wrong direction for this lower-is-better metric. Audit live pages and strongest ascending sources. Official metric weights MAE(PA)/6, MAE(FL)/12, MAE(MT)/3 equally, tiny median/RMSE tie breakers. Public code and score claims are not independent validation. No scalar competition CV available; paired-mask training stems cannot be assumed matched. No manual test labels, per-case leaderboard offsets or filename/input-order dependence.

Five fixed candidates, all based on raw-image ResNet34 U-Net inference with horizontal TTA; measure each of six public apo/fasc model pairs separately. Bounded PA regression clips evaluation depth0.9 to20th/80th percentiles of observed segments.

1. S1: reproduce strongest accessible upstream recipe: source x/y ruler scale; apo threshold0.5; PA50% bounded-depth fit and50% texture; FL0.9 times geometric extension blended25% with MT/sin(PA); final50% public pair and50% mean of five folds.
2. S2: S1 with square pixels, sx=sy from vertical ruler (horizontal1cm ticks only where vertical unavailable).
3. S3: S1 with apo threshold0.6; a reported held-out mask proxy favors this but is not verified scalar CV.
4. S4: S1 with weighted-median PA from observed deeper-half segments, avoiding depth regression. All other settings unchanged.
5. S5: S1 with componentwise median across six model-pair measurement heads rather than arithmetic family average. Tests robustness to segmentation/geometric outliers; correlated models limit its evidence.

Write all five files and freeze hashes before any score is viewed. Check309 rows, exact test ID coverage, columns, finite values, physiological ranges, no duplicate variants. Validate synthetic geometry and raw-image renamed/shuffled inference equivalence on representative images; content-sorted internal aliases and content-addressed caches remove filename/order dependence. Save input/model/code provenance, required licensing, and every fallback. Submit all five per user request; public scores rank candidates but do not justify clean generalization claims. No per-image/clip leaderboard feedback is used.

## Second opinion

Codex gpt-6.1-sol, /root/second_opinion: CHANGE. Most likely failure is assets/runtime and subtle reproduction errors. Keep controlled scale comparison; threshold evidence requires qualification. Original three-fascicle/local-insertion variant changes too much; arbitrary ensemble of geometry variants is not supported. Strengthen whole-pipeline rename/order check. Establish raw-image baseline before submission.

Changed: dropped multi-change spatial geometry candidate and arbitrary A/B/C/D blend; use one robust PA alternative and model-head median. Retain five submissions because user explicitly requests five, acknowledging limited independent support for alternatives. Do not use saved measurement replay as image inference.
