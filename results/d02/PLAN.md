# D02 — Exact local metric, independent reference validation, bounded PA tuning

User requests a private local scorer and hyperparameter search around S1 for tomorrow. User has no separate references. Use existing day1 isolated environment, two CPU cores, about6GB RAM. No Kaggle submissions in D02; today's five slots are used.

The local score reproduces the official UMUD formula, not hidden Kaggle labels or public/private membership. Vendor the unchanged downloaded organizer implementation; reject missing/extra/nonfinite/duplicate rows, verify a fast numerical implementation against it, and bootstrap paired differences by groups.

## Frozen data and reference definitions

OSF original archives, hashes and notices are retained. The 35 static benchmark images have measured PA/FL/MT, with a mean of the6 or7 available expert raters (R5 missing on18 rows). Keep all35 as a one-time transfer audit, never search data.23 have possible pretraining-image matches and12 have no detected matches; those12 occupy only2 image-layout blocks and have no subject mapping. Therefore full Kaggle transfer cannot be statistically certified by the planned minimum3-block gate.

NeuAge has249 raw/annotated pairs from124 author-identified subjects. Only raw partners enter inference. Expert overlays are translated onto a larger canvas without resizing; qualified raw/annotated pixel registration is>=99.5%, and X/Y resolutions match. A prediction-blind decoder uses2 expert aponeurosis lines and3 tracked fascicle paths, evaluates deep terminal tangents, and requires>=95% overlay reconstruction. It qualifies126 views from87 subjects.123 unsupported references are audited with reasons. Two subjects with registration failures are quarantined, leaving93 development views/64 subjects and31 audit views/21 subjects. All249 raw inputs remain in the inference inventory. The initial nearest-partner audit duplicated one raw input; that unscreened input and its subject are quarantined.248 unique raw inputs were screened, with no detected train/test matches; no detected overlap is not proof of no pretraining.

NeuAge target = expert-line-derived PA, not a complete measured UMUD target. No derived MT or invented millimetre label enters optimization. Pixel/cm comes from calibrated expert metadata, checked against visible ruler structure; reference and predicted PA use the native square-pixel coordinate convention. Blind QA overlay examples from both cohorts are frozen before any model error is examined.

## Search fixed before results

Freeze source/labels/splits/protocol hashes. Run/cache the same12 public networks, verify all checkpoint hashes, then cache only sufficient statistics for the searched PA operations: per-fascicle depth/relative-angle/length, aponeurosis-derived raw texture angle, default measurements and pixel-hash pooling groups. Segmentation thresholds and upstream geometry stay fixed.

24 configurations: pa_at in[0.5,0.65,0.8,0.9], texture_weight in[0.25,0.5,0.75], support_high_quantile in[0.8,1.0]. Low quantile0.2; S1 baseline(0.9,0.5,0.8) included. Public-pair/fivefold mean weights50/50 fixed. Change PA output ONLY; preserve S1 FL/MT exactly, including its original sine blend. No fitted offsets, per-device values, per-image knobs, manual test labels, or fitting to aggregate leaderboard scores.

Rank on development image MAE(PA)/6. Estimate parameter-selection performance by five subject-group folds: choose a configuration using only other folds, then evaluate the held-out fold. Select final configuration on all development data and freeze parameters/hash BEFORE opening either audit. Development trials may be resumed without further audit access; an already-opened audit is never described as fresh.

Promotion requires both: (1) subject-audit PA normalized-MAE delta<=-0.02 and paired subject-bootstrap95% upper<0; (2) measured12-image no-detected-overlap transfer UMUD delta<=-0.005, grouped bootstrap upper<0, at least3 layout blocks. FL/MT exact equality and full prediction coverage are mandatory. With only2 transfer blocks, the transfer certification is expected to be inconclusive; retain S1 as default unless the frozen gates are all met. Report exploratory candidates honestly. No retuning after audit. Bootstrap2000 resamples, seed0.

## Second opinion

Required gpt-6.1-sol critique: CHANGE on the original broad512-trial proposal. Main concern automatically extracted geometry could differ from clinical targets. Validate labels/aspect/units independently; quarantine overlaps, reduce search, specify the promotion endpoint, defer learned offsets, and omit an uninformative five-submission ranking diagnostic. Revised scope is24 PA-only configurations and exact FL/MT preservation.

Revised verdict: GO. Guards: preserve x:y aspect ratio, bootstrap subjects/groups rather than frames, freeze extraction/QA/splits/configurations/thresholds before errors, and retain S1 after a failed/inconclusive audit. These guards are implemented. No disagreements requiring owner approval.
