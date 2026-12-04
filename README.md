# Measuring muscle architecture in ultrasound images

**Kaggle · [UMUD Challenge: Muscle Architecture in Ultrasound Data](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data) · November 2026**

From a single B-mode ultrasound image of a skeletal muscle, predict three numbers that physiologists measure by hand:
the **pennation angle** (PA, degrees), the **fascicle length** (FL, mm) and the **muscle thickness** (MT, mm).
The test set has 309 images from five scanner types. Scores are normalised mean absolute errors (lower is better):

$$\text{score} = \tfrac13\left(\tfrac{\text{MAE}_{PA}}{6^\circ} + \tfrac{\text{MAE}_{FL}}{12\,\text{mm}} + \tfrac{\text{MAE}_{MT}}{3\,\text{mm}}\right)$$

This was a three-day sprint (12–14 November 2026, ten submissions in total), run as a series of pre-registered
experiments: each day's plan and candidates were written and hash-frozen before any score was seen.

| | Score | Position |
|---|---:|---|
| **Final private leaderboard** (67% of test, decides the ranking) | **0.25335** | **29th of 690 teams (top 5%)** |
| Final public leaderboard (33% of test) | 0.21529 | 63rd of 690 |
| Day 1, own pipeline | 0.29570 public · 0.33640 private | 174th of 686 before the day-3 submissions |
| Winning team | 0.15579 public | |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/leaderboard_dark.png">
  <img alt="Histogram of public leaderboard scores for 690 teams, with the top-3 cutoff at 0.170, our final score at 0.215 (rank 63) and our day-1 score at 0.296 (rank 174)." src="docs/figures/leaderboard_light.png">
</picture>

## The task in one picture

<p>
<img src="docs/figures/measurement_schematic.png" width="49%" alt="Schematic: superficial and deep aponeuroses, fascicles between them, with PA, FL and MT marked.">
<img src="docs/figures/real_example_clip04.png" width="49%" alt="Real test image with the predicted superficial and deep aponeurosis lines, three thickness arrows and one fascicle.">
</p>

*Left:* what is measured. MT is the distance between the inner edges of the two aponeuroses; PA is the angle of a
fascicle against the deep aponeurosis; FL is the fascicle's length between them, extrapolated when it leaves the frame.
*Right:* one test image (Telemed ArtUs) with our predicted lines: PA 11.6°, FL 88.7 mm, MT 18.3 mm.

The hard part is not segmentation, it is **geometry and calibration**: every scanner burns its own ruler, viewport and
pixel aspect into the screenshot, and a 5% scale error costs more than a mediocre mask.

## What we did

### Day 1: own inference pipeline (`src/umud/`, `scripts/d01_inference/`)

```mermaid
flowchart LR
    A[Raw image<br/>TIFF / PNG] --> B[Layout detection<br/>scanner, viewport]
    B --> C[Ruler decoding<br/>OCR + repeated tick spacing<br/>→ px/mm in x and y]
    A --> D[12 ResNet-34 U-Nets<br/>6 aponeurosis/fascicle pairs<br/>+ horizontal-flip TTA]
    D --> E[Aponeurosis lines<br/>fascicle segments]
    C --> F[Geometry]
    E --> F
    F --> G[MT at 25/50/75% width<br/>PA: depth-bounded fit + texture angle<br/>FL: extension blended with MT/sin PA]
    G --> H[50% public pair +<br/>50% five-fold mean]
    H --> I[submission.csv]
```

- Built on public Kaggle notebooks and checkpoints (credited in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)),
  re-implemented as a content-addressed, order-invariant driver. All 12 checkpoint hashes are pinned and loaded with
  `weights_only=True`.
- **Two bugs found before submitting.** (1) The public notebook ranking we started from sorted scores in the wrong
  direction for a lower-is-better metric. (2) An independent ruler audit found Philips Lumify screenshots cropped before
  the end of the depth ruler, giving a 21% scale error on those images. The fix replaces span/OCR-depth with repeated
  tick spacing. All 58 Lumify fits had 100% gap consistency and agreed with an independent public decoder to within 0.65%.
- Five variants (S1–S5) changed one thing each and were frozen with SHA-256 hashes before the first score came back.
- **Reproducibility:** after the original GPU node failed, the full 309-image run was rebuilt on another machine from
  raw images. S1–S4 came out byte-identical to the uploaded files. S5 (a six-head median) differed only in low-order
  digits.

### Day 2: an honest local validation set (`scripts/d02_validation/`)

There is no labelled validation data with the competition's targets, so we built one from public research archives
([OSF xbawc](https://osf.io/xbawc/)):

- 249 expert-annotated vastus lateralis images (NeuAge). A prediction-blind decoder reconstructs the experts' drawn
  aponeurosis and fascicle lines from the overlays (≥ 95% reconstruction, ≥ 99.5% raw/overlay pixel registration).
  It qualified **126 views from 87 subjects**, split by subject into 93 development and 31 audit views. Two subjects
  with registration failures were quarantined.
- 35 static benchmark images with 6–7 expert raters each as a one-off transfer audit. Images that might overlap with
  model pre-training were screened out.
- A local scorer that wraps the organisers' metric unchanged, with a faster implementation tested against it.
- A pre-registered 24-configuration PA search with subject-grouped cross-validation and bootstrap promotion gates.
  The original compute node went down before the search ran, so day 3 moved on to the strongest public base instead.

### Day 3: stronger base, then stress-testing it (`scripts/d03_review/`)

- Rebuilt the public **geometry-first solution** by Gaddam Shivateja (GPL-3.0; LB 0.215) from its published cache and
  checked it against the reference output. This is the final submission. Its core is ConvNeXt/U-Net++ maps, explicit
  clip detection, per-scanner native-pixel geometry and shrinkage. We did not write that model, and the table below
  credits it as such.
- Tried to beat it four ways, each a single controlled change:
  1. **Vision-language reviewers.** Two GPT-6.1 models measured all 28 Telemed video clips from overlay images, guided
     by a written protocol. On six public benchmark images with expert labels the model was clearly better
     (table below), and a 35% FL blend toward the reviewers' consensus was worse on the leaderboard.
  2. **Learned PA orientation-field head**, blended 50% on non-Telemed images.
  3. **Global Telemed FL offset** of +2 mm.
  4. **Hedge** without the scanner constants that had been tuned on the public leaderboard.
- A literature search checked whether any paper or archive publishes the test labels (none does), and found that
  one competitor's complete manual annotation scored only 0.459. See
  [`docs/research/test_label_search.md`](docs/research/test_label_search.md).

| On 6 expert-labelled benchmark images | MAE PA / 6° | MAE FL / 12 mm | MAE MT / 3 mm | Score |
|---|---:|---:|---:|---:|
| Model (A+) | **0.075** | 0.184 | **0.589** | **0.283** |
| GPT-6.1 reviewer "sol" | 0.164 | 0.387 | 0.630 | 0.394 |
| GPT-6.1 reviewer "terra" | 0.445 | 0.396 | 0.623 | 0.488 |
| Reviewer consensus | 0.245 | **0.180** | 0.608 | 0.344 |

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/public_vs_private_dark.png">
  <img alt="Dot plot of public and private scores for all ten submissions. Private is 0.02 to 0.04 worse than public for all but S2; the ordering is largely preserved." src="docs/figures/public_vs_private_light.png">
</picture>

| Day | Submission | What changed | Public | Private |
|---|---|---|---:|---:|
| D01 | S1 | Own 12-model ensemble, supported-depth PA fit | 0.29570 | 0.33640 |
| D01 | S2 | S1 with square pixels | 0.41829 | 0.41741 |
| D01 | S3 | S1 with aponeurosis threshold 0.6 | 0.30694 | 0.33593 |
| D01 | S4 | S1 with weighted-median PA from deep segments | 0.29867 | 0.33537 |
| D01 | S5 | S1 with median over six model heads | 0.32047 | 0.34646 |
| D03 | **A+** | Rebuilt public geometry-first solution | **0.21529** | **0.25335** |
| D03 | GPT-FL35 | A+ with 35% FL blend toward VLM consensus (Telemed) | 0.22586 | 0.25565 |
| D03 | PA-field50 | A+ with 50% learned-field PA (non-Telemed) | 0.21836 | 0.25420 |
| D03 | Telemed+2 | A+ with +2 mm Telemed FL | 0.21838 | 0.26113 |
| D03 | final_A | A+ without leaderboard-tuned constants | 0.23041 | 0.27122 |

Machine-readable: [`results/submissions.csv`](results/submissions.csv). All ten prediction files are in
[`results/submissions/`](results/submissions/).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/pipeline_agreement_dark.png">
  <img alt="Three scatter plots of day-1 versus final predictions per test image. MT barely moves (mean change 0.09 tau), PA moves 0.26 tau, FL moves most at 0.54 tau." src="docs/figures/pipeline_agreement_light.png">
</picture>

Between the day-1 pipeline and the final one, muscle thickness barely moved (0.09 τ). The predictions that changed
were **fascicle length** (mean change 0.54 τ) and **pennation angle** (0.26 τ), so the 0.08 gain on the leaderboard
must come from those two. FL is the quantity that has to be extrapolated outside the image, and it depends on PA and
on the scale in both axes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/predictions_by_scanner_dark.png">
  <img alt="Strip plots of final PA, FL and MT predictions per scanner. Telemed ArtUs (140 images) has the lowest PA and the longest, most spread-out FL." src="docs/figures/predictions_by_scanner_light.png">
</picture>

The test set is dominated by Telemed ArtUs video clips: 140 images in 28 clips of 5 near-identical frames. These
have the flattest angles and the longest fascicles, so they are where FL errors concentrate. That is why most day-3
experiments targeted them.

## What I learned

1. **Calibration beats segmentation.** Changing only the pixel aspect ratio (S2) cost +0.12, more than every model
   change combined. The cropped-ruler bug alone moved 58 images by 21%.
2. **Public→private shift was uniform, not a shake-up.** Every submission except S2 lost 0.026–0.043 on private,
   and the best submission stayed best. Many other teams fell further, so we climbed from 63rd on the public board to
   29th on the private one: a robust, unexotic pipeline beats one tuned to the 33% public split. The only reorderings were between near-ties: S1, S3 and S4 finished within
   0.001 of each other on private, so the public board's 0.011 spread between them was mostly noise.
3. **The overfitting hedge was the wrong call.** `final_A` removed the scanner constants that had been tuned on the
   public leaderboard, expecting them to overfit. It was worse on private too (0.271 vs 0.253), so those constants
   captured real per-scanner calibration.
4. **VLMs are not annotators here (yet).** The two vision-language reviewers disagreed with each other by 10.5° in
   PA on one benchmark image, and both lost to the segmentation model on expert-labelled images. Blending toward
   them hurt.
5. **Hand labels are not an oracle.** One competitor's full manual annotation of the test set scored 0.459, worse
   than most automatic pipelines. By our estimate the top-3 cutoff (0.170) sits close to inter-rater agreement, so
   the remaining 0.045 gap to the top three is a matter of reproducing the organisers' raters' conventions
   per scanner.
6. **Process pays off under time pressure.** Independent audits of the inputs caught both day-1 bugs before they
   cost a submission. Freezing candidates and hashes before looking at scores kept the comparisons clean, and it is
   why the day-1 run could be verified byte-for-byte after the original GPU node failed.

## Repository layout

```
src/umud/                 geometry, scale/ruler decoding, segmentation, texture angle (D01)
scripts/d01_inference/    driver, median refinement, validation/submission, ruler & benchmark audits
scripts/d02_validation/   OSF data fetch, expert-line decoder, data prep, official + fast local metric, tests
scripts/d03_review/       VLM review packets, static calibration, clip contact sheets, human-review page
scripts/make_figures.py   renders every figure in docs/figures from results/
results/                  submissions.csv, all 10 prediction CSVs, per-day plans/summaries/audits,
                          anonymised public leaderboard (rank, score)
docs/research/            literature search on test-set provenance
```

## Reproducing

```bash
pip install -r requirements.txt
# Data and weights come from Kaggle (needs a Kaggle API token and acceptance of the competition rules)
python scripts/d01_inference/download_data.py
python scripts/d01_inference/download_weights.py
PYTHONPATH=src python scripts/d01_inference/driver.py \
    --input-root <assets dir> --image-dir <test image dir> --root runs/d01 --expected-rows 309
python scripts/d01_inference/refine_median.py
python scripts/d01_inference/finish_and_submit.py --local-folder runs/d01     # validates; --submit uploads

python scripts/make_figures.py        # regenerate the figures from results/
```

The scripts are archived as they ran. Some still assume the original workspace layout (`work/day1/…`) or take
`UMUD_ROOT`, so expect to adjust paths. The day-1 environment was Python 3.11, PyTorch 2.6.0 + CUDA 12.4, on an
RTX 2060 SUPER (8 GB).

## Credits and licence

Code: GPL-3.0 ([`LICENSE`](LICENSE)). Competition data and checkpoints are not redistributed. Their licences and all
upstream notebooks are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The final submission is a rebuild
of Gaddam Shivateja's public solution. The example image is a competition test image (CC BY-NC-SA 4.0).
