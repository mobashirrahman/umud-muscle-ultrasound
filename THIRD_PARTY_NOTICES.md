# Third-party code, models and data

This repository contains only code, predictions and summaries. No competition images, labels or model weights are
included; the scripts download them from their original sources.

| Component | Source | Licence | How it is used here |
|---|---|---|---|
| Competition data (309 test images) | [UMUD Challenge on Kaggle](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/data) | CC BY-NC-SA 4.0 | Not redistributed. `docs/figures/real_example_clip04.png` shows one test image with our overlay, under the same licence. |
| Official metric | [paulritsche/umud-score](https://www.kaggle.com/code/paulritsche/umud-score) | Apache-2.0 (Kaggle public notebook) | Vendored unchanged in `scripts/d02_validation/official_metric.py`. |
| Geometry recipe (D01) | [prvsiyan/trying-some-stuff-with-ultrasound-geometry](https://www.kaggle.com/code/prvsiyan/trying-some-stuff-with-ultrasound-geometry), building on [mawramusawwar/umud-two-u-nets-texture-angle](https://www.kaggle.com/code/mawramusawwar/umud-two-u-nets-texture-angle-lb-0-30652) | Apache-2.0 (Kaggle public notebooks) | Adapted into `src/umud/`. |
| Ruler interpretation | [ambrosm/umud-quick-and-dirty](https://www.kaggle.com/code/ambrosm/umud-quick-and-dirty) | Apache-2.0 (Kaggle public notebook) | Independent cross-check of the scale decoder. |
| Supported-depth idea | [auriclee/0-29922-a-small-geometry-fix](https://www.kaggle.com/code/auriclee/0-29922-a-small-geometry-fix) | Apache-2.0 (stated by author) | Basis of the S1 PA fit. |
| U-Net weights (public pair) | [watehell/umud-r34-unet-weights](https://www.kaggle.com/datasets/watehell/umud-r34-unet-weights) | CC BY-NC-SA 4.0 | Downloaded at run time, SHA-256 pinned in `src/umud/checkpoint_hashes.py`. |
| U-Net weights (5 folds) | [prvsiyan/umud-r34-5fold-unet-weights](https://www.kaggle.com/datasets/prvsiyan/umud-r34-5fold-unet-weights) | CC BY-NC 4.0 | Same. |
| Geometry-first solution (D03 base, "A+") | [shivateja005/umud-geometry-first-solution-lb-0-215](https://www.kaggle.com/code/shivateja005/umud-geometry-first-solution-lb-0-215), © 2026 Gaddam Shivateja | GPL-3.0-only | Rebuilt from its public cache and used as the base of the day-3 experiments. Its code is not copied here; `results/submissions/A_plus_v2.csv` and the D03 variants are outputs derived from it. |
| External validation data (D02) | [OSF xbawc](https://osf.io/xbawc/) (NeuAge annotations, static benchmark) | See OSF project | Downloaded by `scripts/d02_validation/fetch_*.py`; not redistributed. |

Because the day-3 work builds on GPL-3.0 code, this repository's code is released under GPL-3.0 (`LICENSE`).
