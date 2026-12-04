# D03 final submissions and selection

All five slots for 2026-11-14 are used. Public leaderboard, 686 teams, top-3 cutoff 0.17080.

| Ref | Public score | What it is | Role |
|---|---:|---|---|
| **58344745** | **0.21529** | `A_plus_v2` public geometry-first solution, rebuilt | **Primary final submission** |
| 58347643 | 0.21836 | PA-field head blend, alpha 0.50, non-Telemed | Near-duplicate; second-best public |
| 58347706 | 0.21838 | Telemed FL +2 mm global | Rejected; worse |
| 58346686 | 0.22586 | GPT FL consensus blend, 35% | Rejected; worse |
| 58347742 | 0.23041 | `final_A` no-LB-constant hedge | **Private-LB hedge** |

## How to set the two final submissions

Kaggle exposes final-submission selection only in the web UI, not the API.

1. Open the competition's **My Submissions** page:
   `https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/submissions`
2. Tick **58344745** and **58347742**.
3. Click **Submit** / **Select as final** (the wording varies).

If no selection is made, Kaggle automatically selects final submissions; the primary is safe either way, but the hedge will not be used unless selected.

## Recommendation

- Select **58344745** as the first final submission. It is the best public score and the best available model.
- For the second final submission:
  - choose **58347742** (`final_A`, 0.23041) if you want a private-leaderboard hedge against the five public-tuned group constants;
  - choose **58347643** (0.21836) if you want the second-best public score and accept that it is a near-duplicate of the primary.

The public/private split is 33/67. `A_plus_v2` includes five scanner-level constants tuned on the public leaderboard; `final_A` removes the five `A_plus_v2` constants (while keeping the G0 head and the J4 MT constant). The hedge is lower on public but more robust if the constants overfit.

## What was tried today

- GPT-6.1-sol/terra clip review: 56 structured reviews; static benchmark calibration showed the 0.215 model was better on PA/MT, and the FL-only 35% blend scored 0.22586.
- PA-field head blend (alpha 0.50): 0.21836.
- Telemed FL +2 mm: 0.21838.
- No-LB `final_A` hedge: 0.23041.

All local perturbations of the 0.215 model were worse. The model is locally optimal on the public LB.

## Honest assessment

The top-3 cutoff (0.17080) is essentially the human inter-rater agreement floor. No publication or public dataset releases the 309 test labels; the only known manual annotation is private. The public 0.215 solution is rank ~57, and the remaining 0.0445 gap could not be closed with the public data, model weights, GPT second opinions, or global calibration in the available time. Top 3 was not reached.

The literature report is at `reports/UMUD test set publications.md`. The human review page and guide remain at `results/experiments/D03/human_review.html` and `HUMAN_REVIEW_GUIDE.md` for future use.
