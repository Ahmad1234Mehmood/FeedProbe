# FeedProbe: auditing news recommenders with automated personas

A small research project. A news-feed website runs 5 different recommenders. Automated personas
(Playwright) browse it, and we mine patterns in the feeds they receive.

**Question:** Which recommender design and which user behavior make a feed collapse to one topic,
and does a simple fix (exploration) help?

## Pipeline
![Pipeline](pipeline.png)

1. `recommenders.py` - 20,000 articles (AG News, 4 topics). TF-IDF + LSA. 5 recommenders:
   `random` (control), `content`, `lsa_fast`, `content_mmr`, `content_explore` (3 of 10 slots random).
2. `app.py` - FastAPI website. Serves a feed of 10 articles per page, logs every impression and click.
3. `run_audit.py` - Playwright personas. Interest (4 topics) x behavior (focused / curious / random clicker)
   x reading time (deep / glance). 240 sessions, 25 feeds each = 6,000 feeds, 60,000 impressions, 15,328 clicks.
4. `mine.py` - metrics, subgroup discovery (own implementation, WRAcc), held-out check, permutation test, figure.

## Main results (bubble = one topic is >= 70% of the 10 articles)
| Recommender | Feeds in a bubble (25 feeds) | Entropy, last 5 feeds (focused persona) |
|---|---|---|
| random (control) | 1.0% | 1.75 |
| content | 82.3% | 0.50 |
| lsa_fast | 80.5% | 0.56 |
| content_mmr (diversity re-rank) | 83.9% | 0.36 |
| content_explore (30% random slots) | 66.3% | 0.97 |

- The 82.3% is the `content` recommender only. Mean over the 4 personalised recommenders: 78.3%.
- Personalised feeds reach a bubble in about 2 feeds (median), for every persona type, even random clickers.
- Diversity re-ranking (MMR) did not help: the top-50 pool is already one topic.
- Exploration helped most, but it also caps how focused the feed can be.
- Top pattern (found on half of the personas, checked on the other half): *last 3 clicks on the same topic*
  -> bubble rate 78% on held-out personas vs 61% base (lift 1.27). Permutation test: p = 0.005 (200 shuffles).

Files: `fig_topic_share.png`, `summary_*.csv`, `subgroups_*.csv`, `permutation.json`.

## Limits (be honest)
- Simulated personas, not real people. This shows mechanisms, not real-world harm.
- Only 4 coarse topics. The recommenders are simple and have no real popularity or user logs.
- 2 personas per cell (small). Two batches were run (main batch and the exploration batch).
- Rules are about the feedback loop (clicks -> profile -> feed), so some are expected by design.

## Quick check (5 minutes, no audit needed)
```
pip install -r requirements.txt
python mine.py logs.json 200
```
This reads the stored logs and recreates the bubble rates, the subgroup rules, the held-out check, the permutation test and the figure.

## How to run the persona audit
```
bash run_all.sh
```
This downloads AG News, installs the packages and Chromium, then runs two batches of Playwright personas
(batch 1: random, content, lsa_fast, content_mmr = 192 sessions; batch 2: content_explore = 48 sessions). A third batch (48 sessions, `content` only) runs the feed-reset experiment.
The site (`app.py`) is started by `run_audit.py` itself. Raw logs are written to `logs.json` and
`logs_explore.json`. They are also stored in this repo, so you can run `python mine.py logs.json 200` right away (about 5 minutes) without the 35-minute audit. `mine.py` merges both batches.
Personas use fixed seeds. I ran the whole audit again from scratch and got identical results (same bubble rates, same rules, same p-value).

## How to reproduce each main result
| Claim | Where it comes from |
|---|---|
| 82.3% bubble rate (`content`), 66.3% (`content_explore`), 1.0% (random) | `feed_rows.csv` (one row per persona and feed, column `bubble`); `summary_bubble_rate.csv` per behavior; figure `fig_topic_share.png` |
| Subgroup rules | `mine.py` (own WRAcc beam search). Rules found on half of the personas: `subgroups_all_data.csv`. Checked on the other half: `subgroups_heldout.csv` |
| Top rule: last 3 clicks on same topic, lift 1.27 on held-out personas | first row of `subgroups_heldout.csv` |
| Permutation test, p = 0.005 | `permutation.json` (200 shuffles of which session's bubble sequence goes with which session's features; command `python mine.py logs.json 200`) |

You can check all numbers without re-running: the result files are in this repo. Example:
`python -c "import pandas as pd; d=pd.read_csv('feed_rows.csv'); print(d.groupby('rec').bubble.mean())"`

## Extra 1: does a feed reset help? (DSA tool)
The DSA asks platforms to let users reset their feed. In `app.py` there is a `/reset` call that deletes the profile.
48 `content` personas reset their feed after feed 12 (`RESET_AT=12`). Run `python extra_dsa.py logs_reset.json`.

| Feed | Bubble rate |
|---|---|
| 12 (just before the reset) | 83% |
| 13 (right after the reset) | 2% |
| 14 | 69% |
| 15 and later | 88% to 98% |

The reset empties one feed only. The bubble is back in a median of 2 feeds, for all 48 personas, because the personas keep clicking the same topics.
Files: `dsa_reset_bubble_by_step.csv`, `dsa_reset_time_to_bubble.csv`.

## Extra 2: sensitive articles in the feeds
`risk_labels.py` marks an article as "sensitive" if it has one of 18 words (war, killed, attack, terror, crisis, ...).
It is a simple keyword list, not a trained classifier. 10.5% of the 20,000 articles are marked (34% of World articles).
Share of sensitive articles in feeds 11 to 25, for personas interested in World:

| Recommender | Sensitive share |
|---|---|
| random (control) | 9.5% |
| content | 33.7% |
| content_explore | 33.3% |
| lsa_fast | 30.7% |
| content_mmr | 30.3% |

World personas get about 3.5 times more sensitive articles than the control. Command: `python risk_labels.py`.
Limit: the effect also comes from World articles having these words more often. A better label (trained classifier, DSA risk categories) is future work.
Files: `risk_share_by_interest_and_rec.csv`, `risk_share_by_rec.csv`.
