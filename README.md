# FeedProbe: auditing news recommenders with automated personas

I built a small news website with 5 different recommenders. Automated personas (Playwright bots) browse it and I look for patterns in the feeds they get.

The question: which recommender and which user behavior make a feed collapse to one topic? And does a simple fix (some random articles) help?

![Pipeline](pipeline.png)

## How it works

1. `recommenders.py` loads 20,000 articles (AG News, 4 topics). It uses TF-IDF and LSA to build 5 recommenders: `random` (control), `content`, `lsa_fast`, `content_mmr` and `content_explore` (3 of 10 slots are random).
2. `app.py` is the FastAPI website. It shows 10 articles per page and saves every impression and click.
3. `run_audit.py` runs the Playwright personas. Each persona has an interest (4 topics), a behavior (focused, curious or random clicker) and a reading time (deep or glance). That gives 240 sessions with 25 feeds each, so 6,000 feeds, 60,000 impressions and 15,328 clicks.
4. `mine.py` computes the metrics, finds subgroup rules with my own WRAcc code, checks them on held-out personas, runs the permutation test and draws the figure.

## Main results

A feed is a bubble when one topic is at least 70% of the 10 articles.

| Recommender | Feeds in a bubble | Entropy, last 5 feeds (focused persona) |
|---|---|---|
| random (control) | 1.0% | 1.75 |
| content | 82.3% | 0.50 |
| lsa_fast | 80.5% | 0.56 |
| content_mmr (diversity re-rank) | 83.9% | 0.36 |
| content_explore (30% random slots) | 66.3% | 0.97 |

- The 82.3% is for the `content` recommender. The mean of the 4 personalised recommenders is 78.3%.
- Personalised feeds reach a bubble after about 2 feeds (median). This is true for every persona type, even random clickers.
- Diversity re-ranking (MMR) did not help because the top 50 articles are already one topic.
- Exploration helped the most.
- Best rule: last 3 clicks on the same topic. I found it on half of the personas and tested it on the other half. The bubble rate is 78% against 61% base rate (lift 1.27). Permutation test: p = 0.005 with 200 shuffles.

Files: `fig_topic_share.png`, `summary_*.csv`, `subgroups_*.csv`, `permutation.json`.

## Limits

- The personas are bots, not real people. So this shows how the feeds work, not real harm.
- There are only 4 big topics and the recommenders are simple.
- There are only 2 personas per group.
- Many rules come from the feedback loop (clicks change the profile and the profile changes the feed), so some of them are expected.

## Run it

Quick way (about 5 minutes). It uses the saved logs:

```
pip install -r requirements.txt
python mine.py logs.json 200
```

Full audit (about 35 minutes on 2 CPU cores, no GPU):

```
bash run_all.sh
```

This downloads AG News, installs the packages and Chromium and runs 3 batches of personas:
- batch 1: random, content, lsa_fast and content_mmr (192 sessions)
- batch 2: content_explore (48 sessions)
- batch 3: the feed reset test (48 sessions, content only)

`run_audit.py` starts the website by itself. The logs are saved in `logs.json`, `logs_explore.json` and `logs_reset.json`. They are also in this repo. The personas use fixed seeds, so a second run gave me the same numbers.

## Where each result comes from

| Result | Where |
|---|---|
| 82.3% (content), 66.3% (content_explore), 1.0% (random) | `feed_rows.csv` (column `bubble`) and `summary_bubble_rate.csv` |
| Subgroup rules | `mine.py`. Found on half of the personas: `subgroups_all_data.csv`. Tested on the other half: `subgroups_heldout.csv` |
| Top rule, lift 1.27 | first row of `subgroups_heldout.csv` |
| Permutation test, p = 0.005 | `permutation.json` (200 shuffles, command `python mine.py logs.json 200`) |

You can also check the bubble rates without running anything:

```
python -c "import pandas as pd; d=pd.read_csv('feed_rows.csv'); print(d.groupby('rec').bubble.mean())"
```

## Extra 1: does a feed reset help?

The DSA says users should be able to reset their feed. In `app.py` the `/reset` call deletes the profile of a persona. 48 `content` personas reset after feed 12. Run `python extra_dsa.py logs_reset.json`.

| Feed | Bubble rate |
|---|---|
| 12 (before the reset) | 83% |
| 13 (right after) | 2% |
| 14 | 69% |
| 15 and later | 88% to 98% |

The reset only clears one feed. The bubble comes back after 2 feeds (median) for all 48 personas, because the personas keep clicking the same topics.

Files: `dsa_reset_bubble_by_step.csv`, `dsa_reset_time_to_bubble.csv`.

## Extra 2: sensitive articles

`risk_labels.py` marks an article as sensitive if it has one of 18 words (war, killed, attack, terror, crisis and so on). It is a simple word list, not a trained model. 10.5% of the articles are marked (34% of the World articles).

Share of sensitive articles in feeds 11 to 25 for personas who like World:

| Recommender | Sensitive share |
|---|---|
| random (control) | 9.5% |
| content | 33.7% |
| content_explore | 33.3% |
| lsa_fast | 30.7% |
| content_mmr | 30.3% |

World personas get about 3.5 times more sensitive articles than the control. Part of this is because World articles use these words more often. A better label would be a trained classifier. Run it with `python risk_labels.py`.

Files: `risk_share_by_interest_and_rec.csv`, `risk_share_by_rec.csv`.