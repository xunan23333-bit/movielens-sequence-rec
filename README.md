# Movie recommendation from rating histories

Given a user's past ratings, predict which films they will rate next. Even a low rating counts as an interaction. We compare a GRU with single-query attention and rerank their predictions using movie co-occurrence, release years and the user's genre preferences.

## Run

1. Use Python 3.12. Install dependencies with `python -m pip install -r requirements.txt`. The saved run used PyTorch 2.12.0+cu126 on an RTX 4060 Laptop GPU. CPU execution is supported but slower.
2. Place the course files `ratings.csv` and `movies.csv` beside `推荐系统.ipynb`. Ratings need userId, movieId, rating and timestamp. Movies need movieId, title and genres. Tags are optional and unused.
3. Open the notebook in Jupyter and run all 16 code cells in order. No local research scripts or saved weights are required. A run replaces the generated files in `out/`. The included outputs also support reading without retraining.

## Experiment

For each of 610 users, reserve the last five ratings for testing and the preceding five for validation. This leaves 94,736 training rows. Equal timestamps retain their original order. Per-user splits allow calendar overlap across users. These test interactions were also used in earlier coursework experiments.

Both networks read up to 40 ratings with decay 0.95. Training uses 256 sampled negatives per prefix, AdamW, and up to 24 epochs. Every fourth epoch, select the checkpoint with the highest full-catalog validation NDCG@10 on 305 users. A separate 305 users serve as a review group. The GAN experiment in section 7 is separate from the main training data.

Section 8 freezes network predictions. Co-occurrence uses only other users' training records strictly earlier than the user's last training event. Year similarity uses a Gaussian kernel. Centered ratings weight the genre vectors. Normalize each feature by the maximum absolute value among unseen items for that user. Add the three weighted scores to the network output.

For each network, compare 960 settings on the selection group. Average AUC, MAP@10 and NDCG@10 equally across metrics and seeds 42, 7 and 2026. The best mean need not maximize every metric. Both selected 40 rows and a five-year scale. GRU uses decay 0.95 and coefficients (3, 2, 0.1). Query attention uses equal weights across the 40 rows for reranking and coefficients (2, 1, 0.1). The network itself still uses decay 0.95.

## Test results

Each user has five targets and 100 distinct sampled negatives. Validation excludes training and validation items when drawing negatives. Testing excludes all rated items from the negative pool. Pooled AUC compares all candidate pairs. AP divides by five. Full ranking filters training and validation items, retaining the targets. HR is the fraction of users with at least one hit.

| Model | AUC | MAP@10 | NDCG@10 | Full NDCG@10 | Full HR@10 |
|---|---:|---:|---:|---:|---:|
| GRU | 0.8977 | 0.4861 | 0.6133 | 0.0644 | 28.42% |
| GRU + fusion | 0.9091 | 0.4951 | 0.6221 | 0.0605 | 26.89% |
| Query attention | 0.9076 | 0.5073 | 0.6316 | 0.0658 | 28.74% |
| Query attention + fusion | 0.9137 | 0.5139 | 0.6378 | 0.0602 | 26.78% |

Reranking improved all three sampled metrics on average but reduced full-catalog performance. The main test reads training history only. The supplemental test adds validation history to the neural input while keeping the reranking features fixed.

## Output files

- `out/results.json` contains per-seed results, aggregate scores, selected weights and GAN diagnostics.
- `out/grid.csv` records the validation search. `out/progress.json` is an intermediate training log.
- `out/top10.csv` contains ten unrated films per user. After evaluation, the query model trained with seed 42 and the reranker read all known histories for this demonstration.
- The separate historical GAN follow-up in the course package used different sampled candidates. Compare variants within the same protocol.

The MIT license covers the code. Course input files are excluded from the public code repository.
