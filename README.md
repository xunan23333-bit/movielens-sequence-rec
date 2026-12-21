# Movie recommendation from rating histories

Given a user's past ratings, predict which films they will rate next. Even a low rating counts as an interaction. We compare a GRU with single-query attention and rerank their predictions using movie co-occurrence, release years and the user's genre preferences.

For a quick check without the course files, install the dependencies and run [the supplementary notebook](补充实验.ipynb) with its default settings.

## Run the main experiment

1. Use Python 3.12. Install dependencies with `python -m pip install -r requirements.txt`. The saved run used PyTorch 2.12.0+cu126 on an RTX 4060 Laptop GPU. CPU execution is supported but slower.
2. Place the course files `ratings.csv` and `movies.csv` beside `推荐系统.ipynb`. Ratings need userId, movieId, rating and timestamp. Movies need movieId, title and genres. Tags are optional and unused.
3. Open the notebook in Jupyter and run all 16 code cells in order. No local research scripts or saved weights are required. A run replaces the generated files in `out/`. The included outputs also support reading without retraining.

## Experiment

For each of 610 users, reserve the last five ratings for testing and the preceding five for validation. This leaves 94,736 training rows. Equal timestamps retain their original order. Per-user splits allow calendar overlap across users. These test interactions were also used in earlier coursework experiments.

Both networks read up to 40 ratings with decay 0.95. Training uses 256 sampled negatives per prefix, AdamW, and up to 24 epochs. We evaluate every fourth epoch and keep the checkpoint with the highest full-catalog NDCG@10 on 305 validation users. A separate 305 users serve as a review group. The GAN experiment in section 7 is separate from the main training data.

Each movie has 20 genre indicators, a smoothed mean rating and a log rating count. A learned projection adds these features to the movie embedding. The two rating statistics also feed a shared movie bias. Statistics use training data only.

Section 8 freezes network predictions. Co-occurrence uses only other users' training records strictly earlier than the user's last training event. Year similarity uses a Gaussian kernel. We weight genres by ratings standardized within each user and clipped to [−2, 2]. Normalize each feature by the maximum absolute value among unseen items for that user. Add the three weighted scores to the network output.

For each network, we compare 960 settings on the selection group. Average AUC, MAP@10 and NDCG@10 equally across metrics and seeds 42, 7 and 2026. The best mean need not maximize every metric. Both models selected 40 ratings and a five-year scale. GRU uses decay 0.95 and coefficients (3, 2, 0.1). Query attention uses equal weights across the 40 rows for reranking and coefficients (2, 1, 0.1). The network itself still uses decay 0.95.

## Test results

Each user has five targets and 100 distinct sampled negatives. Validation excludes training and validation items when drawing negatives. Testing excludes all rated items from the negative pool. Pooled AUC compares each target score with every negative score across users. AUC ties count as half a win. Ranking breaks ties by ascending movie ID. AP@10 sums precision at each hit in the top ten and divides by five. We average AP@10 and NDCG@10 across users. Full ranking starts with the 9,724 films in the ratings file and removes films rated during training or validation. HR is the fraction of users with at least one hit.

The first three columns use 105 candidates per user. The remaining four cover all eligible films. Both protocols use the same five targets. Values are means over three seeds.

| Model | Sample AUC | Sample MAP@10 | Sample NDCG@10 | Full AUC | Full MAP@10 | Full NDCG@10 | Full HR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0.8431 | 0.3381 | 0.4706 | 0.8433 | 0.0158 | 0.0328 | 14.75% |
| GRU | 0.8977 | 0.4861 | 0.6133 | 0.8974 | 0.0315 | 0.0644 | 28.42% |
| GRU + fusion | 0.9091 | 0.4951 | 0.6221 | 0.9088 | 0.0296 | 0.0605 | 26.89% |
| Query attention | 0.9076 | 0.5073 | 0.6316 | 0.9076 | 0.0317 | 0.0658 | 28.74% |
| Query attention + fusion | 0.9137 | 0.5139 | 0.6378 | 0.9135 | 0.0291 | 0.0602 | 26.78% |

Both models improved on all three sampled metrics and full-catalog AUC. Full-catalog MAP@10, NDCG@10 and hit rate fell. A target moving from rank 500 to rank 50 may outrank many more negatives while remaining outside the top ten. The main test reads training history only. The supplemental test adds validation history to the neural input while keeping the reranking features fixed.

## GAN comparison

We count added ratings across all 303 users with fewer than 60 training ratings. For ranking, the review group contains 161 users below that threshold and 144 with longer histories. The unconditional GAN and random control append ratings that can become training targets. The conditional GAN prepends up to five ratings as context only. All four groups use real histories at validation time. The conditional generator sees the complete training segment. Prepended synthetic inputs can therefore reflect later training events. This offline augmentation experiment is separate from the main models and uses no validation or test ratings to generate records.

For the 161 users with short histories, sampled NDCG@10 was 0.7875 with real ratings alone and 0.7852 with the conditional GAN. The paired 95% interval for the change includes zero. Full-catalog NDCG@10 fell from 0.1343 to 0.1226. The paired 95% interval for that change was [−0.0203, −0.0035]. We averaged seeds 42 and 7 per user and resampled the 161 paired differences 2,000 times. These exploratory intervals describe user sampling only and do not adjust for multiple comparisons. Different candidate pools, insertion positions and training targets prevent us from attributing the difference to the generator alone.

## Supplementary checks

Open `补充实验.ipynb` at the repository root. The default replay uses the three result tables included here and needs neither the course data nor a GPU. Run all cells with `retrain = False` to aggregate the saved seed-level and per-user records in `out/补充实验/` and the resampling results in `out/候选复核.csv`. Set `retrain = True` to train the model variants from the two CSV inputs. The five-candidate-seed check still reads its saved results. For validation, the comparison uses the same 305 review users, 40 events, 0.95 decay, a five-year scale and fixed weights (2, 1, 0.1).

For the five query-attention variants, the replay also reports pooled full-catalog AUC and MAP@10. Other architectures leave those two CSV columns blank. Fixed weights led on full MAP@10 (0.06059), while joint training led on full HR@10 (41.64%). The joint model uses up to three historical feature snapshots per user, each computed from a prefix available at prediction time. These review results do not replace the test scores above.

The GRU padding check takes the state at the last real rating. It is a validation-only experiment. The historical GAN follow-up excluded later test items from validation negatives. Its archived results are shown separately. New runs use the current validation sampler and should not be expected to reproduce the historical sampled scores.

## Output files

- `out/results.json` contains per-seed results, aggregate scores, selected weights and GAN diagnostics.
- `out/grid.csv` records the validation search. `out/progress.json` is an intermediate training log.
- `out/top10.csv` contains ten unrated films per user. After evaluation, the query model trained with seed 42 and the reranker read all known histories for this demonstration.
- The historical GAN follow-up used different sampled candidates. Compare variants within the same protocol.

The MIT license covers the code. Course input files are excluded from the public code repository.
