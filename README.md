# Sequential Movie Recommendation

This course project uses past movie ratings to recommend ten previously unrated movies to each user. It compares a GRU, which reads the history in order, with a single-layer query attention model, which assigns weights to past movies.

## Run the notebook

1. Use Python 3.12 and install the packages in requirements.txt.
2. Put the course files ratings.csv and movies.csv next to 推荐系统.ipynb.
3. Open the notebook and run all 12 code cells in order. CUDA is used when available.

Section 7 splits the GAN experiment into five cells. The saved training and test outputs come from the original run. After reorganizing the code, we regenerated all three augmented datasets and verified that every record matched the original.

The notebook writes metrics to out/results.json and 6,100 recommendations to out/top10.csv.

## Experiment

For each user, the last five ratings are test targets and the previous five are validation targets. Earlier ratings are used for training. Each sampled test compares five targets with 100 fixed negatives. Full-catalog NDCG@10 uses the same targets and filters other known movies.

The selected setting uses 40 past ratings with a decay of 0.95. The model adds genre, smoothed average rating, and rating count to each movie's representation. All rating statistics come from training. The score combines cosine similarity with a movie bias shared by all users. The training setup uses deterministic CUDA operations and resamples negatives each epoch from movies present in training.

## Test results

The main test uses training histories. Results for neural models are the mean and standard deviation across seeds 42, 7, and 2026. The same held-out interactions were used in earlier experiments. The test compares methods on this split.

| Model | Params | AUC | GAUC | MAP@10 | NDCG@10 | FullNDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity Baseline (train count) | 0 | 0.8431 | 0.8437 | 0.3381 | 0.4706 | 0.0328 |
| GRU (Base: 40, equal, none) | 648,064 | 0.8881 ± 0.0018 | 0.8810 ± 0.0021 | 0.4451 ± 0.0044 | 0.5750 ± 0.0048 | 0.0577 ± 0.0016 |
| GRU (Selected: 40, decay 0.95, both) | 649,474 | 0.8977 ± 0.0017 | 0.8937 ± 0.0019 | 0.4861 ± 0.0007 | 0.6133 ± 0.0014 | 0.0644 ± 0.0018 |
| Query Attention (Base: 40, equal, none) | 659,264 | 0.9027 ± 0.0011 | 0.9005 ± 0.0009 | 0.4693 ± 0.0020 | 0.5972 ± 0.0019 | 0.0532 ± 0.0011 |
| **Query Attention (Selected: 40, decay 0.95, both)** | **660,674** | **0.9076 ± 0.0015** | **0.9048 ± 0.0018** | **0.5073 ± 0.0041** | **0.6316 ± 0.0037** | **0.0658 ± 0.0010** |

The supplementary test extends the inference history with validation ratings, without retraining. It is recorded separately in out/results.json.

## GAN augmentation

The unconditional generator uses noise. The conditional generator also sees training ratings and genre preferences. For the popular-movie control, added counts, scores, and times match the unconditional GAN. The ranking scores below average seeds 42 and 7 for 161 validation review users with fewer than 60 training ratings. Added rows count all 303 eligible training users. The genre column compares similarity to the user’s profile with similarity after shuffling profiles.

| Training Arm | Added Rows | Train Genre Personalization Lift | Short-History NDCG@10 | Delta vs Original (95% Bootstrap CI) |
| --- | ---: | ---: | ---: | --- |
| Original (no aug) | 0 | — | 0.7909 | — |
| Unconditional GAN (Top-200 append) | 8,298 | -0.0264 | 0.7908 | -0.0001 `[-0.0129, +0.0119]` |
| Conditional Masked CFGAN (Top-500 prepend 5) | 1,486 | +0.0778 | 0.7894 | -0.0015 `[-0.0084, +0.0057]` |
| Equal-Count Popular Control | 8,298 | -0.0289 | 0.7917 | +0.0008 `[-0.0106, +0.0122]` |

All three confidence intervals include zero. The exported recommendations use query attention trained on the original data.

### Additional checks outside the main run

In two follow-up runs per variant, we kept the same 161 review users and measured full-catalog NDCG@10. The original training data scored 0.13430, and prepending conditional GAN ratings scored 0.12259. For a matched control, we replaced only the generated movie IDs with a uniform sample without replacement from each user’s unrated training top-500 pool (NumPy default_rng seed 20261215, ascending user order). This scored 0.12709. In a separate check, changing only the minimum generated rating from 3 to 0.5 changed 285 of 1,486 ratings and scored 0.12350. Neither change recovered the original performance.

These checks used the generator with seed 42 and recommender seeds 42 and 7. To repeat them, apply each change separately in section 7.4 and use the best validation checkpoint from fit. Rank the full catalog with training items filtered out, retain the five validation targets, and average per-user NDCG@10 for the short-history review group. These supplemental runs are separate from the default notebook outputs.

## Data Credit and License

- Dataset: [GroupLens MovieLens Latest Small](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) — F. Maxwell Harper and Joseph A. Konstan (2015), *The MovieLens Datasets: History and Context*, ACM TiiS, [doi:10.1145/2827872](https://doi.org/10.1145/2827872).
- Code license: MIT (see [LICENSE](LICENSE)).
