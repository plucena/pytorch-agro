# Training the model

This page explains how the harvest model **`hybrid_v1`** is trained: the techniques, the files involved at each step, and the tools and libraries used. It is written for developers who want to read, change or rerun the training code.

- **What the model is and how it scores:** [MODEL.md](MODEL.md).
- **The data files:** [DATASET.md](DATASET.md).
- **Retraining on new data and shipping a new version:** [MODEL_UPDATE.md](MODEL_UPDATE.md).

---

## 1. Overview

`hybrid_v1` is trained in two stages, on the train split only:

1. **B3, a parametric curve model,** is fitted with classical least squares (SciPy and scikit-learn). It gives each variety's maturation curves and, for any forecast date, an estimate of six plot parameters θ.
2. **A PyTorch network learns bounded corrections to B3.** Its output layers start at zero, so before training the model is exactly B3. Training runs end to end through B3's curve formulas.

Checkpoints are chosen by **harvest regret on the val split**, not by the training loss. After training, the decision settings are tuned on val and the model is exported to a folder with no Python pickles.

```
agro synth          data/synthetic/v0.2/<variant>/     plots, weather, samples, truth, curves, splits
agro prepare        issues.parquet + normalizer.json   forecast dates with oracle labels; train-only scalers
agro train          runs/train/<name>/                 stage 1: fit B3; stage 2: train the corrections
                                                       model.pt, history.csv, train.log (safety margin tuned on val)
agro export         models/<name>/                     weights.pt + JSON files, no pickles
agro backtest       runs/backtest/...                  tune the expected-value rule on val, then export again
```

---

## 2. Tools and libraries

All dependencies are declared in [pyproject.toml](pyproject.toml). Python 3.11 or later is required; the project uses 3.12.

| Library | Version | Used for in training |
|---|---|---|
| **PyTorch** (`torch`) | ≥ 2.2 | the network (`nn.Module`, `Conv1d`, `Embedding`, `LayerNorm`), autograd, `Dataset`/`DataLoader`, the AdamW optimizer, the cosine learning-rate schedule, gradient clipping, `torch.save`/`torch.load` |
| **NumPy** | ≥ 1.26 | building each training example, padding, seeded random generators (`np.random.default_rng`, `SeedSequence`) |
| **pandas** | ≥ 2.1 | the plot, sample, issue-date and history tables |
| **PyArrow** | ≥ 15 | reading and writing the Parquet files |
| **SciPy** | ≥ 1.11 | `scipy.optimize.least_squares`: B3's variety curves (bounded trust-region fit) and each plot's θ (Levenberg–Marquardt MAP fit) |
| **scikit-learn** | ≥ 1.4 | `Ridge` for B3's prior on θ; `HistGradientBoostingRegressor` for the B2 baseline |
| **pydantic** | ≥ 2.6 | validated configuration objects (`ModelConfig`, `DataConfig`, `ProcessorConfig` in `config.py`) |
| **PyYAML** | ≥ 6 | the `configs/*.yaml` files and `--set` overrides |
| pytest | ≥ 8 (dev) | the training and leakage tests (§7) |
| matplotlib | ≥ 3.8 (dev) | sanity plots from `agro synth --plots` |
| hatchling | build | packaging; installs the `agro` command line |
| GitHub Actions | CI | runs the test suite on CPU-only PyTorch on every push and pull request (`.github/workflows/ci.yml`) |

**Hardware.** Training runs on `cpu`, `mps` (Apple GPU) or `cuda` (`--device`). `hybrid_v1` was trained on Apple MPS: about 30 s per epoch, about 25 minutes in total including the val checks. The expected-value tuning, which draws many curve samples, ran on CPU.

The web app's libraries (Django, HTMX, Plotly, django-q2) only serve the trained model and play no part in training.

---

## 3. Files

### Inputs

| File | Written by | Used for |
|---|---|---|
| `data/synthetic/v0.2/reference/plots.parquet` | `agro synth` | static features, availability dates, cohort and split of each plot-season |
| `.../weather.parquet` | `agro synth` | daily weather per farm, 1998–2026 |
| `.../samples.parquet` | `agro synth` | noisy lab samples and fruit counts: the inputs and the training targets |
| `.../curves.parquet`, `truth.parquet` | `agro synth` | hidden noise-free curves: only for the oracle labels and for scoring on val |
| `.../issues.parquet` | `agro prepare` | one row per plot-season and forecast date, with the oracle's best day `t_star_day` |
| `.../normalizer.json` | `agro prepare` | means, SDs and category vocabularies, fitted on train only |
| `configs/model.yaml` | by hand | network size, loss weights, optimizer settings |
| `configs/data.yaml` | by hand | splits, forecast-date schedule, weather scenarios, GDD settings |
| `configs/processor.yaml` | by hand | quality limits and objective used by the harvest rule and the val score |

`data/` and `runs/` are gitignored: regenerate the data with `agro synth` and `agro prepare` (§6).

### Code

| Path | Role in training |
|---|---|
| `src/pytorch_agro/cli.py` | the `agro` commands; `_train` reads the configs, applies `--set` overrides and starts the run |
| `src/pytorch_agro/train.py` | `MaturationNetForecaster`: builds the model, the training loop, val checks, early stopping, save and load |
| `src/pytorch_agro/models/curve_baseline.py` | B3: variety curve fits, per-plot θ, the ridge prior, the MAP estimate and its Laplace covariance |
| `src/pytorch_agro/models/maturation_net.py` | the shared network backbone and `compute_loss` (all loss terms) |
| `src/pytorch_agro/models/hybrid.py` | `HybridNet` (the correction heads), `b3_curves_torch` (B3's formulas in PyTorch), `B3Augment` (adds B3's estimates to each example) |
| `src/pytorch_agro/data/dataset.py` | `SyntheticTables.item` (builds one example from what was known at the forecast date), `IssueDataset`, `fit_normalizer` |
| `src/pytorch_agro/data/scenarios.py` | weather known at the forecast date, then historical scenarios |
| `src/pytorch_agro/data/features.py` | the 16 daily channels (GDD, water deficit, hot days, rain windows, flags) |
| `src/pytorch_agro/data/schema.py` | which columns are inputs and when each becomes available |
| `src/pytorch_agro/data/collate.py` | pads variable-length samples into batches with validity masks |
| `src/pytorch_agro/data/normalize.py` | the `Normalizer` and its JSON format |
| `src/pytorch_agro/data/splits.py`, `issue_dates.py` | farm cohorts and crop-year splits; the forecast-date schedule |
| `src/pytorch_agro/evaluate.py` | `tune_margin` and the regret score used to select checkpoints |
| `src/pytorch_agro/uncertainty.py` | curve samplers and the expected-value tuning done after training |
| `src/pytorch_agro/export.py` | the pickle-free export and its loader |
| `src/pytorch_agro/config.py` | pydantic models for every config file, with defaults |

### Outputs

| File | Content |
|---|---|
| `runs/train/<name>/model.pt` | the best checkpoint: weights, config, normalizer, the fitted B3, val regret and margin, history. **A pickle:** only load ones you created |
| `runs/train/<name>/history.csv` | one row per epoch (columns in §6) |
| `runs/train/<name>/train.log` | the same lines as printed during training |
| `models/<name>/` | the export: `weights.pt`, `model_config.json`, `normalizer.json`, `b3.json`, `decision.json` (MODEL.md, Appendix C) |

---

## 4. Data techniques

### Synthetic data with independent random streams

The data comes from an agronomic simulator (`src/pytorch_agro/synth/`, settings in `configs/synth.yaml`). Each part of the simulator draws from its own named random stream (`synth/rng.py`: the seed plus a CRC32 of the stream's name, through NumPy's `SeedSequence`). Changing one rule, such as a variety's maturity, doesn't shift the random draws of another part, such as the sampling schedule. That keeps the simulator variants comparable.

### Splits by farm and by crop year

Plot-seasons are split two ways at once (`data/splits.py`, `configs/data.yaml`):

| | Crop years 2010–2018 | 2019 | 2020 | 2021 | 2022–2024 |
|---|---|---|---|---|---|
| **Cohort A** (70% of farms) | train | embargo | val | embargo | test |
| **Cohort B** (15%) | — | embargo | val | embargo | test |
| **Cohort C** (15%) | — | embargo | — | embargo | test |
| **Triângulo Mineiro** (held-out region) | — | — | — | — | test_ood |

- **Embargo years** (2019, 2021) are dropped, so no season overlaps two splits.
- **Cohorts are stratified by region,** so every cohort covers every region.
- **Cohort B** tests farms the model has never seen, in the val and test years.

Training uses only the **5,347 train plot-seasons**. Val (11,806 forecast dates) selects checkpoints and tunes settings. Test is scored once, at the end (RESULTS.md).

### Forecast dates

Each plot-season has a forecast every 14 days, from a fixed day after bloom (120, 170 or 220 for early, mid and late varieties) to a fixed last day (`data/issue_dates.py`). The schedule depends only on the bloom date and the variety group, never on the hidden best day, so the schedule itself can't leak the answer.

### Only what was known on the forecast date

`SyntheticTables.item(ps_id, tau_day, scenario)` is the single place where examples are built, and it enforces availability:

- **Static features** with an availability date (leaf N, greening incidence, CVC, crop load) are masked until that date has passed. The model also receives the mask.
- **Lab samples** are inputs only once their results are available (sample day plus lab delay).
- **Weather** is observed through the day before the forecast date, then filled from a scenario.

Every example records the latest weather and sample dates it read (`audit_weather_until`, `audit_samples_until`), and the tests check them (§7).

### Weather scenarios as augmentation

For the days after the forecast date, the model never sees the real weather. `data/scenarios.py` fills them from the same farm's weather on the same calendar days **k years earlier**, k from 2 to 11. With k ≥ 2 every source date lies before bloom.

- **`climatology`:** the mean over all k, smoothed with a 15-day moving average. Used for val checks and predictions.
- **one analog year k:** used for the expected-value samples and for training.
- **`random`, during training:** each example uses climatology half the time and a random analog year otherwise. This exposes the network to realistic weather spread instead of a single smooth average.

### Labels

- **The lab samples of the whole season,** including those after the forecast date, are the training targets. They are passed separately from the inputs and never enter the network's input tensors.
- **The oracle's best day** `t_star_day` is computed by `agro prepare` from the hidden curves. It exists for an optional loss term, which `hybrid_v1` doesn't use (`lambda_date=0`, §5.3).

### Normalization

`fit_normalizer` (run by `agro prepare`) fits everything on **train only**:
- static features: mean and SD over train plot-seasons,
- forecast-date features (bloom day of year as sin/cos, days since bloom): over train forecast dates,
- daily channels: over 400 random train seasons with fully observed weather,
- sample features: over all train samples,
- category vocabularies for region, variety, variety group and rootstock, with index 0 reserved for unknown values.

Missing values become 0 after scaling, and a separate mask tells the network which values were present. A column that is entirely missing gets mean 0 and SD 1.

### Batching

Each plot-season has a different number of samples. `collate_issues` pads samples and targets to the longest in the batch and adds validity masks (`sample_valid`, `target_valid`, `target_mask`), so padding never enters the encoder or the loss. Fixed-size inputs (static features, the 481 × 16 daily channels, B3's parameters) are stacked directly.

---

## 5. Model training techniques

### 5.1 Stage 1: fitting B3

`CurveBaseline().fit(tables)` runs at the start of `agro train --kind hybrid`, on train plot-seasons only. It takes under a minute.

1. **Variety curves.** For each of the 7 varieties, five curve formulas against cumulative GDD (logistic weight; juice rise, plateau and decline; Brix rising to a ceiling; acidity decaying to a floor; retention from a rising hazard) are fitted to all train samples with `scipy.optimize.least_squares`, with bounds and starting values scaled to the variety's typical GDD at harvest. Retention is fitted to log ratios of fruit counts.
2. **Measurement noise.** The residual SD of each measurement is estimated in two passes: around the variety curves, then around the per-plot fits.
3. **Per-plot θ.** For every train plot-season, the six parameters (weight scale, maturation speed, juice shift, Brix shift, acid scale, fruit-drop scale) are fitted to all of its samples with weak priors.
4. **A prior from plot features.** A scikit-learn `Ridge` regression (α = 1) of θ on 11 standardized plot features plus a one-hot rootstock gives the prior mean for any plot. The SD of its residuals gives the prior width.

**At a forecast date,** `posterior()` finds the MAP estimate of θ from the samples available at that date, shrunk toward the prior, using Levenberg–Marquardt least squares (`method="lm"`). The Laplace approximation `pinv(JᵀJ)` gives θ's covariance, used later for uncertainty sampling.

These estimates depend on the plot and the forecast date but not on the weather scenario, so `B3Augment` caches them: each one is computed once and reused across epochs.

### 5.2 Stage 2: the network

**Backbone** (`models/maturation_net.py`, shared with the stand-alone MaturationNet):

| Part | Technique |
|---|---|
| Static encoder | learned embeddings (8 dimensions) for the 4 categories, concatenated with values and masks, then a 2-layer MLP |
| Sample encoder | DeepSets: an MLP on each available sample, then mean and max pooling over samples and log(1 + count). The result doesn't depend on sample order |
| Weather encoder | a causal temporal convolutional network (TCN): 8 residual blocks, kernel 3, dilations 1 to 128 (receptive field 511 days). Inputs are left-padded, so day d only sees days up to d. LayerNorm is applied per day, because normalizing over time would break causality |
| Fusion | FiLM: the static and sample context produce a scale γ and shift β applied to every day's weather features |
| Decoder | an MLP at every day, with sine/cosine time features (8 frequencies) and the sample context |
| Activations and regularization | GELU, dropout 0.1, weight decay 1e-4 |

**Hybrid heads** (`models/hybrid.py`):

- **θ correction:** Δθ = 2 × (B3 prior SD) × tanh(head). Each parameter can move at most ±2 prior SDs from B3's estimate.
- **Daily residuals:** tanh-bounded adjustments to weight (×exp(±0.02)), juice (±0.01), Brix (±0.2) and acidity (×exp(±0.03)).
- **Retention** is B3's hazard curve with the corrected drop parameter, so it starts at 1 and can only fall.
- **Zero initialization:** the weights and biases of `theta_head` and of the decoder's last layer start at zero. The untrained model reproduces B3 to float precision, and training moves it away from B3 only where the data supports it.
- **Differentiable B3:** `b3_curves_torch` re-implements B3's formulas in PyTorch, evaluated on the scenario GDD the network sees, so gradients flow from the loss through the curves into the network.

### 5.3 The loss (`compute_loss`)

| Term | Technique | Weight in `hybrid_v1` |
|---|---|---|
| Quality | heteroscedastic Gaussian negative log-likelihood of every weight, juice, Brix and acidity sample of the season, in standardized units. The network predicts a log-variance per target and per day (clamped to [−8, 4]), so it can say where it is unsure | 1 |
| Fruit counts | Gaussian NLL of log(count / first count of the season) against the same ratio of predicted retention, with a learned noise scale. Ratios cancel the unknown absolute crop load | `lambda_count` 1.0 |
| Harvest date | a soft, differentiable version of the harvest rule: a softmax over days of log juice per ha plus log-sigmoid quality limits, at temperature 0.02, gives an expected harvest day, compared with the oracle's day by a Huber loss (δ = 7 days) | `lambda_date` **0** (0.2 in `model.yaml`; 0 was slightly better in early tests) |
| Smoothness | mean squared second difference of the juice, Brix and log-acidity curves | `lambda_smooth` 0.01 |
| Correction penalty | mean of squared pre-scaling corrections (tanh outputs of both heads), which keeps the model near B3 unless the data supports a change | `lambda_correction` 1.0 |

The total loss is negative because the NLL terms include the log-variance.

**What made the penalty and bounds necessary:** without them, the hybrid made B3 *worse* on a small 30-farm dataset (MODEL.md §3).

### 5.4 Optimization

| Setting | Value | Where |
|---|---|---|
| Optimizer | AdamW, learning rate **0.0005** (overridden from 0.002), weight decay 1e-4 | `train.py`, `--set learning_rate=0.0005` |
| Schedule | `CosineAnnealingLR` over `max_epochs` (40), stepped once per epoch | `train.py` |
| Batch size | 64, shuffled with a seeded generator | `configs/model.yaml` |
| Gradient clipping | global norm 1.0 (`clip_grad_norm_`) | `configs/model.yaml` |
| Examples per epoch | **one random forecast date per train plot-season** (5,347), drawn again each epoch | `IssueDataset(mode="random_issue")` |
| Data loading | single process (`DataLoader` default) | `train.py` |

**Sampling one forecast date per season each epoch** keeps every season equally weighted, whatever its number of forecast dates, and over the epochs shows the model each season at many stages. The draw uses a generator seeded from `(seed, epoch, index)`, so a run is reproducible.

### 5.5 Checkpoint selection and early stopping

- **Score:** every `eval_every` (2) epochs, the model predicts curves for every val forecast date (climatology weather), `tune_margin` tries ratio safety margins from 0 to 3 in steps of 0.25, and the lowest **mean regret** is the epoch's score. `--full-val` uses all 11,806 val forecast dates; without it, a seeded 300-plot-season subsample is used.
- **Epoch 0 is B3:** before the first update, the hybrid is scored as it stands, which is exactly B3. A run can therefore never return a model worse than B3 on val.
- **Best state kept:** a deep copy of the weights is kept whenever val regret improves by more than 1e-4.
- **Early stopping:** training stops after `patience` (4) val checks without improvement, and the best weights are restored.
- **Why regret and not loss:** the training loss kept falling after the best epoch (MODEL.md §1). The goal is a better harvest decision, so the checkpoint is chosen on the decision metric.

For `hybrid_v1`: epoch 0 (B3) scored 8.64%, epoch 18 scored 7.51% and was kept, and training stopped at epoch 26.

### 5.6 After training

These steps don't change the weights. They tune how the curves become a date, on val only:

1. **Safety margin:** already tuned at each val check (§5.5). The best checkpoint's margin, +0.75 on the sugar-to-acid ratio limit for `hybrid_v1`, is saved with it and exported as `safety_margin`.
2. **Expected-value rule** (`agro backtest --uncertainty`, `uncertainty.py`): `HybridSampler` draws 50 curve sets per forecast date (10 analog weather years × 5 draws of θ from the Laplace covariance). A grid search picks the decision spread and ratio margin with the lowest regret (0.5 and +0.5), and separately the interval spread whose P10–P90 coverage is closest to 80% (2.0).
3. **Export** (`agro export --decision ...`): weights saved as a tensor-only state dict, which loads with `torch.load(..., weights_only=True)`; everything else, including the fitted B3, as JSON. The export records provenance (checkpoint, git commit, training data, processor limits). Loading it gives the same curves as the checkpoint, to within 1e-6.

---

## 6. Running it

**Setup and data:**

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/agro synth                                          # data/synthetic/v0.2/reference/
.venv/bin/agro prepare --data data/synthetic/v0.2/reference   # issues.parquet + normalizer.json
```

**Train `hybrid_v1`** (about 25 minutes on Apple MPS):

```bash
.venv/bin/agro train --data data/synthetic/v0.2/reference --out runs/train/hybrid_v1 --kind hybrid --full-val \
    --device mps --set learning_rate=0.0005 --set lambda_date=0.0
```

| Option | Effect |
|---|---|
| `--kind hybrid` | the network corrects B3 (default `net`: the stand-alone MaturationNet) |
| `--full-val` | select on all val forecast dates instead of 300 plot-seasons |
| `--device cpu\|mps\|cuda` | where to train |
| `--seed N` | the seed for initialization, shuffling, sampling and the val subsample |
| `--max-epochs N` | override `max_epochs` |
| `--set KEY=VALUE` | override any `configs/model.yaml` setting (values parsed as YAML); repeatable |
| `--config`, `--data-config`, `--processor` | other config files |

**Export, tune the expected-value rule, export again** (the tuning takes about 26 minutes on CPU):

```bash
.venv/bin/agro export --checkpoint runs/train/hybrid_v1/model.pt --out models/hybrid_v1
.venv/bin/agro backtest --data data/synthetic/v0.2/reference --method hybrid_net:models/hybrid_v1 --split val --uncertainty
.venv/bin/agro export --checkpoint runs/train/hybrid_v1/model.pt --out models/hybrid_v1 --decision <expected-value settings JSON>
```

MODEL_UPDATE.md §7.3 shows how to build the settings JSON from the backtest's `summary.json`.

**Reading `history.csv`:**

| Column | Meaning |
|---|---|
| `epoch` | 0 is the untrained model (B3, hybrid only) |
| `total`, `quality`, `count`, `date`, `smooth` | mean training loss terms over the epoch. `date` is logged even when its weight is 0 |
| `date_mae` | mean error, in days, of the soft harvest day against the oracle, on train |
| `val_regret`, `val_margin` | the val score and its tuned margin, on check epochs only |
| `seconds` | training time of the epoch, without the val check |

**Seeds.** To check that a result isn't luck, train with `--seed 1` to `--seed 4` (MODEL.md, Appendix E). The five `hybrid_v1` seeds give 7.62% ± 0.09 val regret.

---

## 7. Tests that guard training

`.venv/bin/pytest -q` runs them all (about 4 minutes); CI runs them on every push.

| Test file | What it checks |
|---|---|
| `tests/test_dataset.py` | inputs don't change when the weather after the forecast date changes; every record read is dated before the forecast date; only samples available by then are inputs; static features stay masked until available; splits don't overlap; the normalizer is fitted on train only; the forecast schedule ignores the hidden maturity |
| `tests/test_maturation_net.py` | curve shapes; the TCN is causal (curves up to day d ignore later inputs); the loss is finite and a batch can be fitted; the soft harvest rule matches the hard rule at low temperature; fit, predict, save and load |
| `tests/test_hybrid.py` | B3's PyTorch formulas match the NumPy ones; the untrained hybrid reproduces B3; corrections stay within their bounds; training never returns a model worse than B3 on val; save and load; predictions ignore future weather |
| `tests/test_export.py` | B3 and the hybrid survive the JSON export and reload unchanged |
| `tests/test_uncertainty.py` | the samplers and the expected-value tuning |

---

## 8. Reproducibility and caveats

- **Seeded everywhere:** `torch.manual_seed`, the `DataLoader` shuffle generator, per-example NumPy generators seeded by `(seed, epoch, index)`, and the val subsample. The simulator uses named streams from `configs/synth.yaml`'s seed (42).
- **GPU results differ slightly from CPU** because of floating-point order; MPS runs are not bit-for-bit repeatable across machines.
- **Training checkpoints are pickles** (`torch.load(..., weights_only=False)`); share the exported folder instead.
- **Training and selection need the simulator's hidden truth** (`curves.parquet`, `truth.parquet`) for the oracle labels and val regret. Real field data has no such files; MODEL_UPDATE.md §10 lists what must change before training on it.
- **B3's curve forms are close to the simulator's formulas,** which helps both B3 and the hybrid. Results on real orchards will differ (MODEL.md §6).
