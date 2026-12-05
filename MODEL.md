# Models

This page covers how pytorch-agro recommends a harvest date: the models, the decision step on top of them, where the code lives, how each one is trained, and the results so far. All results are on **synthetic** data (see [DATASET.md](DATASET.md)). They compare methods under known assumptions; they say nothing yet about real farms.

## What is predicted

For one plot-season at an **issue date τ** (the day a forecast is made), the goal is the harvest day that maximizes juice per hectare while meeting the processor's quality limits:

```
J(d) = fruit per ha × retention(d) × weight(d) / 1000 × juice_fraction(d)       (kg juice / ha)
feasible(d) ⇔ 10 ≤ Brix(d) / acid(d) ≤ 18,  juice_fraction(d) ≥ 0.45,  Brix(d) ≥ 9
candidate days d ∈ [τ + 7, bloom + 480]
```

The limits, the objective (juice or soluble solids) and the booking lead are processor settings in `configs/processor.yaml`.

The models don't predict the date directly. They predict **maturation curves** for every day of the season:
- fruit weight,
- juice fraction,
- Brix (soluble solids in the juice, mostly sugars, measured in °Bx),
- acidity,
- retention (the share of fruit still on the tree).

A **shared harvest rule** then turns any set of curves into a date. The same rule applied to the noise-free simulator curves is the **oracle**, whose date t\*_τ is both the training label and the yardstick for scoring.

```
inputs known at τ ──► model ──► curves (or curve samples) ──► decision layer ──► recommended day + status
                                                                 │
true curves ─────────────────────────────────────────────────────┴─► oracle t*_τ (label, scoring)
```

The status is `feasible`, or `no_feasible_date` when no day in the window is expected to meet the limits.

## Methods at a glance

| ID | Method | Output | Role |
|---|---|---|---|
| B0 | Calendar: median days from bloom to the best day, per variety | date | lowest bar |
| B1 | GDD threshold: median heat units at the best day, per variety | date | simple agronomic rule |
| B2 | Gradient boosting on season-so-far summaries | date | diagnostic (no curves, can't flag) |
| B3 | Parametric curves against GDD, adjusted per plot | curves (+ samples) | the reference a learned model must beat |
| NN | MaturationNet (PyTorch), stand-alone | curves (+ ensemble samples) | doesn't beat B3 |
| **Hybrid** | **MaturationNet correcting B3** (milestone 7b) | curves (+ samples) | **current best: 7.6% ± 0.1 over 5 seeds (fixed margin), 7.1% with the expected-value rule; better than B3 on every stress variant** |

Any curve method can use any of these decision layers:
1. **the hard rule,**
2. **the hard rule with a safety margin on the ratio limit,**
3. **the expected-value rule over curve samples** (with an optional margin).

Margins and spreads are always tuned on val.



### How the baselines were defined

They form a **ladder**: each step uses more of the information available at the forecast date than the one before, so the table shows where a forecast's value comes from.

| Step | Information added |
|---|---|
| B0 | the variety and the calendar only |
| B1 | + the weather: the heat accumulated by the plot |
| B2 | + everything known at the forecast date, given to a standard machine-learning model |
| B3 | + an explicit model of how fruit matures, adjusted to each plot with its own lab samples |

B3 was added after a review of the plan. The review pointed out that the neural network needs a comparison that **uses the same inputs and makes the same decision**. Otherwise "the network wins" wouldn't show that the network learned anything.

**Shared protocol:**
- Every method is **fitted on the train split only** (2010–2018 seasons, cohort A farms).
- Each gets its own **safety margin tuned on val**: extra days, or a stricter sugar-to-acid ratio.
- In the table above, each is fitted **once on the reference simulator** and scored **unchanged** on each variant. Nothing is refitted, so the table measures what happens when reality differs from the data a method learned from.

#### How each method works

**B0 — Calendar** (`b0_calendar`, `models/baselines.py`)
- **Fitting:** for each variety, the median number of days from bloom to the best harvest day across training seasons. For example, about 340 days for Pera.
- **Prediction:** bloom date + that number of days. Every plot of the variety, in every year, gets the same answer.
- **Margin:** +72 days. Its errors are large, so it has to wait long to avoid early picks that fail the ratio limit.
- **What it ignores:** weather, the plot, greening, and the lab samples.
- **On the variants:** fixed calendar days can't follow a change in maturation speed (`alt_maturation`, 42.0%) or in fruit drop (`alt_drop`, 43.3%).

**B1 — Heat units** (`b1_gdd`, `models/baselines.py`)
- **Fitting:** for each variety, the median growing degree-days (heat above 12 °C, summed since bloom) reached on the best harvest day in training seasons.
- **Prediction:** at the forecast date, it adds up the heat observed so far, extends it with the farm's typical weather for the rest of the season, and recommends the first day the total reaches the variety's threshold.
- **Margin:** +48 days.
- **What it adds over B0:** warm years and warm farms are harvested earlier.
- **What it ignores:** the plot's own fruit (samples), greening, nutrition and crop load.
- **On the variants:** its threshold is tuned to the reference heat-to-maturity relationship, so a faster maturation rule (`alt_maturation`, 26.2%) breaks it. It doesn't model fruit drop, so faster drop also hurts (`alt_drop`, 24.5%).

**B2 — Gradient boosting** (`b2_gbm`, `models/baselines.py`)
- **What it is:** scikit-learn's `HistGradientBoostingRegressor`, the same algorithm family as LightGBM.
- **Input features:** a summary of everything known at the forecast date:
  - all static plot features and the categories (variety, rootstock, region),
  - heat, water deficit and hot days accumulated so far, and rain in the last 30 days,
  - projected heat at days 240, 300, 360 and 420 under typical weather,
  - the latest lab values (weight, juice, Brix, acidity, ratio), the ratio's recent trend, and fruit counts.
- **Target:** days from the forecast date to the oracle's best day, learned from 30,000 training forecast dates.
- **Prediction:** forecast date + the predicted days.
- **Margin:** +33 days.
- **Strength:** it uses the plot's samples, so its date error is much lower than B0's or B1's.
- **Weaknesses:**
  - it predicts a date directly, with no curves, so it can't tell *why* a day is good, can't flag a season with no feasible day, and can't use the expected-value rule,
  - it learned the reference simulator's input-to-date mapping, so it degrades as much as B1 on the variants (24.0–24.5%).

**B3 — Curve baseline** (`b3_curves`, `models/curve_baseline.py`)
- **What it models:** the fruit's maturation, like an agronomist would, instead of guessing a date.
- **Fitting:**
  - one set of smooth curves per variety against accumulated heat: weight, juice, Brix, acidity and fruit retention (see "B3: curve baseline" below),
  - six per-plot adjustments: size, maturation speed, juice level, Brix level, acidity level and fruit-drop rate,
  - priors for those adjustments predicted from the plot's features (greening, leaf N, crop load, age, irrigation…).
- **Prediction:** at the forecast date, it sets the six adjustments from the plot's lab samples so far, pulled toward the priors, and extends the curves with typical weather. The shared harvest rule then picks the day with the most juice that meets the quality limits.
- **Margin:** the ratio limit is raised by 1.0 (with the fixed-margin rule).
- **Why it degrades least on the variants:**
  - **`alt_maturation`:** the plot's samples reveal the faster maturation, through the "maturation speed" adjustment, and the curves follow (+5.9 points, against +10.1 to +11.2 for B1 and B2).
  - **`alt_drop`:** fruit counts on marked trees feed the "fruit-drop rate" adjustment (+7.5 points). The variety-level drop curve still comes from the reference, which is why this is B3's hardest variant.

---

## B3: curve baseline (`src/pytorch_agro/models/curve_baseline.py`)

### What GDD is

**GDD (growing degree-days)** measures how much useful heat a crop has received. Fruit develops in step with accumulated warmth, not with the calendar, so B3 measures the season's progress in GDD rather than in days.

Each day adds the degrees of mean temperature above a **base temperature**, below which citrus fruit barely develops:

```
daily GDD = max(0, min(Tmean, 36 °C) − 12 °C)
cumulative GDD(d) = sum of daily GDD from bloom to day d
```

- **Base 12 °C:** a cool winter day at 14 °C adds 2 GDD, and a summer day at 26 °C adds 14.
- **Cap at 36 °C:** extreme heat doesn't speed development further.
- **Settings:** both values are in `configs/data.yaml` (`features.gdd_base`, `features.gdd_cap`).

**Why it matters for oranges.** Two plots of the same variety that bloom on the same day can mature weeks apart. One in the warm Noroeste (mean about 24 °C) piles up heat much faster than one at altitude in the Sudoeste (about 21 °C). Counted in GDD, they reach maturity at about the same point. In the simulator, for example, Pera matures at about 3,550 GDD after bloom, which is roughly 340–360 days at a typical site. A warm year gets there sooner, and a cool one later.

**How it's computed at a forecast date τ.** The model can't know the future weather, so:
- **up to the day before τ:** the farm's observed temperatures,
- **after that:** the weather scenario (climatology: the same calendar days averaged over 2–11 years earlier), giving the *expected* GDD for the rest of the season.

**How B3 uses it:**
- Every B3 curve (weight, juice, Brix, acidity, fruit drop) is a function of cumulative GDD, not of days.
- The per-plot **maturation speed** adjustment rescales the GDD axis. A plot whose samples show faster ripening is moved further along its curves for the same heat.
- In the `alt_maturation` variant the simulator counts GDD from 10.5 °C instead of 12 °C. Fruit then ripens earlier than a 12 °C GDD count predicts, and the maturation-speed adjustment is what lets B3 catch up from the plot's samples.

### Curve forms

Each variety has its own parametric curves against cumulative GDD since bloom:

| Curve | Form |
|---|---|
| weight | logistic |
| juice | rise, plateau, then linear decline |
| Brix | rise toward a ceiling |
| acidity | exponential decay toward a floor |
| retention | survival from a hazard that rises after maturity |

**Plot parameters θ.** Six adjustments for each plot-season:
- weight scale,
- maturation speed (scales GDD),
- juice shift,
- Brix shift,
- acid scale,
- fruit-drop scale.

**Fitting** (`CurveBaseline.fit`, train split only, about 50 s):
1. Fit the variety curves with nonlinear least squares on every train sample, with GDD from the observed weather.
2. Fit θ for each train plot-season on all its samples, with weak priors. Fruit counts enter as log(count / first count of the season).
3. Fit a ridge regression of θ on static features (HLB, leaf N, crop load, age, irrigation, altitude, latitude, sand, N applied, density, CVC, rootstock). It gives a **prior mean μ(x)**, and its residual spread gives the prior width.

**Prediction at τ** (`predict`): a MAP estimate of θ from the samples available at τ, shrunk toward μ(x). The curves are evaluated on GDD from the climatology scenario: observed weather up to τ, then the farm's own history.

**Uncertainty** (`posterior`): a Laplace covariance (JᵀJ)⁻¹ of θ at the MAP estimate. `B3Sampler` draws 10 analog weather years × 5 θ draws, giving 50 curve sets per issue date.

---

## MaturationNet (`src/pytorch_agro/models/maturation_net.py`)

```
static (23 values + masks) + 4 category embeddings ─► MLP ──────────┐
samples available at τ (K × 7 + masks) ─► DeepSets (mean, max, count) ┴─► context ─► FiLM (γ, β)
daily channels (481 × 16: observed weather to τ, then scenario) ─► causal TCN ─► per-day features ─┘
per-day features + time embedding + sample context ─► decoder MLP ─► 10 outputs per day
```

| Part | Details |
|---|---|
| Static encoder | 23 normalized values with availability masks, plus 8-dimensional embeddings for region, variety, variety group and rootstock. Unseen categories map to "unknown". |
| Sample encoder | DeepSets over the samples whose lab results are available at τ, with masks for missing values |
| Temporal encoder | **causal** TCN: 8 residual blocks, kernel 3, dilations 1 to 128 (receptive field 511 days), per-day LayerNorm, GELU, dropout 0.1. The curve at day d depends only on inputs up to day d (tested). |
| Fusion | FiLM: per-day features × (1 + γ) + β, from the static and sample context |
| Decoder | MLP (hidden 128) at every day 0–480 with a sinusoidal time embedding |

**Size:** about 160k parameters.

**Output curves** (the shape constraints are built in, not learned):

| Curve | Construction |
|---|---|
| weight | cumulative growth (non-negative daily increments) × dehydration (starts at 1, can only fall) |
| retention | exp(−cumulative non-negative hazard); starts at 1, can only fall |
| juice fraction | 0.1 + 0.7 · sigmoid |
| Brix | 3 + 13 · sigmoid |
| acidity | exp(·), predicted in log space |
| variances | one log-variance per quality target, in standardized units |

**Loss** (`compute_loss`):

| Term | Weight | Description |
|---|---|---|
| Quality NLL | 1 | Gaussian negative log-likelihood of every sample of the season (weight, juice, Brix, acid), standardized with train statistics |
| Fruit counts | 1 | Gaussian on log(count_k / first count) against log(retention_k / retention_first), with a learned σ. Cancels the marked trees' unknown fruit load. |
| Soft harvest rule | 0.2 | Huber loss (δ = 7 days) between the softmax-expected day under log J + log(soft feasibility) and the oracle's t\*_τ, on feasible issue dates only |
| Smoothness | 0.01 | squared second differences of juice, Brix and log acidity |

### Training (`src/pytorch_agro/train.py`)

**Data:** `IssueDataset(split="train", mode="random_issue", scenario="random")`.
- Each epoch draws **one random issue date per train plot-season** (5,347 per epoch).
- The weather after τ is climatology half the time, otherwise one random analog year.
- Inputs contain only what was known at τ. Targets are all samples of the season plus t\*_τ.

**Procedure:**
- AdamW (lr 0.002, weight decay 1e-4), cosine schedule, batch 64, gradient clipping at 1.0, up to 40 epochs.
- Every 2 epochs, val is scored: predict curves for a 300-plot-season val subsample, tune the ratio safety margin, and compute regret. The checkpoint with the lowest val regret is kept, and training stops after 4 evaluations without improvement.
- Speed: about 20 s per epoch on Apple MPS (`--device mps`), about 4.7× faster than CPU. A run takes 4–6 minutes.

**Output** (`runs/train/<name>/`):

| File | Content |
|---|---|
| `model.pt` | weights, model config, the normalizer, default fruit per ha, best val regret, tuned margin, history |
| `history.csv` | per-epoch losses, val regret and margin |
| `train.log` | the same, as text |

Hyperparameters are in `configs/model.yaml`; command-line flags override the device, epochs and seed.

---

## Hybrid: MaturationNet correcting B3 (`src/pytorch_agro/models/hybrid.py`)

**Why.** The stand-alone network has to learn every curve's shape from noisy samples, and it stays behind B3. The hybrid keeps B3's curve shapes and lets the network learn **only what B3 gets wrong** for each plot and issue date.

```
B3 (fitted on train) ──► variety curve parameters + θ_B3 (plot parameters fitted to samples available at τ)
MaturationNet backbone (same inputs) ──► Δθ (correction to θ) + small daily residuals
B3 curve forms in torch (θ_B3 + Δθ, scenario GDD) + residuals ──► weight, juice, Brix, acid, retention
```

| Part | Details |
|---|---|
| B3 inputs (`B3Augment`) | for each item: the variety's 20 curve parameters and B3's MAP θ at τ (cached by plot-season and issue date; it doesn't depend on the weather scenario) |
| Backbone | the same as MaturationNet: static encoder, sample encoder, causal TCN, FiLM |
| Plot correction | Δθ = 2 × (B3 prior SD) × tanh(head): at most ±2 prior standard deviations per parameter |
| Daily residuals | weight ×exp(±0.02), juice ±0.01, Brix ±0.2, acidity ×exp(±0.03), bounded with tanh |
| Retention | B3's hazard curve with the corrected drop-scale parameter, so it still starts at 1 and can only fall |
| Start | both correction heads start at zero, so the untrained model reproduces B3 to float precision |

**Loss:** the MaturationNet loss (quality NLL, fruit-count log ratios, smoothness) plus a **correction penalty**, `lambda_correction × (mean tanh(head)² + mean residual²)` with `lambda_correction: 1.0`. Corrections stay near zero unless the data supports them. The soft date loss is turned off (`lambda_date: 0`), which was slightly better on the small dataset.

**Training:**
- `agro train --kind hybrid --full-val --device mps --set learning_rate=0.0005 --set lambda_date=0.0`.
- B3 is fitted first (about 20 s).
- Val is scored at **epoch 0 (pure B3)** and every 2 epochs on the **full** val split. The best checkpoint is kept, so the result can't be worse than B3 on val.
- About 20–30 s per epoch on MPS. The reference run stopped at epoch 26, with the best at epoch 18, in about 25 minutes.
- The checkpoint stores the fitted B3 along with the network.

**What didn't work first.** With wider residual bounds (±5% weight, ±0.03 juice, ±0.5 °Bx, ±10% acidity) and no penalty, the hybrid made B3 worse on the 30-farm dataset (8.2% against 5.2%). The bounds and the penalty fixed that, but the hybrid only *beats* B3 with the full training set (5,347 plot-seasons).

---

## Model files, parameters and how to use them

### The model to use: `models/hybrid_v1/` (in the repository)

The recommended model is the **hybrid, seed 0** (7.5% val regret; 7.1% with the expected-value rule). It is committed as a small, self-contained folder that holds **only what's needed to run it**: no training history, no Python pickles.

| File | Size | Format | Contents | Used for |
|---|---|---|---|---|
| `weights.pt` | 645 KB | PyTorch state dict, **tensors only** | the network's 160,653 values (weights, biases, B3 prior SDs); names and shapes in the table below | rebuilding the network; loads with `torch.load(..., weights_only=True)` |
| `model_config.json` | 1 KB | JSON | `kind: hybrid`, `season_days: 480`, export format version, and every `configs/model.yaml` setting used in training (hidden size 64, TCN dilations, dropout, loss weights…) | building the network with the right shapes |
| `normalizer.json` | 3 KB | JSON | train-only means and standard deviations (23 static, 14 daily, 6 sample features) and the category vocabularies (region, variety, variety group, rootstock) | turning raw inputs into the scale the network was trained on |
| `b3.json` | 9 KB | JSON | the fitted B3 the network corrects: 20 curve parameters per variety, the ridge prior (6 × 15 coefficients, 6 intercepts, feature means and SDs, rootstock list), the prior SDs, measurement noise, default crop load per variety | B3's estimate θ_B3 at each issue date, and the curve shapes |
| `decision.json` | 1 KB | JSON | `safety_margin` 0.75 (fixed-margin rule); `expected_value` settings (decision spread 0.5, ratio margin +0.5, interval spread 2.0, weather years 2–11, 5 θ draws); `default_fruits_per_ha`; provenance (source checkpoint, git commit, training data, processor limits, best val regret) | the harvest decision on top of the curves |

**Created with:**
```bash
.venv/bin/agro export --checkpoint runs/train/hybrid_v1/model.pt --out models/hybrid_v1 --decision <expected-value settings JSON>
```

**Loading:** `MaturationNetForecaster.load(Path("models/hybrid_v1"), processor)` accepts the folder. So do `agro predict --checkpoint models/hybrid_v1` and `agro backtest --method hybrid_net:models/hybrid_v1`. Nothing in the folder is unpickled: the weights load as plain tensors and the rest is JSON (`src/pytorch_agro/export.py`).

**Verified:** the folder gives the same curves as the training checkpoint, with differences under 1e-6 (tested in `tests/test_export.py`).

**What else is needed to run it:**
- **The code:** this repository, which defines the network (`models/hybrid.py`, `models/maturation_net.py`) and the B3 curve forms.
- **Inputs for each forecast:** a plot-season's static data, weather and samples available at the issue date, in the schema described in [DATASET.md](DATASET.md).

### Training checkpoints (local only, not in the repository)

Each training run also writes a folder under `runs/train/<name>/`, which is gitignored:

| File | Size | Content |
|---|---|---|
| `model.pt` | about 660 KB | a **pickle**: network weights, configuration, normalizer, the fitted B3 object (hybrid only), tuned margin, history. Loading it runs code (`weights_only=False`), so it's for local use only. |
| `history.csv` | a few KB | per-epoch losses, val regret and margin |
| `train.log` | a few KB | the same, as text |

**Trained runs on the training machine:**

| Run | Kind | Best val regret | Val margin |
|---|---|---|---|
| `runs/train/hybrid_v1` | hybrid (seed 0); **exported to `models/hybrid_v1`** | 7.51% | ratio +0.75 |
| `runs/train/hybrid_v1_seed{1,2,3,4}` | hybrid | 7.58 / 7.63 / 7.65 / 7.74% | ratio +0.75 |
| `runs/train/net_v1` | stand-alone MaturationNet (seed 0) | 14.2%* | ratio +1.25 |
| `runs/train/net_v1_seed{1,2,3,4}` | stand-alone MaturationNet | 11.3 / 13.1 / 11.3 / 12.0%* | ratio +1.25 to +1.5 |

\* on the 300-plot-season val subsample; the hybrid figures are on full val.

To export another run, use `agro export --checkpoint runs/train/<name>/model.pt --out models/<name>`.

### Network weights and biases

These are the tensors in `models/hybrid_v1/weights.pt`. The hybrid has **160,653 values**: 158,904 weights, 1,742 biases, the learned count-noise scale, and B3's 6 prior standard deviations (a fixed buffer, not trained). The stand-alone MaturationNet has 160,131: the same backbone, a 10-output decoder, and no θ head. Everything is float32.

| Module | Layers (shapes are weight; bias) | Weights | Biases | Role |
|---|---|---|---|---|
| `embeddings` | region (6 × 8), variety (8 × 8), variety group (4 × 8), rootstock (5 × 8); index 0 = unknown | 184 | — | category vectors |
| `static_mlp` | Linear 78 → 64 (64 × 78; 64), GELU, Linear 64 → 64 (64 × 64; 64) | 9,088 | 128 | 23 static values + 23 masks + 32 embedding values → static context |
| `sample_mlp` | Linear 13 → 64, Linear 64 → 64 | 4,928 | 128 | each available lab sample (7 features + 6 masks) |
| `sample_out` | Linear 129 → 64 (mean, max, log count of samples) | 8,256 | 64 | sample-set context |
| `context` | Linear 128 → 64, Linear 64 → 128 | 16,384 | 192 | FiLM γ and β (64 each) from [static, sample] context |
| `daily_in` | Conv1d 16 → 64, kernel 1 (64 × 16 × 1; 64) | 1,024 | 64 | 16 daily channels → 64 features |
| `tcn` | 8 causal blocks, each Conv1d 64 → 64 kernel 3 (64 × 64 × 3; 64) + LayerNorm (gain 64; bias 64); dilations 1, 2, 4, …, 128 | 98,816 | 1,024 | season-so-far weather and heat, day by day |
| `decoder` | Linear 144 → 128 (128 × 144; 128), Linear 128 → 8 (8 × 128; 8) | 19,456 | 136 | per-day outputs: 4 residuals + 4 log-variances (stand-alone network: 10 outputs, 128 × 10) |
| `theta_head` | Linear 128 → 6 (6 × 128; 6), hybrid only | 768 | 6 | correction Δθ to B3's 6 plot parameters |
| `log_sigma_count` | scalar | 1 | — | noise scale of the fruit-count loss |
| `prior_sd` | buffer (6,) | — | — | B3 prior standard deviations, which bound Δθ to ±2 SD |

In the hybrid, `decoder.3` and `theta_head` were **initialized to zero**, so the untrained model is exactly B3. The trained values are the learned corrections.

### B3 parameters (`models/hybrid_v1/b3.json`)

B3 isn't trained by gradient descent. It's fitted by nonlinear least squares and ridge regression, and its parameters are stored in `b3.json`:

| Part | Size | Content |
|---|---|---|
| Variety curves (`variety_curves`) | 20 per variety × 7 varieties | weight (3), juice (6), Brix (4), acidity (3), retention (4) |
| Plot-parameter prior (`prior.ridge_coef`, `prior.ridge_intercept`) | 6 × 15 coefficients + 6 intercepts | θ prior mean from 11 static features (standardized with `prior.feature_mean`, `prior.feature_std`) + 4 rootstock indicators |
| Prior width (`prior.prior_sd`) | 6 | 0.069 (weight scale), 0.016 (speed), 0.007 (juice), 0.148 (Brix), 0.014 (acid), 0.087 (drop) |
| Measurement noise (`measurement_sd`) | 5 | weight 7.5 g, juice 0.019, Brix 0.33, acid 0.049, log count ratio 0.025 |
| Default crop load (`default_crop_load`) | 7 | fruits per tree per variety, used when the crop-load estimate isn't available yet |

**Fitted variety curves (main values):**

| Variety | Max weight (g) | GDD at half weight | Juice peak | Brix ceiling | Acid floor (%) | Base drop / day | Extra drop after maturity / day | GDD where drop rises |
|---|---|---|---|---|---|---|---|---|
| Hamlin | 166.8 | 1,683 | 0.513 | 11.07 | 0.680 | 5.3e-4 | 3.4e-3 | 2,872 |
| Westin | 176.9 | 1,704 | 0.522 | 11.15 | 0.730 | 6.0e-4 | 3.4e-3 | 2,948 |
| Rubi | 155.4 | 1,699 | 0.512 | 11.21 | 0.733 | 4.8e-4 | 3.7e-3 | 2,882 |
| Pera | 157.2 | 1,967 | 0.541 | 11.50 | 0.874 | 6.8e-4 | 2.9e-3 | 3,331 |
| Valencia | 185.3 | 2,254 | 0.547 | 11.80 | 0.915 | 6.3e-4 | 2.9e-3 | 3,828 |
| Natal | 174.0 | 2,229 | 0.533 | 11.81 | 0.915 | 6.4e-4 | 2.8e-3 | 3,860 |
| Folha Murcha | 191.6 | 2,391 | 0.528 | 12.25 | 0.954 | 6.1e-4 | 2.8e-3 | 4,235 |

These are close to the simulator's settings for each variety (for example, Pera's fruit drop rises at about 3,330 GDD against a true maturity of about 3,550 adjusted for rootstock). That closeness is what makes B3 strong on synthetic data.

### How to use a trained model

**Command line:** recommendations for every issue date of a split, with the checkpoint's own val margin. The test splits are reserved for the final report (`agro final`).

```bash
.venv/bin/agro predict --data data/synthetic/v0.2/reference --checkpoint models/hybrid_v1 \
    --split val --out runs/predict/hybrid_v1_val.csv
# columns: ps_id, issue_idx, tau_day, issue_date, recommended_day, status, recommended_date
```

**Python: curves and a recommendation for any plot-season and issue date:**

```python
from pathlib import Path

from pytorch_agro.config import load_data_config, load_processor_config
from pytorch_agro.data.dataset import SyntheticTables
from pytorch_agro.decision.rule import decide
from pytorch_agro.evaluate import decision_processor
from pytorch_agro.train import MaturationNetForecaster

processor = load_processor_config("configs/processor.yaml")
tables = SyntheticTables("data/synthetic/v0.2/reference", load_data_config("configs/data.yaml"), processor)
model = MaturationNetForecaster.load(Path("models/hybrid_v1"), processor)  # the exported folder

issues = tables.issues[tables.issues["split"] == "val"].head(5)  # any rows with ps_id and tau_day
pred = model.predict(tables, issues)  # curves for days 100..480: weight_g, juice_frac, brix, acid, retention
dec = decide(pred.curves, pred.fruits_per_ha, pred.days, issues["tau_day"].to_numpy(),
             decision_processor(processor, model.val_margin_))
print(dec.day, dec.status)  # recommended day since bloom, and "feasible" or "no_feasible_date"
```

For data without true curves (new seasons), load with `SyntheticTables(..., load_curves=False)`. The oracle columns are then missing, but `predict` still works.

**Python: expected-value decision with date intervals** (the best setting found on val):

```python
from pytorch_agro.uncertainty import EVForecaster, HybridSampler

settings = model.decision_settings["expected_value"]  # from models/hybrid_v1/decision.json
ev = EVForecaster(HybridSampler(model, device="cpu"), processor)
ev.spread_, ev.margin_, ev.interval_spread_ = settings["decision_spread"], settings["ratio_margin"], settings["interval_spread"]
out = ev.predict(tables, issues)
print(out.day, out.status, out.date_quantiles, out.p_no_feasible)  # day, flag, P10/P50/P90, P(no feasible)
```

**Inspecting the weights and B3's parameters:**

```python
import json

import torch

weights = torch.load("models/hybrid_v1/weights.pt", map_location="cpu", weights_only=True)  # tensors only
for name, tensor in weights.items():
    print(name, tuple(tensor.shape))
theta_head = weights["theta_head.weight"]  # (6, 128): context → Δθ

b3 = json.load(open("models/hybrid_v1/b3.json"))
print(b3["variety_curves"]["Pera"]["weight"], b3["prior"]["prior_sd"])
```

Training checkpoints under `runs/train/` are pickles. They need `weights_only=False`, which runs code when loaded, so only open the ones you created yourself.

---

## Decision layer

### Hard rule (`src/pytorch_agro/decision/rule.py`)
- **Choice:** the day with the largest J among feasible days in the window. Ties go to the earliest day.
- **No feasible day:** it returns the day with the smallest normalized violation, with status `no_feasible_date`.

### Safety margin (`evaluate.py`, `--tune-margin`)
**Why it's needed:** in most seasons the best day is the first day the ratio reaches 10. A method deciding on point estimates picks at its *predicted* crossing, misses the limit about half the time, and a rejected load is worth nothing.

**What it does:**
- **Curve methods** decide as if `ratio_min` were higher by a margin (0–3).
- **Date methods** add days (0–90).

The margin is chosen on val for each method. The oracle and the scoring always keep the real limits.

### Expected-value rule (`src/pytorch_agro/uncertainty.py`, `--uncertainty`)
- **Choice:** given S curve samples, pick the day maximizing the mean over samples of J(d) · 1(feasible).
- **Per-sample dates** give P10/P50/P90 and P(no feasible date). Above 0.5, the issue date is flagged. Both are judged against the **real** quality limits, so a safety margin doesn't distort the reported dates.
- **Two settings tuned on val** (milestone 8b):
  - **decision:** the spread factor (which widens the samples) and ratio margin with the lowest regret,
  - **reported intervals:** the spread whose P10–P90 coverage is closest to 80%.

  The decision then stays regret-optimal while the dates shown to a user are calibrated.
- **Samplers:**
  - B3: 10 analog weather years × 5 draws from its Laplace posterior over θ,
  - hybrid: 10 weather years × 5 draws of θ around θ_B3 + Δθ, with the network's daily residuals applied to each,
  - stand-alone network: weather years × ensemble members.

---

## Results (v0.2 reference simulator, val split, 11,806 issue dates)

**Metric:** regret = share of the oracle's juice lost by harvesting on the recommended day. A pick that breaks a true limit counts as a total loss.

### All methods

| Method | Decision | Regret | Avoidable violations | Date MAE (days) |
|---|---|---|---|---|
| B0 calendar | +72 days | 31.6% | 18.9% | 50.7 |
| B1 GDD threshold | +48 days | 15.0% | 9.2% | 34.2 |
| B2 gradient boosting | +33 days | 14.5% | 7.5% | 28.1 |
| B3 curves | ratio +1.0 | 8.6% | 3.2% | 22.2 |
| B3 curves | expected value, spread 0.5, ratio +0.5 | 8.2% | 5.2% | 15.4 |
| MaturationNet (seed 0) | ratio +1.25 | 14.3% | 6.8% | 26.2 |
| Hybrid (B3 + network), seed 0 | ratio +0.75 | 7.5% | 3.6% | 16.1 |
| Hybrid, 5 seeds | ratio +0.75 | 7.62% ± 0.09 | | |
| **Hybrid** | **expected value, spread 0.5, ratio +0.5** | **7.1%** | 3.6% | 15.3 |

The hybrid figures are somewhat optimistic, because the same val split chose the stopping epoch, the margin and the spreads (as it chose every method's margin). The test split gives the unbiased comparison.

**The decision layer matters as much as the model.** Without a margin, every method loses a third or more of the juice (B3: 38.5%) to ratio-limit rejections.

### Curve accuracy (RMSE over the candidate window)

| Model | Weight (g) | Juice | Brix | Acid | Retention |
|---|---|---|---|---|---|
| B3 | 3.7 | **0.008** | 0.25 | 0.015 | **0.028** |
| MaturationNet (seed 0) | 6.9 | 0.014 | 0.29 | 0.024 | 0.069 |
| **Hybrid** | **3.0** | **0.008** | **0.21** | **0.012** | **0.028** |

### Where value is lost (fixed-margin decision)

| Slice | B3 | Hybrid |
|---|---|---|
| HLB < 5% | 1.7% | 1.5% |
| HLB 5–15% | 2.6% | 2.1% |
| HLB 15–30% | 9.1% | 7.3% |
| HLB ≥ 30% | 26.9% | 24.6% |
| best day = earliest allowed ("asap") | 2.0% | 1.2% |
| best day ≤ 30 days away | 7.2% | 5.4% |
| best day 31–60 days away | 7.9% | 6.3% |
| best day 61–120 days away | 9.5% | 8.2% |
| best day > 120 days away | 15.9% | 15.1% |
| training farms (cohort A) | 9.0% | 7.8% |
| new farms (cohort B) | 7.0% | 6.3% |
| early / mid / late varieties | 6.1 / 10.3 / 9.4% | 5.7 / 9.3 / 7.3% |

- The hybrid improves on B3 in **every** slice.
- The hardest cases are still heavy greening and long lead times.

### Robustness across simulator variants

Each method is fitted on the reference simulator and scored unchanged on the variants (val regret):

| Method | reference | alt_drop | alt_maturation | harvest_censored | late_weight_loss |
|---|---|---|---|---|---|
| B0 | 31.6% | 43.3% | 42.0% | 31.6% | 33.6% |
| B1 | 15.0% | 24.5% | 26.2% | 15.0% | 16.5% |
| B2 | 14.5% | 24.0% | 24.5% | 14.7% | 15.8% |
| **B3** | **8.6%** | **16.2%** | **14.5%** | **8.7%** | **9.7%** |

- **Ranking:** the same on every variant.
- **B3:** degrades least.
- **Hybrid against B3** (separate stress run, `runs/stress_hybrid/`):

| Method | reference | alt_drop | alt_maturation | harvest_censored | late_weight_loss |
|---|---|---|---|---|---|
| B3 | 8.6% | 16.2% | 14.5% | 8.7% | 9.7% |
| **Hybrid** | **7.5%** | **13.4%** | **12.1%** | **7.5%** | **8.2%** |

  The hybrid beats B3 on every variant and degrades less on each: +5.9 points against +7.5 on `alt_drop`, and +4.6 against +5.9 on `alt_maturation`. Its corrections aren't just fitting the reference simulator.
- **Hardest variants:** changes to fruit drop and maturation speed cost every method the most.



#### What each variant changes (columns of the table)

| Variant | Change from the reference simulator | Effect |
|---|---|---|
| `reference` | none; the methods were fitted on it | baseline numbers |
| `alt_drop` | fruit drop after maturity is twice as fast, and greening increases it more (×5 instead of ×3) | waiting is costlier; every method loses 7.5–11.7 points |
| `alt_maturation` | heat counted from 10.5 °C instead of 12 °C, faster acidity decline, Brix levels off later | fruit matures earlier than the methods expect; losses of 5.9–11.2 points |
| `harvest_censored` | samples stop at the grower's usual harvest date, as in real records | almost no change (≤ 0.3 points): most val forecasts come before that date |
| `late_weight_loss` | fruit loses up to 10% of its weight from dehydration after maturity | small losses (1–2 points): it only costs methods that pick late, which every safety margin makes them do |

### MaturationNet training runs (val regret on the 300-plot-season subsample)

| Seed | Best val regret | Stopped at epoch |
|---|---|---|
| 0 | 14.2% | 10 |
| 1 | 11.3% | 12 |
| 2 | 13.1% | 14 |
| 3 | 11.3% | 10 |
| 4 | 12.0% | 24 |

- **Seed spread is large** (11–14%).
- **Training loss keeps falling** while val regret stalls after 2–4 epochs.

### Hybrid training runs (full val, milestone 7c)

| Seed | Best val regret | Best epoch | Stopped at epoch |
|---|---|---|---|
| 0 (`hybrid_v1`) | 7.51% | 18 | 26 |
| 1 | 7.58% | 22 | 30 |
| 2 | 7.63% | 12 | 20 |
| 3 | 7.65% | 10 | 18 |
| 4 | 7.74% | 30 | 30 |
| **mean ± SD** | **7.62% ± 0.09** | | |

- **Every seed beats B3:** each is better than B3's 8.64% (epoch 0 of every run) and B3's expected-value decision (8.2%).
- **Stable:** the spread is 0.23 points, against 11–14% for the stand-alone network. Starting from B3 makes training stable.
- **Seed 0, used in the detailed tables, is the best of the five,** so 7.6% is the fairer headline.

### Uncertainty (full val)

| Model | Setting | Regret | P10–P90 coverage | Interval width |
|---|---|---|---|---|
| B3 | expected value + margin (regret-optimal, milestone 8) | 8.2% | 50% (uncalibrated) | 11 days |
| B3 | expected value, spread 2, no margin | 15.2% | 78% | 23 days |
| B3 | expected value, spread 3, no margin | 13.8% | 86% | 32 days |
| **Hybrid** | **decision: spread 0.5, ratio +0.5; intervals: spread 2.0** (milestone 8b) | **7.1%** | **78%** | 23 days |
| Hybrid | expected value, no margin (best spread, 3.0) | 13.2% | 87% | 33 days |

- **Decision and intervals no longer trade off.** Since milestone 8b, the decision uses the regret-optimal setting and the reported dates use a separately calibrated spread. The hybrid gets both the lowest regret (7.1%) and 78% coverage for a nominal 80% P10–P90 interval.
- **Biased errors:** B3's and the hybrid's errors near the ratio crossing are **biased**. A margin fixes that, and wider samples don't: expected value without a margin is much worse for both.
- **Flag recall** for the hybrid with expected value is 0.91, against 0.99 with the fixed margin. P(no feasible date) is now judged on the real limits, which flags fewer borderline cases.
- **Pending:** a stress test of both expected-value methods on all variants is running (`runs/stress_ev/`). It also re-tunes B3's expected-value decision with the real-limit flags and calibrated intervals.

### Fruit-drop sensitivity (milestone 7c)

**Question:** what if the farm doesn't count fruit on marked trees? Then B3 can't fit fruit drop from data, and its variety retention curves fall back to a default hazard prior: a base rate plus a post-maturity rate. The analysis multiplies that prior's drop rates by 0.5–2 to see how much a wrong prior costs.

**Setup:**
- **Data:** `no_retention`, the same farms, plots and truth as the reference, but without fruit counts (`observe_retention: false`).
- **Model:** B3 fitted on it.
- **Margin:** each factor is scored with the margin tuned at factor 1 ("fixed") and with a margin re-tuned for that factor.
- **Run:** `agro sensitivity`, results in `runs/sensitivity/v0.2/no_retention/`.

| Drop prior × | Regret, fixed margin | Regret, re-tuned margin | Mean shift in recommended day | Recommendations moved > 7 days | Retention RMSE |
|---|---|---|---|---|---|
| 0.5 | 8.6% | 8.6% | +4.6 days | 23% | 0.243 |
| 0.75 | 8.5% | 8.5% | +1.4 | 8% | 0.170 |
| **1** | **8.5%** | 8.5% (margin +0.75) | 0 | 0% | 0.106 |
| 1.5 | 8.6% | 8.6% | −1.4 | 11% | 0.081 |
| 2 | 9.1% | 8.9% (margin +1.0) | −2.1 | 13% | 0.121 |
| *B3 **with** fruit counts* | *8.6%* (margin +1.0) | | | | *0.028* |

**Findings:**
- **Fruit counts barely change the decision in this simulator.** Without them, B3's retention curve is about 4× less accurate, but regret is the same (8.5% against 8.6%). The harvest day is mostly set by when the sugar-to-acid ratio passes 10. After that, J falls through juice decline as well as fruit drop, and the safety margin keeps picks close to the crossing, so the drop rate rarely moves the best day.
- **A wrong prior costs little.** Halving or doubling the drop rate shifts the mean recommendation by −2 to +5 days and costs at most 0.6 points of regret. Re-tuning the margin recovers part of that at ×2.
- **The prior is slightly too slow on average.** Retention error is lowest at ×1.5, because the simulator raises drop with greening (×(1 + 3·HLB)) and this prior doesn't.
- **Optimistic caveat:** the default prior uses the same base and post-maturity rates as the simulator, so factor 1 is close to the truth. On real orchards with heavy greening, drop may matter more. The pilot should still collect fruit counts where it can.

---

## Known limitations

- **The stand-alone MaturationNet doesn't beat B3.** B3's curve forms are close to the simulator's, and the network would have to learn them from about 5,000 noisy seasons. The hybrid gets around this by keeping B3's shapes.
- **The hybrid's gain is real but modest:** 7.6% ± 0.1 over 5 seeds, and 7.1% with the expected-value rule, against 8.2–8.6% for B3. It is measured on val, which also chose the stopping epoch, margin and spreads, so the test split is needed for an unbiased figure.
- **Intervals are calibrated on val only** (78% coverage). Their calibration on the stress variants and on test is still to be checked.
- **Simulator dependence:** every number above comes from the simulator. B3's advantage partly reflects how closely its forms match the simulator, and that may not hold on real orchards.
- **Fruit drop matters little for the decision in this simulator** (see the sensitivity analysis). That conclusion depends on the ratio limit dominating the timing, and it may not carry over to orchards with heavy greening.

## Next steps

1. **Expected-value stress test:** finish B3 and the hybrid with expected value on all variants, including interval coverage per variant.
2. **Final test report:** scored once (`--final`) per cohort and variant, plus test-ood.

## Reproduce

```bash
# data
.venv/bin/agro synth --variant all
.venv/bin/agro prepare --data data/synthetic/v0.2/reference

# baselines (fit on train, margin tuned on val)
.venv/bin/agro backtest --data data/synthetic/v0.2/reference --method b3_curves --split val --tune-margin
.venv/bin/agro backtest --data data/synthetic/v0.2/reference --method b3_curves --split val --uncertainty   # ~25 min

# MaturationNet
.venv/bin/agro train --data data/synthetic/v0.2/reference --out runs/train/net_v1 --device mps
.venv/bin/agro backtest --data data/synthetic/v0.2/reference --method maturation_net:runs/train/net_v1/model.pt \
    --split val --tune-margin
.venv/bin/agro predict --data data/synthetic/v0.2/reference --checkpoint runs/train/net_v1/model.pt \
    --split val --out runs/predict/net_v1_val.csv

# hybrid: network correcting B3 (~25 min on MPS)
.venv/bin/agro train --data data/synthetic/v0.2/reference --out runs/train/hybrid_v1 --kind hybrid --full-val \
    --device mps --set learning_rate=0.0005 --set lambda_date=0.0
.venv/bin/agro backtest --data data/synthetic/v0.2/reference --method hybrid_net:runs/train/hybrid_v1/model.pt \
    --split val --tune-margin

# fruit-drop sensitivity without fruit counts (~3 min)
.venv/bin/agro synth --variant no_retention
.venv/bin/agro prepare --data data/synthetic/v0.2/no_retention
.venv/bin/agro sensitivity --data data/synthetic/v0.2/no_retention \
    --reference-report runs/backtest/v0.2/reference/val/b3_curves_tuned/summary.json

# robustness across simulator variants (~13 min for the baselines)
.venv/bin/agro stress --data-root data/synthetic/v0.2
.venv/bin/agro stress --data-root data/synthetic/v0.2 --methods b3_curves,hybrid_net:runs/train/hybrid_v1/model.pt \
    --out runs/stress_hybrid

# hybrid seeds (~25 min each on MPS)
for seed in 1 2 3 4; do
  .venv/bin/agro train --data data/synthetic/v0.2/reference --out runs/train/hybrid_v1_seed$seed --kind hybrid \
      --full-val --device mps --seed $seed --set learning_rate=0.0005 --set lambda_date=0.0
done

# hybrid with the expected-value rule and calibrated intervals (~26 min on CPU)
.venv/bin/agro backtest --data data/synthetic/v0.2/reference --method hybrid_net:runs/train/hybrid_v1/model.pt \
    --split val --uncertainty

# expected-value methods across variants (~2 h)
.venv/bin/agro stress --data-root data/synthetic/v0.2 \
    --variants reference,alt_drop,alt_maturation,harvest_censored,late_weight_loss \
    --methods b3_curves_ev,hybrid_ev:runs/train/hybrid_v1/model.pt --out runs/stress_ev
```

## Code map

| Path | Content |
|---|---|
| `src/pytorch_agro/decision/rule.py` | objective J, quality limits, hard harvest rule |
| `src/pytorch_agro/decision/oracle.py` | dense true curves and the oracle t\*_τ for each issue date |
| `src/pytorch_agro/models/base.py` | prediction types (curves, dates) |
| `src/pytorch_agro/models/baselines.py` | B0, B1, B2 |
| `src/pytorch_agro/models/curve_baseline.py` | B3, with its Laplace posterior |
| `src/pytorch_agro/models/maturation_net.py` | MaturationNet backbone and curve head, the soft rule, losses |
| `src/pytorch_agro/models/hybrid.py` | hybrid: B3 inputs per item, B3 curve forms in torch, bounded corrections |
| `src/pytorch_agro/train.py` | training loop, forecaster wrapper, checkpoints |
| `src/pytorch_agro/export.py` | pickle-free export and loading of a trained model (`agro export`) |
| `models/hybrid_v1/` | the exported recommended model: weights and the JSON files needed to run it |
| `src/pytorch_agro/uncertainty.py` | curve samplers (B3, hybrid, network), expected-value rule, decision tuning and separate interval calibration |
| `src/pytorch_agro/evaluate.py` | backtest scoring, safety-margin tuning, reports |
| `src/pytorch_agro/stress.py` | fit on reference, score on every variant |
| `src/pytorch_agro/sensitivity.py` | B3 fruit-drop prior sensitivity on data without fruit counts |
| `configs/model.yaml` | MaturationNet hyperparameters |
| `configs/processor.yaml` | objective, quality limits, booking lead |
| `tests/test_maturation_net.py`, `tests/test_hybrid.py`, `tests/test_uncertainty.py`, `tests/test_baselines.py`, `tests/test_sensitivity.py` | model tests |
