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
- Brix,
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
| **B3** | **Parametric curves against GDD, adjusted per plot** | curves (+ samples) | **current best; the reference to beat** |
| NN | MaturationNet (PyTorch) | curves (+ ensemble samples) | main model; doesn't beat B3 yet |

Any curve method can use any of these decision layers:
1. **the hard rule,**
2. **the hard rule with a safety margin on the ratio limit,**
3. **the expected-value rule over curve samples** (with an optional margin).

Margins and spreads are always tuned on val.

---

## B3: curve baseline (`src/pytorch_agro/models/curve_baseline.py`)

**Curve forms.** Each variety has its own parametric curves against cumulative GDD since bloom:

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
- **Per-sample dates** give P10/P50/P90 and P(no feasible date). Above 0.5, the issue date is flagged.
- **Tuned jointly on val:** a spread factor (widens the samples) and an optional ratio margin.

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
| **B3 curves** | **expected value, spread 0.5, ratio +0.5** | **8.2%** | 5.2% | 15.4 |
| MaturationNet (seed 0) | ratio +1.25 | 14.3% | 6.8% | 26.2 |

**The decision layer matters as much as the model.** Without a margin, every method loses a third or more of the juice (B3: 38.5%) to ratio-limit rejections.

### Curve accuracy (RMSE over the candidate window)

| Model | Weight (g) | Juice | Brix | Acid | Retention |
|---|---|---|---|---|---|
| B3 | **3.7** | **0.008** | **0.25** | **0.015** | **0.028** |
| MaturationNet (seed 0) | 6.9 | 0.014 | 0.29 | 0.024 | 0.069 |

### Where B3 loses value (fixed-margin decision)

| Slice | Regret |
|---|---|
| HLB < 5% | 1.7% |
| HLB 5–15% | 2.6% |
| HLB 15–30% | 9.1% |
| HLB ≥ 30% | 26.9% |
| best day = earliest allowed ("asap") | 2.0% |
| best day > 120 days away | 15.9% |
| new farms (cohort B) | 7.0% (training farms: 9.0%) |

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
- **Hardest variants:** changes to fruit drop and maturation speed cost every method the most.

### MaturationNet training runs (val regret on the 300-plot-season subsample)

| Seed | Best val regret | Stopped at epoch |
|---|---|---|
| 0 | 14.2% | 10 |
| 1 | 11.3% | 12 |
| 2 | 13.1% | 14 |
| 3 | 11.3% | — |
| 4 | training | — |

- **Seed spread is large** (11–14%).
- **Training loss keeps falling** while val regret stalls after 2–4 epochs.

### Uncertainty (B3 sampler, full val)

| Setting | Regret | P10–P90 coverage | Interval width |
|---|---|---|---|
| expected value + margin (regret-optimal) | 8.2% | 50% | 11 days |
| expected value, spread 2, no margin | 15.2% | 78% | 23 days |
| expected value, spread 3, no margin | 13.8% | 86% | 32 days |

B3's errors near the ratio crossing are **biased**. A margin fixes that, and wider samples don't.

---

## Known limitations

- **MaturationNet doesn't beat B3 yet.** B3's curve forms are close to the simulator's, and the network learns them from about 5,000 noisy seasons. Its retention and weight curves are its weakest.
- **Date intervals aren't calibrated** at the regret-optimal setting (50% coverage for a nominal 80% P10–P90 interval).
- **Simulator dependence:** every number above comes from the simulator. B3's advantage partly reflects how closely its forms match the simulator, and that may not hold on real orchards.
- **The fruit-drop sensitivity analysis** (training without fruit counts) hasn't been run yet.

## Next steps

1. **MaturationNet as a correction to B3.** The network predicts B3's plot parameters θ for each issue date, plus bounded residual curves on top of the variety curves. Weight becomes asymptote × shape. Early stopping uses full val. It counts as done only if it beats **8.2%** on the reference and B3 on every variant.
2. **Network ensemble with the expected-value rule:** once seed 4 finishes.
3. **Separate interval calibration** (target 80% coverage) from the decision setting.
4. **Final test report:** scored once (`--final`) per cohort and variant, plus test-ood.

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

# robustness across simulator variants (~13 min)
.venv/bin/agro stress --data-root data/synthetic/v0.2
```

## Code map

| Path | Content |
|---|---|
| `src/pytorch_agro/decision/rule.py` | objective J, quality limits, hard harvest rule |
| `src/pytorch_agro/decision/oracle.py` | dense true curves and the oracle t\*_τ for each issue date |
| `src/pytorch_agro/models/base.py` | prediction types (curves, dates) |
| `src/pytorch_agro/models/baselines.py` | B0, B1, B2 |
| `src/pytorch_agro/models/curve_baseline.py` | B3, with its Laplace posterior |
| `src/pytorch_agro/models/maturation_net.py` | MaturationNet, the soft rule, losses |
| `src/pytorch_agro/train.py` | training loop, forecaster wrapper, checkpoints |
| `src/pytorch_agro/uncertainty.py` | curve samplers, expected-value rule, spread and margin tuning |
| `src/pytorch_agro/evaluate.py` | backtest scoring, safety-margin tuning, reports |
| `src/pytorch_agro/stress.py` | fit on reference, score on every variant |
| `configs/model.yaml` | MaturationNet hyperparameters |
| `configs/processor.yaml` | objective, quality limits, booking lead |
| `tests/test_maturation_net.py`, `tests/test_uncertainty.py`, `tests/test_baselines.py` | model tests |
