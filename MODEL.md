# Models

This page explains how pytorch-agro recommends an orange harvest date: how the recommended model, **`hybrid_v1`**, was trained, how it is built, how it compares with simpler methods, and how its recommendation becomes a date. Reference material (baseline details, files and weights, every validation experiment, commands) is in the appendices.

**Status:**
- **Training and selection** are complete.
- **The held-out test evaluation is complete:** see [RESULTS.md](RESULTS.md). On synthetic test data, `hybrid_v1` with the expected-value harvest rule loses **9.7%** of the attainable juice, against 13.1% for the B3 curve baseline and 36.2% for a fixed calendar.
- **All data is synthetic** ([DATASET.md](DATASET.md)). The numbers compare methods under known assumptions; they don't measure the benefit on real orchards.

**Regret,** the metric used throughout, is the share of the best day's juice per hectare that is lost by harvesting on the recommended day. A harvest that breaks a processor quality limit counts as a total loss.

---

## 1. How the recommended model was trained

### Why a hybrid

The first neural model, a stand-alone network that predicts every maturation curve from scratch, **trailed B3**: 14.3% val regret against 8.6%.
- **B3** is the baseline that fits a set of maturation curves per variety and adjusts them to each plot from its lab samples.
- **Why B3 is hard to beat:** its curve shapes are close to how fruit matures, and the network would have had to learn those shapes from about 5,000 noisy seasons.

**`hybrid_v1` keeps B3 and learns only corrections.** It starts from B3's predictions and learns small, bounded corrections from the noisy quality measurements and fruit counts.

### The sequence

1. **Fit B3** on the train split (about 20 s). This gives each variety's curves and, for any forecast date, B3's estimate of the plot's six adjustment parameters.
2. **Train the corrections:** a network reads what is known at the forecast date and outputs a correction to B3's plot parameters plus small daily adjustments. Its correction heads start at zero, so **before training the model is exactly B3**.
3. **Check harvest performance every two epochs** on the full val split: predict, tune the safety margin, and measure regret.
4. **Keep the best checkpoint and export it** to `models/hybrid_v1/`.

### What the model sees: one forecast date

Take one training example: a plot-season forecast on **day 170 after bloom**.

**Inputs** (only what was known on day 170):
- the plot's static data (location, soil, variety, rootstock, tree age, irrigation, nitrogen), with measurements such as leaf N, Huanglongbing (HLB, citrus greening) incidence and the crop-load estimate included only once their availability date has passed,
- the lab results (weight, juice, Brix, acidity, fruit counts) whose results were available by day 170,
- **observed weather through day 169** (weather for a day becomes known the next day),
- **historical weather scenarios for day 170 onward:** the same farm's weather on the same calendar days 2–11 years earlier, as an average or one random year. The real future weather is never used.

**Targets** (labels, never inputs):
- **every lab sample of the season,** including those taken after day 170. Later samples still teach the model how the fruit actually developed, through the quality and fruit-count losses,
- **the simulated best harvest day** for that forecast date (t\*_τ). It isn't used for the shipped model, because its weight in the loss (`lambda_date`) is 0, which was slightly better in early tests.

**Sampling and selection:**
- **Training:** each epoch draws **one random forecast date for each of the 5,347 training plot-seasons**.
- **Checkpoint selection:** uses **all 11,806 val forecast dates**. Each prediction is scored against the simulator's true curves and best day.

The file schemas behind these inputs are in [DATASET.md](DATASET.md).

### Why epoch 18 shipped

Run `runs/train/hybrid_v1` (Apple MPS, learning rate 0.0005, about 25 minutes):

| Epoch | Val regret | What happened |
|---|---|---|
| 0 | 8.64% | the starting point: B3 alone (the correction heads are zero) |
| 18 | **7.51%** | the best checkpoint, saved and exported |
| 26 | 7.59% | training stopped after four val checks (epochs 20–26) without improvement |

- **Selected by regret, not loss:** training loss kept falling after epoch 18 (−6.15 at epoch 18, −6.27 at epoch 26), but the checkpoint was chosen by **val regret**, because the goal is a better harvest recommendation, not a lower loss.
- **Which number is which:**
  - **7.51%** is the checkpoint's val score with the fixed safety margin.
  - **7.1%** is its val score with the **expected-value harvest rule** tuned on val (§4).
  - On the held-out **test** split, the same model scores **10.7%** and **9.7%** (RESULTS.md). Test has more greening than val.
- **Robust to the seed:** five seeds give 7.62% ± 0.09 on val, and all of them beat B3.

### Reproduce the shipped model

```bash
.venv/bin/agro train --data data/synthetic/v0.2/reference --out runs/train/hybrid_v1 --kind hybrid --full-val \
    --device mps --set learning_rate=0.0005 --set lambda_date=0.0
.venv/bin/agro export --checkpoint runs/train/hybrid_v1/model.pt --out models/hybrid_v1 --decision <expected-value settings JSON>
```

The data must be generated and prepared first (Appendix E). The exported folder is described in Appendix C.

---

## 2. What is predicted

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

A **shared harvest rule** then turns any set of curves into a date. The same rule applied to the noise-free simulator curves is the **oracle**, whose date t\*_τ is the yardstick for scoring.

```
inputs known at τ ──► model ──► curves (or curve samples) ──► decision layer ──► recommended day + status
                                                                 │
true curves ─────────────────────────────────────────────────────┴─► oracle t*_τ (scoring)
```

The status is `feasible`, or `no_feasible_date` when no day in the window is expected to meet the limits.

---

## 3. How the hybrid is built (`src/pytorch_agro/models/hybrid.py`)

```
B3 (fitted on train) ──► variety curve parameters + θ_B3 (plot parameters fitted to samples available at τ)
network (same inputs) ──► Δθ (correction to θ) + small daily residuals
B3 curve forms in torch (θ_B3 + Δθ, scenario GDD) + residuals ──► weight, juice, Brix, acid, retention
```

| Part | Details |
|---|---|
| B3 | per-variety curves against accumulated heat (GDD; Appendix A) and six per-plot parameters θ (weight scale, maturation speed, juice shift, Brix shift, acid scale, fruit-drop scale), estimated from the samples available at τ |
| Network backbone | static encoder (values, availability masks, embeddings for region, variety, variety group and rootstock), a set encoder over the available samples, a **causal** TCN over the 481 × 16 daily weather channels (the curve at day d depends only on inputs up to day d), and FiLM fusion |
| Plot correction | Δθ = 2 × (B3 prior SD) × tanh(head): at most ±2 prior standard deviations per parameter |
| Daily residuals | weight ×exp(±0.02), juice ±0.01, Brix ±0.2, acidity ×exp(±0.03) |
| Retention | B3's hazard curve with the corrected drop parameter, so it starts at 1 and can only fall |
| Start | both correction heads are zero, so the untrained model reproduces B3 to float precision |
| Size | 160,653 values (tensor shapes in Appendix C) |

**Loss:**
- the Gaussian negative log-likelihood of every quality sample of the season,
- fruit counts as log(count / first count of the season),
- a smoothness penalty,
- a **correction penalty** (`lambda_correction` 1.0), which keeps corrections near zero unless the data supports them.

**What didn't work first.** With wider residual bounds and no penalty, the hybrid made B3 *worse* on a small 30-farm dataset (8.2% against 5.2%). Bounds and penalty fixed that, and the gain over B3 only appeared with the full training set.

---

## 4. From curves to a date: the decision layer

### Hard rule (`decision/rule.py`)
- **Choice:** among the days that meet the limits, the one with the most juice. Ties go to the earliest day.
- **No feasible day:** it returns the least-bad day, flagged `no_feasible_date`.

### Safety margin (`evaluate.py`, `--tune-margin`)
- **Why it's needed:** in most seasons the best day is the first day the sugar-to-acid ratio reaches 10. A method deciding on its best guess picks at its *predicted* crossing, misses the limit about half the time, and a rejected load is worth nothing. Without a margin, every method loses a third or more of the juice (B3: 38.5% on val).
- **What it does:** curve methods decide as if the ratio limit were higher, by +0.75 for `hybrid_v1`. Date methods add days instead.
- **Where it's tuned:** on val. The oracle and the scoring always keep the real limits.

### Expected-value rule (`uncertainty.py`, `--uncertainty`)
- **Samples:** for `hybrid_v1`, 50 curve sets per forecast date: 10 historical weather years × 5 draws of the plot parameters around θ_B3 + Δθ.
- **Choice:** the day that maximizes the average over samples of J(d) × 1(meets the limits).
- **Dates:** each sample's own best day gives **P10/P50/P90 dates** for the true best day and P(no feasible date), judged on the real limits. Above 0.5, the forecast date is flagged.
- **Two settings tuned on val:**
  - the **decision** setting (spread 0.5, ratio margin +0.5), chosen for the lowest regret,
  - the **reported range** (spread 2.0), chosen for P10–P90 coverage closest to 80%.
- **Why it helps:** it gives the best results on val (7.1%), on test (9.7%) and across simulator variants.

---

## 5. Comparison with the baselines

The baselines form a ladder: each uses more of the information available at the forecast date. Details are in Appendix A.

| Method | What it uses | Val regret | **Test regret** |
|---|---|---|---|
| B0 calendar | the variety and the calendar only | 31.6% | 36.2% |
| B1 heat-unit (GDD) threshold | + weather (accumulated heat) | 15.0% | 18.8% |
| B2 gradient boosting | + everything known, summarized for a standard machine-learning model | 14.5% | 18.1% |
| B3 curves | + an explicit maturation model adjusted to each plot | 8.6% | 13.1% |
| Stand-alone MaturationNet | the same inputs, a network learning the curves from scratch | 14.3% | — |
| **`hybrid_v1`** (fixed margin) | B3 + learned corrections | **7.5%** | **10.7%** |
| **`hybrid_v1` + expected value** | the same curves, with the expected-value rule | **7.1%** | **9.7%** |

- **Every method is worse on test:** the test seasons carry more greening (42% of forecast dates on plots with HLB ≥ 30%, against 29% on val).
- **The ranking holds on test, on unseen farms and on every simulator variant** (RESULTS.md).
- **Where the remaining loss is:** high-greening plots (about 27–30% regret at HLB ≥ 30%) and forecasts made more than 120 days ahead.

---

## 6. Known limitations

- **Simulator dependence:** B3's curve forms are close to the simulator's formulas, which flatters both B3 and the hybrid. Real orchards will differ.
- **The test-set expected-value results** were computed before a reproducibility fix to the samplers. They are valid estimates but can't be reproduced forecast date by forecast date (RESULTS.md §1).
- **Interval calibration drifts:** P10–P90 coverage is 78% on val and 88% on test, so the range is somewhat too wide on test, which is conservative.
- **Greening dominates the remaining error.** The out-of-region test region had little greening, so it's a weak test of geographic generalization.
- **Fruit drop matters little in this simulator** (Appendix D, sensitivity), because the ratio limit dominates the timing. That may not hold in orchards with heavy greening.

## 7. Next steps

- **Real data:** loaders for real weather, soil, Fundecitrus surveys and the farm's own maturation samples, with the same schema and availability dates.
- **A prospective farm pilot:** comparable plots follow either the model's recommendation or the farm's usual practice. Measure delivered juice per hectare and rejected loads, and collect repeated measurements and fruit counts across the harvest window.

---
---

# Appendices

## Appendix A. Baselines in detail

**Shared protocol:** every method is fitted on the train split only (2010–2018 seasons, cohort A farms). Each gets its own safety margin, tuned on val. For the robustness tests, each is fitted once on the reference simulator and scored unchanged on each variant.

B3 was added after a review of the plan, which pointed out that the neural model needs a comparison that **uses the same inputs and makes the same decision**.

**B0 — Calendar** (`b0_calendar`, `models/baselines.py`)
- **Fitting and prediction:** the median number of days from bloom to the best day, per variety (for example, about 340 days for Pera). The forecast is bloom + that number of days.
- **Margin:** +72 days.
- **What it ignores:** weather, the plot, greening and the samples.

**B1 — Heat units** (`b1_gdd`)
- **Fitting:** the median accumulated GDD at the best day, per variety.
- **Prediction:** the first day the season's GDD (observed, then typical weather) reaches that threshold.
- **Margin:** +48 days.
- **What it ignores:** the plot's samples, greening, nutrition and crop load.

**B2 — Gradient boosting** (`b2_gbm`)
- **Model:** scikit-learn `HistGradientBoostingRegressor`, predicting the days from the forecast date to the best day.
- **Inputs:** static features, accumulated heat, deficit and hot days, rain, projected heat, the latest lab values and their trend, and fruit counts, from 30,000 training forecast dates.
- **Margin:** +33 days.
- **Limits:** it produces no curves, so it can't flag or use the expected-value rule.

**B3 — Curve baseline** (`b3_curves`, `models/curve_baseline.py`)
- **Variety curves** against cumulative GDD:

  | Curve | Form |
  |---|---|
  | weight | logistic |
  | juice | rise, plateau, then linear decline |
  | Brix | rise toward a ceiling |
  | acidity | exponential decay toward a floor |
  | retention | survival from a hazard that rises after maturity |

- **Six plot parameters θ:** weight scale, maturation speed (scales GDD), juice shift, Brix shift, acid scale, fruit-drop scale.
- **Fitting** (train only, about 50 s):
  1. nonlinear least squares for the variety curves,
  2. θ for each train plot-season on all its samples, with weak priors,
  3. a ridge regression of θ on static features (HLB, leaf N, crop load, age, irrigation, altitude, latitude, sand, N applied, density, CVC, rootstock), which gives the prior mean and, from its residuals, the prior width.
- **Prediction at τ:** a MAP estimate of θ from the samples available at τ, shrunk toward the prior. The curves are evaluated on GDD from the climatology scenario.
- **Uncertainty:** a Laplace covariance of θ, used by `B3Sampler`.
- **Margin:** ratio +1.0.

### What GDD is

**GDD (growing degree-days)** measures useful heat:

```
daily GDD = max(0, min(Tmean, 36 °C) − 12 °C);  cumulative GDD(d) = sum from bloom to day d
```

- **Why it matters:** fruit develops with accumulated warmth, not with the calendar. A plot in the warm Noroeste (about 24 °C) matures weeks before one in the Sudoeste (about 21 °C), but at about the same GDD. Pera, for example, matures at about 3,550 GDD in the simulator, roughly 340–360 days.
- **At a forecast date:** GDD uses observed temperatures, then the weather scenario.
- **The maturation-speed parameter** rescales the GDD axis. That is how B3 adapts when fruit ripens faster, for example in the `alt_maturation` variant, which counts heat from 10.5 °C.
- **Settings:** `configs/data.yaml` (`features.gdd_base`, `features.gdd_cap`).

### Stand-alone MaturationNet (`models/maturation_net.py`)

| Part | Details |
|---|---|
| Inputs | the same as the hybrid: 23 static values with masks and 4 category embeddings; available samples; the 481 × 16 daily channels |
| Architecture | static MLP; DeepSets sample encoder; causal TCN (8 residual blocks, kernel 3, dilations 1–128, receptive field 511 days, per-day LayerNorm); FiLM; a decoder MLP at every day with a time embedding |
| Curves | weight = cumulative growth × dehydration; retention = exp(−cumulative hazard); juice and Brix bounded with a sigmoid; acidity in log space; a log-variance per quality target |
| Loss | quality NLL (1), fruit-count log ratios (1), soft harvest rule against t\*_τ (0.2, Huber, δ = 7 days), smoothness (0.01) |
| Training | AdamW (lr 0.002), cosine schedule, batch 64, up to 40 epochs; val regret checked every 2 epochs on a 300-plot-season subsample; about 20 s per epoch on MPS |
| Result | 14.3% val regret (seed 0); seeds 11–14%; training loss kept falling while val regret stalled |

---

## Appendix B. Validation experiments

All on the v0.2 reference val split (11,806 forecast dates) unless stated. The final test results are in RESULTS.md.

### All methods (val)

| Method | Decision | Regret | Avoidable violations | Date MAE (days) |
|---|---|---|---|---|
| B0 calendar | +72 days | 31.6% | 18.9% | 50.7 |
| B1 GDD threshold | +48 days | 15.0% | 9.2% | 34.2 |
| B2 gradient boosting | +33 days | 14.5% | 7.5% | 28.1 |
| B3 curves | ratio +1.0 | 8.6% | 3.2% | 22.2 |
| B3 curves | expected value, spread 0.5, ratio +0.5 | 8.2% | 5.2% | 15.4 |
| MaturationNet (seed 0) | ratio +1.25 | 14.3% | 6.8% | 26.2 |
| Hybrid, seed 0 | ratio +0.75 | 7.5% | 3.6% | 16.1 |
| Hybrid, 5 seeds | ratio +0.75 | 7.62% ± 0.09 | | |
| Hybrid | expected value, spread 0.5, ratio +0.5 | 7.1% | 3.6% | 15.3 |

### Curve accuracy (RMSE over the candidate window, val)

| Model | Weight (g) | Juice | Brix | Acid | Retention |
|---|---|---|---|---|---|
| B3 | 3.7 | 0.008 | 0.25 | 0.015 | 0.028 |
| MaturationNet (seed 0) | 6.9 | 0.014 | 0.29 | 0.024 | 0.069 |
| Hybrid | 3.0 | 0.008 | 0.21 | 0.012 | 0.028 |

### Where value is lost (fixed margin, val)

| Slice | B3 | Hybrid |
|---|---|---|
| HLB < 5% / 5–15% / 15–30% / ≥ 30% | 1.7 / 2.6 / 9.1 / 26.9% | 1.5 / 2.1 / 7.3 / 24.6% |
| best day: asap / ≤ 30 / 31–60 / 61–120 / > 120 days away | 2.0 / 7.2 / 7.9 / 9.5 / 15.9% | 1.2 / 5.4 / 6.3 / 8.2 / 15.1% |
| cohort A (training farms) / B (new farms) | 9.0 / 7.0% | 7.8 / 6.3% |
| early / mid / late varieties | 6.1 / 10.3 / 9.4% | 5.7 / 9.3 / 7.3% |

### Robustness across simulator variants (val)

Fitted on the reference simulator and scored unchanged:

| Method | reference | alt_drop | alt_maturation | harvest_censored | late_weight_loss |
|---|---|---|---|---|---|
| B0 | 31.6% | 43.3% | 42.0% | 31.6% | 33.6% |
| B1 | 15.0% | 24.5% | 26.2% | 15.0% | 16.5% |
| B2 | 14.5% | 24.0% | 24.5% | 14.7% | 15.8% |
| B3 | 8.6% | 16.2% | 14.5% | 8.7% | 9.7% |
| B3, expected value | 8.2% | 13.3% | 11.6% | 8.4% | 8.8% |
| Hybrid | 7.5% | 13.4% | 12.1% | 7.5% | 8.2% |
| **Hybrid, expected value** | **7.1%** | **12.6%** | **11.1%** | **7.1%** | **7.8%** |

**What each variant changes:**

| Variant | Change |
|---|---|
| `alt_drop` | fruit drop after maturity twice as fast; greening raises it more (×5 instead of ×3) |
| `alt_maturation` | heat counted from 10.5 °C instead of 12 °C; acidity falls faster; Brix levels off later |
| `harvest_censored` | samples stop at the grower's usual harvest date |
| `late_weight_loss` | fruit loses up to 10% of its weight after maturity |

**Findings:**
- **The hybrid with expected value is best on every variant.**
- **Expected value helps most when the rules change:** about 3 points for B3 on `alt_drop` and `alt_maturation`, and about 1 point for the hybrid.

### Training runs (val)

| Seed | Hybrid best val regret (best epoch / stopped) | Stand-alone MaturationNet (300-plot-season subsample) |
|---|---|---|
| 0 | 7.51% (18 / 26) | 14.2% |
| 1 | 7.58% (22 / 30) | 11.3% |
| 2 | 7.63% (12 / 20) | 13.1% |
| 3 | 7.65% (10 / 18) | 11.3% |
| 4 | 7.74% (30 / 30) | 12.0% |

### Uncertainty (val)

| Model | Setting | Regret | P10–P90 coverage | Width |
|---|---|---|---|---|
| B3 | expected value + margin, before interval calibration (milestone 8) | 8.2% | 50% | 11 days |
| B3 | expected value, spread 2, no margin | 15.2% | 78% | 23 days |
| Hybrid | decision spread 0.5 + ratio +0.5; range at spread 2.0 | 7.1% | 78% | 23 days |
| Hybrid | expected value, no margin (best spread, 3.0) | 13.2% | 87% | 33 days |

The errors near the ratio crossing are **biased**, so a margin is still needed: wider samples alone don't fix bias.

### Fruit-drop sensitivity (B3 without fruit counts, val)

| Drop prior × | Regret (fixed margin) | Mean shift in recommended day | Recommendations moved > 7 days | Retention RMSE |
|---|---|---|---|---|
| 0.5 | 8.6% | +4.6 days | 23% | 0.243 |
| 1 | 8.5% | 0 | 0% | 0.106 |
| 2 | 9.1% | −2.1 | 13% | 0.121 |
| *with fruit counts* | *8.6%* | | | *0.028* |

**Findings:**
- **Fruit counts barely change the decision in this simulator:** without them, retention is about 4× less accurate, but regret is the same.
- **A drop prior off by 2× costs at most 0.6 points.**
- **Caveat:** the default prior uses the simulator's own base rates, which is optimistic.

---

## Appendix C. Model files, weights and parameters

### `models/hybrid_v1/` (in the repository)

The folder holds only what is needed to run the model: no training history and no Python pickles.

| File | Size | Format | Contents |
|---|---|---|---|
| `weights.pt` | 645 KB | PyTorch state dict, tensors only | the 160,653 network values; loads with `torch.load(..., weights_only=True)` |
| `model_config.json` | 1 KB | JSON | `kind: hybrid`, `season_days: 480`, export format version, every training setting (hidden size 64, TCN dilations, dropout, loss weights, learning rate 0.0005, `lambda_date` 0) |
| `normalizer.json` | 3 KB | JSON | train-only means and SDs (23 static, 14 daily, 6 sample features), category vocabularies |
| `b3.json` | 9 KB | JSON | the fitted B3: 20 curve parameters × 7 varieties, ridge prior (6 × 15 + 6), feature means and SDs, rootstocks, prior SDs, measurement noise, default crop load |
| `decision.json` | 1 KB | JSON | safety margin 0.75; expected-value settings (decision spread 0.5, ratio margin +0.5, interval spread 2.0, weather years 2–11, 5 θ draws); default fruit per ha; provenance (source checkpoint, git commit, training data, processor limits, best val regret) |

- **Loading:** `MaturationNetForecaster.load(Path("models/hybrid_v1"), processor)`, `agro predict --checkpoint models/hybrid_v1`, or `agro backtest --method hybrid_net:models/hybrid_v1`. Nothing is unpickled (`src/pytorch_agro/export.py`).
- **Verified:** it gives the same curves as the training checkpoint, with differences under 1e-6.
- **Training checkpoints** under `runs/train/<name>/` (`model.pt`, `history.csv`, `train.log`) are local and gitignored. `model.pt` is a pickle, which runs code when loaded, so only open ones you created. To export another run, use `agro export --checkpoint runs/train/<name>/model.pt --out models/<name>`.

### Network weights and biases (`weights.pt`)

158,904 weights, 1,742 biases, the count-noise scale, and B3's 6 prior SDs (a fixed buffer). Everything is float32.

| Module | Layers (weight; bias) | Weights | Biases |
|---|---|---|---|
| `embeddings` | region 6 × 8, variety 8 × 8, variety group 4 × 8, rootstock 5 × 8 (index 0 = unknown) | 184 | — |
| `static_mlp` | Linear 78 → 64, Linear 64 → 64 | 9,088 | 128 |
| `sample_mlp` | Linear 13 → 64, Linear 64 → 64 | 4,928 | 128 |
| `sample_out` | Linear 129 → 64 | 8,256 | 64 |
| `context` | Linear 128 → 64, Linear 64 → 128 (FiLM γ, β) | 16,384 | 192 |
| `daily_in` | Conv1d 16 → 64, kernel 1 | 1,024 | 64 |
| `tcn` | 8 × (Conv1d 64 → 64, kernel 3 + LayerNorm 64) | 98,816 | 1,024 |
| `decoder` | Linear 144 → 128, Linear 128 → 8 (4 residuals + 4 log-variances) | 19,456 | 136 |
| `theta_head` | Linear 128 → 6 (Δθ) | 768 | 6 |
| `log_sigma_count`, `prior_sd` | scalar; buffer (6,) | 1 | — |

`decoder.3` and `theta_head` were initialized to zero, so their trained values are the learned corrections to B3.

### Fitted B3 variety curves (`b3.json`, main values)

| Variety | Max weight (g) | GDD at half weight | Juice peak | Brix ceiling | Acid floor (%) | Base drop / day | Extra drop after maturity / day | GDD where drop rises |
|---|---|---|---|---|---|---|---|---|
| Hamlin | 166.8 | 1,683 | 0.513 | 11.07 | 0.680 | 5.3e-4 | 3.4e-3 | 2,872 |
| Westin | 176.9 | 1,704 | 0.522 | 11.15 | 0.730 | 6.0e-4 | 3.4e-3 | 2,948 |
| Rubi | 155.4 | 1,699 | 0.512 | 11.21 | 0.733 | 4.8e-4 | 3.7e-3 | 2,882 |
| Pera | 157.2 | 1,967 | 0.541 | 11.50 | 0.874 | 6.8e-4 | 2.9e-3 | 3,331 |
| Valencia | 185.3 | 2,254 | 0.547 | 11.80 | 0.915 | 6.3e-4 | 2.9e-3 | 3,828 |
| Natal | 174.0 | 2,229 | 0.533 | 11.81 | 0.915 | 6.4e-4 | 2.8e-3 | 3,860 |
| Folha Murcha | 191.6 | 2,391 | 0.528 | 12.25 | 0.954 | 6.1e-4 | 2.8e-3 | 4,235 |

**B3 prior widths:**

| Parameter | Prior SD |
|---|---|
| weight scale | 0.069 |
| speed | 0.016 |
| juice | 0.007 |
| Brix | 0.148 |
| acid | 0.014 |
| drop | 0.087 |

**Measurement noise:**

| Measurement | Noise (SD) |
|---|---|
| weight | 7.5 g |
| juice | 0.019 |
| Brix | 0.33 |
| acid | 0.049 |
| log count ratio | 0.025 |

---

## Appendix D. Using the model

**Command line:** recommendations for every forecast date of a split.

```bash
.venv/bin/agro predict --data data/synthetic/v0.2/reference --checkpoint models/hybrid_v1 --split val \
    --out runs/predict/hybrid_v1_val.csv
```

**Python: curves and a fixed-margin recommendation.**

```python
from pathlib import Path

from pytorch_agro.config import load_data_config, load_processor_config
from pytorch_agro.data.dataset import SyntheticTables
from pytorch_agro.decision.rule import decide
from pytorch_agro.evaluate import decision_processor
from pytorch_agro.train import MaturationNetForecaster

processor = load_processor_config("configs/processor.yaml")
tables = SyntheticTables("data/synthetic/v0.2/reference", load_data_config("configs/data.yaml"), processor)
model = MaturationNetForecaster.load(Path("models/hybrid_v1"), processor)

issues = tables.issues[tables.issues["split"] == "val"].head(5)  # any rows with ps_id and tau_day
pred = model.predict(tables, issues)  # curves for days 100..480
dec = decide(pred.curves, pred.fruits_per_ha, pred.days, issues["tau_day"].to_numpy(),
             decision_processor(processor, model.val_margin_))
print(dec.day, dec.status)
```

**Python: the expected-value decision with a best-day range.**

```python
from pytorch_agro.uncertainty import EVForecaster, HybridSampler

settings = model.decision_settings["expected_value"]  # from models/hybrid_v1/decision.json
ev = EVForecaster(HybridSampler(model, device="cpu"), processor)
ev.spread_, ev.margin_, ev.interval_spread_ = settings["decision_spread"], settings["ratio_margin"], settings["interval_spread"]
out = ev.predict(tables, issues)
print(out.day, out.status, out.date_quantiles, out.p_no_feasible)
```

**Inspecting the weights and B3's parameters.**

```python
import json

import torch

weights = torch.load("models/hybrid_v1/weights.pt", map_location="cpu", weights_only=True)
print({name: tuple(t.shape) for name, t in weights.items()})
b3 = json.load(open("models/hybrid_v1/b3.json"))
print(b3["variety_curves"]["Pera"]["weight"], b3["prior"]["prior_sd"])
```

For new seasons without true curves, load with `SyntheticTables(..., load_curves=False)`. The web app (`webapp/`, see README) serves the same forecasts interactively and through a JSON API.

---

## Appendix E. Experiment commands

```bash
# data
.venv/bin/agro synth --variant all
for v in reference alt_drop alt_maturation harvest_censored late_weight_loss; do
  .venv/bin/agro prepare --data data/synthetic/v0.2/$v
done

# baselines, margins tuned on val
.venv/bin/agro backtest --data data/synthetic/v0.2/reference --method b3_curves --split val --tune-margin
.venv/bin/agro backtest --data data/synthetic/v0.2/reference --method b3_curves --split val --uncertainty      # ~25 min

# stand-alone MaturationNet
.venv/bin/agro train --data data/synthetic/v0.2/reference --out runs/train/net_v1 --device mps

# hybrid seeds 1-4 (~25 min each on MPS)
for seed in 1 2 3 4; do
  .venv/bin/agro train --data data/synthetic/v0.2/reference --out runs/train/hybrid_v1_seed$seed --kind hybrid \
      --full-val --device mps --seed $seed --set learning_rate=0.0005 --set lambda_date=0.0
done

# hybrid with the expected-value rule (~26 min on CPU)
.venv/bin/agro backtest --data data/synthetic/v0.2/reference --method hybrid_net:models/hybrid_v1 --split val --uncertainty

# robustness across simulator variants
.venv/bin/agro stress --data-root data/synthetic/v0.2                                                   # baselines, ~13 min
.venv/bin/agro stress --data-root data/synthetic/v0.2 --methods b3_curves,hybrid_net:models/hybrid_v1 --out runs/stress_hybrid
.venv/bin/agro stress --data-root data/synthetic/v0.2 --variants reference,alt_drop,alt_maturation,harvest_censored,late_weight_loss \
    --methods b3_curves_ev,hybrid_ev:models/hybrid_v1 --out runs/stress_ev                               # ~3 h

# fruit-drop sensitivity without fruit counts
.venv/bin/agro synth --variant no_retention && .venv/bin/agro prepare --data data/synthetic/v0.2/no_retention
.venv/bin/agro sensitivity --data data/synthetic/v0.2/no_retention \
    --reference-report runs/backtest/v0.2/reference/val/b3_curves_tuned/summary.json

# final held-out test report (scored once; see RESULTS.md)
.venv/bin/agro final --config configs/final.yaml --out runs/final/v0.2
```

## Appendix F. Code map

| Path | Content |
|---|---|
| `src/pytorch_agro/decision/rule.py`, `decision/oracle.py` | objective, limits, harvest rule; the oracle for each forecast date |
| `src/pytorch_agro/models/baselines.py`, `models/curve_baseline.py` | B0–B2; B3 with its Laplace posterior |
| `src/pytorch_agro/models/maturation_net.py`, `models/hybrid.py` | the network backbone and losses; the hybrid |
| `src/pytorch_agro/train.py`, `export.py` | training, checkpoints; pickle-free export |
| `src/pytorch_agro/uncertainty.py` | curve samplers, expected-value rule, decision and interval tuning |
| `src/pytorch_agro/evaluate.py`, `stress.py`, `sensitivity.py`, `final.py` | backtests, stress tests, sensitivity, the final report |
| `models/hybrid_v1/` | the exported recommended model |
| `configs/model.yaml`, `configs/processor.yaml`, `configs/final.yaml` | hyperparameters; processor limits; frozen final settings |
