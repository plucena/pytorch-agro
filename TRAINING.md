# Training the model

This page explains how the harvest model **`hybrid_v1`** is trained: the techniques, the files involved at each step, and the tools and libraries used. It is written for developers who want to read, change or rerun the training code.

- **What the model is and how it scores:** [MODEL.md](MODEL.md).
- **The data files:** [DATASET.md](DATASET.md).
- **Retraining on new data and shipping a new version:** [MODEL_UPDATE.md](MODEL_UPDATE.md).

---

## 1. Overview

`hybrid_v1` is trained in two stages, on the train split only:

1. **B3, a parametric curve model,** is fitted by classical statistical estimation, not by a neural network. Its curves are fitted with nonlinear least squares from **SciPy** (`scipy.optimize.least_squares`); **scikit-learn** supplies only one ridge regression, for B3's prior. B3 gives each variety's maturation curves and, for any forecast date, an estimate of six plot parameters θ. §2 explains how it works.
2. **A PyTorch network learns bounded corrections to B3.** For each forecast date, the network reads what was known that day and outputs two things: small changes to B3's six plot parameters θ, and small day-by-day adjustments to the curves. B3's formulas, written in PyTorch, turn the corrected parameters into curves, and the loss compares those curves with the season's lab samples. Gradients flow back through B3's formulas into the network, and only the network's weights change; B3 stays fixed. The output layers start at zero, so before training the model is exactly B3. This is **supervised deep learning used for residual learning on top of a knowledge-based model**, often called hybrid or grey-box modeling. §3.1 explains how it works.

Checkpoints are chosen by **harvest regret on the val split**, not by the training loss.

- **Harvest regret** is the share of juice per hectare lost by harvesting on the model's recommended day instead of the best possible day (the oracle's day, §4). Both days are judged on the simulator's true, noise-free curves. For example, if the best day would give 10,000 kg of juice per hectare and the recommended day gives 9,200 kg, the regret is 8%. A recommended day that breaks one of the processor's quality limits counts as a total loss (100% regret), because the load would be rejected. The score of a checkpoint is the mean regret over every val forecast date that has a feasible best day.
- **The val split** holds the 2020 seasons of cohort A and cohort B farms (§8). The network never trains on them, so the score shows how the model does on a season it hasn't seen, and on cohort B, on farms it hasn't seen.
- **Why not the training loss:** the loss measures how well the curves fit the lab samples, but what matters is the harvest date picked from those curves. A small curve error near the day the sugar-to-acid ratio crosses its limit can move the date a lot, while a larger error far from harvest may not move it at all. Selecting on regret scores the decision directly.

After training, the decision settings are tuned on val and the model is exported to a folder with no Python pickles.

```
agro synth          data/synthetic/v0.2/<variant>/     plots, weather, samples, truth, curves, splits
agro prepare        issues.parquet + normalizer.json   forecast dates with oracle labels; train-only scalers
agro train          runs/train/<name>/                 stage 1: fit B3; stage 2: train the corrections
                                                       model.pt, history.csv, train.log (safety margin tuned on val)
agro export         models/<name>/                     weights.pt + JSON files, no pickles
agro backtest       runs/backtest/...                  tune the expected-value rule on val, then export again
```

---

## 2. Stage 1: B3, the curve model

Code: `src/pytorch_agro/models/curve_baseline.py` (`CurveBaseline`). `CurveBaseline().fit(tables)` runs at the start of `agro train --kind hybrid`, on train plot-seasons only, and takes under a minute.

### How B3 and the network fit together

B3 provides the curves; the PyTorch network only adjusts them. For every forecast date τ, in training and in prediction alike:

```
                what was known at forecast date τ
       (plot features, lab samples so far, weather + scenario)
                  │                               │
                  ▼                               ▼
   ┌─────────────────────────────┐   ┌─────────────────────────────────┐
   │ PyTorch network  (stage 2)  │   │ B3  (stage 1)                   │
   │ learned by gradient descent │   │ fitted once with SciPy and      │
   │                             │   │ scikit-learn, then fixed        │
   └──────┬───────────────┬──────┘   └───────┬──────────────────┬──────┘
          │               │                  │                  │
          ▼               │                  ▼                  │ variety curves
   Δθ: change to the six  │           θ_B3: B3's estimate       │ (20 parameters
   plot parameters, at    │           of the six plot           │  per variety)
   most ±2 prior SDs      │           parameters at τ           │
          │               │                  │                  │
          └───────────────┼──────► (+) ◄─────┘                  │
                          │         │                           ▼
                          │         ▼                 ┌──────────────────────────────┐
                          │   θ = θ_B3 + Δθ ─────────►│ B3's curve formulas,         │
                          │                           │ rewritten in PyTorch         │
                          │                           │ (evaluated on scenario GDD)  │
                          │                           └──────────────┬───────────────┘
                          ▼                                          ▼
                   daily residuals  ─────────────────────────────►  (+)
                   (small, bounded)                                  │
                                                                     ▼
                                         curves: weight, juice, Brix, acidity, retention
                                                                     │
                                ┌────────────────────────────────────┴─────────────────┐
                                ▼  training                                            ▼  prediction
              loss: curves against every lab sample                     harvest rule ──► recommended day
              of the season, + correction penalty
                                │
                                ▼
              gradients flow back through B3's formulas into the network;
              AdamW updates the network's weights only. B3 never changes.
```


| Part                                       | How it is learned                                  | Library      | When                      | Changes during network training?              |
| ------------------------------------------ | -------------------------------------------------- | ------------ | ------------------------- | --------------------------------------------- |
| B3 variety curves                          | nonlinear least squares                            | SciPy        | once, on train            | no                                            |
| B3 prior for θ                            | ridge regression                                   | scikit-learn | once, on train            | no                                            |
| θ_B3 at each forecast date                | penalized least squares on the samples known at τ | SciPy        | per forecast date, cached | no: it is a fixed input to the curve formulas |
| B3's curve formulas in PyTorch             | not learned: a fixed layer                         | PyTorch      | —                        | no                                            |
| Network weights (Δθ and daily residuals) | gradient descent with backpropagation (AdamW)      | PyTorch      | every training step       | **yes: the only part that is trained**        |

The network's output layers start at zero, so Δθ = 0 and the residuals are 0 before training: the untrained hybrid is exactly B3. Training can only move it away from B3 within the bounds, and only where that lowers the loss. §3.1 explains the network in detail.

### What B3 is

B3 describes how an orange matures with a **small set of curve formulas chosen from agronomy**, not with a network. Each curve is a function of **accumulated heat (cumulative GDD since bloom)** rather than of calendar days, because fruit develops with warmth (MODEL.md, Appendix A).

The model has two levels:

- **Variety level:** one set of curves per variety (Hamlin, Pera, Valencia and the others), shared by every plot of that variety. These hold the typical shape: when the fruit gains weight, when Brix levels off, how fast acidity falls.
- **Plot level:** six numbers θ that bend the variety curves to fit one particular plot in one particular season.


| θ parameter     | What it changes                                                |
| ---------------- | -------------------------------------------------------------- |
| weight scale     | bigger or smaller fruit (multiplies weight)                    |
| maturation speed | the whole season runs faster or slower (rescales the GDD axis) |
| juice shift      | more or less juice (adds to the juice fraction)                |
| Brix shift       | sweeter or less sweet (adds to Brix)                           |
| acid scale       | more or less acidity (multiplies acidity)                      |
| drop scale       | faster or slower fruit drop (multiplies the drop hazard)       |

With g = cumulative GDD × exp(−speed), and σ the logistic (S-shaped) function, the curves are:


| Curve          | Formula                                                                                | Shape                                            | Variety parameters |
| -------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------ | ------------------ |
| weight (g)     | Wmax · σ((g − g50) / s) · exp(weight scale)                                        | S-curve rising to a maximum                      | 3                  |
| juice fraction | j0 + (jpeak − j0) · σ((g − jm) / js) − jr · max(g − jd, 0) / 1000 + juice shift | rises, plateaus, then declines slowly            | 6                  |
| Brix           | b0 + (bmax − b0) · σ((g − bm) / bs) + Brix shift                                   | rises toward a ceiling                           | 4                  |
| acidity        | (afloor + (a0 − afloor) · exp(−k · g / 1000)) · exp(acid scale)                   | decays toward a floor                            | 3                  |
| retention      | exp(−cumulative hazard × exp(drop scale)), hazard = h0 + h1 · σ((g − gm) / gs)    | starts at 1; fruit drop speeds up after maturity | 4                  |

That is **20 parameters per variety** (140 for the 7 varieties) plus **6 per plot-season**. The fitted values are in `models/hybrid_v1/b3.json` and MODEL.md, Appendix C.

### How B3 is fitted


| Step                 | What is estimated                                                                                                                           | Method                                                                                                                                                           | Library              |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| 1. Variety curves    | the 20 curve parameters of each variety, from all train samples of that variety                                                             | **nonlinear least squares** with bounds (trust-region reflective algorithm), each curve fitted separately; retention fitted to log ratios of fruit counts        | SciPy`least_squares` |
| 2. Measurement noise | the SD of each measurement around the curves                                                                                                | residual standard deviation, in two passes (around the variety curves, then around the per-plot fits)                                                            | NumPy                |
| 3. Per-plot θ       | θ for every train plot-season, from all of its samples                                                                                     | **regularized nonlinear least squares** (Levenberg–Marquardt) with a weak penalty that keeps θ near 0                                                          | SciPy`least_squares` |
| 4. Prior for θ      | how θ depends on the plot: greening, leaf N, crop load, tree age, irrigation, altitude, latitude, sand, N applied, density, CVC, rootstock | **ridge regression** (linear least squares with an L2 penalty, α = 1) from those 15 inputs to the 6 values of θ; the SD of its residuals gives the prior width | scikit-learn`Ridge`  |

**At a forecast date** (training, val and production alike), `posterior()` estimates the plot's θ from only the lab samples available by then. It minimizes:

```
Σ over samples ((measured − curve) / noise SD)²  +  Σ over the 6 parameters ((θ − prior mean) / prior SD)²
```

with Levenberg–Marquardt (`least_squares(method="lm")`). The first sum pulls θ toward the plot's own measurements; the second pulls it toward what plots with similar features usually look like. Early in the season, with few samples, the prior dominates; as samples arrive, the plot's own data takes over. With no samples at all, θ is the prior mean.

It also returns θ's **covariance** from the Laplace approximation, `pinv(JᵀJ)` (J is the Jacobian of the residuals at the optimum). The expected-value rule draws θ from it (§3.5).

These estimates depend on the plot and the forecast date but not on the weather scenario, so `B3Augment` caches them: each one is computed once and reused across epochs.

### Is B3 trained with least squares from scikit-learn?

**Mostly no.** Every curve fit (steps 1 and 3, and the forecast-date estimate) uses **SciPy's** `scipy.optimize.least_squares`, a general nonlinear least-squares solver. scikit-learn is used for one step only: the `Ridge` regression that predicts θ's prior from plot features (step 4). Ridge regression is also least squares, but linear and with a penalty.

None of B3 is fitted with gradient descent, mini-batches or epochs. Each fit is a deterministic optimization that runs once, to convergence. Gradient-descent training (PyTorch, AdamW) applies only to the network in stage 2.

### What kind of machine learning B3 is

B3 is **classical supervised learning with a parametric statistical model**, not deep learning:

- **Nonlinear regression (curve fitting):** the shapes are fixed by hand from domain knowledge, and only their parameters are learned from data. This is sometimes called a *grey-box* or *mechanistic* model.
- **Hierarchical (multilevel) model:** parameters at the variety level are shared by many plots, and plot-level parameters are shrunk toward a prior. This shrinkage is also called *partial pooling*.
- **Empirical Bayes:** the prior is itself learned from the training data (the ridge regression), instead of being set by hand.
- **MAP estimation:** with Gaussian measurement noise and a Gaussian prior, the most probable θ is exactly the penalized least-squares solution above. The Laplace approximation turns it into an approximate posterior distribution.

Because it has only 20 parameters per variety and 6 per plot, B3 learns well from about 5,000 noisy seasons. That is why it was hard for the stand-alone network to beat (MODEL.md §1), and why the hybrid keeps B3 and lets the network learn only bounded corrections to it.

---

## 3. Stage 2: the network that corrects B3

Code: `src/pytorch_agro/models/hybrid.py` (`HybridNet`), built on the backbone in `src/pytorch_agro/models/maturation_net.py`, trained by `src/pytorch_agro/train.py`.

#### Why learn corrections instead of curves

B3 is already a good model, but it has blind spots:

- its curves depend on weather only through accumulated heat (GDD). Water stress, hot days and heavy rain don't enter them,
- its plot features act only through a linear prior (the ridge regression),
- early in the season, θ is estimated from very few noisy samples.

A network trained to predict the curves from scratch would have to rediscover the shape of maturation from about 5,000 noisy seasons, and it did worse than B3 (14.3% against 8.6% val regret, MODEL.md §1). The hybrid instead **keeps B3 and learns only what B3 gets wrong**. Starting from a strong model and learning the difference is called *residual learning*. It needs much less data, because the network only has to learn small adjustments.

#### What the network is

**Backbone** (`models/maturation_net.py`, shared with the stand-alone MaturationNet):


| Part                           | Technique                                                                                                                                                                                                                                                             |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Static encoder                 | learned embeddings (8 dimensions) for the 4 categories, concatenated with values and masks, then a 2-layer MLP                                                                                                                                                        |
| Sample encoder                 | DeepSets: an MLP on each available sample, then mean and max pooling over samples and log(1 + count). The result doesn't depend on sample order                                                                                                                       |
| Weather encoder                | a causal temporal convolutional network (TCN): 8 residual blocks, kernel 3, dilations 1 to 128 (receptive field 511 days). Inputs are left-padded, so day d only sees days up to d. LayerNorm is applied per day, because normalizing over time would break causality |
| Fusion                         | FiLM: the static and sample context produce a scale γ and shift β applied to every day's weather features                                                                                                                                                           |
| Decoder                        | an MLP at every day, with sine/cosine time features (8 frequencies) and the sample context                                                                                                                                                                            |
| Activations and regularization | GELU, dropout 0.1, weight decay 1e-4                                                                                                                                                                                                                                  |

The backbone reads the same raw inputs B3 uses (plot features, lab samples available at the forecast date) plus all 16 daily weather channels. It does **not** receive B3's estimate θ_B3 as an input: B3 enters only at the output, where the corrections are applied.

#### How the corrections are applied

Two output heads sit on the backbone:

- **θ correction** (`theta_head`, one per forecast date): Δθ = 2 × (B3 prior SD) × tanh(head). tanh keeps each value between −1 and 1, so each parameter can move at most ±2 prior SDs from B3's estimate. The plot is then described by **θ_B3 + Δθ**.
- **Daily residuals** (the decoder, one set per day): tanh-bounded adjustments to weight (×exp(±0.02)), juice (±0.01), Brix (±0.2) and acidity (×exp(±0.03)), and a log-variance per measurement and day for the loss.

The curves are then built in three steps:

```
1. B3's formulas (in PyTorch) at θ_B3 + Δθ, on the scenario GDD   →  corrected B3 curves
2. + the bounded daily residuals                                    →  final weight, juice, Brix, acidity
3. retention: B3's hazard curve with the corrected drop parameter   →  starts at 1, can only fall
```

- **Differentiable B3:** `b3_curves_torch` re-implements B3's NumPy formulas in PyTorch, so the whole chain from network weights to curves can be differentiated. A test checks that both versions give the same curves.
- **B3 stays frozen:** B3's variety parameters and θ_B3 arrive in each batch as fixed numbers (added by `B3Augment`). They are not PyTorch parameters, so training never changes them. Only the network's weights (about 160,000 values) are learned.
- **Zero initialization:** the weights and biases of `theta_head` and of the decoder's last layer start at zero, so Δθ = 0 and every residual is 0. The untrained model reproduces B3 to float precision, and training moves it away from B3 only where the data supports it.

#### One training step

1. **Build a batch** of 64 examples. Each is one train plot-season at one random forecast date, with only what was known that day, plus B3's θ_B3 and variety parameters for that date (§8, §2).
2. **Forward pass:** the backbone encodes the inputs; the heads output Δθ, the daily residuals and the log-variances; the curves are built as above for all 481 days of the season.
3. **Loss** (§3.2): the curves are compared with **every lab sample of the season**, including those taken after the forecast date. A correction penalty is added, so a correction must reduce the error by more than it costs.
4. **Backward pass:** PyTorch's autograd computes the gradient of the loss with respect to every network weight. It flows through the residuals and through B3's formulas into Δθ, then into the heads and the backbone.
5. **Update:** gradients are clipped to norm 1.0 and AdamW updates the weights (§3.3).

About 84 such steps make one epoch (5,347 seasons / 64). Every two epochs the model is scored on val, and the best one is kept (§3.4).

#### What kind of machine learning this is

The network is **supervised deep learning**, trained by mini-batch gradient descent with backpropagation. Several more specific ideas are combined:


| Idea                                                                                                                                                               | Where it appears                                                                       |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------- |
| **Hybrid (grey-box) modeling:** a model built from domain knowledge combined with a neural network. Also called physics-informed or theory-guided machine learning | B3's formulas are a fixed layer inside the network                                     |
| **Residual learning:** learn the difference from a strong starting model instead of the whole answer                                                               | the network outputs Δθ and residuals, not curves; zero initialization starts from B3 |
| **Differentiable programming:** a hand-written model made differentiable so gradients can pass through it                                                          | `b3_curves_torch`                                                                      |
| **Probabilistic (heteroscedastic) regression:** the network predicts a variance as well as a value, and is trained by Gaussian maximum likelihood                  | the log-variance outputs and the NLL loss                                              |
| **Regularization toward a prior model:** penalizing distance from B3, much like a Bayesian prior centered on B3                                                    | the correction penalty and the tanh bounds                                             |
| **Sequence and set models:** a causal temporal convolutional network for the daily weather, DeepSets for the varying number of lab samples, FiLM to combine them   | the backbone                                                                           |
| **Multi-task learning:** one network predicts several related curves at once                                                                                       | weight, juice, Brix, acidity and retention share the backbone                          |
| **Selection on the decision, not the loss:** the checkpoint is chosen by harvest regret on val                                                                     | §3.4                                                                                  |

It is **not** reinforcement learning or unsupervised learning: every training signal is a measured lab value compared with a predicted curve.

#### Results

The corrections lowered val regret from 8.64% (B3) to 7.51% (MODEL.md §1). They also made every curve at least as accurate as B3's: for example, the error in weight fell from 3.7 g to 3.0 g and in Brix from 0.25 to 0.21 (MODEL.md, Appendix B).

### 3.2 The loss (`compute_loss`)


| Term               | Technique                                                                                                                                                                                                                                                 | Weight in`hybrid_v1`                                                            |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| Quality            | heteroscedastic Gaussian negative log-likelihood of every weight, juice, Brix and acidity sample of the season, in standardized units. The network predicts a log-variance per target and per day (clamped to [−8, 4]), so it can say where it is unsure | 1                                                                               |
| Fruit counts       | Gaussian NLL of log(count / first count of the season) against the same ratio of predicted retention, with a learned noise scale. Ratios cancel the unknown absolute crop load                                                                            | `lambda_count` 1.0                                                              |
| Harvest date       | a soft, differentiable version of the harvest rule: a softmax over days of log juice per ha plus log-sigmoid quality limits, at temperature 0.02, gives an expected harvest day, compared with the oracle's day by a Huber loss (δ = 7 days)             | `lambda_date` **0** (0.2 in `model.yaml`; 0 was slightly better in early tests) |
| Smoothness         | mean squared second difference of the juice, Brix and log-acidity curves                                                                                                                                                                                  | `lambda_smooth` 0.01                                                            |
| Correction penalty | mean of squared pre-scaling corrections (tanh outputs of both heads), which keeps the model near B3 unless the data supports a change                                                                                                                     | `lambda_correction` 1.0                                                         |

The total loss is negative because the NLL terms include the log-variance.

**What made the penalty and bounds necessary:** without them, the hybrid made B3 *worse* on a small 30-farm dataset (MODEL.md §3).

### 3.3 Optimization


| Setting            | Value                                                                              | Where                                    |
| ------------------ | ---------------------------------------------------------------------------------- | ---------------------------------------- |
| Optimizer          | AdamW, learning rate**0.0005** (overridden from 0.002), weight decay 1e-4          | `train.py`, `--set learning_rate=0.0005` |
| Schedule           | `CosineAnnealingLR` over `max_epochs` (40), stepped once per epoch                 | `train.py`                               |
| Batch size         | 64, shuffled with a seeded generator                                               | `configs/model.yaml`                     |
| Gradient clipping  | global norm 1.0 (`clip_grad_norm_`)                                                | `configs/model.yaml`                     |
| Examples per epoch | **one random forecast date per train plot-season** (5,347), drawn again each epoch | `IssueDataset(mode="random_issue")`      |
| Data loading       | single process (`DataLoader` default)                                              | `train.py`                               |

**Sampling one forecast date per season each epoch** keeps every season equally weighted, whatever its number of forecast dates, and over the epochs shows the model each season at many stages. The draw uses a generator seeded from `(seed, epoch, index)`, so a run is reproducible.

### 3.4 Checkpoint selection and early stopping

- **Score:** every `eval_every` (2) epochs, the model predicts curves for every val forecast date (climatology weather), `tune_margin` tries ratio safety margins from 0 to 3 in steps of 0.25, and the lowest **mean regret** is the epoch's score. `--full-val` uses all 11,806 val forecast dates; without it, a seeded 300-plot-season subsample is used.
- **Epoch 0 is B3:** before the first update, the hybrid is scored as it stands, which is exactly B3. A run can therefore never return a model worse than B3 on val.
- **Best state kept:** a deep copy of the weights is kept whenever val regret improves by more than 1e-4.
- **Early stopping:** training stops after `patience` (4) val checks without improvement, and the best weights are restored.
- **Why regret and not loss:** the training loss kept falling after the best epoch (MODEL.md §1). The goal is a better harvest decision, so the checkpoint is chosen on the decision metric.

For `hybrid_v1`: epoch 0 (B3) scored 8.64%, epoch 18 scored 7.51% and was kept, and training stopped at epoch 26.

### 3.5 After training

These steps don't change the weights. They tune how the shared harvest rule (§4) turns the curves into a date, on val only:

1. **Safety margin:** already tuned at each val check (§3.4). The best checkpoint's margin, +0.75 on the sugar-to-acid ratio limit for `hybrid_v1`, is saved with it and exported as `safety_margin`.
2. **Expected-value rule** (`agro backtest --uncertainty`, `uncertainty.py`): `HybridSampler` draws 50 curve sets per forecast date (10 analog weather years × 5 draws of θ from the Laplace covariance). A grid search picks the decision spread and ratio margin with the lowest regret (0.5 and +0.5), and separately the interval spread whose P10–P90 coverage is closest to 80% (2.0).
3. **Export** (`agro export --decision ...`): weights saved as a tensor-only state dict, which loads with `torch.load(..., weights_only=True)`; everything else, including the fitted B3, as JSON. The export records provenance (checkpoint, git commit, training data, processor limits). Loading it gives the same curves as the checkpoint, to within 1e-6.

---

## 4. The shared harvest rule: from curves to a date

Code: `src/pytorch_agro/decision/rule.py` (`decide`, `objective_values`, `constraint_violation`), with the oracle in `decision/oracle.py`, the safety margin in `evaluate.py` (`decision_processor`) and the expected-value version in `uncertainty.py` (`ev_decide`). Settings: `configs/processor.yaml`.

The models in §2 and §3 don't predict a date. They predict **maturation curves**: fruit weight, juice fraction, Brix, acidity and retention, for every day of the season. A single function, `decide`, turns any set of curves into a recommended harvest day. It is **shared**: B3, the stand-alone network, the hybrid and the oracle all use the same rule. Differences in regret therefore come only from the quality of the curves, never from different ways of picking a date. (The date baselines B0–B2 predict a day directly and skip the rule.)

The rule itself is not learned. It is a fixed calculation from the processor's settings.

```
 curves for every candidate day ──┐
 (weight, juice, Brix, acidity,   │
  retention)                      │
 fruits per hectare ──────────────┼──► 1. candidate ──► 2. juice ──► 3. quality ──► 4. choose ──► day + status
 forecast date τ ─────────────────┤       window         per ha        limits          the day
 processor settings ──────────────┘    [τ+7, 480]        J(d)          met?
 (limits, objective, lead time)
```

### The four steps

1. **Candidate window.** Only days from **τ + 7** (the booking lead: a harvest must be booked a week ahead) to **day 480 after bloom** (the end of the season) can be chosen.
2. **Juice per hectare on each day:**
   ```
   J(d) = fruits per ha × retention(d) × weight(d) / 1000 × juice fraction(d)        (kg of juice per ha)
   ```
   Fruits per hectare is trees per hectare × the crop-load estimate. When the crop load isn't known yet, the training median is used. With `objective: solids`, J is multiplied by Brix / 100 to give kg of soluble solids instead.
3. **Quality limits.** A day is **feasible** when the processor would accept the fruit:
   ```
   10 ≤ Brix / acidity ≤ 18       juice fraction ≥ 0.45       Brix ≥ 9
   ```
4. **Choose:**
   - among the feasible days in the window, the day with the **most juice per hectare**. Ties go to the earliest day. Status `feasible`.
   - if no day is feasible, the **least-bad day**: the one with the smallest total shortfall, each limit's shortfall divided by the limit itself. Status `no_feasible_date`, so the user knows the forecast doesn't expect the fruit to qualify.
   - if the window is empty, no day (−1) and status `no_window`. The forecast schedule stops early enough that this doesn't happen in practice.

### Why the best day is usually the first acceptable one

The limits usually decide the timing, not the juice curve. In most seasons, by the time the sugar-to-acid ratio (Brix / acidity) reaches 10, juice per hectare has stopped growing: fruit weight has levelled off while fruit keeps dropping. Every later day then gives less juice, so the best day is usually **the first day the ratio reaches 10** (MODEL.md §4).

That makes the ratio crossing the critical prediction:

```
 juice per ha  ▲      ╭──────╮
               │    ╱          ╲___
               │  ╱                 ╲____
               └──────────────┬──────────────► days
                              │
 Brix / acid   ▲              │      ╱
               │              │   ╱
          10 ──┼──────────────●╱  ← first feasible day: usually the best day
               │          ╱   │
               └──────────────┴──────────────► days
                  not feasible │ feasible
```

A forecast that picks a day just before the true crossing gives fruit the processor rejects, which is scored as a total loss. A forecast a few days late loses only a little juice. The rule's two refinements below exist because of that asymmetry.

### The oracle: the yardstick

The **oracle** applies the same rule to the simulator's **true, noise-free curves** and the true fruit count. For each forecast date τ, it gives the best day still possible, **t\*_τ**, and its juice per hectare, J\*. `agro prepare` computes these for every forecast date and stores them in `issues.parquet`.

Regret is measured against the oracle: the recommended day is looked up on the **true** curves, and

```
regret = (J* − true juice per ha on the recommended day) / J*
```

A recommended day that breaks a true quality limit earns nothing (`infeasible_value: 0`), so its regret is 100%. Forecast dates where even the oracle finds no feasible day are left out of the mean.

### How the models use the rule

| Way the rule is used | What changes | Where it's used |
|---|---|---|
| **Hard rule with a safety margin** | the model decides as if the lower ratio limit were 10 + margin (+0.75 for `hybrid_v1`), so it waits a little past its predicted crossing. The margin is tuned on val, from 0 to 3 in steps of 0.25 (§3.4). The oracle and the scoring keep the real limit of 10 | checkpoint selection during training; `agro predict`; the web app's fixed mode |
| **Expected-value rule** | the model draws 50 sets of curves (10 historical weather years × 5 draws of θ). For each day it averages J(d) over the samples, counting 0 for samples where the day breaks the limits (with a ratio margin of +0.5), and picks the day with the highest average. Each sample's own best day, under the real limits, gives the P10/P50/P90 range for the true best day. If more than half the samples have no feasible day, it returns the least-bad day with status `no_feasible_date` (§3.5) | the shipped decision for `hybrid_v1`: 7.1% val regret against 7.5% with the hard rule |
| **Soft rule (differentiable)** | a smooth version for training: a softmax over days of log juice plus soft quality limits, giving an expected harvest day that gradients can flow through (§3.2) | an optional loss term; weight 0 in `hybrid_v1` |

Without a margin, every method loses a third or more of the juice (B3: 38.5% val regret), because deciding at the predicted crossing misses the limit about half the time.

### Processor settings (`configs/processor.yaml`)

| Setting | Value | Meaning |
|---|---|---|
| `objective` | `juice` | maximize kg of juice per ha (`solids`: kg of soluble solids) |
| `ratio_min`, `ratio_max` | 10, 18 | accepted range of Brix / acidity |
| `juice_min` | 0.45 | minimum juice fraction |
| `brix_min` | 9 | minimum Brix |
| `booking_lead_days` | 7 | earliest pick: forecast date + 7 days |
| `season_end_days` | 480 | last candidate day, counted from bloom |
| `infeasible_value` | 0 | share of the best day's juice earned by a pick that breaks the true limits (0 = load rejected) |

Changing these settings changes both the oracle and every model's decision. The oracle is recomputed each time the data is loaded, so t\*_τ follows the new settings; run `agro prepare` again to refresh `issues.parquet`. With `lambda_date` 0 the network's training loss doesn't use the limits, but the checkpoint was chosen under them, and the margins and expected-value settings must be tuned again on val.

---

## 5. Other models that could be used (not tried yet)

**Already tried:**

- **B0:** days from bloom per variety.
- **B1:** a heat (GDD) threshold.
- **B2:** gradient boosting that predicts the date directly.
- **B3:** the curve model (§2), with fixed variety curves, a ridge prior and a Laplace posterior.
- **The stand-alone MaturationNet:** a network that predicts the curves from scratch.
- **The hybrid.**
- **A soft harvest-date loss**, in early tests.
- **The expected-value decision rule.**

Everything below is **untried**. Each row is a candidate with a reason to expect a gain, not a measured result. Any new model must be compared with `hybrid_v1` on val regret before the test split is touched (MODEL_UPDATE.md §7.4).

**Improving or replacing B3 (stage 1):**


| Model                                                                            | What it would do here                                                                                             | Why it might help                                                                                                                                               | Cost and risks                                                                                                | Libraries                                        |
| -------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| **Nonlinear prior for θ** (gradient boosting or random forest instead of ridge) | predict the six plot parameters from plot features with a nonlinear model                                         | greening causes most of the remaining error (about 25% regret at HLB ≥ 30%), and its effect is unlikely to be linear or independent of variety and crop load   | cheap to try: one model swap in step 4. The prior width must still come from held-out residuals               | scikit-learn, LightGBM                           |
| **Joint hierarchical model** (nonlinear mixed effects, or fully Bayesian)        | fit variety curves and plot parameters together, instead of the current separate steps                            | uncertainty in the variety curves would be carried into each forecast. The Laplace samples now cover only about 50% of best days at the best decision setting   | full Bayesian fitting is slow (minutes to hours); each forecast needs fast inference, for example variational | PyMC, NumPyro, Stan                              |
| **Gaussian process around B3**                                                   | use B3 as the mean curve and a Gaussian process over GDD for each plot's deviations                               | flexible plot-specific shapes with calibrated uncertainty, still anchored on B3                                                                                 | one small GP per forecast date is cheap, but kernel choice and hyperparameters need tuning                    | GPyTorch, scikit-learn`GaussianProcessRegressor` |
| **State-space model with a Kalman or particle filter**                           | treat the fruit's maturity as a hidden state that advances with daily weather and is corrected by each lab sample | it matches how forecasts are used: the estimate is updated every two weeks as samples arrive, and daily weather (stress, rain) can drive the rate, not only GDD | the state equations must be designed; particle filters are slow on many seasons                               | FilterPy, NumPyro, or custom NumPy               |

**Improving or replacing the network (stage 2):**


| Model                                                              | What it would do here                                                                                                   | Why it might help                                                                                                                                                    | Cost and risks                                                                                                                                          | Libraries                                                                         |
| ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| **Ensemble of the hybrid seeds**                                   | average the five trained`hybrid_v1` seeds, or use them as extra samples in the expected-value rule                      | ensembles usually lower error and give an estimate of the network's own uncertainty, which the expected-value rule now ignores (it samples only weather and B3's θ) | cheapest option: the five seeds exist in`runs/train/`. `--ensemble` supports only the stand-alone network, and its planned 5-model run never took place | PyTorch (existing code)                                                           |
| **Gradient-boosted trees for the corrections**                     | learn Δθ from tabular summaries: θ fitted on the whole season minus θ_B3 at the forecast date                       | simpler and faster than the network, easy to explain with feature importances or SHAP, strong on small tabular data                                                  | it can't learn daily residuals or train through the curves, and summaries lose detail in the daily weather                                              | LightGBM, XGBoost, SHAP                                                           |
| **Neural differential equation (universal differential equation)** | model maturation*rates* (d weight / d day and so on) as B3-like terms plus a small network driven by each day's weather | the weather would act every day, through growth rates, as it does in an orchard. Curve shape limits are easy to impose                                               | slower to train (an ODE solver in the loop) and harder to tune                                                                                          | torchdiffeq                                                                       |
| **Transformer over days and samples**                              | replace the TCN and DeepSets encoders with attention over days (with a causal mask) and over lab samples                | can relate any two days directly, and its attention weights show which periods mattered                                                                              | 5,347 training seasons is little data for a transformer, so overfitting is likely                                                                       | PyTorch`nn.TransformerEncoder`, pytorch-forecasting (Temporal Fusion Transformer) |
| **Recurrent network (LSTM or GRU)**                                | replace the TCN with a recurrent encoder over the season                                                                | natural for a season that unfolds day by day                                                                                                                         | usually no better than a TCN on series this long, and slower to train                                                                                   | PyTorch                                                                           |
| **Monte Carlo dropout or a Bayesian last layer**                   | sample the network's corrections at prediction time                                                                     | adds network uncertainty to the expected-value samples cheaply (the model already has dropout 0.1)                                                                   | its uncertainty is often poorly calibrated without tuning                                                                                               | PyTorch                                                                           |

**Changing how the date and its range are produced:**


| Model                                        | What it would do here                                                                                    | Why it might help                                                                                                                                          | Cost and risks                                                                                                 | Libraries                                                       |
| -------------------------------------------- | -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| **Conformal prediction**                     | adjust the P10–P90 range of best days on held-out data so it covers 80% by construction                 | coverage now drifts (78% on val, 88% on test); conformal methods guarantee coverage when seasons are exchangeable                                          | needs a calibration set separate from val tuning; the guarantee weakens if test seasons differ (more greening) | MAPIE, or a few lines of NumPy                                  |
| **Decision-focused training**                | train on a smooth version of regret (expected juice under the quality limits) instead of fitting samples | the training would target what is scored. The simpler soft-date loss (`lambda_date` 0.2) was tried and was slightly worse, but a regret-based loss was not | unstable gradients near the ratio limit; it may need the sample loss as well                                   | PyTorch (extend`soft_decision`)                                 |
| **Optimal stopping (a sequential decision)** | decide at each forecast date whether to book the harvest now or wait two weeks for more samples          | waiting has value when the forecast is uncertain; the current rule always picks a date                                                                     | a larger change in what is predicted, which needs a simulator of the booking process                           | custom dynamic programming, or reinforcement-learning libraries |

**For the move to real orchards** (MODEL.md §7): **pretrain on the simulator, then fine-tune** the network on real farm data, keeping B3 refitted on real samples. That is transfer learning, and it may help most when real seasons are few.

**Where to start:** the hybrid seed ensemble, a nonlinear prior for θ, and conformal intervals each change one step, reuse existing code or data, and target known weak points (network uncertainty, greening, and interval calibration).

---

## 6. Tools and libraries

All dependencies are declared in [pyproject.toml](pyproject.toml). Python 3.11 or later is required; the project uses 3.12.


| Library               | Version      | Used for in training                                                                                                                                                                                  |
| --------------------- | ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **PyTorch** (`torch`) | ≥ 2.2       | the network (`nn.Module`, `Conv1d`, `Embedding`, `LayerNorm`), autograd, `Dataset`/`DataLoader`, the AdamW optimizer, the cosine learning-rate schedule, gradient clipping, `torch.save`/`torch.load` |
| **NumPy**             | ≥ 1.26      | building each training example, padding, seeded random generators (`np.random.default_rng`, `SeedSequence`)                                                                                           |
| **pandas**            | ≥ 2.1       | the plot, sample, issue-date and history tables                                                                                                                                                       |
| **PyArrow**           | ≥ 15        | reading and writing the Parquet files                                                                                                                                                                 |
| **SciPy**             | ≥ 1.11      | `scipy.optimize.least_squares`: B3's variety curves (bounded trust-region fit) and each plot's θ (Levenberg–Marquardt MAP fit)                                                                      |
| **scikit-learn**      | ≥ 1.4       | `Ridge` for B3's prior on θ; `HistGradientBoostingRegressor` for the B2 baseline                                                                                                                     |
| **pydantic**          | ≥ 2.6       | validated configuration objects (`ModelConfig`, `DataConfig`, `ProcessorConfig` in `config.py`)                                                                                                       |
| **PyYAML**            | ≥ 6         | the`configs/*.yaml` files and `--set` overrides                                                                                                                                                       |
| pytest                | ≥ 8 (dev)   | the training and leakage tests (§10)                                                                                                                                                                  |
| matplotlib            | ≥ 3.8 (dev) | sanity plots from`agro synth --plots`                                                                                                                                                                 |
| hatchling             | build        | packaging; installs the`agro` command line                                                                                                                                                            |
| GitHub Actions        | CI           | runs the test suite on CPU-only PyTorch on every push and pull request (`.github/workflows/ci.yml`)                                                                                                   |

**Hardware.** Training runs on `cpu`, `mps` (Apple GPU) or `cuda` (`--device`). `hybrid_v1` was trained on Apple MPS: about 30 s per epoch, about 25 minutes in total including the val checks. The expected-value tuning, which draws many curve samples, ran on CPU.

The web app's libraries (Django, HTMX, Plotly, django-q2) only serve the trained model and play no part in training.

---

## 7. Files

### Inputs


| File                                          | Written by     | Used for                                                                          |
| --------------------------------------------- | -------------- | --------------------------------------------------------------------------------- |
| `data/synthetic/v0.2/reference/plots.parquet` | `agro synth`   | static features, availability dates, cohort and split of each plot-season         |
| `.../weather.parquet`                         | `agro synth`   | daily weather per farm, 1998–2026                                                |
| `.../samples.parquet`                         | `agro synth`   | noisy lab samples and fruit counts: the inputs and the training targets           |
| `.../curves.parquet`, `truth.parquet`         | `agro synth`   | hidden noise-free curves: only for the oracle labels and for scoring on val       |
| `.../issues.parquet`                          | `agro prepare` | one row per plot-season and forecast date, with the oracle's best day`t_star_day` |
| `.../normalizer.json`                         | `agro prepare` | means, SDs and category vocabularies, fitted on train only                        |
| `configs/model.yaml`                          | by hand        | network size, loss weights, optimizer settings                                    |
| `configs/data.yaml`                           | by hand        | splits, forecast-date schedule, weather scenarios, GDD settings                   |
| `configs/processor.yaml`                      | by hand        | quality limits and objective used by the harvest rule and the val score           |

`data/` and `runs/` are gitignored: regenerate the data with `agro synth` and `agro prepare` (§9).

### Code


| Path                                                | Role in training                                                                                                                    |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `src/pytorch_agro/cli.py`                           | the`agro` commands; `_train` reads the configs, applies `--set` overrides and starts the run                                        |
| `src/pytorch_agro/train.py`                         | `MaturationNetForecaster`: builds the model, the training loop, val checks, early stopping, save and load                           |
| `src/pytorch_agro/models/curve_baseline.py`         | B3: variety curve fits, per-plot θ, the ridge prior, the MAP estimate and its Laplace covariance                                   |
| `src/pytorch_agro/models/maturation_net.py`         | the shared network backbone and`compute_loss` (all loss terms)                                                                      |
| `src/pytorch_agro/models/hybrid.py`                 | `HybridNet` (the correction heads), `b3_curves_torch` (B3's formulas in PyTorch), `B3Augment` (adds B3's estimates to each example) |
| `src/pytorch_agro/data/dataset.py`                  | `SyntheticTables.item` (builds one example from what was known at the forecast date), `IssueDataset`, `fit_normalizer`              |
| `src/pytorch_agro/data/scenarios.py`                | weather known at the forecast date, then historical scenarios                                                                       |
| `src/pytorch_agro/data/features.py`                 | the 16 daily channels (GDD, water deficit, hot days, rain windows, flags)                                                           |
| `src/pytorch_agro/data/schema.py`                   | which columns are inputs and when each becomes available                                                                            |
| `src/pytorch_agro/data/collate.py`                  | pads variable-length samples into batches with validity masks                                                                       |
| `src/pytorch_agro/data/normalize.py`                | the`Normalizer` and its JSON format                                                                                                 |
| `src/pytorch_agro/data/splits.py`, `issue_dates.py` | farm cohorts and crop-year splits; the forecast-date schedule                                                                       |
| `src/pytorch_agro/evaluate.py`                      | `tune_margin` and the regret score used to select checkpoints                                                                       |
| `src/pytorch_agro/uncertainty.py`                   | curve samplers and the expected-value tuning done after training                                                                    |
| `src/pytorch_agro/export.py`                        | the pickle-free export and its loader                                                                                               |
| `src/pytorch_agro/config.py`                        | pydantic models for every config file, with defaults                                                                                |

### Outputs


| File                            | Content                                                                                                                                  |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `runs/train/<name>/model.pt`    | the best checkpoint: weights, config, normalizer, the fitted B3, val regret and margin, history.**A pickle:** only load ones you created |
| `runs/train/<name>/history.csv` | one row per epoch (columns in §9)                                                                                                       |
| `runs/train/<name>/train.log`   | the same lines as printed during training                                                                                                |
| `models/<name>/`                | the export:`weights.pt`, `model_config.json`, `normalizer.json`, `b3.json`, `decision.json` (MODEL.md, Appendix C)                       |

---

## 8. Data techniques

### Synthetic data with independent random streams

The data comes from an agronomic simulator (`src/pytorch_agro/synth/`, settings in `configs/synth.yaml`). Each part of the simulator draws from its own named random stream (`synth/rng.py`: the seed plus a CRC32 of the stream's name, through NumPy's `SeedSequence`). Changing one rule, such as a variety's maturity, doesn't shift the random draws of another part, such as the sampling schedule. That keeps the simulator variants comparable.

### Splits by farm and by crop year

Plot-seasons are split two ways at once (`data/splits.py`, `configs/data.yaml`):


|                                          | Crop years 2010–2018 | 2019    | 2020 | 2021    | 2022–2024 |
| ---------------------------------------- | --------------------- | ------- | ---- | ------- | ---------- |
| **Cohort A** (70% of farms)              | train                 | embargo | val  | embargo | test       |
| **Cohort B** (15%)                       | —                    | embargo | val  | embargo | test       |
| **Cohort C** (15%)                       | —                    | embargo | —   | embargo | test       |
| **Triângulo Mineiro** (held-out region) | —                    | —      | —   | —      | test_ood   |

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

Every example records the latest weather and sample dates it read (`audit_weather_until`, `audit_samples_until`), and the tests check them (§10).

### Weather scenarios as augmentation

For the days after the forecast date, the model never sees the real weather. `data/scenarios.py` fills them from the same farm's weather on the same calendar days **k years earlier**, k from 2 to 11. With k ≥ 2 every source date lies before bloom.

- **`climatology`:** the mean over all k, smoothed with a 15-day moving average. Used for val checks and predictions.
- **one analog year k:** used for the expected-value samples and for training.
- **`random`, during training:** each example uses climatology half the time and a random analog year otherwise. This exposes the network to realistic weather spread instead of a single smooth average.

### Labels

- **The lab samples of the whole season,** including those after the forecast date, are the training targets. They are passed separately from the inputs and never enter the network's input tensors.
- **The oracle's best day** `t_star_day` is computed by `agro prepare` from the hidden curves. It exists for an optional loss term, which `hybrid_v1` doesn't use (`lambda_date=0`, §3.2).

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

## 9. Running it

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


| Option                                     | Effect                                                                       |
| ------------------------------------------ | ---------------------------------------------------------------------------- |
| `--kind hybrid`                            | the network corrects B3 (default`net`: the stand-alone MaturationNet)        |
| `--full-val`                               | select on all val forecast dates instead of 300 plot-seasons                 |
| `--device cpu|mps|cuda`                    | where to train                                                               |
| `--seed N`                                 | the seed for initialization, shuffling, sampling and the val subsample       |
| `--max-epochs N`                           | override`max_epochs`                                                         |
| `--set KEY=VALUE`                          | override any`configs/model.yaml` setting (values parsed as YAML); repeatable |
| `--config`, `--data-config`, `--processor` | other config files                                                           |

**Export, tune the expected-value rule, export again** (the tuning takes about 26 minutes on CPU):

```bash
.venv/bin/agro export --checkpoint runs/train/hybrid_v1/model.pt --out models/hybrid_v1
.venv/bin/agro backtest --data data/synthetic/v0.2/reference --method hybrid_net:models/hybrid_v1 --split val --uncertainty
.venv/bin/agro export --checkpoint runs/train/hybrid_v1/model.pt --out models/hybrid_v1 --decision <expected-value settings JSON>
```

MODEL_UPDATE.md §7.3 shows how to build the settings JSON from the backtest's `summary.json`.

**Reading `history.csv`:**


| Column                                        | Meaning                                                                            |
| --------------------------------------------- | ---------------------------------------------------------------------------------- |
| `epoch`                                       | 0 is the untrained model (B3, hybrid only)                                         |
| `total`, `quality`, `count`, `date`, `smooth` | mean training loss terms over the epoch.`date` is logged even when its weight is 0 |
| `date_mae`                                    | mean error, in days, of the soft harvest day against the oracle, on train          |
| `val_regret`, `val_margin`                    | the val score and its tuned margin, on check epochs only                           |
| `seconds`                                     | training time of the epoch, without the val check                                  |

**Seeds.** To check that a result isn't luck, train with `--seed 1` to `--seed 4` (MODEL.md, Appendix E). The five `hybrid_v1` seeds give 7.62% ± 0.09 val regret.

---

## 10. Tests that guard training

`.venv/bin/pytest -q` runs them all (about 4 minutes); CI runs them on every push.


| Test file                      | What it checks                                                                                                                                                                                                                                                                                                                     |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tests/test_dataset.py`        | inputs don't change when the weather after the forecast date changes; every record read is dated before the forecast date; only samples available by then are inputs; static features stay masked until available; splits don't overlap; the normalizer is fitted on train only; the forecast schedule ignores the hidden maturity |
| `tests/test_maturation_net.py` | curve shapes; the TCN is causal (curves up to day d ignore later inputs); the loss is finite and a batch can be fitted; the soft harvest rule matches the hard rule at low temperature; fit, predict, save and load                                                                                                                |
| `tests/test_hybrid.py`         | B3's PyTorch formulas match the NumPy ones; the untrained hybrid reproduces B3; corrections stay within their bounds; training never returns a model worse than B3 on val; save and load; predictions ignore future weather                                                                                                        |
| `tests/test_export.py`         | B3 and the hybrid survive the JSON export and reload unchanged                                                                                                                                                                                                                                                                     |
| `tests/test_uncertainty.py`    | the samplers and the expected-value tuning                                                                                                                                                                                                                                                                                         |

---

## 11. Reproducibility and caveats

- **Seeded everywhere:** `torch.manual_seed`, the `DataLoader` shuffle generator, per-example NumPy generators seeded by `(seed, epoch, index)`, and the val subsample. The simulator uses named streams from `configs/synth.yaml`'s seed (42).
- **GPU results differ slightly from CPU** because of floating-point order; MPS runs are not bit-for-bit repeatable across machines.
- **Training checkpoints are pickles** (`torch.load(..., weights_only=False)`); share the exported folder instead.
- **Training and selection need the simulator's hidden truth** (`curves.parquet`, `truth.parquet`) for the oracle labels and val regret. Real field data has no such files; MODEL_UPDATE.md §10 lists what must change before training on it.
- **B3's curve forms are close to the simulator's formulas,** which helps both B3 and the hybrid. Results on real orchards will differ (MODEL.md §6).
