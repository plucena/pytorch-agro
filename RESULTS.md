# Final test results

These are the **final, held-out results** of the harvest-date models (milestone 9). Every method was fitted on the train split, every setting was chosen on the val split, and the test splits were then **scored once**, on 2026-12-05.

All data is **synthetic**: it comes from the simulator described in `plans/ARCH.md` and [DATASET.md](DATASET.md). The numbers compare methods under known assumptions; they don't measure the benefit on real orchards, which needs a farm pilot. The models are described in [MODEL.md](MODEL.md).

## Headline

**Metric: regret**, the share of the best possible juice per hectare that is lost by harvesting on the recommended day. Lower is better. A harvest that breaks a processor quality limit counts as a total loss.

| Method | Test regret | Out-of-region test regret |
|---|---|---|
| B0: calendar days per variety | 36.2% | 21.4% |
| B1: heat-unit (GDD) threshold | 18.8% | 5.3% |
| B2: gradient boosting | 18.1% | 7.9% |
| B3: per-variety curves adjusted per plot | 13.1% | 1.4% |
| B3 with the expected-value rule | 10.5% | 0.7% |
| Hybrid `hybrid_v1` (network correcting B3), fixed safety margin | 10.7% | 0.6% |
| **Hybrid `hybrid_v1` with the expected-value rule** | **9.7%** | **0.5%** |

- **Best method:** the hybrid with the expected-value rule. It loses **9.7%** of the attainable juice on test, against 13.1% for the B3 curve baseline with a fixed margin and 36.2% for a fixed calendar.
- **The decision rule matters as much as the model.** With a fixed safety margin, the hybrid is 2.4 points better than B3. Adding the expected-value rule gains another point for the hybrid and 2.6 points for B3.
- **The ranking from validation holds on test:** hybrid < B3 < B1, B2 < B0, with each step's expected-value version ahead of its fixed-margin version.

---

## 1. Protocol

**Settings were frozen before any test scoring.** Every method's setting was chosen on val and written to `configs/final.yaml`:

| Method | Setting |
|---|---|
| B0 calendar | +72 days |
| B1 GDD threshold | +48 days |
| B2 gradient boosting | +33 days |
| B3 | ratio limit +1.0 |
| Hybrid (seeds 0–4) | ratio limit +0.75 |
| Hybrid, expected value | decision spread 0.5, ratio limit +0.5; date range at spread 2.0 |
| B3, expected value | decision spread 0.5, ratio limit +0.5; date range at spread 2.0 (its range spread was calibrated on val at the start of the run) |

**Scored once:** `agro final` fitted each method on train and scored the test splits a single time. It recorded the time and the settings in `runs/final/v0.2/SCORED_ONCE.json` (2026-12-05 19:51 UTC), and refuses to score again without `--force`.

**Test data:**

| Split | Crop years | Plot-seasons | Forecast dates | Farm cohorts |
|---|---|---|---|---|
| test | 2022–2024 | 2,233 | 35,837 | A (training farms), B (farms seen only in val), C (farms never seen before) |
| test-ood | 2022–2024 | 254 | 4,051 | Triângulo Mineiro, a region held out of every earlier split |

**Simulator variants:** the B0–B3 baselines and the hybrid (seed 0) were also scored, unchanged, on four simulator variants (§7).

**Expected-value methods:** they were scored on the reference simulator only. Sampling 50 curve sets for each of 40,000 forecast dates takes about an hour per method.

### Caveat on the two expected-value results

`hybrid_ev` and `b3_curves_ev` were scored **before** a reproducibility fix to the curve samplers (web app milestone W5, commit `be11822`).
- **The old behaviour:** the samplers seeded their random draws from the batch of forecast dates being scored, so a given forecast date could get slightly different draws depending on which other dates shared its batch.
- **After the fix:** each forecast date is seeded from its own identity.
- **What it means for these results:** they remain valid estimates, since the draws are random either way and no setting changed. But they can't be reproduced forecast date by forecast date with the current code. A re-run would give statistically equivalent but not identical numbers.
- **Not affected:** the fixed-margin results (every other row), which involve no random draws. They are reproduced exactly by the current code, for example by a batch run in the web app: 35,837 forecast dates, regret 0.10744434865143652, identical to this report.

---

## 2. Main results (reference simulator)

| Method | Split | Regret | Regret P90 | Avoidable violations | "No feasible date" recall | Date error (days) | Within 14 days | P10–P90 coverage (width) |
|---|---|---|---|---|---|---|---|---|
| B0 calendar | test | 36.2% | 100% | 18.8% | — | 63.6 | 13% | — |
| B1 GDD threshold | test | 18.8% | 100% | 12.2% | — | 33.1 | 32% | — |
| B2 gradient boosting | test | 18.1% | 33.6% | 7.7% | — | 33.9 | 6% | — |
| B3 curves | test | 13.1% | 37.3% | 3.7% | 0.94 | 28.9 | 47% | — |
| B3, expected value | test | 10.5% | 27.0% | 4.6% | 0.84 | 19.9 | 55% | 84% (22 days) |
| Hybrid | test | 10.7% | 31.9% | 3.2% | 0.98 | 22.3 | 51% | — |
| **Hybrid, expected value** | test | **9.7%** | 27.8% | **2.9%** | 0.92 | 20.5 | 53% | 88% (23 days) |
| B3 curves | test-ood | 1.4% | 4.6% | 0.0% | 1.00 | 14.3 | 65% | — |
| **Hybrid, expected value** | test-ood | **0.5%** | 1.7% | 0.0% | 1.00 | 7.7 | 82% | 88% (14 days) |

**How to read the columns:**
- **Avoidable violations:** recommended days that break a quality limit, on forecast dates where a feasible day existed.
- **"No feasible date" recall:** the share of forecast dates where no day can meet the limits that the method correctly flagged. B0–B2 predict a date directly and can't flag.
- **Date error:** the distance to the best day, which matters less than regret when juice per hectare is flat around the best day.

**Findings:**
- **Fewer rejected loads:** the hybrid with the expected-value rule has the lowest regret and the fewest avoidable violations (2.9%).
- **Flags:** the fixed-margin hybrid flags hopeless forecast dates best (recall 0.98, precision 0.76). The expected-value rule flags fewer (0.92) but more precisely (0.92).
- **Date ranges are somewhat too wide on test:** the hybrid's P10–P90 range covers the true best day 88% of the time, against a nominal 80% (78% on val). That's on the safe side, at 23 days wide.

---

## 3. Validation versus test

| Method | Val regret | Test regret | Change |
|---|---|---|---|
| B0 calendar | 31.6% | 36.2% | +4.6 |
| B1 GDD threshold | 15.0% | 18.8% | +3.8 |
| B2 gradient boosting | 14.5% | 18.1% | +3.6 |
| B3 curves | 8.6% | 13.1% | +4.5 |
| B3, expected value | 8.2% | 10.5% | +2.3 |
| Hybrid (seed 0) | 7.5% | 10.7% | +3.2 |
| Hybrid, expected value | 7.1% | 9.7% | +2.6 |

**Every method is worse on test, mainly because the test seasons carry more greening:**

| | val | test |
|---|---|---|
| Mean share of trees with Huanglongbing (HLB, citrus greening) | 25% | 33% |
| Forecast dates on plots with HLB ≥ 30% | 29% | 42% |
| Forecast dates where some day can meet the quality limits | 86% | 78% |

In the simulator, HLB spreads over the years, and greening lowers sugar, raises acidity and speeds fruit drop. The hardest cases are therefore more frequent in 2022–2024 than in the 2020 validation season. Part of the drop is also the usual optimism of val figures, since val chose the margins, spreads and stopping epochs.

**The ordering of methods and the gap between them hold:** the hybrid stays 2.4 points ahead of B3 with fixed margins (1.1 points on val), and the expected-value hybrid is best on both.

---

## 4. Farm cohorts: training farms, val-only farms, untouched farms

Test regret by cohort (reference simulator):

| Method | A: training farms (24,792 dates) | B: seen only in val (5,639) | C: never seen (5,406) |
|---|---|---|---|
| B3 curves | 13.7% | 12.8% | 10.9% |
| B3, expected value | 10.9% | 10.0% | 9.1% |
| Hybrid | 11.1% | 10.6% | 9.1% |
| **Hybrid, expected value** | **10.0%** | **9.6%** | **8.4%** |

**No sign of memorizing farms.** Farms the models never saw (cohort C) do as well as, or better than, the training farms. The ordering of cohorts follows their greening levels, not familiarity: the same pattern appears for B3, which has no learned farm-specific component.

---

## 5. Out-of-region test (Triângulo Mineiro)

Every method does far better here: the hybrid with expected value reaches 0.5%, against 1.4% for B3 and 21.4% for the calendar.

**This is mostly because the region has very little greening** (mean HLB 3%, and no plot at 30% or more), not because the region is easy to generalize to. It does show that the models carry over to a region with somewhat different weather and soils without breaking: with low greening, the gaps between methods shrink but their order stays the same. It's a weaker test of geographic generalization than it looks, and a region with high greening would be a sterner one.

---

## 6. Where value is lost

Test regret by greening level and by lead time (days from the forecast date to the best day):

| Slice | B3 curves | Hybrid | Hybrid, expected value | Share of test forecast dates |
|---|---|---|---|---|
| HLB < 5% | 1.0% | 0.4% | 0.4% | 9% |
| HLB 5–15% | 3.8% | 2.1% | 2.1% | 29% |
| HLB 15–30% | 12.5% | 8.6% | 8.0% | 20% |
| HLB ≥ 30% | 32.5% | 29.8% | 26.5% | 42% |
| best day is the earliest allowed ("harvest now") | 3.9% | 2.6% | 1.6% | |
| best day ≤ 30 days away | 12.7% | 10.2% | 8.5% | |
| 31–60 days | 13.4% | 10.7% | 9.5% | |
| 61–120 days | 17.0% | 13.9% | 13.0% | |
| more than 120 days | 28.4% | 25.0% | 24.3% | |

- **Greening dominates.** Below 15% HLB, the hybrid loses about 2% or less. At 30% or more it loses about 27–30%, because heavily infected fruit often never reaches the sugar-to-acid ratio the processor requires, and fruit drop is fast. Such plots make up 42% of the test forecast dates, so they account for most of the total regret.
- **Long-range forecasts are hard.** Forecasts made more than 120 days before the best day lose about 24–28%, whatever the method.
- **The improvements are broad.** The hybrid improves on B3 in every slice, and the expected-value rule improves most on high-greening plots and short lead times.

---

## 7. Robustness: simulator variants (test split)

Each method was fitted on the reference simulator and scored **unchanged** on test data from variants with different rules:

| Method | reference | alt_drop | alt_maturation | harvest_censored | late_weight_loss |
|---|---|---|---|---|---|
| B0 calendar | 36.2% | 51.0% | 55.8% | 36.2% | 38.6% |
| B1 GDD threshold | 18.8% | 28.3% | 26.1% | 18.8% | 20.5% |
| B2 gradient boosting | 18.1% | 30.6% | 31.9% | 18.4% | 20.0% |
| B3 curves | 13.1% | 23.2% | 19.8% | 13.1% | 14.5% |
| **Hybrid** | **10.7%** | **19.5%** | **17.0%** | **10.7%** | **11.8%** |

**What each variant changes:**

| Variant | Change |
|---|---|
| `alt_drop` | fruit drop after maturity twice as fast, and greening increases it more |
| `alt_maturation` | heat counted from 10.5 °C instead of 12 °C; acidity falls faster; Brix levels off later |
| `harvest_censored` | lab samples stop at the grower's usual harvest date |
| `late_weight_loss` | fruit loses up to 10% of its weight after maturity |

**Findings:**
- **The hybrid is best on every variant,** and it degrades least on the two hardest: +8.8 points on `alt_drop` (B3: +10.1) and +6.2 on `alt_maturation` (B3: +6.7).
- **The method ranking is stable at the top:** hybrid < B3 < the others. B1 and B2 swap places on some variants, which they didn't on val.
- **Censoring samples at the grower's harvest changes almost nothing,** because most forecasts are made before that date.
- **The expected-value methods weren't run on the variants on test.** On val they were best on every variant (milestone 8b): the hybrid with expected value scored 7.1% (reference), 12.6% (`alt_drop`) and 11.1% (`alt_maturation`).

---

## 8. Seed spread (hybrid, test)

Five training seeds of the hybrid, scored with the same fixed margin:

| Seed | 0 (`hybrid_v1`) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Test regret | 10.74% | 10.93% | 10.98% | 10.77% | 11.06% |
| Test-ood regret | 0.56% | 0.55% | 0.57% | 0.60% | 0.56% |

The mean is **10.9% ± 0.14**, and every seed beats B3 (13.1%) by about 2 points. Seed 0, the committed model `models/hybrid_v1`, is the best of the five, as it was on val, so the result isn't a lucky draw. The spread is small, because training starts from B3.

---

## 9. What these results do and don't show

**They show:**
- On data generated by the simulator, correcting a parametric maturation model with a neural network (the hybrid) reliably beats both the parametric model alone and generic machine learning.
- Deciding by expected value over curve samples helps further.
- The gains hold on unseen farms, an unseen region and changed simulator rules.

**They don't show:**
- **Benefit on real orchards.** B3's parametric forms are close to the simulator's own formulas, which flatters B3 and the hybrid alike, and real maturation, weather and measurement noise will differ.
- **Generalization to a high-greening region.** The out-of-region test had little greening.
- **Exact reproducibility of the two expected-value results** (§1 caveat).

**The biggest remaining loss is in high-greening plots and long-range forecasts.** On real farms, those are also where better data (fruit counts, and HLB surveys within the season) would help most.

**Next step (`plans/ARCH.md` §9):** loaders for real data with the same schema and availability dates, and a prospective pilot. Comparable plots would follow either the model's recommendation or the farm's usual practice, and the comparison would measure delivered juice per hectare and rejected loads.

---

## 10. Files and reproduction

| Path | Content |
|---|---|
| `configs/final.yaml` | the frozen settings |
| `runs/final/v0.2/SCORED_ONCE.json` | when the test splits were scored, and with which settings |
| `runs/final/v0.2/final_results.csv` | every metric per method, variant, split and cohort |
| `runs/final/v0.2/<variant>/<split>/<method>/per_issue.parquet` | one row per forecast date: recommendation, oracle, regret, breakdown fields |

`runs/` is local and gitignored. The committed model is `models/hybrid_v1/` (see MODEL.md).

```bash
.venv/bin/agro synth --variant all
for v in reference alt_drop alt_maturation harvest_censored late_weight_loss; do
  .venv/bin/agro prepare --data data/synthetic/v0.2/$v
done
.venv/bin/agro final --config configs/final.yaml --out runs/final/v0.2 --force   # about 2 hours
```

A fixed-margin result can also be reproduced from the web app: **Batch runs → test → fixed safety margin**, or `POST /api/runs`. The run page compares its result with this report.
