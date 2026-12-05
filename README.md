# pytorch-agro

Recommends the harvest date for an orange plot in Brazil, choosing the day that gives the most fruit weight and juice. The model forecasts maturation curves (fruit weight, juice %, Brix, acidity and fruit retention), and a shared harvest rule then picks the date within the processor's quality limits.

Phase 1 runs entirely on a synthetic dataset generated from agronomic rules.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Generate the synthetic dataset

```bash
.venv/bin/agro synth                      # reference simulator → data/synthetic/v0.1/reference/
.venv/bin/agro synth --variant all        # every stress-test variant
.venv/bin/agro synth --n-farms 30 --plots # quick run with sanity plots
```

Each run writes these files, plus a `DATA_CARD.md` that summarizes the dataset:

| File | Content |
|---|---|
| `plots.parquet` | features, availability dates, cohort and split for each plot-season |
| `weather.parquet` | daily weather, one continuous series per farm |
| `samples.parquet` | noisy maturation samples and fruit counts |
| `truth.parquet` | hidden values (evaluation only) |
| `curves.parquet` | noise-free daily curves (evaluation only) |
| `splits.json` | cohorts and crop-year splits |

## Prepare the issue-date dataset

```bash
.venv/bin/agro prepare --data data/synthetic/v0.2/reference
```

This step writes two files:
- **`issues.parquet`:** one row per plot-season and issue date, holding the oracle's best date for that issue date (`t_star_day`) and the lead time.
- **`normalizer.json`:** scalers and vocabularies, fitted on the train split only.

In Python, `pytorch_agro.data.dataset.IssueDataset` serves items that contain only what was known on each issue date.

## Backtest a method

```bash
.venv/bin/agro backtest --data data/synthetic/v0.2/reference --method oracle_curves --split val
```

This scores the method on every issue date of the split and writes `REPORT.md`, `summary.json` and `per_issue.parquet` under `runs/backtest/`.
- **Metrics:** regret against the oracle, quality-limit violations, "no feasible date" flags, date error and curve error.
- **Breakdowns:** lead time, variety, region, greening (HLB) level and farm cohort.
- **Test splits:** these are refused unless you pass `--final`.
- **Baselines:**
  - `b0_calendar`: days from bloom, per variety,
  - `b1_gdd`: a heat-unit (GDD) threshold,
  - `b2_gbm`: gradient boosting that predicts the date directly,
  - `b3_curves`: per-variety curves adjusted with each plot's samples.
- **`--tune-margin`:** picks each method's safety margin on val.
- **Reference methods:** `oracle_curves` and `oracle_shift_<days>` read the hidden truth. They exist only to check the scoring.

## Configuration

| File | Settings |
|---|---|
| `configs/synth.yaml` | generator parameters and simulator variants |
| `configs/processor.yaml` | objective (juice or solids), quality limits, booking lead |
| `configs/data.yaml` | farm cohorts, crop-year splits, embargo years |

## Tests

```bash
.venv/bin/pytest -q                 # everything (about 4 minutes)
.venv/bin/pytest -q -m "not slow"   # skips tests that generate extra datasets
```
