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

## Configuration

| File | Settings |
|---|---|
| `configs/synth.yaml` | generator parameters and simulator variants |
| `configs/processor.yaml` | objective (juice or solids), quality limits, booking lead |
| `configs/data.yaml` | farm cohorts, crop-year splits, embargo years |

## Tests

```bash
.venv/bin/pytest -q
```
