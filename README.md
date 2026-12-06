# orange harvest predictor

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


| File              | Content                                                             |
| ----------------- | ------------------------------------------------------------------- |
| `plots.parquet`   | features, availability dates, cohort and split for each plot-season |
| `weather.parquet` | daily weather, one continuous series per farm                       |
| `samples.parquet` | noisy maturation samples and fruit counts                           |
| `truth.parquet`   | hidden values (evaluation only)                                     |
| `curves.parquet`  | noise-free daily curves (evaluation only)                           |
| `splits.json`     | cohorts and crop-year splits                                        |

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

## Training the model

```bash
.venv/bin/agro train --data data/synthetic/v0.2/reference --out runs/train/hybrid_v1 --kind hybrid --full-val \
    --device mps --set learning_rate=0.0005 --set lambda_date=0.0
```

[TRAINING.md](TRAINING.md) explains the techniques, files, tools and libraries used to train `hybrid_v1`. [MODEL.md](MODEL.md) describes the model and how it compares with the baselines.

## Web app (local)

A Django app for browsing the synthetic test data and running forecasts with `models/hybrid_v1`. [WEBAPP.md](WEBAPP.md) describes every page and API endpoint and how to run it. So far it has the overview page, plot-season browsing (list with filters and a farm map; detail with sample and weather charts), and forecasts: pick a forecast date on a plot-season and see `hybrid_v1`'s predicted curves and recommended harvest date, next to the simulator's truth (true best day and regret), with editable processor limits and an expected-value mode that adds an 80% range for the best harvest day. The farm simulation (`/farms/`) picks a farm and a "today" date and forecasts every season of the farm that has bloomed by then, using only the data known that day: a harvest calendar, each plot's recommended date and 80% range, lab results and heat so far, and recent weather (also as JSON at `GET /api/farms/<farm_id>/forecast?date=YYYY-MM-DD`). Batch runs (`/runs/`) score a whole test split in the background, with CSV export, and a JSON API serves forecasts and runs (`POST /api/forecast`, `POST /api/runs`, `GET /api/runs/<id>`). The first forecast after the server starts takes about 20 s while the model and data load.

```bash
.venv/bin/pip install -e ".[dev,web]"
cd webapp
../.venv/bin/python manage.py migrate
../.venv/bin/python manage.py import_synthetic   # test splits of data/synthetic/v0.2/reference (~15 s)
../.venv/bin/python manage.py runserver      # http://127.0.0.1:8000
../.venv/bin/python manage.py qcluster       # background worker for batch runs (another terminal)
../.venv/bin/python manage.py test
```

The app has no login and is meant for local use only. Override paths with environment variables:


| Variable                | Default                         |
| ----------------------- | ------------------------------- |
| `AGRO_DATA_DIR`         | `data/synthetic/v0.2/reference` |
| `AGRO_MODEL_DIR`        | `models/hybrid_v1`              |
| `AGRO_PROCESSOR_CONFIG` | `configs/processor.yaml`        |
| `AGRO_DB_PATH`          | `webapp/db.sqlite3`             |

## Updating the model

[MODEL_UPDATE.md](MODEL_UPDATE.md) covers adding new data (synthetic or real), rebuilding the Parquet files, and retraining, checking and shipping a new model version.

## Configuration


| File                     | Settings                                                  |
| ------------------------ | --------------------------------------------------------- |
| `configs/synth.yaml`     | generator parameters and simulator variants               |
| `configs/processor.yaml` | objective (juice or solids), quality limits, booking lead |
| `configs/data.yaml`      | farm cohorts, crop-year splits, embargo years             |

## Tests

```bash
.venv/bin/pytest -q                 # everything (about 4 minutes)
.venv/bin/pytest -q -m "not slow"   # skips tests that generate extra datasets
```
