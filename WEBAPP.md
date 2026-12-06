# Web app

A local Django app for exploring the synthetic test data and the trained harvest model `hybrid_v1`. You can browse farms and plot-seasons, ask the model for a harvest date on any day of a season, step a whole farm through time, and score entire test splits in the background. The model and its results are described in [MODEL.md](MODEL.md) and [RESULTS.md](RESULTS.md), and the data in [DATASET.md](DATASET.md).

**Scope:**
- **Data:** the held-out test splits of `data/synthetic/v0.2/reference`: `test` (2,233 plot-seasons, crop years 2022–2024) and `test_ood` (254 plot-seasons from a region the model never trained on). Train and val data aren't loaded, so you can't see the model scored on data it was tuned on.
- **Model:** `models/hybrid_v1` only.
- **Truth:** because the data is synthetic, the app can show what really happened (the true curves, the true best harvest day and the juice lost against it). Every such display is labelled "synthetic only".
- **Access:** no login and no admin. It is meant to run on your own machine only.

---

## Run it

**Prerequisites:** Python 3.12, the repository checked out, and the synthetic dataset generated and prepared. The dataset is about 250 MB and isn't in the repository.

```bash
# from the repository root
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev,web]"

# the data, if data/synthetic/v0.2/reference doesn't exist yet
.venv/bin/agro synth --variant reference
.venv/bin/agro prepare --data data/synthetic/v0.2/reference

# the app
cd webapp
../.venv/bin/python manage.py migrate
../.venv/bin/python manage.py import_synthetic     # loads the test splits into SQLite (~15 s)
../.venv/bin/python manage.py runserver           # http://127.0.0.1:8000
```

**For batch runs,** start the background worker in a second terminal:

```bash
cd webapp
../.venv/bin/python manage.py qcluster
```

**First forecast:** it takes about 20 seconds after the server starts, while the model and the data load. After that a forecast takes well under a second, and an expected-value forecast about a quarter of a second.

**Re-importing:** run `import_synthetic --replace` after regenerating the data, or `import_synthetic --data <folder>` to load another dataset folder.

**Tests:**

```bash
cd webapp
../.venv/bin/python manage.py test     # 61 tests, about 40 s
```

### Settings

Paths come from environment variables; the defaults suit a normal checkout.

| Variable | Default | What it sets |
|---|---|---|
| `AGRO_DATA_DIR` | `data/synthetic/v0.2/reference` | the dataset folder |
| `AGRO_MODEL_DIR` | `models/hybrid_v1` | the exported model |
| `AGRO_PROCESSOR_CONFIG` | `configs/processor.yaml` | default quality limits and objective |
| `AGRO_DATA_CONFIG` | `configs/data.yaml` | splits, forecast schedule, weather features |
| `AGRO_FINAL_MARKER` | `runs/final/v0.2/SCORED_ONCE.json` | the final report, which batch runs compare against |
| `AGRO_DB_PATH` | `webapp/db.sqlite3` | the SQLite database |
| `AGRO_Q_SYNC` | unset | `1` runs batch runs inline, without a worker (tests, debugging) |

---

## What it offers

### Overview (`/`)

The starting page. It shows:
- **the model:** its val score, the safety margin, the expected-value settings, the architecture, what it was trained on, its source checkpoint and git commit, and its files,
- **the data:** the dataset folder, test and out-of-region plot-seasons with their crop years, the number of farms, and how many plot-seasons are imported,
- **the default processor limits:** sugar-to-acid ratio 10–18, juice at least 45%, Brix at least 9 °Bx, and 7 days' booking lead.

### Plot-seasons (`/plots/`)

A plot-season is one plot in one crop year: the unit everything is forecast for.

- **Filters:** split, farm cohort, region, variety, crop year and Huanglongbing (HLB, citrus greening) level, plus a search by id. Each filter lists only the values that exist.
- **Sorting:** by id, crop year, variety, region, bloom date or greening level.
- **Farm map:** every farm in the filtered set, colored by region and sized by the number of plot-seasons.
- **Paging:** the table shows 50 rows per page.

### One plot-season (`/plots/<ps_id>/`)

**The season's facts:**
- the season (bloom date and when it was confirmed),
- the plot (variety, rootstock, tree age, density, irrigation, nitrogen, leaf N, greening and CVC incidence, crop load) and the farm with its soil.

**Charts:**
- **Lab results over the season:** fruit weight, juice, Brix, acidity, ratio and fruit counts.
- **Weather:** season totals (heat units, rain, mean temperature, days above 35 °C) and daily charts.

**The forecast panel:**
- **Forecast date:** pick it with the slider (any day in the season) or a scheduled date button. The model sees only what was known that day: lab reports that had arrived, weather through the day before, and historical weather after that.
- **Predicted maturation curves:** weight, juice, Brix, acidity, ratio and fruit retention, with uncertainty bands. The quality limits are drawn on the curves.
- **Expected juice per hectare** for each candidate day, with the recommended harvest date and its status. "No feasible day" means no day is expected to meet the limits.
- **Lab results:** those known on the forecast date are shown apart from later ones.
- **Decision rule:**
  - **Fixed safety margin** is the default. It decides as if the minimum ratio were 0.75 higher, so a slightly late prediction doesn't break the limit.
  - **Expected value + date range** decides over 50 sampled futures. It adds the 80% range for the true best day and the probability that no day meets the limits.
- **Truth toggle** (on by default): overlays the true curves and the true best day, and shows the regret, the share of the best possible juice lost.
- **Processor limits:** edit the ratio range, minimum juice and Brix, booking lead, the credit for a rejected load, and the objective (juice or soluble solids). The decision is recomputed; the model isn't re-run.
- **Link to the farm:** a link opens the farm simulation on this season's first forecast date.

### Farm simulation (`/farms/`)

Pick a farm and a "today" date, and see the forecasts as the farm would have seen them that day.

- **Farm list:** search by id and filter by region.
- **Date:** the picker is limited to dates with something to show. Use ±14-day buttons to step through the season.
- **Hidden seasons:** seasons whose bloom hadn't been confirmed by "today" are hidden and only counted, so the page never reveals the future.
- **Season states:** each visible season is either *active* (forecast at the days since its bloom) or *closed* (its harvest window is over).
- **Summary cards:** the active seasons, the next recommended harvest on the farm, and what data was known that day.
- **Harvest calendar:** per active season, the candidate days, the recommended day, the 80% range (expected-value mode), the true best day and a "today" line.
- **Plots table:** for each plot-season:
  - variety and greening, days since bloom, heat so far (growing degree days), lab results known and the latest one (ratio, Brix),
  - the recommended date and days to go, expected juice, the 80% range as dates,
  - the true best day and regret,
  - a link to the plot's curves for the same date.
- **Weather:** the farm's observed rain and mean temperature for the last 90 days.
- **Controls:** the same decision rule, truth toggle and processor limits as the plot page.

### Batch runs (`/runs/`)

These score every forecast date of a whole test split in the background, the same way the command-line backtest does.

**Start a run:**
- choose the split (`test` or `test_ood`), optionally one farm cohort, the decision rule and the processor limits,
- a full fixed-margin run of `test` (35,837 forecast dates) takes about 5 minutes. It needs the `qcluster` worker; without it the run stays queued and the page says so.

**The run page:**
- **Progress:** it updates every 2 seconds while the run works.
- **Summary:** regret, quality-limit violations, how often "no feasible day" was flagged correctly, date error, and 80% range coverage (expected value).
- **Against the final report:** the final report's figure for the same model, rule, split and cohort, and whether the run reproduces it. With default limits, a fixed-margin `test` run matches it exactly.
- **Charts:** regret by lead time, greening level and cohort, and a table by variety.
- **CSV:** `/runs/<id>/predictions.csv`, one row per forecast date with the recommendation, the range and the truth.

### JSON API

The API needs no authentication and doesn't check CSRF tokens, because the app runs locally. Errors come back as `{"error": "..."}` with status 400 or 404.

**`POST /api/forecast`:** one forecast.

```bash
curl -s -X POST http://127.0.0.1:8000/api/forecast -H 'Content-Type: application/json' \
  -d '{"ps_id": "F0000-P1-2022", "issue_date": "2023-06-15", "mode": "ev", "processor": {"ratio_min": 11}}'
```

| Field | Meaning |
|---|---|
| `ps_id` | a test plot-season |
| `tau_day` or `issue_date` | the forecast date, as days since bloom or as a date |
| `mode` | `fixed` (default) or `ev` |
| `processor` | optional limits: `ratio_min`, `ratio_max`, `juice_min`, `brix_min`, `booking_lead_days`, `infeasible_value`, `objective` |
| `curves` | `true` to include the predicted daily curves |

**Returns:**
- the recommended day and date, the status and the expected juice in kg/ha,
- the safety margin, and the limits used along with which ones you changed,
- in `ev` mode, the best-day range (P10/P50/P90 as days, P10/P90 as dates) and `p_no_feasible`.

**`GET /api/farms/<farm_id>/forecast?date=YYYY-MM-DD`:** the farm simulation. It also takes `mode=fixed|ev`, `truth=0|1` and the processor fields as query parameters.

**Returns:**
- every visible season with its state, days since bloom, samples known and heat so far,
- for active seasons, the recommendation, days to go and expected juice (plus the range in `ev` mode),
- the truth, unless `truth=0`,
- the number of hidden later seasons.

**`POST /api/runs`:** start a batch run with `{"split": "test", "cohort": "", "mode": "fixed", "processor": {...}}`. Returns 202 and the run's id.

**`GET /api/runs/<id>`:** the run's status, progress, summary and, when done, the CSV link.

---

## Known limits

- **No real-data mode:** the app reads the synthetic dataset only, and the truth displays depend on it.
- **One model at a time:** `AGRO_MODEL_DIR` switches the model the forecasts use. However, the plot page heading, the batch-runs page text and the model name stored with each run still say `hybrid_v1`. See [MODEL_UPDATE.md](MODEL_UPDATE.md) for retraining and switching.
- **Single user:** SQLite and the database-backed task queue are fine on one machine, not for a shared server.
