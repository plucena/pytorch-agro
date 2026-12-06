# Updating the model with new data

This guide covers how to add new data, rebuild the Parquet files, and retrain, check and ship a new version of the harvest model. It is written for whoever maintains the model. The file schemas are in [DATASET.md](DATASET.md), and the model and how `hybrid_v1` was trained are in [MODEL.md](MODEL.md).

**Two cases, and how far each is supported today:**

| Case | Examples | Supported today? |
|---|---|---|
| **A. New synthetic data** | more farms or crop years, changed simulator rules, a new variant | yes, end to end (§3, §5.1, §6–§9) |
| **B. Real field data** | lab results, weather stations and farm records from real growers | the input files map one to one onto the same schema (§3, §5.2). Training, model selection and scoring still need the simulator's hidden truth files, which real data doesn't have; §10 lists what must change |

---

## 1. The update cycle

```
new data ─► 1 write the dataset folder (plots, weather, samples + splits)
            2 agro prepare            issues.parquet (labels) + normalizer.json (train-only scalers)
            3 agro train --kind hybrid        runs/train/<name>/model.pt   (best epoch by val regret)
            4 agro export                     models/<name>/               (weights + JSON, no pickles)
            5 agro backtest --uncertainty     expected-value settings tuned on val
            6 agro export --decision ...      models/<name>/decision.json  (final export)
            7 compare with the current model on val; accept or reject
            8 agro final (once)               held-out test results → RESULTS.md
            9 point the web app at the new data and model
```

**Rules that hold at every step:**
- **The test splits are scored once,** at step 8, after every setting has been chosen on val. Never tune or pick a checkpoint on test.
- **Never overwrite a published version.** Write new data under a new version (`v0.3`) and the new model under a new name (`models/hybrid_v2`). `hybrid_v1`, RESULTS.md and the web app keep pointing at `v0.2` until you switch them.
- **Only the exported model folder is committed.** `data/` and `runs/` stay local and are gitignored.

---

## 2. Where things go

| What | Where | Committed? |
|---|---|---|
| dataset | `data/synthetic/<version>/<variant>/` (for real data, choose e.g. `data/field/<version>/`) | no |
| training run | `runs/train/<name>/` (`model.pt`, `history.csv`, `train.log`) | no |
| val backtests | `runs/backtest/<version>/<variant>/val/<method>/` | no |
| final test report | `runs/final/<version>/` | no |
| exported model | `models/<name>/` (`weights.pt` and four JSON files) | **yes** |
| results write-up | `RESULTS.md` | yes |

---

## 3. What information each season needs

Each row below is something the model reads. **Every measurement needs the date it became known,** not just the date it was taken. The model only sees a value once that date has passed, which is what keeps forecasts honest. A lab result taken on 3 June and reported on 7 June is known from 7 June.

### Per farm (`plots.parquet`, repeated on each of the farm's plot-seasons)

| Information | Column(s) | Unit |
|---|---|---|
| farm id | `farm_id` | e.g. `F0042` |
| region | `region` | one of the six regions (a new region is treated as "unknown") |
| location | `lat`, `lon`, `altitude_m` | degrees, m |
| soil analysis | `sand_pct`, `clay_pct`, `organic_matter_g_dm3`, `ph_cacl2`, `cec_mmolc_dm3`, `p_mg_dm3`, `k_mmolc_dm3`, `soil_n_mg_kg` | %, g/dm³, pH (CaCl₂), mmolc/dm³, mg/dm³, mmolc/dm³, mg/kg |

### Per plot-season (`plots.parquet`, one row per plot and crop year)

| Information | Column(s) | Known from |
|---|---|---|
| ids | `ps_id` (`<plot_id>-<crop year>`), `plot_id`, `crop_year` (year of the bloom) | always |
| variety and group | `variety`, `variety_group` (`early`, `mid`, `late`) | always |
| rootstock | `rootstock` | always |
| trees | `planting_year`, `tree_age`, `trees_per_ha` | always |
| management | `irrigated` (bool), `n_applied_kg_ha`, `n_splits` | always |
| **main bloom** | `bloom_date` (day 0 of the season) | `bloom_available_from` (the simulator uses bloom + 21 days) |
| leaf nitrogen | `leaf_n_g_kg` | `leaf_n_available_from` (sampling date + lab delay) |
| greening and CVC surveys | `hlb_incidence`, `cvc_incidence` (share of trees, 0–1) | `hlb_available_from` (survey date) |
| crop load | `crop_load_fruits_per_tree` | `crop_load_available_from` (the count date) |
| grower's usual harvest | `grower_harvest_date` | optional; null if unknown |
| cohort and split | `cohort`, `split` | assigned in §4 |

`variety` and `variety_group` are required on every row: the variety picks B3's curves and the group sets the forecast schedule (`configs/data.yaml`, `issue_schedule`). **A variety must appear in the train split before the model can forecast it,** because B3 fits one set of curves per variety. A new rootstock or region becomes "unknown" to the network. That works, but those plots lose the information.

Missing numeric values may be left as NaN; the model masks them. A measurement that was taken needs its availability date; if it was never taken, leave the value NaN.

### Per farm per day (`weather.parquet`)

| Column | Unit |
|---|---|
| `farm_id`, `date` | |
| `tmin`, `tmax`, `tmean` | °C |
| `rain_mm` | mm/day |
| `rh_pct` | % relative humidity |
| `rs_mj_m2` | solar radiation, MJ m⁻² day⁻¹ |
| `et0_mm` | reference evapotranspiration, mm/day (the simulator uses Hargreaves) |

**Coverage rules** (`data/scenarios.py` raises an error otherwise):
- **One complete daily series per farm,** with the same first and last date for every farm and no missing days. Fill gaps (for example from the nearest station) before writing the file.
- **History:** days after the forecast date are filled from the same farm's weather 2 to 11 years earlier. Each farm therefore needs **at least 11 years of weather before its first bloom,** plus 14 days.
- **End:** the series must reach **bloom + 480 days** for every season. For a season still in progress, rows after yesterday must exist but are never read as observed weather. Fill them with the farm's average for those calendar days.

### Per lab visit (`samples.parquet`)

| Column | Unit / meaning |
|---|---|
| `ps_id`, `sample_idx` (visit number), `day` (days since bloom), `sample_date` | |
| `available_from` | the date the lab report arrived |
| `weight_g` | mean fruit weight, g |
| `juice_frac` | juice as a fraction of fruit weight (0.52, not 52) |
| `brix` | soluble solids, °Bx |
| `acid` | titratable acidity, % |
| `fruit_count_mean` | mean fruit on the marked trees (NaN if not counted) |
| `fruit_drop_count` | dropped fruit counted under those trees since the last visit (NaN if not counted) |
| `n_marked_trees` | number of marked trees; 0 if counts aren't taken |

- **Most important:** these four measurements are the network's main training targets. More visits per season, and more seasons, help most.
- **Fruit counts are optional.** Without them the model falls back on B3's fruit-drop prior, which costs accuracy (MODEL.md, "Fruit-drop sensitivity").
- **Sampling bias:** in the simulator, visit dates depend only on bloom and variety group. If real visits become more frequent as fruit nears maturity, the visit dates themselves carry information the model wasn't trained on. Record the schedule as it was planned, or at least note when it changed.

### Hidden truth (synthetic only): `curves.parquet`, `truth.parquet`

The generator writes these. They hold the noise-free daily curves and the true fruit per hectare, which are used for labels, model selection and scoring, **never as model inputs.** Real data has no equivalent; see §10.

### Folder metadata

| File | Needed by | Content |
|---|---|---|
| `config_resolved.yaml` | `SyntheticTables` (reads `synth.season_days`) | the generator writes it. For real data, write at least `synth: {season_days: 480}` |
| `splits.json` | reporting | farm → cohort, crop-year ranges, embargo years, out-of-distribution (OOD) region (§4) |

---

## 4. Assigning splits

Splits are set in `configs/data.yaml` and stored per row in `plots.parquet` (`cohort`, `split`) and in `splits.json`.

- **By time:** train seasons come first, then val, then test, each separated by an **embargo year** that no split uses. This stops a season's weather or lab results from leaking into a neighbouring split.
- **By farm:** farms are drawn into cohorts A (70%), B (15%) and C (15%), stratified by region. A farms are used for train, val and test, B farms for val and test, and C farms for test only, so val and test include farms the model never trained on. Farms in the held-out region (`triangulo_mineiro`) go to `test_ood` only.

**Adding later crop years:** move the windows forward and keep the embargo years. For example, with seasons through 2026:

```yaml
# configs/data.yaml (a copy for the new version)
crop_years:
  train: [2010, 2020]
  val: [2022, 2022]
  test: [2024, 2026]
embargo: [2021, 2023]
```

**Keep each farm's cohort.** Existing farms keep the cohort in the current `splits.json`, so a farm that was test-only never ends up in train. Only new farms are drawn:

```python
import json
from pytorch_agro.config import load_data_config
from pytorch_agro.data.splits import assign_cohorts, label_plot_seasons, splits_payload, write_splits

cfg = load_data_config("configs/data.yaml")
old = json.load(open("data/synthetic/v0.2/reference/splits.json"))["farm_cohort"]
farms = plots[["farm_id", "region"]].drop_duplicates()
new = assign_cohorts(farms[~farms["farm_id"].isin(old)], cfg, seed=42)
farm_cohort = {**new, **old}
plots = label_plot_seasons(plots, farm_cohort, cfg)          # adds cohort and split
write_splits(out / "splits.json", splits_payload(farm_cohort, cfg))
```

The synthetic generator does all of this itself (§5.1).

---

## 5. Generating the Parquet files

### 5.1 New synthetic data

1. **Bump the version** in `configs/synth.yaml` (`version: v0.3`) so nothing under `v0.2` is overwritten.
2. **Change what you need:**
   - `n_farms`, `plots_per_farm`,
   - `crop_years`, and `weather_dates` (must start 11+ years before the first crop year and end 480+ days after the last bloom),
   - variety, rootstock or region parameters,
   - a variant under `variants:`.

   Update `configs/data.yaml` to match (§4).
3. **Generate:**

```bash
.venv/bin/agro synth --variant reference --plots   # → data/synthetic/v0.3/reference/, with sanity plots
.venv/bin/agro synth --variant all                 # every stress-test variant, about 30 s each
```

4. **Read `DATA_CARD.md`** in the new folder: counts per split, the calibration tables (best-day timing per variety, juice per hectare, Brix and ratio at harvest) and climate by region. Compare them with `v0.2`. A big shift means the simulator change did more than intended.

The generator assigns cohorts afresh from its seed. Regenerating with the same `seed` and `n_farms` gives the same farms and cohorts.

### 5.2 Real field data

Write the same files with pandas, in a new folder:

```python
from pathlib import Path
import pandas as pd

out = Path("data/field/v0.1")
out.mkdir(parents=True, exist_ok=True)
plots.to_parquet(out / "plots.parquet", index=False)      # §3 columns, with cohort and split from §4
weather.to_parquet(out / "weather.parquet", index=False)  # one complete daily series per farm
samples.to_parquet(out / "samples.parquet", index=False)
(out / "config_resolved.yaml").write_text("synth:\n  season_days: 480\n")
```

**Check before going further:**

```python
from pytorch_agro.data.schema import STATIC_NUMERIC, STATIC_CATEGORICAL, STATIC_AVAILABILITY

assert plots["ps_id"].is_unique
required = set(STATIC_NUMERIC) | set(STATIC_CATEGORICAL) | set(STATIC_AVAILABILITY.values()) | {
    "ps_id", "plot_id", "farm_id", "crop_year", "bloom_date", "bloom_available_from", "split", "cohort"}
assert not required - set(plots.columns), required - set(plots.columns)
assert (plots["bloom_available_from"] >= plots["bloom_date"]).all()
assert (samples["available_from"] >= samples["sample_date"]).all()          # reports arrive after sampling
assert samples["ps_id"].isin(plots["ps_id"]).all()
n_days = weather.groupby("farm_id")["date"].agg(["min", "max", "count"])
assert n_days["min"].nunique() == 1 and n_days["max"].nunique() == 1       # same range for every farm
assert (n_days["count"] == (n_days["max"] - n_days["min"]).dt.days + 1).all()  # no missing days
assert samples["juice_frac"].dropna().between(0, 1).all()                  # a fraction, not a percentage
```

Then read §10 before training: today's training code needs `curves.parquet` and `truth.parquet`.

---

## 6. Prepare the issue-date table

```bash
.venv/bin/agro prepare --data data/synthetic/v0.3/reference
```

This step writes two files:
- **`issues.parquet`:** one row per plot-season and forecast date, with the simulated best harvest day for that date (`t_star_day`) and its status.
- **`normalizer.json`:** means, standard deviations and category lists, fitted on the train split only.

**What to check in its printout:**
- **Counts:** plot-seasons and forecast dates per split are what you expected (in `v0.2`: train 5,347 plot-seasons and 85,824 dates; val 736 and 11,806).
- **`feasible`:** the share of forecast dates where some day meets the quality limits. `v0.2` is mostly feasible, so a sharp drop means the limits in `configs/processor.yaml` no longer suit the data.
- **`normalizer fitted on`:** `latest_record_date` must be **before the first val bloom.** Otherwise train data overlaps val in time; fix the split years.

Then run the quick tests, which also cover the configs:

```bash
.venv/bin/pytest -q -m "not slow"
```

---

## 7. Retrain

### 7.1 Train the hybrid

Use the same settings that produced `hybrid_v1` (MODEL.md §1):

```bash
.venv/bin/agro train --data data/synthetic/v0.3/reference --out runs/train/hybrid_v2 --kind hybrid --full-val \
    --device mps --set learning_rate=0.0005 --set lambda_date=0.0
```

- **What happens:** B3 is fitted on train (about 20 s), then the network learns corrections to it. Val regret is measured every two epochs on the full val split. The best epoch is kept, and training stops after four checks without improvement.
- **Time:** about 25 minutes on Apple MPS for `v0.2`. It scales with the number of train plot-seasons. Use `--device cuda` or `cpu` elsewhere.
- **Read `runs/train/hybrid_v2/history.csv`:**
  - **epoch 0** is B3 alone (the correction heads start at zero),
  - the best epoch should be **later than 0 and lower than epoch 0.** If epoch 0 is the best, the network learned nothing useful on this data; don't ship it,
  - `val_margin` is the safety margin tuned at that epoch (0.75 for `hybrid_v1`).
- **Seeds:** to check the gain isn't luck, train a few more seeds (`--seed 1`, `--seed 2`, … into separate folders). For `hybrid_v1`, five seeds gave 7.62% ± 0.09.

### 7.2 First export

```bash
.venv/bin/agro export --checkpoint runs/train/hybrid_v2/model.pt --out models/hybrid_v2
```

This writes `weights.pt`, `model_config.json`, `normalizer.json`, `b3.json` and `decision.json` (safety margin and provenance), with no pickles. The training checkpoint `model.pt` is a pickle, so only load checkpoints you created.

### 7.3 Tune the expected-value rule on val

```bash
.venv/bin/agro backtest --data data/synthetic/v0.3/reference --method hybrid_net:models/hybrid_v2 \
    --split val --uncertainty          # about 26 min on CPU for v0.2's val split
```

- **What it tunes:** the decision setting (spread and ratio margin, for the lowest regret) and the reported range (spread, for 80% coverage of the P10–P90 dates).
- **Where the results go:** `summary.json` and `tuning_val.csv` under `runs/backtest/v0.3/reference/val/hybrid_net_ev/`.

Copy the chosen values into the final export:

```bash
.venv/bin/python - <<'EOF'
import json
s = json.load(open("runs/backtest/v0.3/reference/val/hybrid_net_ev/summary.json"))
json.dump({"expected_value": {
    "decision_spread": s["decision_spread"], "ratio_margin": s["ratio_margin"], "interval_spread": s["interval_spread"],
    "weather_years": [2, 11], "theta_draws": 5,
    "source": "tuned on val, runs/backtest/v0.3/reference/val/hybrid_net_ev"}},
    open("runs/train/hybrid_v2/decision_ev.json", "w"), indent=2)
EOF
.venv/bin/agro export --checkpoint runs/train/hybrid_v2/model.pt --out models/hybrid_v2 \
    --decision runs/train/hybrid_v2/decision_ev.json
```

`weather_years` and `theta_draws` are the sampler settings used during tuning. Change them only if you changed the sampler.

### 7.4 Compare with the current model, on val

Score the current model and B3 on the **new** val split, with their margins tuned on val too:

```bash
D=data/synthetic/v0.3/reference
.venv/bin/agro backtest --data $D --method hybrid_net:models/hybrid_v1 --split val --tune-margin
.venv/bin/agro backtest --data $D --method hybrid_net:models/hybrid_v2 --split val --tune-margin
.venv/bin/agro backtest --data $D --method b3_curves --split val --tune-margin
```

**Accept `hybrid_v2` only if:**
- **regret:** its val regret is lower than both `hybrid_v1` and B3 on the same split, with the fixed margin and with the expected-value rule,
- **violations:** its quality-limit violation rate isn't higher,
- **coverage:** its P10–P90 coverage is close to 80%,
- **seeds:** the gain holds across seeds,
- **robustness:** for a simulator change, it also holds on the stress-test variants (`agro stress`; MODEL.md Appendix E).

If it fails, keep `hybrid_v1` and record why.

### 7.5 Final test report (once)

Copy `configs/final.yaml` to `configs/final_v0.3.yaml` and update it:
- `data_root: data/synthetic/v0.3`,
- the checkpoint paths (`runs/train/hybrid_v2/model.pt`),
- the margins from §7.1 and §7.4,
- the expected-value settings from §7.3.

Every value in that file must come from val. Then run:

```bash
.venv/bin/agro final --config configs/final_v0.3.yaml --out runs/final/v0.3
```

- **Scored once:** this writes `SCORED_ONCE.json` and refuses to run again unless you pass `--force`. Don't use `--force` to fish for a better number.
- **Write it up:** add the results to RESULTS.md as a new section, keeping the `v0.2` results.
- **Update MODEL.md:** the model files (Appendix C) and the comparison table (§5).

### 7.6 Commit

Commit `models/hybrid_v2/`, the new configs, and the RESULTS.md and MODEL.md updates. `data/` and `runs/` stay local.

---

## 8. Forecasting new seasons without retraining

To forecast seasons that are still running, you don't need to retrain. Add the new seasons to the dataset as in §3 (with `split` left null or set to a split you don't train on). Then load without the truth files:

```python
from pathlib import Path
from pytorch_agro.config import load_data_config, load_processor_config
from pytorch_agro.data.dataset import SyntheticTables
from pytorch_agro.train import MaturationNetForecaster

processor = load_processor_config("configs/processor.yaml")
tables = SyntheticTables("data/field/v0.1", load_data_config("configs/data.yaml"), processor, load_curves=False)
model = MaturationNetForecaster.load(Path("models/hybrid_v1"), processor)
```

Then predict as in MODEL.md Appendix D. Retrain only when enough new seasons have finished (with their full lab results) to change what the model learns: at least one more crop year.

---

## 9. Point the web app at the new data and model

The web app reads its paths from environment variables:

```bash
export AGRO_DATA_DIR=data/synthetic/v0.3/reference
export AGRO_MODEL_DIR=models/hybrid_v2
export AGRO_DATA_CONFIG=configs/data.yaml          # the data.yaml used for v0.3
export AGRO_FINAL_MARKER=runs/final/v0.3/SCORED_ONCE.json

cd webapp
../.venv/bin/python manage.py import_synthetic --replace   # re-imports the test splits
../.venv/bin/python manage.py runserver
../.venv/bin/python manage.py qcluster                     # batch runs, in another terminal
```

- **What it imports:** only the test splits (`test`, `test_ood`).
- **Restart:** restart both the server and the worker after changing the variables. The model is loaded once per process.
- **Old runs:** batch runs created with the old model stay in the database and still show the old numbers. Delete them or note the change.
- **Labels:** the plot page heading, the batch-runs page text and the model name stored with each run still say `hybrid_v1` (`templates/orchards/plot_detail.html`, `templates/forecasts/run_list.html`, `PredictionRun.model_name`). Update them when you switch models.

---

## 10. Real field data: what still needs work

Training loss uses only the lab samples (`lambda_date` is 0), so the network itself can learn from real data. Several other steps read the simulator's truth files, which real data doesn't have:

| Step | Reads | Effect with real data |
|---|---|---|
| `issues.parquet` labels (`t_star_day`, `oracle_status`) | `curves.parquet`, `truth.parquet` (`fruits_per_ha`) | `prepare` and training fail without these files |
| B3's starting maturity point per variety | `t_star_day` on train | B3 can't be fitted as written |
| checkpoint selection (val regret each epoch) | true curves | training can't pick the best epoch |
| safety margin and expected-value tuning | true curves | the decision layer can't be tuned |
| backtests, the final report, the web app's truth overlay and batch runs | true curves | nothing can be scored |

**Options, roughly from least to most work:**
1. **Reference curves from dense sampling.** For seasons sampled often (weekly near harvest), estimate daily curves by smoothing the lab results. Take fruit per hectare from harvest records (boxes delivered × fruit per box). Write these as `curves.parquet` and `truth.parquet`, and say clearly that they are estimates. Everything above then runs unchanged, but regret is measured against the estimate, not the truth.
2. **Select checkpoints on sample likelihood.** Change `_val_regret` in `src/pytorch_agro/train.py` to score how well the predicted curves explain the val lab results. Seed B3's starting maturity point from the variety's typical maturity heat units in `configs/synth.yaml` instead of `t_star_day`.
3. **Score against actual harvests.** Where a plot was harvested on a known day with known juice and acceptance at the processor, compare the recommendation with that outcome. This is the evaluation that matters to growers, and it needs a harvest-records table that the schema doesn't have yet.

Until one of these exists, real data can be used for **forecasting with the current model** (§8), but not for retraining or scoring it.
