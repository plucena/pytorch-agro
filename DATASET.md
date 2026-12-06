# Dataset reference

This page covers every Parquet file the project produces: where it lives, what's in it, and how it feeds model training and evaluation. All data is **synthetic**. It comes from the agronomic simulator in `src/pytorch_agro/synth/`; the design is in `plans/ARCH.md` §3.

## How the synthetic data is generated

There is no real orchard data in this project yet. Instead, `agro synth` runs a **rule-based simulator** of orange orchards in the São Paulo citrus belt and the Triângulo Mineiro. It builds 300 farms with their own daily weather from 1998 to 2026, then follows each plot through the crop years 2010–2024: when it blooms, how its fruit matures day by day, and what a farm's lab would have measured along the way.

The simulator is not a machine-learning model. Every step is an explicit formula with random variation, and every setting is in `configs/synth.yaml`. Because the simulator also keeps the **true, noise-free answer** for every season, methods can be scored exactly. Real orchards don't offer that.

### The pipeline

`src/pytorch_agro/synth/generate.py` runs these steps in order. A full dataset takes about 30 seconds.

```
 1. farms        sites.py       region, location, altitude, soil; hidden greening level
 2. plots        sites.py       variety, rootstock, planting year, density, irrigation, nitrogen plan
 3. weather      weather.py     one daily series per farm, 1998–2026
 4. plot-seasons sites.py       each crop year: tree age, nitrogen, leaf N, greening, crop load
 5. bloom        phenology.py   bloom date from the first rains after the dry winter
 6. true curves  maturation.py  noise-free daily weight, juice, Brix, acidity, retention
 7. observations observe.py     lab samples, fruit counts and field measurements, with noise and dates
 8. answers      generate.py    best harvest day (shared harvest rule), cohorts and splits
                                        │
                                        ▼
    plots · weather · samples  (what a farm could know)        truth · curves  (hidden answers)
```

### Step by step

**1. Farms** (`make_farms`). Each of the 300 farms gets a region, drawn by share: Norte, Noroeste, Centro, Sul, Sudoeste and Triângulo Mineiro. Within its region's box it gets a latitude, longitude and altitude. It also gets a soil analysis whose values are correlated as in real soils: sandier soils have less clay and organic matter, CEC rises with clay, and soil N rises with organic matter. Hidden farm values set how much greening (HLB) the farm starts with, how fast it spreads and how well the farm removes infected trees.

**2. Plots** (`make_plots`). Each farm has 2 to 6 plots. Each plot draws:
- a variety (Hamlin, Westin, Rubi, Pera, Valencia, Natal, Folha Murcha) and a rootstock (Rangpur, Swingle, Sunki, Cleopatra), by their shares;
- a planting year from 1990 to 2016, with denser planting in later years;
- drip irrigation, at the region's irrigated share;
- a nitrogen plan and a CVC incidence. CVC is recorded as a feature but doesn't affect the fruit in this simulator.

**3. Weather** (`generate_weather`). One continuous daily series per farm:

| Variable | How it's made |
|---|---|
| temperature | a yearly cycle that is cooler further south and higher up, with a regional offset, plus a random shift for each year and day-to-day anomalies (an autoregressive process). 60% of the anomalies' variance is shared by the farms of a region |
| rain | wet and dry days from a two-state Markov chain (a wet day makes the next one more likely to be wet), correlated within a region; amounts from a gamma distribution. Monthly totals follow a wet summer and a dry May–September, scaled by region and by a random factor for each year |
| Tmax, Tmin | the mean ± half the daily range, which is wider in the dry season and narrower on wet days |
| humidity, solar radiation, ET0 | derived from the season, wet days and the daily range: radiation from the FAO-56 extraterrestrial radiation, ET0 by Hargreaves |

The years before 2010 exist only as history for the weather scenarios the models use (see weather.parquet below).

**4. Plot-seasons** (`make_plot_seasons`). Each plot is followed year by year, keeping only years when the trees are 3 to 25 years old. Each year:
- the nitrogen applied varies around the plot's plan, and leaf N follows from the nitrogen applied and the soil N;
- greening grows along a logistic curve, at the farm's spread rate minus what tree removal takes out;
- the crop load (fruit set per tree) depends on the variety, rootstock, tree age and greening, times random variation for the year. A heavy year tends to be followed by a light one (alternate bearing).

**5. Bloom** (`phenology.py`). Citrus in this region blooms after the first good rain ends the dry winter. For each farm and year, the trigger is the first time 3-day rain exceeds 20 mm after at least 45 dry days in the previous 60, searching from July 15. Bloom follows 21 days later. If no such rain comes, a weaker rule or a September 30 default applies. Each plot then shifts by up to ±7 days, and irrigated plots bloom up to 10 days earlier.

**6. True maturation curves** (`simulate_curves`). For every plot-season and every day from bloom to day 480:
- **Heat:** growing degree-days, GDD = max(0, min(Tmean, 36 °C) − 12 °C), accumulated since bloom. Maturation runs on heat, not on the calendar. Each variety and rootstock needs a set GDD total M to mature (for example, about 3,550 for Pera).
- **Water stress:** a daily soil-water balance (rain in, crop evapotranspiration out, capacity set by clay, irrigated plots topped up). It counts the share of fruit-growth days with dry soil; drought-tolerant rootstocks feel it less.
- **Five curves:**

| Curve | Shape over GDD | What changes it |
|---|---|---|
| fruit weight | S-curve up to a maximum | maximum size lowered by nitrogen away from the optimum, water stress, a heavy crop and greening; young trees bear larger fruit. In the `late_weight_loss` variant, fruit also dries out after maturity |
| juice fraction | rises, levels off, then slowly declines after maturity | peak lowered by water stress and greening |
| Brix | rises to a ceiling | ceiling set by variety and rootstock, lowered by excess nitrogen and greening; rain in the previous week dilutes it (by up to 0.6 °Bx) |
| acidity | falls toward a floor | floor raised by greening |
| retention (fruit still on the tree) | starts at 1 and falls | a daily drop rate that rises sharply after maturity and is multiplied by greening, plus extra drop on very hot days (Tmax > 35 °C) and, once mature, on days of heavy rain (> 40 mm) |

These curves are stored in `curves.parquet` and never shown to the models.

**7. Observations** (`observe.py`). What a farm would actually measure:
- **Lab samples:** every 14 ± 3 days from bloom + 110, 160 or 210 days (early, mid, late varieties); 10% of visits are skipped. Each sample reads the true curves that day plus measurement noise: weight ±5%, juice ±0.02, Brix ±0.3, acidity ±0.05. Results arrive 2 to 5 days later (`available_from`).
- **Fruit counts:** 5 marked trees start with a random number of fruits around the crop load. At each date each fruit survives with the probability given by the retention curve. Dropped fruit is found under the tree 90% of the time, and counts have ±3% error.
- **Missing values:** 3% of sample values are removed at random.
- **Field measurements with their dates:** leaf N (sampled February 15, results 7–14 days later, with noise), the greening and CVC survey (May 15), the crop-load estimate (bloom + 90 days, ±10%) and the bloom date itself (confirmed 21 days after bloom).

Sampling and survey schedules depend only on bloom and variety group, never on when the fruit actually matures, so the timing of the data can't give the answer away.

**8. Answers and splits** (`generate.py`). The shared harvest rule is applied to the true curves to record each season's best harvest day in `truth.parquet`, with the true values before measurement noise. Farms are assigned to cohorts and plot-seasons to train, val and test splits (`data/splits.py`, `configs/data.yaml`). `agro prepare` later adds the best day for every forecast date (issues.parquet).

### Observable versus hidden

The simulator keeps a strict line between what a farm could know and what only the simulator knows:

| Observable (model inputs) | Hidden (scoring only) |
|---|---|
| plots.parquet: noisy measurements with the date each becomes known | truth.parquet: true leaf N, greening and crop load, maturity GDD, water stress, best day |
| weather.parquet | curves.parquet: noise-free daily curves |
| samples.parquet: noisy, dated, with gaps | internal drivers such as greening spread rates, which are never written |

### Reproducibility and variants

- **Seeded:** the seed in `configs/synth.yaml` (42) fixes the whole dataset. Each part of the simulator draws from its own named random stream (`synth/rng.py`), so changing one rule doesn't change the random draws of another.
- **Variants:** `configs/synth.yaml` lists overrides that change one rule at a time, keeping the same farms, plots, weather and splits. The variants are listed in the next section, and MODEL.md, Appendix B describes what each one changes. They test whether a method still works when the rules it learned from change.
- **Record:** each dataset folder holds `config_resolved.yaml`, the exact settings used, and a `DATA_CARD.md` with counts and summaries.

### Limits

The rules are simplified agronomy, chosen to produce realistic ranges and relationships, not fitted to measured orchards. Results on this data compare methods under known assumptions; they don't measure performance on real farms. In particular, B3's curve formulas are close to the simulator's own (MODEL.md §6). Greening is the only disease that affects the fruit; pests and management events such as pruning are not simulated.

## Where the files live

```
data/synthetic/<version>/<variant>/        # written by `agro synth`, completed by `agro prepare`
├── plots.parquet        model input   one row per plot-season: static features, availability dates, split
├── weather.parquet      model input   one daily series per farm
├── samples.parquet      model input   noisy maturation samples and fruit counts
│                        + label       (every sample of the season is a training target)
├── issues.parquet       index + label one row per (plot-season, issue date) with the oracle's best date
├── truth.parquet        hidden        true drivers and season-level answers (evaluation only)
├── curves.parquet       hidden        noise-free daily curves (oracle and evaluation only)
├── splits.json, normalizer.json, config_resolved.yaml, DATA_CARD.md, sanity/*.png
runs/backtest/<version>/<variant>/<split>/<method>/
└── per_issue.parquet    output        one row per scored issue date
```

- **Current version:** `v0.2`.
- **Variants:** `reference`, `alt_maturation`, `alt_drop`, `late_weight_loss` and `harvest_censored`. They share the same schema, farms, plots and splits; only the simulator's rules differ.
- **Size:** each variant folder is about 250 MB.
- **Not committed:** `data/` and `runs/` are gitignored. Rebuild them with:

```bash
.venv/bin/agro synth --variant all                          # all five variants, about 30 s each
.venv/bin/agro prepare --data data/synthetic/v0.2/reference # adds issues.parquet and normalizer.json
```

**Keys used across files:**

| Key | Meaning | Example |
|---|---|---|
| `farm_id` | farm | `F0042` |
| `plot_id` | plot | `F0042-P1` |
| `ps_id` | plot-season, the unit of everything below | `F0042-P1-2016` |
| crop year | year of the bloom | `2016` |
| `day` / `tau_day` | days since that plot-season's bloom | `0` = bloom |

**Model input or not?**

| File | Seen by models as input? | Used as a training label? | Used by evaluation? |
|---|---|---|---|
| plots.parquet | yes, after each field's availability date | no | grouping only |
| weather.parquet | yes, up to the day before the issue date | no | no |
| samples.parquet | yes, once `available_from` ≤ issue date | yes, all samples of the season | no |
| issues.parquet | defines the training and evaluation items | yes (`t_star_day`, `oracle_status`) | yes |
| truth.parquet | **never** | no (only `fruits_per_ha`, which the oracle uses) | yes |
| curves.parquet | **never** | no (it produces the oracle labels) | yes |
| per_issue.parquet | no (output) | no | it *is* the evaluation |

Only `SyntheticTables.item()` in `src/pytorch_agro/data/dataset.py` builds model inputs. It applies every availability rule, and the tests in `tests/test_dataset.py` check that nothing dated after the issue date reaches the inputs.

---

## plots.parquet

**One row per plot-season** (13,967 rows in v0.2 reference). It holds the observable static description of the season: farm and soil, plot management, the bloom date, measurements together with the date each becomes known, and the split.

| Column | Type | Description |
|---|---|---|
| `ps_id`, `plot_id`, `farm_id` | string | keys |
| `crop_year` | int | year of the bloom (2010–2024) |
| `region` | string | `norte`, `noroeste`, `centro`, `sul`, `sudoeste`, `triangulo_mineiro` |
| `lat`, `lon`, `altitude_m` | float | farm location |
| `sand_pct`, `clay_pct`, `organic_matter_g_dm3`, `ph_cacl2`, `cec_mmolc_dm3`, `p_mg_dm3`, `k_mmolc_dm3`, `soil_n_mg_kg` | float | farm soil analysis |
| `variety` | string | Hamlin, Westin, Rubi, Pera, Valencia, Natal, Folha_Murcha |
| `variety_group` | string | `early`, `mid` or `late`; sets the issue schedule |
| `rootstock` | string | Rangpur, Swingle, Sunki, Cleopatra |
| `planting_year`, `tree_age` | int | tree age in that crop year (3–25) |
| `trees_per_ha` | float | planting density |
| `irrigated` | bool | drip irrigation |
| `n_applied_kg_ha`, `n_splits` | float, int | nitrogen fertilizer for the year |
| `bloom_date` | timestamp | main bloom; day 0 of the season |
| `bloom_available_from` | timestamp | bloom + 21 days (when the bloom is confirmed) |
| `leaf_n_g_kg` | float | leaf N analysis (noisy measurement) |
| `leaf_n_available_from` | timestamp | leaf sampling date + lab delay (Feb–Mar, before bloom) |
| `hlb_incidence` | float | greening (HLB) survey, share of trees (noisy) |
| `hlb_available_from` | timestamp | survey date (May 15 of the crop year) |
| `cvc_incidence` | float | CVC incidence; available with the HLB survey |
| `crop_load_fruits_per_tree` | float | fruit-set count estimate (noisy) |
| `crop_load_available_from` | timestamp | bloom + 90 days |
| `grower_harvest_date` | timestamp | the farm's usual harvest. Filled only in `harvest_censored`, null elsewhere |
| `cohort` | string | `A`, `B`, `C` or `OOD` (farm cohort, ARCH §4) |
| `split` | string | `train`, `val`, `test`, `test_ood`, or null (embargo year, or a cohort not used that year) |

**Plot-seasons per split** (v0.2): train 5,347; val 736; test 2,233; test_ood 254; unused 5,397.

**How it's used in training**
- **Static inputs:** 20 numeric columns (`STATIC_NUMERIC` in `data/schema.py`) form the static vector, plus 3 issue features: bloom day-of-year as sin and cos, and `tau_day`.
- **Masking:** a value whose `*_available_from` is after the issue date is replaced by 0 and its mask bit set to 0.
- **Categories:** `region`, `variety`, `variety_group` and `rootstock` become integer codes (`cats`). Values never seen in train (the OOD region) become 0, "unknown".
- **Fruit per hectare:** `trees_per_ha × crop_load_fruits_per_tree` is the fruit count the harvest rule uses for model predictions (`fruits_per_ha_obs`).
- **Selection:** `split` picks which plot-seasons belong to each dataset. The normalizer is fitted only on `split == "train"` rows.

---

## weather.parquet

**One row per farm per day:** 300 farms × 10,592 days (1998-01-01 to 2026-12-31) = 3,177,600 rows. Each farm has one continuous series, not one per season. The years before 2010 are history for the weather scenarios.

| Column | Type | Unit |
|---|---|---|
| `farm_id` | string | |
| `date` | timestamp | |
| `tmin`, `tmax`, `tmean` | float32 | °C |
| `rain_mm` | float32 | mm/day |
| `rh_pct` | float32 | % |
| `rs_mj_m2` | float32 | MJ m⁻² day⁻¹ (solar radiation) |
| `et0_mm` | float32 | mm/day (Hargreaves reference evapotranspiration) |

**How it's used in training** (`data/scenarios.py`, `data/features.py`)

`WeatherStore` loads the table as an array of farms × dates × variables. For each item it builds the window from bloom − 14 to bloom + 480 days:
- **Up to the day before the issue date:** the real weather (weather for day d is available on day d + 1).
- **After that:** a scenario taken from the same farm's history:
  - `climatology`: the 15-day-smoothed mean of the same calendar days 2 to 11 years earlier,
  - an analog year k from 2 to 11: the same calendar days exactly k years earlier.

  Because k is at least 2, every source date is before bloom.

From that window, `daily_channels` makes a **(481, 16)** matrix for days 0–480:

| Group | Channels |
|---|---|
| raw weather | `tmin`, `tmax`, `tmean`, `rain_mm`, `rh_pct`, `rs_mj_m2`, `et0_mm` |
| derived | `gdd` (base 12 °C, capped at 36 °C), `cum_gdd`, `deficit_mm` (ET0 − rain), `cum_deficit_mm`, `hot_day` (Tmax > 35 °C), `cum_hot_days`, `rain_window_mm` (14-day sum) |
| flags | `observed` (1 = real weather, 0 = scenario), `day_frac` (day / 480) |

- **Normalization:** the first 14 channels are standardized with train statistics. The two flags are left as they are.
- **Training:** a random choice per item between climatology and one analog year.
- **Evaluation:** climatology. The uncertainty step uses all ten analog years.

---

## samples.parquet

**One row per maturation sample** (291,221 in reference; 163k in `harvest_censored`). There are about 21 per plot-season, taken every 14 ± 3 days from bloom + 110/160/210 days (early/mid/late) to the end of the season. About 10% of visits are skipped. The schedule depends only on bloom and variety group, never on the hidden maturity point.

| Column | Type | Description |
|---|---|---|
| `ps_id` | string | |
| `sample_idx` | int | position in the planned schedule (gaps = skipped visits) |
| `day` | int | days since bloom |
| `sample_date` | timestamp | `bloom_date + day` |
| `available_from` | timestamp | sample date + 2–5 days lab delay |
| `weight_g` | float | mean fruit weight (±5% noise) |
| `juice_frac` | float | juice content, fraction of fruit weight (±0.02) |
| `brix` | float | soluble solids, °Bx (±0.3) |
| `acid` | float | titratable acidity, % (±0.05) |
| `fruit_count_mean` | float | mean fruit on 5 marked trees (±3% counting error) |
| `fruit_drop_count` | float | dropped fruit counted under those trees since the last visit |
| `n_marked_trees` | int | 5, or 0 when retention isn't observed |

- **Missing values:** about 3% of values are NaN at random.
- **Fruit counts off:** with `observe_retention: false` in `configs/synth.yaml`, the two count columns are all NaN.

**How it's used in training**
- **Inputs** (`sample_x`, shape K × 7): only samples with `available_from` ≤ the issue date. The columns are:
  - `day_frac`,
  - weight, juice, Brix and acidity, standardized,
  - `fruit_count_rel` = `fruit_count_mean / crop_load`,
  - `fruit_drop_rel` = `fruit_drop_count / (n_marked_trees × crop_load)`.

  A K × 6 mask marks which values exist.
- **Targets** (`target_days`, `target_values`, `target_mask`): **every** sample of the season, whatever the issue date. These are labels, never inputs.
  - Gaussian negative log-likelihood on weight, juice, Brix and acidity,
  - the fruit-count loss on log(count / first count of the season), which cancels the marked trees' unknown fruit load.

---

## issues.parquet

Written by `agro prepare`. **One row per (plot-season, issue date)**: 223,978 rows (train 85,824; val 11,806; test 35,837; test_ood 4,051; the rest unused).

**Issue dates** run every 14 days, from bloom + 120/170/220 days to bloom + 320/400/440 days (early/mid/late). They depend only on bloom and variety group.

| Column | Type | Description |
|---|---|---|
| `ps_id` | string | |
| `issue_idx` | int | 0, 1, 2, … within the plot-season |
| `tau_day` | int | issue date τ in days since bloom |
| `issue_date` | timestamp | `bloom_date + tau_day` |
| `split`, `cohort`, `crop_year`, `variety_group` | | copied from plots.parquet |
| `t_star_day` | int | **label:** the oracle's best harvest day from this issue date on (shared harvest rule on the true curves, window [τ + 7, 480]) |
| `oracle_status` | string | `feasible`, `no_feasible_date` (no day meets the quality limits) or `no_window` |
| `j_star` | float | true juice kg/ha on `t_star_day` |
| `lead_days` | int | `t_star_day − tau_day`. Reporting only; never used to choose issue dates |

**How it's used in training**
- **The index of training items:**
  - `IssueDataset(mode="random_issue")` draws one random issue date per train plot-season per epoch,
  - `mode="all_issues"` (evaluation) uses every row of a split.
- **Labels for the soft harvest-rule loss:** `t_star_day` and `oracle_status`, applied only where the status is `feasible`.
- **Baseline training:** B2 regresses `t_star_day − tau_day` directly. B0 and B1 use `t_star_day` at each plot-season's first issue date as the season's best day.
- **Rebuilt on the fly:** `SyntheticTables` recomputes this table from plots and curves when it loads. The file is a cached copy for inspection.

---

## truth.parquet — hidden, evaluation only

**One row per plot-season.** These are the simulator's true drivers and season-level answers. No model reads this file.

| Column | Description |
|---|---|
| `maturity_gdd` | true GDD to maturity (variety × rootstock) |
| `maturity_day` | first day the cumulative GDD reaches it (−1 if never) |
| `leaf_n_true`, `hlb_true`, `fruits_per_tree_true` | values before measurement noise |
| `fruits_per_ha` | true fruit at set per hectare. The oracle and the scoring use it to compute J |
| `water_stress` | share of growth-phase days under water stress |
| `season_t_star_day`, `season_status`, `season_j_star` | best day over the whole season (issue date = bloom, no booking lead) |
| `season_j_max_unconstrained` | highest J ignoring the quality limits |

**Used by:** the oracle (`fruits_per_ha`), backtest scoring, the data card, and the stress tests.

---

## curves.parquet — hidden, evaluation only

**One row per plot-season per day, days 100–480:** 13,967 × 381 = 5,321,427 rows. These are the simulator's noise-free daily curves.

| Column | Type | Description |
|---|---|---|
| `ps_id` | string | |
| `day` | int16 | days since bloom (100–480) |
| `gdd` | float32 | cumulative GDD since bloom (simulator base, from real weather) |
| `weight_g` | float32 | mean fruit weight |
| `juice_frac` | float32 | juice fraction |
| `brix` | float32 | °Bx |
| `acid` | float32 | % acidity |
| `retention` | float32 | share of the fruit set still on the tree |

**How it's used**
- **Oracle:** `decision/oracle.py` loads it as dense arrays (`CurveTable`) and applies the shared harvest rule for every issue date, producing `t_star_day`, `oracle_status` and `j_star` in issues.parquet.
- **Scoring:** `evaluate.py` reads the true J and the quality limits on the recommended day (regret, violations), and computes curve RMSE against model predictions.
- **Never a model input.** The `oracle_curves` reference method reads it on purpose to check the scoring (regret must be exactly 0).

---

## per_issue.parquet — backtest output

Written by `agro backtest` under `runs/backtest/<version>/<variant>/<split>/<method>/`. **One row per scored issue date.** It contains every issues.parquet column, plus:

| Column | Description |
|---|---|
| `pred_day`, `pred_status` | the method's recommended day and status after the harvest rule (and safety margin) |
| `j_true_at_pick` | true J on the recommended day |
| `realized_value` | J if the pick meets the true limits, else at most `infeasible_value` × `j_star` |
| `violates_limits` | the pick breaks a true quality limit |
| `regret` | `(j_star − realized_value) / j_star`, only where `oracle_status == feasible` |
| `abs_day_error` | \|pred_day − t_star_day\| |
| `flagged` | the method returned `no_feasible_date` |
| `lead_bucket` | `asap`, `<=30`, `31-60`, `61-120`, `>120` |
| `rmse_<curve>` | curve RMSE over the candidate window (curve methods only) |
| `pred_p10`, `pred_p50`, `pred_p90`, `p_no_feasible` | date quantiles and P(no feasible date) (expected-value methods only) |
| `variety`, `region`, `hlb_incidence`, `hlb_bucket` | grouping columns for the report |

**Used by:** `REPORT.md` and `summary.json` in the same folder, and the stress-test summaries. It isn't used for training.

---

## Other files in a dataset folder

| File | Content |
|---|---|
| `splits.json` | farm → cohort, crop-year ranges per split, embargo years, OOD region |
| `normalizer.json` | train-only means and standard deviations (static, daily, sample features), category vocabularies, and provenance (`latest_record_date` is before the first val bloom) |
| `config_resolved.yaml` | the exact generator and processor settings used |
| `DATA_CARD.md` | counts, calibration tables, climate by region, split sizes |
| `sanity/` | plots of the true curves and of the best-day distribution |

## From files to a training batch

```
plots ─┐
weather├─► SyntheticTables.item(ps_id, tau_day, scenario, normalizer)
samples┘       │  (availability rules applied here)
issues ────────┤  which (ps_id, tau_day) and the label t_star_day
               ▼
        IssueDataset ─► collate_issues ─► batch tensors:
          static (B, 23)  static_mask (B, 23)  cats (B, 4)
          daily (B, 481, 16)
          sample_x (B, K, 7)  sample_mask (B, K, 6)  sample_valid (B, K)
          target_days (B, Kt)  target_values (B, Kt, 6)  target_mask (B, Kt, 6)
          tau_day, window_start, t_star_day, oracle_status, fruits_per_ha_obs (B,)
```

truth.parquet and curves.parquet enter only through the oracle labels in issues.parquet and through scoring.
