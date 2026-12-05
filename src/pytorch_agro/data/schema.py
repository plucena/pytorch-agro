"""Which columns are model inputs, and when each becomes available (ARCH.md §1.4, §2).

Everything not listed here (truth.parquet, curves.parquet, hidden generator values) never
reaches the model's inputs.
"""

from __future__ import annotations

# Static numeric features from plots.parquet. Known at the start of the crop year unless
# listed in STATIC_AVAILABILITY.
STATIC_NUMERIC = (
    "lat",
    "lon",
    "altitude_m",
    "sand_pct",
    "clay_pct",
    "organic_matter_g_dm3",
    "ph_cacl2",
    "cec_mmolc_dm3",
    "p_mg_dm3",
    "k_mmolc_dm3",
    "soil_n_mg_kg",
    "tree_age",
    "trees_per_ha",
    "irrigated",
    "n_applied_kg_ha",
    "n_splits",
    "leaf_n_g_kg",
    "hlb_incidence",
    "cvc_incidence",
    "crop_load_fruits_per_tree",
)

# Derived per issue: bloom day-of-year (sin, cos) and the issue day since bloom.
ISSUE_NUMERIC = ("bloom_doy_sin", "bloom_doy_cos", "tau_day")

STATIC_CATEGORICAL = ("region", "variety", "variety_group", "rootstock")

# feature -> column holding the date from which it may be used
STATIC_AVAILABILITY = {
    "leaf_n_g_kg": "leaf_n_available_from",
    "hlb_incidence": "hlb_available_from",
    "cvc_incidence": "hlb_available_from",
    "crop_load_fruits_per_tree": "crop_load_available_from",
}

WEATHER_VARS = ("tmin", "tmax", "tmean", "rain_mm", "rh_pct", "rs_mj_m2", "et0_mm")
DERIVED_DAILY = ("gdd", "cum_gdd", "deficit_mm", "cum_deficit_mm", "hot_day", "cum_hot_days", "rain_window_mm")
FLAG_DAILY = ("observed", "day_frac")
DAILY_CHANNELS = WEATHER_VARS + DERIVED_DAILY + FLAG_DAILY
NORMALIZED_DAILY = WEATHER_VARS + DERIVED_DAILY  # flags are already on a 0-1 scale

# Maturation samples: model input features (each with a missing-value mask).
SAMPLE_VALUES = ("weight_g", "juice_frac", "brix", "acid", "fruit_count_rel", "fruit_drop_rel")
SAMPLE_FEATURES = ("day_frac",) + SAMPLE_VALUES

# Curve targets measured by samples (raw units), used by the training loss.
TARGET_VALUES = ("weight_g", "juice_frac", "brix", "acid", "fruit_count_mean", "fruit_drop_count")
