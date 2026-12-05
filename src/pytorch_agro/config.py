"""Typed configuration loaded from the YAML files in configs/."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

Group = Literal["early", "mid", "late"]
GROUPS: tuple[Group, ...] = ("early", "mid", "late")


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- synth


class RegionCfg(_Cfg):
    share: float
    lat: tuple[float, float]
    lon: tuple[float, float]
    alt: tuple[float, float]
    temp_offset: float
    rain_factor: float
    dry_season_rain_factor: float
    irrigated_share: float
    hlb_initial: float
    hlb_growth: float


class VarietyCfg(_Cfg):
    group: Group
    share: float
    gdd_maturity: float
    wmax_g: float
    juice_peak: float
    brix_max: float
    acid_final: float
    fruits_per_tree: float


class RootstockCfg(_Cfg):
    share: float
    maturity_factor: float
    size_factor: float
    brix_offset: float
    load_factor: float
    drought_tolerance: float


class WeatherCfg(_Cfg):
    monthly_rain_mm: tuple[float, ...]
    monthly_wet_frac: tuple[float, ...]
    wet_persistence: float
    gamma_shape: float
    base_temp_sea_level: float
    lat_gradient: float
    lapse_rate: float
    temp_amplitude: float
    temp_amplitude_lat: float
    temp_ar_phi: float
    temp_ar_sigma: float
    regional_corr: float
    year_shift_sigma: float
    year_shift_max: float
    year_rain_sigma: float
    dtr_base: float
    dtr_dry_season: float
    dtr_wet_day: float

    @model_validator(mode="after")
    def _twelve_months(self) -> WeatherCfg:
        if len(self.monthly_rain_mm) != 12 or len(self.monthly_wet_frac) != 12:
            raise ValueError("monthly_rain_mm and monthly_wet_frac need 12 values")
        return self


class PhenologyCfg(_Cfg):
    gdd_base: float
    gdd_cap: float
    bloom_earliest: str
    trigger_rain_mm: float
    trigger_window_days: int
    dry_day_mm: float
    dry_lookback_days: int
    dry_days_required: int
    fallback_earliest: str
    default_bloom: str
    bloom_lag_days: int
    plot_noise_sd: float
    plot_noise_max: int
    irrigated_advance_days: tuple[int, int]
    irrigated_extra_sd: float
    bloom_confirm_days: int


class ManagementCfg(_Cfg):
    n_applied_kg_ha: tuple[float, float]
    n_year_sd: float
    n_splits: tuple[int, int]
    leaf_n_base: float
    leaf_n_per_kg_n: float
    leaf_n_per_soil_n: float
    leaf_n_sd: float
    hlb_removal_eff: tuple[float, float]
    hlb_max: float
    cvc_mean: float
    load_year_sd: float
    alternate_bearing: float


class MaturationCfg(_Cfg):
    weight_g50_frac: float
    weight_s_frac: float
    young_tree_size_bonus: float
    n_opt: float
    n_curvature: float
    n_floor: float
    water_stress_coef: float
    load_exponent: float
    hlb_weight_coef: float
    weight_loss_max: float
    weight_loss_onset_frac: float
    weight_loss_ramp_frac: float
    juice_start: float
    juice_mid_frac: float
    juice_s_frac: float
    juice_decline_delta_frac: float
    juice_decline_rate: float
    juice_stress_coef: float
    juice_hlb_coef: float
    brix_start: float
    brix_mid_frac: float
    brix_s_frac: float
    brix_excess_n_threshold: float
    brix_excess_n_coef: float
    brix_hlb_coef: float
    brix_rain_coef: float
    brix_rain_max: float
    acid_start: float
    acid_decay: float
    acid_hlb_coef: float
    drop_base: float
    drop_post: float
    drop_post_s_frac: float
    drop_hlb_mult: float
    hot_day_c: float
    drop_hot_day: float
    heavy_rain_mm: float
    drop_heavy_rain: float
    kc: float
    bucket_base_mm: float
    bucket_per_clay_pct: float
    stress_threshold: float
    growth_phase_frac: tuple[float, float]


class ObservationCfg(_Cfg):
    first_sample_offset: dict[Group, int]
    interval_days: int
    jitter_days: int
    dropout: float
    missing_value_rate: float
    weight_rel_sd: float
    juice_sd: float
    brix_sd: float
    acid_sd: float
    marked_trees: int
    tree_load_dispersion: float
    count_rel_sd: float
    drop_detect_prob: float
    lab_delay_days: tuple[int, int]
    leaf_sample_month_day: str
    leaf_lab_delay_days: tuple[int, int]
    leaf_n_obs_sd: float
    hlb_survey_month_day: str
    hlb_obs_sd: float
    crop_load_offset_days: int
    crop_load_rel_sd: float
    harvest_censored: bool
    grower_harvest_days: dict[Group, int]
    grower_harvest_sd: float


class SynthConfig(_Cfg):
    version: str
    variant: str = "reference"
    seed: int
    n_farms: int
    plots_per_farm: tuple[int, int]
    crop_years: tuple[int, int]
    weather_dates: tuple[str, str]
    season_days: int
    curve_start_day: int
    tree_age_range: tuple[int, int]
    planting_years: tuple[int, int]
    observe_retention: bool
    regions: dict[str, RegionCfg]
    varieties: dict[str, VarietyCfg]
    rootstocks: dict[str, RootstockCfg]
    weather: WeatherCfg
    phenology: PhenologyCfg
    management: ManagementCfg
    maturation: MaturationCfg
    observation: ObservationCfg


# --------------------------------------------------------------------------- processor


class ProcessorConfig(_Cfg):
    objective: Literal["juice", "solids"] = "juice"
    ratio_min: float = 10.0
    ratio_max: float = 18.0
    juice_min: float = 0.45
    brix_min: float = 9.0
    booking_lead_days: int = 7
    season_end_days: int = 480
    infeasible_value: float = 0.0

    @model_validator(mode="after")
    def _check(self) -> ProcessorConfig:
        if not 0.0 <= self.infeasible_value <= 1.0:
            raise ValueError("infeasible_value must be between 0 and 1")
        if self.ratio_min >= self.ratio_max:
            raise ValueError("ratio_min must be below ratio_max")
        return self


# --------------------------------------------------------------------------- data / splits


SplitName = Literal["train", "val", "test"]


class IssueScheduleCfg(_Cfg):
    first_issue_offset: dict[Group, int]
    last_issue_offset: dict[Group, int]
    interval_days: int


class ScenarioCfg(_Cfg):
    analog_year_offsets: tuple[int, int]
    climatology_smooth_days: int

    @property
    def offsets(self) -> list[int]:
        return list(range(self.analog_year_offsets[0], self.analog_year_offsets[1] + 1))


class FeatureCfg(_Cfg):
    gdd_base: float
    gdd_cap: float
    hot_day_c: float
    rain_window_days: int
    pre_bloom_days: int


class DataConfig(_Cfg):
    cohorts: dict[str, float]
    cohort_use: dict[str, tuple[SplitName, ...]]
    ood_region: str | None
    crop_years: dict[SplitName, tuple[int, int]]
    embargo: tuple[int, ...]
    issue_schedule: IssueScheduleCfg | None = None
    scenarios: ScenarioCfg | None = None
    features: FeatureCfg | None = None

    @model_validator(mode="after")
    def _check(self) -> DataConfig:
        if abs(sum(self.cohorts.values()) - 1.0) > 1e-6:
            raise ValueError("cohort shares must sum to 1")
        if set(self.cohort_use) != set(self.cohorts):
            raise ValueError("cohort_use must list every cohort")
        years = [y for lo, hi in self.crop_years.values() for y in range(lo, hi + 1)]
        if len(years) != len(set(years)):
            raise ValueError("crop-year splits overlap")
        if set(years) & set(self.embargo):
            raise ValueError("embargo years overlap a split")
        return self


# --------------------------------------------------------------------------- loading


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_synth_config(
    path: str | Path,
    variant: str = "reference",
    overrides: dict[str, Any] | None = None,
) -> SynthConfig:
    raw = _read_yaml(path)
    variants = raw.pop("variants", {}) or {}
    if variant not in variants:
        raise ValueError(f"unknown variant {variant!r}; known: {sorted(variants)}")
    merged = deep_merge(raw, variants[variant] or {})
    if overrides:
        merged = deep_merge(merged, overrides)
    merged["variant"] = variant
    return SynthConfig.model_validate(merged)


def synth_variants(path: str | Path) -> list[str]:
    return sorted((_read_yaml(path).get("variants") or {}).keys())


def load_processor_config(path: str | Path) -> ProcessorConfig:
    return ProcessorConfig.model_validate(_read_yaml(path))


def load_data_config(path: str | Path) -> DataConfig:
    return DataConfig.model_validate(_read_yaml(path))


# --------------------------------------------------------------------------- model


class ModelConfig(_Cfg):
    hidden: int = 64
    embedding_dim: int = 8
    tcn_dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    tcn_kernel: int = 3
    decoder_hidden: int = 128
    dropout: float = 0.1
    time_frequencies: int = 8
    lambda_count: float = 1.0
    lambda_date: float = 0.2
    lambda_smooth: float = 0.01
    lambda_correction: float = 1.0
    date_huber_days: float = 7.0
    soft_rule_temperature: float = 0.02
    soft_ratio_scale: float = 0.3
    soft_juice_scale: float = 0.01
    soft_brix_scale: float = 0.2
    batch_size: int = 64
    learning_rate: float = 0.002
    weight_decay: float = 0.0001
    max_epochs: int = 40
    eval_every: int = 2
    patience: int = 4
    grad_clip: float = 1.0
    seed: int = 0
    device: Literal["cpu", "mps", "cuda"] = "cpu"


def load_model_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ModelConfig:
    return ModelConfig.model_validate(deep_merge(_read_yaml(path), overrides or {}))
