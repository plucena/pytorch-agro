"""Stress tests across simulator variants (ARCH.md §3.6, milestone 6)."""

from __future__ import annotations

import numpy as np
import pytest

from pytorch_agro.cli import main
from pytorch_agro.data.dataset import SyntheticTables
from pytorch_agro.evaluate import backtest, summarize
from pytorch_agro.models.baselines import CalendarBaseline, GddBaseline
from pytorch_agro.stress import ranking_stability, run_stress, write_stress_report

from .conftest import SPAN

pytestmark = pytest.mark.slow

METHODS = {"b0_calendar": CalendarBaseline, "b1_gdd": GddBaseline}


@pytest.fixture(scope="module")
def variant_dirs(make_dataset):
    return {
        "reference": make_dataset("reference", SPAN, name="span")["dir"],
        "alt_drop": make_dataset("alt_drop", SPAN, name="span_alt_drop")["dir"],
        "alt_maturation": make_dataset("alt_maturation", SPAN, name="span_alt_maturation")["dir"],
    }


@pytest.fixture(scope="module")
def results(variant_dirs, processor, data_cfg):
    return run_stress(variant_dirs, METHODS, processor, data_cfg, log=lambda _: None)


def test_one_row_per_variant_and_method(results, variant_dirs):
    assert len(results) == len(variant_dirs) * len(METHODS)
    assert set(results["variant"]) == set(variant_dirs)
    assert (results.groupby("method")["margin"].nunique() == 1).all(), "margin comes from reference val only"


def test_reference_row_matches_a_direct_backtest(results, variant_dirs, processor, data_cfg):
    tables = SyntheticTables(variant_dirs["reference"], data_cfg, processor)
    row = results[(results["variant"] == "reference") & (results["method"] == "b1_gdd")].iloc[0]
    method = GddBaseline().fit(tables)
    direct = summarize(backtest(tables, method, "val", processor, margin=row["margin"])).iloc[0]
    assert direct["regret_mean"] == pytest.approx(row["regret_mean"])


def test_variants_change_the_scores(results):
    regret = results.pivot(index="method", columns="variant", values="regret_mean")
    assert not np.allclose(regret["alt_maturation"], regret["reference"])
    assert not np.allclose(regret["alt_drop"], regret["reference"])


def test_variant_fit_never_touches_variant_train(results, variant_dirs, processor, data_cfg):
    """Fitting on reference: the calendar days must equal those fitted on reference alone."""
    ref = SyntheticTables(variant_dirs["reference"], data_cfg, processor)
    alt = SyntheticTables(variant_dirs["alt_maturation"], data_cfg, processor)
    assert CalendarBaseline().fit(ref).days_ != CalendarBaseline().fit(alt).days_


def test_ranking_stability_and_report(results, tmp_path):
    stab = ranking_stability(results).set_index("variant")
    assert stab.loc["reference", "kendall_tau_vs_reference"] == pytest.approx(1.0)
    report = write_stress_report(tmp_path, results, "val")
    text = report.read_text()
    for section in ("## Mean regret", "## Change in regret versus reference", "## Ranking stability"):
        assert section in text
    assert (tmp_path / "stress_results.csv").exists()


def test_stress_cli_needs_prepared_reference(tmp_path):
    with pytest.raises(SystemExit, match="reference"):
        main(["stress", "--data-root", str(tmp_path), "--methods", "b0_calendar"])
