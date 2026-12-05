"""Fruit-drop sensitivity analysis and data without fruit counts (ARCH.md §6, milestone 7c)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pytorch_agro.data.dataset import SyntheticTables
from pytorch_agro.data.normalize import Normalizer
from pytorch_agro.models.curve_baseline import CurveBaseline
from pytorch_agro.sensitivity import run_retention_sensitivity, scale_drop

from .conftest import SPAN


def test_normalizer_handles_fully_missing_columns():
    x = np.array([[1.0, np.nan], [3.0, np.nan], [np.nan, np.nan]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean, std = Normalizer._stats(x)
    np.testing.assert_allclose(mean, [2.0, 0.0])
    np.testing.assert_allclose(std, [1.0, 1.0])


def test_scale_drop_changes_only_the_copy(tables):
    b3 = CurveBaseline().fit(tables)
    before = {v: vc.r.copy() for v, vc in b3.curves_.items()}
    faster = scale_drop(b3, 2.0)
    for v, vc in b3.curves_.items():
        np.testing.assert_array_equal(vc.r, before[v])
        np.testing.assert_allclose(faster.curves_[v].r[:2], 2.0 * before[v][:2])
        np.testing.assert_array_equal(faster.curves_[v].r[2:], before[v][2:])
    G = np.linspace(0, 5000, 481)
    vc = next(iter(b3.curves_))
    slow = b3.curves_[vc].retention(G, np.zeros(6))
    fast = faster.curves_[vc].retention(G, np.zeros(6))
    assert np.all(fast <= slow + 1e-12) and fast[-1] < slow[-1]


@pytest.mark.slow
def test_sensitivity_on_data_without_counts(make_dataset, data_cfg, processor):
    d = make_dataset("no_retention", SPAN, name="span_no_retention")
    assert d["samples"]["fruit_count_mean"].isna().all()
    tables = SyntheticTables(d["dir"], data_cfg, processor)
    summary, per_issue = run_retention_sensitivity(tables, processor, (0.5, 1.0, 2.0), log=lambda _: None)
    s = summary.set_index("drop_factor")
    assert s.loc[1.0, "share_moved_over_7_days"] == 0.0 and s.loc[1.0, "mean_shift_days"] == 0.0
    # faster fruit drop makes the method harvest earlier, slower drop later
    assert s.loc[2.0, "mean_shift_days"] <= 0.0 <= s.loc[0.5, "mean_shift_days"]
    assert len(per_issue) == (tables.issues["split"] == "val").sum()
