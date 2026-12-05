"""Final test report runner (milestone 9)."""

from __future__ import annotations

import pytest

from pytorch_agro.final import MARKER, run_final


@pytest.fixture
def plan(span):
    return {
        "data_root": str(span["dir"].parent),
        "reference": span["dir"].name,
        "variants": [span["dir"].name],
        "splits": ["test", "test_ood"],
        "methods": {
            "b0_calendar": {"kind": "baseline", "margin": 30.0, "variants": "all"},
            "b1_gdd": {"kind": "baseline", "margin": 20.0, "variants": "all"},
        },
    }


def test_final_scores_test_once_per_cohort(plan, processor, data_cfg, tmp_path):
    results = run_final(plan, processor, data_cfg, tmp_path, log=lambda _: None)
    assert set(results["split"]) == {"test", "test_ood"}
    scopes = set(results.loc[results["split"] == "test", "scope"])
    assert "all" in scopes and {"cohort A", "cohort B", "cohort C"} & scopes
    assert (tmp_path / MARKER).exists()
    assert (tmp_path / plan["reference"] / "test" / "b0_calendar" / "per_issue.parquet").exists()


def test_final_refuses_to_score_twice(plan, processor, data_cfg, tmp_path):
    run_final(plan, processor, data_cfg, tmp_path, only=["b0_calendar"], log=lambda _: None)
    with pytest.raises(RuntimeError, match="already scored"):
        run_final(plan, processor, data_cfg, tmp_path, only=["b0_calendar"], log=lambda _: None)
    run_final(plan, processor, data_cfg, tmp_path, only=["b0_calendar"], force=True, log=lambda _: None)
