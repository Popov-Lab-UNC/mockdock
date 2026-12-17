from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from mockdock import EvaluationReport, MDEvaluator


@pytest.mark.unit
@pytest.mark.parametrize(
    ("benchmark", "expected_rows"),
    [
        ("CHK1", 44),
        ("DPP4", 36),
        ("ITK", 22),
        ("PEPCK", 21),
        ("PptT", 60),
        ("TTK", 25),
        ("VEGFR2", 24),
    ],
)
def test_bundled_full_reference_metrics_all_benchmarks(benchmark: str, expected_rows: int):
    ref_df = MDEvaluator.compute_reference_metrics(benchmark)
    assert len(ref_df) == expected_rows
    for col in (
        "smiles",
        "qed",
        "sa",
        "mw",
        "clogp",
        "molskill_score",
        "stoplight_score",
        "aizynthfinder_score",
        "aizynthfinder_state_score",
    ):
        assert col in ref_df.columns
        assert ref_df[col].null_count() == 0


def _make_synthetic_run(run_dir: Path, benchmark: str = "ITK", model: str = "demo_model") -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    # ITK fragment: O=c1cccc[nH]1
    frag = "O=c1cccc[nH]1"
    status = {
        "schema_version": 1,
        "benchmark": benchmark,
        "model": model,
        "fragment_smiles": frag,
        "budget_total": 20,
        "budget_used": 15,
    }
    (run_dir / "status.json").write_text(json.dumps(status))

    # 12 novel fragment-containing molecules + 3 non-fragment molecules
    smiles = [f"O=c1ccc({'C' * i})c[nH]1" for i in range(1, 13)] + ["CCO", "CCN", "INVALID_SMILES"]
    rows = []
    for idx, s in enumerate(smiles, start=1):
        is_frag = idx <= 12
        rows.append(
            {
                "smiles": s,
                "original_smiles": s,
                "docking_score": -8.0 - 0.1 * idx if is_frag else float("nan"),
                "norm_score": 0.4 + 0.06 * idx if is_frag else 0.0,
                "reward_score": min(1.0, 0.4 + 0.06 * idx) if is_frag else 0.0,
                "valid_pose_found": is_frag,
                "skip_reason": None
                if is_frag
                else ("invalid_molecule" if s == "INVALID_SMILES" else "failed_2d_match"),
                "oracle_call": idx,
            }
        )
    pl.DataFrame(rows).write_csv(run_dir / "results.csv")


@pytest.mark.unit
def test_evaluate_report_and_reference_comparison(tmp_path: Path):
    run_dir = tmp_path / "run_1"
    _make_synthetic_run(run_dir)

    ev = MDEvaluator(run_dir)
    report = ev.evaluate(compare_reference=True, min_samples=10, save=False)
    assert isinstance(report, EvaluationReport)
    assert report.sampling["n_effective_yield"] == 12
    assert report.optimization["avg_top_10"] is not None
    assert report.optimization["avg_top_10_uncapped"] >= report.optimization["avg_top_10"]
    assert report.optimization["auc_top_10"] > 0.0
    assert report.chemical_quality["eyr_mean_qed"] is not None
    assert report.reference_comparison is not None
    assert "cliffs_delta" in report.reference_comparison.columns
    assert "QED" in report.summary()


@pytest.mark.unit
def test_aggregate_multiple_replicates(tmp_path: Path):
    _make_synthetic_run(tmp_path / "seed1" / "ITK", benchmark="ITK", model="modelA")
    _make_synthetic_run(tmp_path / "seed2" / "ITK", benchmark="ITK", model="modelA")

    suite = MDEvaluator.aggregate([tmp_path], compare_reference=True, min_samples=10)
    assert len(suite["runs"]) == 2
    assert len(suite["summary_by_target"]) == 1
    assert suite["summary_by_target"]["n_runs"][0] == 2
    assert len(suite["macro_summary"]) == 1
    assert not suite["quality_vs_reference"].is_empty()
