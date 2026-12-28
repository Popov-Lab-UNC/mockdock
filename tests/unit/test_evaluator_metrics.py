from __future__ import annotations

from pathlib import Path

import polars as pl

from mockdock import evaluator as evaluator_mod


def test_compute_metrics_generates_expected_keys(tmp_path: Path, monkeypatch):
    class _FakeLoader:
        def __init__(self, benchmark_name, scratch_dir=None):
            del benchmark_name, scratch_dir
            self.fragment_smiles = "c1ccccc1"

        @staticmethod
        def get_initial_compounds():
            return pl.DataFrame({"canonical_smiles": ["CC"]})

    class _PassAllFilters:
        @staticmethod
        def evaluate(mol):
            return {"pass": True, "rules_hit": [], "mw": 200, "logp": 2.0}

    monkeypatch.setattr(evaluator_mod, "BenchmarkLoader", _FakeLoader)
    monkeypatch.setattr(evaluator_mod, "MDFilters", lambda **kwargs: _PassAllFilters())

    df = pl.DataFrame(
        {
            "smiles": ["CCO", "CCN"],
            "original_smiles": ["CC", "CCN"],
            "norm_score": [0.3, 0.9],
            "reward_score": [0.3, 0.9],
            "skip_reason": [None, None],
            "valid_pose_found": [True, False],
        }
    )
    csv_path = tmp_path / "results.csv"
    df.write_csv(csv_path)

    ev = evaluator_mod.MDEvaluator.from_csv(csv_path, benchmark="CHK1")
    out = ev.compute_metrics(output_path=tmp_path / "metrics.json")
    assert "validity" in out
    assert "avg_top_1" in out
    assert "valid_pose_rate" in out
    assert out["avg_top_1"] >= out["avg_top_10"]

    # Check active medchem & yield metrics
    assert "fraction_medchem_pass" in out
    assert "fragment_adherence" in out
    assert "effective_yield_rate" in out
    assert "effective_medchem_pass" in out


def test_compute_metrics_deduplicates_unique_smiles(tmp_path: Path, monkeypatch):
    class _FakeLoader:
        def __init__(self, benchmark_name, scratch_dir=None):
            del benchmark_name, scratch_dir
            self.fragment_smiles = "c1ccccc1"

        @staticmethod
        def get_initial_compounds():
            return pl.DataFrame({"canonical_smiles": ["CC"]})

    class _PassAllFilters:
        @staticmethod
        def evaluate(mol):
            return {"pass": True, "rules_hit": [], "mw": 200, "logp": 2.0}

    monkeypatch.setattr(evaluator_mod, "BenchmarkLoader", _FakeLoader)
    monkeypatch.setattr(evaluator_mod, "MDFilters", lambda **kwargs: _PassAllFilters())

    # CCO is repeated 3 times with 0.9, CCN is 0.1
    df = pl.DataFrame(
        {
            "smiles": ["CCO", "CCO", "CCO", "CCN"],
            "original_smiles": ["CCO", "CCO", "CCO", "CCN"],
            "norm_score": [0.9, 0.9, 0.9, 0.1],
            "reward_score": [0.9, 0.9, 0.9, 0.1],
            "skip_reason": [None, None, None, None],
            "valid_pose_found": [True, True, True, True],
        }
    )
    csv_path = tmp_path / "results.csv"
    df.write_csv(csv_path)

    ev = evaluator_mod.MDEvaluator.from_csv(csv_path, benchmark="CHK1")
    out = ev.compute_metrics(output_path=tmp_path / "metrics.json")

    # With deduplication and zero-padding to k=10:
    # Top 2 unique are CCO (0.9) and CCN (0.1) -> avg_top_10 = (0.9 + 0.1 + 8 * 0.0) / 10 = 0.1
    assert out["avg_top_1"] == 0.9
    assert round(out["avg_top_10"], 4) == 0.1


def test_zero_valid_run_returns_none_for_conditional_metrics(tmp_path: Path, monkeypatch):
    class _FakeLoader:
        def __init__(self, benchmark_name, scratch_dir=None):
            del benchmark_name, scratch_dir
            self.fragment_smiles = "c1ccccc1"

        @staticmethod
        def get_initial_compounds():
            return pl.DataFrame({"canonical_smiles": ["CC"]})

    class _PassAllFilters:
        @staticmethod
        def evaluate(mol):
            return {"pass": True, "rules_hit": [], "mw": 200, "logp": 2.0}

    monkeypatch.setattr(evaluator_mod, "BenchmarkLoader", _FakeLoader)
    monkeypatch.setattr(evaluator_mod, "MDFilters", lambda **kwargs: _PassAllFilters())

    df = pl.DataFrame(
        {
            "smiles": ["INVALID_1", "INVALID_2"],
            "original_smiles": ["INVALID_1", "INVALID_2"],
            "norm_score": [0.0, 0.0],
            "reward_score": [0.0, 0.0],
            "skip_reason": ["invalid_molecule", "invalid_molecule"],
            "valid_pose_found": [False, False],
        }
    )
    csv_path = tmp_path / "results.csv"
    df.write_csv(csv_path)

    ev = evaluator_mod.MDEvaluator.from_csv(csv_path, benchmark="CHK1")
    report = ev.evaluate(compare_reference=False, output_path=tmp_path / "metrics.json")
    out = report.to_dict()

    # Unconditional rates stay 0.0
    assert out["validity"] == 0.0
    assert out["effective_yield_rate"] == 0.0
    # Conditional 0/0 rates return None (serialized as null/NaN)
    assert out["uniqueness"] is None
    assert out["fragment_adherence"] is None
    assert out["novelty"] is None
    assert out["fraction_medchem_pass"] is None
    assert out["effective_medchem_pass"] is None
    # Summary and JSON serialization must succeed with None values
    summary = report.summary()
    assert "N/A" in summary
    assert (tmp_path / "metrics.json").exists()
