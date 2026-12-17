from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from mockdock import cli


@pytest.mark.unit
def test_cli_list_and_info(capsys):
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "CHK1" in out
    assert "VEGFR2" in out

    assert cli.main(["info", "CHK1"]) == 0
    info_out = capsys.readouterr().out
    assert "2R0U" in info_out
    assert "Reference Series Medians:" in info_out


@pytest.mark.unit
def test_cli_eval_and_aggregate(tmp_path: Path, capsys):
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    (run_dir / "status.json").write_text(
        json.dumps(
            {
                "benchmark": "ITK",
                "model": "test_clm",
                "fragment_smiles": "O=c1cccc[nH]1",
                "budget_total": 10,
                "budget_used": 2,
            }
        )
    )
    pl.DataFrame(
        {
            "smiles": ["O=c1ccc(C)c[nH]1", "CCO"],
            "original_smiles": ["O=c1ccc(C)c[nH]1", "CCO"],
            "docking_score": [-8.5, float("nan")],
            "norm_score": [0.5, 0.0],
            "reward_score": [0.5, 0.0],
            "valid_pose_found": [True, False],
            "skip_reason": [None, "failed_2d_match"],
            "oracle_call": [1, 2],
        }
    ).write_csv(run_dir / "results.csv")

    assert cli.main(["eval", str(run_dir), "--compare-ref", "--no-save"]) == 0
    eval_out = capsys.readouterr().out
    assert "mockdock Evaluation Summary: ITK" in eval_out

    out_dir = tmp_path / "agg_out"
    assert cli.main(["aggregate", str(tmp_path), "--output-dir", str(out_dir)]) == 0
    assert (out_dir / "runs.csv").exists()
    assert (out_dir / "summary_by_target.csv").exists()
