from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import polars as pl
import pytest

from mockdock.scorers import (
    AiZynthFinderScorer,
    CallableQualityScorer,
    MolSkillScorer,
    RDKitQualityScorer,
    StoplightScorer,
    load_sidecar_scores,
    resolve_scorer,
    save_sidecar_scores,
)


@pytest.mark.unit
def test_rdkit_quality_scorer():
    scorer = RDKitQualityScorer()
    df = scorer.score(["CCO", "c1ccccc1"])
    assert len(df) == 2
    assert set(["smiles", "qed", "sa", "mw", "clogp"]).issubset(df.columns)
    assert df["qed"].null_count() == 0
    assert df["mw"].null_count() == 0


@pytest.mark.unit
def test_callable_scorer_and_resolve():
    scorer = resolve_scorer(("custom_prop", lambda smis: [float(len(s)) for s in smis]))
    assert isinstance(scorer, CallableQualityScorer)
    df = scorer.score(["CC", "CCCC"])
    assert df["custom_prop"].to_list() == [2.0, 4.0]

    with pytest.raises(ValueError, match="Unknown scorer"):
        resolve_scorer("nonexistent_scorer")


@pytest.mark.unit
def test_sidecar_score_roundtrip(tmp_path: Path):
    df = pl.DataFrame({"smiles": ["CCO", "CCN"], "molskill_score": [1.5, 2.5]})
    save_sidecar_scores(tmp_path, "scores_molskill.csv", df)
    loaded = load_sidecar_scores(tmp_path)
    assert "molskill" in loaded
    assert loaded["molskill"]["molskill_score"].to_list() == [1.5, 2.5]


@pytest.mark.unit
def test_molskill_subprocess_adapter():
    mock_proc = MagicMock(returncode=0, stdout=json.dumps({"scores": [3.2, -1.4]}), stderr="")
    with patch("mockdock.scorers.subprocess.run", return_value=mock_proc):
        scorer = MolSkillScorer(python_executable="/fake/python")
        df = scorer.score(["CCO", "CCN"])
    assert df["molskill_score"].to_list() == [3.2, -1.4]


@pytest.mark.unit
def test_stoplight_subprocess_adapter(tmp_path: Path):
    mock_proc = MagicMock(returncode=0, stdout=json.dumps({"scores": [0.42, 0.85]}), stderr="")
    with patch("mockdock.scorers.subprocess.run", return_value=mock_proc):
        scorer = StoplightScorer(stoplight_dir=tmp_path, python_executable="/fake/python")
        df = scorer.score(["CCO", "CCN"])
    assert df["stoplight_score"].to_list() == [0.42, 0.85]


@pytest.mark.unit
def test_aizynthfinder_subprocess_adapter(tmp_path: Path):
    cfg = tmp_path / "config.yml"
    cfg.write_text("search:\n  algorithm: mcts\n")
    mock_proc = MagicMock(
        returncode=0,
        stdout=json.dumps({"binary_scores": [1.0, 0.0], "state_scores": [0.95, 0.40]}),
        stderr="",
    )
    with patch("mockdock.scorers.subprocess.run", return_value=mock_proc):
        scorer = AiZynthFinderScorer(config_path=cfg, python_executable="/fake/python")
        df = scorer.score(["CCO", "CCN"])
    assert df["aizynthfinder_score"].to_list() == [1.0, 0.0]
    assert df["aizynthfinder_state_score"].to_list() == [0.95, 0.40]
