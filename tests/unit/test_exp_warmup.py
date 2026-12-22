"""Unit tests for unified initial-compound warm-up helpers in exps/."""

from __future__ import annotations

import pathlib
import sys

import pytest

from mockdock.loader import BenchmarkLoader

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPS_ROOT = REPO_ROOT / "exps"
if str(EXPS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPS_ROOT))

from common.warmup import select_initial_compounds  # noqa: E402
from libinvent.run import _prepare_libinvent_tl_pairs  # noqa: E402


class _DummyOracle:
    def __init__(self, benchmark: str):
        self._loader = BenchmarkLoader(benchmark)
        self.score_called = False

    def get_initial_compounds(self):
        return self._loader.get_initial_compounds()

    def score(self, smiles_list):
        self.score_called = True
        return {s: 0.5 for s in smiles_list}


@pytest.mark.parametrize("bm", BenchmarkLoader.list_benchmarks())
def test_select_initial_compounds_all_benchmarks(bm, tmp_path):
    oracle = _DummyOracle(bm)
    selected = select_initial_compounds(oracle, n_warmup=25, output_dir=tmp_path)

    assert len(selected) > 0
    assert not oracle.score_called, "Should use pre-computed scores without calling oracle.score()"
    # Strictly positive and sorted descending
    scores = [sc for _, sc in selected]
    assert all(sc > 0.0 for sc in scores)
    assert scores == sorted(scores, reverse=True)
    # Audit CSV written
    csv_path = tmp_path / "initial_compounds_warmup.csv"
    assert csv_path.exists()
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "smiles,score"
    assert len(lines) == len(selected) + 1


def test_select_initial_compounds_zero_and_cap(tmp_path):
    oracle = _DummyOracle("PptT")
    assert select_initial_compounds(oracle, n_warmup=0, output_dir=tmp_path) == []
    assert not (tmp_path / "initial_compounds_warmup.csv").exists()

    capped = select_initial_compounds(oracle, n_warmup=3, output_dir=tmp_path)
    assert len(capped) == 3


@pytest.mark.parametrize(
    "bm,expect_nonempty",
    [
        ("CHK1", True),
        ("DPP4", False),  # Two attachment points on same atom -> rejected by REINVENT4 LibINVENT TL
        ("ITK", True),
        ("PEPCK", True),
        ("PptT", True),
        ("VEGFR2", True),
        ("TTK", False),  # Fused ring across attachment points -> standard decomposition yields 0
    ],
)
def test_prepare_libinvent_tl_pairs(bm, expect_nonempty):
    loader = BenchmarkLoader(bm)
    scaffold = loader.libinvent_scaffold_with_dummies or loader.fragment_smiles_with_dummies
    oracle = _DummyOracle(bm)
    warmup = select_initial_compounds(oracle, n_warmup=25)
    pairs = _prepare_libinvent_tl_pairs(warmup, scaffold)

    if expect_nonempty:
        assert len(pairs) > 0
        for scaf_smi, dec_smi in pairs:
            assert "[*]" in scaf_smi
            assert "*" in dec_smi
            assert "[*]" not in dec_smi
            n_attach = scaf_smi.count("[*]")
            n_decs = len(dec_smi.split("|"))
            assert n_attach == n_decs
    else:
        assert pairs == []
