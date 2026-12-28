# src/mockdock/evaluator.py
"""
MDEvaluator — post-hoc metric computation for mockdock benchmark runs.

Supports all three metric families from the MOCKDOCK paper:

1. Sampling metrics (Validity, Uniqueness, Fragment-adherence, Novelty, EYR, MedChem Pass Rate, Diversity)
2. Optimization metrics (Avg Top-1/10/100 capped & uncapped, AUC Top-10/100, Valid Pose Rate)
3. Chemical quality metrics (QED, SA, MW, cLogP, optional MolSkill/STOPLIGHT/AiZynthFinder)
   and statistical comparisons (Cliff's Delta, Wasserstein W1, KS, MWU) vs. experimental reference series.

Usage (CLI):
    mockdock eval ./my_run [--budget 500] [--compare-ref] [--output eval_metrics.json]
    python -m mockdock.evaluator ./my_run [--budget 500] [--output eval_metrics.json]

Usage (Python API):
    from mockdock import MDEvaluator
    ev = MDEvaluator("./my_run")
    report = ev.evaluate(compare_reference=True)
    print(report.summary())
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem import QED, Descriptors

from .filters import MDFilters
from .loader import BenchmarkLoader
from .metrics import (
    QUALITY_METRIC_MAP,
    QUALITY_METRIC_SPECS,
    auc_top_k,
    compute_distribution_comparison,
    compute_morgan_fingerprints,
    novelty,
    running_top_k_curve,
    scaffold_diversity,
    snn,
    snn_from_fps,
    tanimoto_diversity,
    tanimoto_diversity_from_fps,
)
from .scorers import (
    QualityScorer,
    calculate_sa_score,
    load_sidecar_scores,
    resolve_scorer,
    save_sidecar_scores,
)
from .utils import get_robust_match

METRIC_DESCRIPTIONS = {
    "validity": "Fraction of generated SMILES that parse into valid RDKit molecules.",
    "uniqueness": "Fraction of valid molecules that are structurally distinct.",
    "internal_diversity": "Average pairwise Tanimoto distance among unique valid molecules.",
    "scaffold_diversity": "Fraction of unique Murcko scaffolds among unique valid molecules.",
    "mean_qed": "Mean quantitative estimate of drug-likeness (QED) of unique valid molecules.",
    "mean_sa": "Mean synthetic accessibility score of unique valid molecules (1=easy, 10=hard; null if sascorer unavailable).",
    "eyr_mean_qed": "Mean QED of Effective Yield Rate (EYR) molecules.",
    "eyr_mean_sa": "Mean SA score of Effective Yield Rate (EYR) molecules.",
    "eyr_mean_mw": "Mean molecular weight (Da) of Effective Yield Rate (EYR) molecules.",
    "eyr_mean_clogp": "Mean cLogP of Effective Yield Rate (EYR) molecules.",
    "fragment_adherence": "Fraction of unique valid molecules containing the required 2D fragment.",
    "novelty": "Fraction of unique valid molecules not in the model-visible initial compounds.",
    "snn": "Avg max Tanimoto similarity between unique valid molecules and initial compounds.",
    "fraction_medchem_pass": "Fraction of unique valid fragment-containing molecules passing PAINS/BMS alerts and physchem bounds.",
    "effective_yield_rate": "Fraction of all generated molecules that are valid, unique, novel, and contain the 2D fragment.",
    "effective_medchem_pass": "Fraction of Effective Yield Rate molecules passing PAINS/BMS alerts and physchem bounds.",
    "avg_top_1": "Reward score of the single best-scoring molecule (zero-padded; null if budget < 1).",
    "avg_top_10": "Mean reward score of the 10 best-scoring unique molecules (zero-padded; null if budget < 10).",
    "avg_top_100": "Mean reward score of the 100 best-scoring unique molecules (zero-padded; null if budget < 100).",
    "auc_top_10": "AUC of running top-10 reward curve over cumulative oracle calls for unique molecules.",
    "auc_top_100": "AUC of running top-100 reward curve over cumulative oracle calls for unique molecules.",
    "avg_top_1_uncapped": "Uncapped normalized score (floored at 0) of the best-scoring unique molecule.",
    "avg_top_10_uncapped": "Mean uncapped normalized score (floored at 0) of the top-10 unique molecules.",
    "avg_top_100_uncapped": "Mean uncapped normalized score (floored at 0) of the top-100 unique molecules.",
    "auc_top_10_uncapped": "AUC of running top-10 uncapped normalized score curve over cumulative oracle calls.",
    "valid_pose_rate": "Fraction of docked molecules with a pose within the RMSD threshold.",
    "best_docking_score": "Best (most negative) valid docking energy (kcal/mol) observed in the run.",
}


@dataclass
class _PreparedRun:
    """Single-pass parsed representation of an evaluated run DataFrame."""

    df: pl.DataFrame
    smiles_col: str
    generated_raw: list[Any]
    valid_smiles: list[str]
    unique_smiles: list[str]
    mol_map: dict[str, Chem.Mol]
    unique_mols: list[Chem.Mol]
    ref_smiles_canonical: set[str]
    frag_passing_set: set[str]
    novel_unique_smiles: list[str]
    eyr_set: set[str]
    filter_results: list[dict[str, Any]]


@dataclass
class EvaluationReport:
    """Structured evaluation report covering sampling, optimization, and chemical quality."""

    benchmark: str
    model: str | None
    budget_total: int | None
    evaluated_budget: int | None
    n_evaluated_rows: int
    sampling: dict[str, Any]
    optimization: dict[str, Any]
    chemical_quality: dict[str, Any]
    reference_comparison: pl.DataFrame | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary with flat top-level keys plus grouped sections."""
        flat: dict[str, Any] = {
            "benchmark": self.benchmark,
            "model": self.model,
            "budget_total": self.budget_total,
            "evaluated_budget": self.evaluated_budget,
            "n_evaluated_rows": self.n_evaluated_rows,
        }
        flat.update(self.sampling)
        flat.update(self.optimization)
        flat.update(self.chemical_quality)
        flat["sampling"] = dict(self.sampling)
        flat["optimization"] = dict(self.optimization)
        flat["chemical_quality"] = dict(self.chemical_quality)
        if self.reference_comparison is not None:
            flat["reference_comparison"] = self.reference_comparison.to_dicts()
        flat["descriptions"] = METRIC_DESCRIPTIONS
        return flat

    def to_json(self, output_path: str | Path) -> Path:
        """Write the report to a JSON file."""
        out = Path(output_path)
        with open(out, "w") as f:
            json.dump(self.to_dict(), f, indent=2, allow_nan=False)
        return out

    def summary(self) -> str:
        """Format the report into a readable paper-aligned summary table."""

        def _fmt(val: Any, fmt_str: str = ".3f") -> str:
            if val is None:
                return "N/A"
            if isinstance(val, float) and np.isnan(val):
                return "N/A"
            return f"{val:{fmt_str}}"

        s = self.sampling
        o = self.optimization
        q = self.chemical_quality

        lines = [
            "===========================================================",
            f" mockdock Evaluation Summary: {self.benchmark}",
            "===========================================================",
            f" Model:               {self.model or 'N/A'}",
            f" Budget Total:        {self.budget_total if self.budget_total is not None else 'N/A'}",
            f" Evaluated Budget:    {self.evaluated_budget if self.evaluated_budget is not None else 'N/A'}",
            f" Evaluated Rows:      {self.n_evaluated_rows}",
            "-----------------------------------------------------------",
            " Sampling Metrics:",
            f"   Validity:          {_fmt(s.get('validity'), '.1%')}",
            f"   Uniqueness:        {_fmt(s.get('uniqueness'), '.1%')}",
            f"   Fragment Adherence:{_fmt(s.get('fragment_adherence'), '.1%')}",
            f"   Novelty:           {_fmt(s.get('novelty'), '.1%')}",
            f"   Effective Yield:   {_fmt(s.get('effective_yield_rate'), '.1%')} (n={s.get('n_effective_yield', 0)})",
            f"   MedChem Pass (EYR):{_fmt(s.get('effective_medchem_pass'), '.1%')}",
            f"   Internal Diversity:{_fmt(s.get('internal_diversity'), '.3f')}",
            f"   Scaffold Diversity:{_fmt(s.get('scaffold_diversity'), '.3f')}",
            f"   SNN:               {_fmt(s.get('snn'), '.3f')}",
            "-----------------------------------------------------------",
            " Optimization & Docking Metrics:",
            f"   Avg Top 1:         {_fmt(o.get('avg_top_1'))}",
            f"   Avg Top 10:        {_fmt(o.get('avg_top_10'))}",
            f"   Avg Top 100:       {_fmt(o.get('avg_top_100'))}",
            f"   AUC Top 10:        {_fmt(o.get('auc_top_10'))}",
            f"   AUC Top 100:       {_fmt(o.get('auc_top_100'))}",
            f"   Valid Pose Rate:   {o.get('valid_pose_rate', 0.0):.1%}",
            f"   Best Docking:      {_fmt(o.get('best_docking_score'), '.2f')} kcal/mol",
            "-----------------------------------------------------------",
            " Chemical Quality (EYR Set):",
            f"   Mean QED:          {_fmt(q.get('eyr_mean_qed'))}",
            f"   Mean SA:           {_fmt(q.get('eyr_mean_sa'), '.2f')}",
            f"   Mean MW:           {_fmt(q.get('eyr_mean_mw'), '.1f')} Da",
            f"   Mean cLogP:        {_fmt(q.get('eyr_mean_clogp'), '.2f')}",
        ]
        if q.get("eyr_mean_molskill_score") is not None:
            lines.append(f"   Mean MolSkill:     {_fmt(q.get('eyr_mean_molskill_score'), '.2f')}")
        if q.get("eyr_mean_stoplight_score") is not None:
            lines.append(f"   Mean STOPLIGHT:    {_fmt(q.get('eyr_mean_stoplight_score'), '.3f')}")
        if q.get("eyr_mean_aizynthfinder_state_score") is not None:
            lines.append(
                f"   Mean AiZynth:      {_fmt(q.get('eyr_mean_aizynthfinder_state_score'), '.3f')}"
            )

        if self.reference_comparison is not None and not self.reference_comparison.is_empty():
            lines.append("-----------------------------------------------------------")
            lines.append(" vs. Experimental Reference Series (Cliff's Delta):")
            for row in self.reference_comparison.iter_rows(named=True):
                label = row["metric_label"]
                arrow = "↑" if row["higher_is_better"] else "↓"
                delta = row.get("cliffs_delta")
                w1 = row.get("wasserstein_dist")
                if row.get("insufficient_sample") or delta is None:
                    lines.append(f"   {label} ({arrow}): insufficient samples (n={row['n_gen']})")
                else:
                    sign = "+" if delta > 0 else ""
                    lines.append(
                        f"   {label:14s} ({arrow}): delta={sign}{delta:.2f} | W1={w1:.3f} (n={row['n_gen']})"
                    )

        lines.append("===========================================================")
        return "\n".join(lines)


class MDEvaluator:
    """
    Post-hoc evaluator for mockdock benchmark runs.

    Reads benchmark metadata and execution logs directly from an MDOracle run directory
    (or external CSV via ``MDEvaluator.from_csv``). Safe and fast to run on CPU-only nodes.
    """

    def __init__(
        self,
        run_dir: str | Path,
        *,
        budget: int | None = None,
        model: str | None = None,
        scratch_dir: Path | str | None = None,
        max_tanimoto_samples: int = 1000,
        seed: int = 42,
    ):
        target_path = Path(run_dir).resolve()
        if target_path.is_file() and (target_path.parent / "status.json").exists():
            target_path = target_path.parent

        status_file = target_path / "status.json"
        if not status_file.exists():
            raise FileNotFoundError(
                f"Run directory '{target_path}' does not contain 'status.json'. "
                f"An MDOracle run directory containing status.json is required. "
                f"If you are evaluating an external CSV, use MDEvaluator.from_csv(...) instead."
            )

        with open(status_file) as f:
            self._status = json.load(f)

        self.run_dir: Path | None = target_path
        self._csv_path: Path | None = target_path / "results.csv"

        self.benchmark_name: str = self._status.get("benchmark", "")
        if not self.benchmark_name:
            raise ValueError(f"Invalid status.json in '{target_path}': missing 'benchmark' field.")

        self._model: str | None = model if model is not None else self._status.get("model")
        self.budget_total: int | None = self._status.get("budget_total")

        if budget is not None:
            if budget <= 0:
                raise ValueError(f"budget must be a positive integer, got {budget}")
            self.budget: int | None = budget
        else:
            self.budget = None

        self.scratch_dir: Path | None = (
            Path(scratch_dir).resolve() if scratch_dir is not None else None
        )
        self._loader = BenchmarkLoader(self.benchmark_name, scratch_dir=self.scratch_dir)
        self._filters = MDFilters(active_rulesets=["PAINS", "BMS"])

        if self._status.get("fragment_smiles"):
            self.fragment_smiles: str = self._status["fragment_smiles"]
        elif hasattr(self._loader, "get_fragment_smiles"):
            self.fragment_smiles = self._loader.get_fragment_smiles(self._model)
        else:
            self.fragment_smiles = getattr(self._loader, "fragment_smiles", "")

        self.max_tanimoto_samples: int = max_tanimoto_samples
        self.seed: int = seed

    @classmethod
    def from_oracle(cls, oracle, **kwargs) -> MDEvaluator:
        """Instantiate MDEvaluator directly from a live MDOracle session."""
        return cls(oracle.run_dir, **kwargs)

    @classmethod
    def from_csv(
        cls,
        results_csv: str | Path | None,
        benchmark: str,
        *,
        budget: int | None = None,
        model: str | None = None,
        fragment_smiles: str | None = None,
        scratch_dir: Path | str | None = None,
        max_tanimoto_samples: int = 1000,
        seed: int = 42,
    ) -> MDEvaluator:
        """Instantiate MDEvaluator for an external CSV without requiring status.json."""
        if results_csv is not None:
            csv_path = Path(results_csv).resolve()
            if not csv_path.exists():
                raise FileNotFoundError(f"Results CSV not found: {csv_path}")
        else:
            csv_path = None

        if budget is not None and budget <= 0:
            raise ValueError(f"budget must be a positive integer, got {budget}")

        obj = cls.__new__(cls)
        obj.run_dir = csv_path.parent if csv_path is not None else None
        obj._status = {}
        obj._csv_path = csv_path
        obj.benchmark_name = benchmark
        obj._model = model
        obj.budget_total = budget
        obj.budget = budget
        obj.scratch_dir = Path(scratch_dir).resolve() if scratch_dir is not None else None
        obj._loader = BenchmarkLoader(benchmark, scratch_dir=obj.scratch_dir)
        obj._filters = MDFilters(active_rulesets=["PAINS", "BMS"])

        if fragment_smiles is not None:
            obj.fragment_smiles = fragment_smiles
        elif hasattr(obj._loader, "get_fragment_smiles"):
            obj.fragment_smiles = obj._loader.get_fragment_smiles(model)
        else:
            obj.fragment_smiles = getattr(obj._loader, "fragment_smiles", "")

        obj.max_tanimoto_samples = max_tanimoto_samples
        obj.seed = seed
        return obj

    @classmethod
    def compute_reference_metrics(
        cls,
        benchmark: str,
        *,
        subset: str = "all",
        scratch_dir: Path | str | None = None,
    ) -> pl.DataFrame:
        """
        Return baseline reference compound properties for a benchmark.

        For the 7 bundled benchmarks, returns pre-computed full-series metrics including
        ``smiles, qed, sa, mw, clogp, molskill_score, stoplight_score, aizynthfinder_score,
        aizynthfinder_state_score``. Falls back to computing RDKit metrics on the fly for
        custom benchmarks.

        Args:
            benchmark: Benchmark name (e.g. ``"CHK1"``).
            subset: ``"all"`` (default, full experimental reference series used in Paper Sec 4.4),
                ``"initial"`` (bottom 25% model-visible set), or ``"validation"`` (top 75%).
            scratch_dir: Optional custom cache directory.
        """
        loader = BenchmarkLoader(benchmark, scratch_dir=scratch_dir)

        if subset == "all":
            bundled = loader.get_reference_scores()
            if not bundled.is_empty():
                return bundled
            compounds_df, _, _ = loader.get_full_data_and_threshold()
        elif subset == "initial":
            compounds_df = loader.get_initial_compounds()
        elif subset == "validation":
            compounds_df = loader.get_validation_compounds()
        else:
            raise ValueError(f"subset must be 'all', 'initial', or 'validation', got {subset!r}")

        if compounds_df.is_empty():
            return pl.DataFrame(
                schema={
                    "smiles": pl.Utf8,
                    "qed": pl.Float64,
                    "sa": pl.Float64,
                    "mw": pl.Float64,
                    "clogp": pl.Float64,
                }
            )

        col = "canonical_smiles" if "canonical_smiles" in compounds_df.columns else "smiles"
        rows = []
        seen = set()
        for s in compounds_df[col].to_list():
            mol = Chem.MolFromSmiles(str(s))
            if mol is None:
                continue
            can = Chem.MolToSmiles(mol)
            if can in seen:
                continue
            seen.add(can)
            rows.append(
                {
                    "smiles": can,
                    "qed": float(QED.qed(mol)),
                    "sa": cls._sa_score(mol),
                    "mw": float(Descriptors.MolWt(mol)),
                    "clogp": float(Descriptors.MolLogP(mol)),
                }
            )

        if not rows:
            return pl.DataFrame(
                schema={
                    "smiles": pl.Utf8,
                    "qed": pl.Float64,
                    "sa": pl.Float64,
                    "mw": pl.Float64,
                    "clogp": pl.Float64,
                }
            )

        df = pl.DataFrame(rows)
        # Join bundled pre-computed scores if requesting a subset of a bundled benchmark
        bundled = loader.get_reference_scores()
        if not bundled.is_empty():
            extra_cols = [c for c in bundled.columns if c != "smiles" and c not in df.columns]
            if extra_cols:
                df = df.join(bundled.select(["smiles", *extra_cols]), on="smiles", how="left")
        return df

    # ── Loading & Single-Pass Preparation ─────────────────────────────────────

    def load_results(self, budget: int | None = None) -> pl.DataFrame:
        """
        Load and filter results from results.csv.

        Filters out uncounted / budget_exhausted rows and slices to effective_budget.
        """
        if self._csv_path is None or not self._csv_path.exists():
            dir_str = f" in {self.run_dir}" if self.run_dir else ""
            raise FileNotFoundError(
                f"No results.csv found{dir_str}. Has oracle.score() been run yet?"
            )

        df = pl.read_csv(self._csv_path)

        if "oracle_call" in df.columns:
            df = df.filter(pl.col("oracle_call").is_not_null())
        elif "skip_reason" in df.columns:
            df = df.filter(
                pl.col("skip_reason").is_null() | (pl.col("skip_reason") != "budget_exhausted")
            )

        effective_budget = budget if budget is not None else self.budget
        if effective_budget is not None:
            if effective_budget <= 0:
                raise ValueError(f"budget must be a positive integer, got {effective_budget}")
            df = df.head(effective_budget)

        return df

    def _prepare_run(self, df: pl.DataFrame) -> _PreparedRun:
        """Parse and canonicalize SMILES once, computing fragment/novelty/MedChem masks."""
        ref_smiles_df = self._loader.get_initial_compounds()
        ref_smiles: set[str] = set()
        if not ref_smiles_df.is_empty():
            col = "canonical_smiles" if "canonical_smiles" in ref_smiles_df.columns else "smiles"
            ref_smiles = set(ref_smiles_df[col].to_list())
        ref_smiles_canonical = self._canonicalize_smiles_set(ref_smiles)

        smiles_col = "smiles" if "smiles" in df.columns else "original_smiles"
        generated_raw = (
            df[smiles_col].to_list() if not df.is_empty() and smiles_col in df.columns else []
        )

        valid_smiles: list[str] = []
        mol_map: dict[str, Chem.Mol] = {}
        for generated_s in generated_raw:
            gen_mol = Chem.MolFromSmiles(str(generated_s))
            if gen_mol is None:
                continue
            generated_canonical = Chem.MolToSmiles(gen_mol)
            if generated_canonical not in mol_map:
                mol_map[generated_canonical] = gen_mol
            valid_smiles.append(generated_canonical)

        unique_smiles = list(mol_map.keys())
        unique_mols = [mol_map[s] for s in unique_smiles]
        frag_passing_set = self._fragment_passing_set_mols(mol_map, self.fragment_smiles)
        novel_unique_smiles = [s for s in unique_smiles if s not in ref_smiles_canonical]
        eyr_set = {s for s in novel_unique_smiles if s in frag_passing_set}
        filter_results = [self._filters.evaluate(m) for m in unique_mols]

        return _PreparedRun(
            df=df,
            smiles_col=smiles_col,
            generated_raw=generated_raw,
            valid_smiles=valid_smiles,
            unique_smiles=unique_smiles,
            mol_map=mol_map,
            unique_mols=unique_mols,
            ref_smiles_canonical=ref_smiles_canonical,
            frag_passing_set=frag_passing_set,
            novel_unique_smiles=novel_unique_smiles,
            eyr_set=eyr_set,
            filter_results=filter_results,
        )

    # ── Category-Specific Metric Methods ──────────────────────────────────────

    def _sampling_from_prepared(self, prep: _PreparedRun) -> dict[str, Any]:
        unique_fps = compute_morgan_fingerprints(prep.unique_mols)
        ref_mols = [Chem.MolFromSmiles(s) for s in prep.ref_smiles_canonical]
        ref_fps = compute_morgan_fingerprints([m for m in ref_mols if m is not None])

        frag_pass_results = [
            r for s, r in zip(prep.unique_smiles, prep.filter_results) if s in prep.frag_passing_set
        ]
        eyr_results = [
            r for s, r in zip(prep.unique_smiles, prep.filter_results) if s in prep.eyr_set
        ]

        return {
            "n_generated": len(prep.generated_raw),
            "n_valid": len(prep.valid_smiles),
            "n_unique": len(prep.unique_smiles),
            "n_fragment_adherent": len(prep.frag_passing_set),
            "n_novel": len(prep.novel_unique_smiles),
            "n_effective_yield": len(prep.eyr_set),
            "validity": len(prep.valid_smiles) / max(len(prep.generated_raw), 1),
            "uniqueness": (
                len(prep.unique_smiles) / len(prep.valid_smiles) if prep.valid_smiles else None
            ),
            "fragment_adherence": (
                len(prep.frag_passing_set) / len(prep.unique_smiles) if prep.unique_smiles else None
            ),
            "novelty": novelty(prep.unique_smiles, prep.ref_smiles_canonical),
            "effective_yield_rate": len(prep.eyr_set) / max(len(prep.generated_raw), 1),
            "effective_medchem_pass": (
                sum(1 for r in eyr_results if r["pass"]) / len(eyr_results) if eyr_results else None
            ),
            "fraction_medchem_pass": (
                sum(1 for r in frag_pass_results if r["pass"]) / len(frag_pass_results)
                if frag_pass_results
                else None
            ),
            "internal_diversity": tanimoto_diversity_from_fps(
                unique_fps, max_samples=self.max_tanimoto_samples, seed=self.seed
            ),
            "scaffold_diversity": scaffold_diversity(prep.unique_smiles),
            "snn": snn_from_fps(unique_fps, ref_fps),
        }

    def compute_sampling_metrics(self, budget: int | None = None) -> dict[str, Any]:
        """Compute Paper Section 4.2 sampling & diversity metrics."""
        effective_budget = budget if budget is not None else self.budget
        df = self.load_results(budget=effective_budget)
        prep = self._prepare_run(df)
        return self._sampling_from_prepared(prep)

    def _optimization_from_df(
        self, df: pl.DataFrame, smiles_col: str, effective_budget: int | None
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}

        if not df.is_empty():
            scored_df = (
                df.filter(pl.col("skip_reason").is_null()) if "skip_reason" in df.columns else df
            )
            if not scored_df.is_empty() and "reward_score" in scored_df.columns:
                unique_scored = (
                    scored_df.sort("reward_score", descending=True)
                    .unique(subset=[smiles_col], keep="first")
                    .sort("reward_score", descending=True)
                )
                top_scores = unique_scored["reward_score"].to_list()
            else:
                top_scores = []

            if not scored_df.is_empty() and "norm_score" in scored_df.columns:
                unique_uncapped = (
                    scored_df.sort("norm_score", descending=True)
                    .unique(subset=[smiles_col], keep="first")
                    .sort("norm_score", descending=True)
                )
                top_uncapped = [
                    max(float(v), 0.0)
                    for v in unique_uncapped["norm_score"].to_list()
                    if v is not None and not np.isnan(v)
                ]
            else:
                top_uncapped = []
        else:
            top_scores = []
            top_uncapped = []

        for k in (1, 10, 100):
            if effective_budget is not None and effective_budget < k:
                out[f"avg_top_{k}"] = None
                out[f"avg_top_{k}_uncapped"] = None
            else:
                padded = (top_scores + [0.0] * k)[:k]
                out[f"avg_top_{k}"] = float(sum(padded) / k)
                if "norm_score" in df.columns:
                    padded_u = (top_uncapped + [0.0] * k)[:k]
                    out[f"avg_top_{k}_uncapped"] = float(sum(padded_u) / k)
                else:
                    out[f"avg_top_{k}_uncapped"] = None

        out["auc_top_10"] = auc_top_k(
            df, k=10, effective_budget=effective_budget, score_col="reward_score"
        )
        out["auc_top_100"] = auc_top_k(
            df, k=100, effective_budget=effective_budget, score_col="reward_score"
        )
        out["auc_top_10_uncapped"] = (
            auc_top_k(df, k=10, effective_budget=effective_budget, score_col="norm_score")
            if "norm_score" in df.columns
            else None
        )

        # valid_pose_rate denominator: all docked molecules (skip_reason is null or failed_rmsd)
        if not df.is_empty() and "valid_pose_found" in df.columns:
            if "skip_reason" in df.columns:
                docked_df = df.filter(
                    pl.col("skip_reason").is_null() | (pl.col("skip_reason") == "failed_rmsd")
                )
            else:
                docked_df = df
            out["n_docked"] = len(docked_df)
            if not docked_df.is_empty():
                out["valid_pose_rate"] = float(
                    len(docked_df.filter(pl.col("valid_pose_found"))) / len(docked_df)
                )
            else:
                out["valid_pose_rate"] = 0.0
        else:
            out["n_docked"] = 0
            out["valid_pose_rate"] = 0.0

        # Best valid docking energy (kcal/mol)
        if not df.is_empty() and "docking_score" in df.columns:
            valid_dock = df.filter(
                pl.col("docking_score").is_not_null() & pl.col("docking_score").is_not_nan()
            )
            if "skip_reason" in valid_dock.columns:
                valid_dock = valid_dock.filter(pl.col("skip_reason").is_null())
            out["best_docking_score"] = (
                float(valid_dock["docking_score"].min()) if not valid_dock.is_empty() else None
            )
        else:
            out["best_docking_score"] = None

        return out

    def compute_optimization_metrics(self, budget: int | None = None) -> dict[str, Any]:
        """Compute Paper Section 4.3 & 4.6 optimization and pose-validation metrics."""
        effective_budget = budget if budget is not None else self.budget
        df = self.load_results(budget=effective_budget)
        smiles_col = "smiles" if "smiles" in df.columns else "original_smiles"
        return self._optimization_from_df(df, smiles_col, effective_budget)

    def _chemical_quality_summary(
        self, mol_df: pl.DataFrame, unique_mols: list[Chem.Mol]
    ) -> dict[str, Any]:
        """Summarize chemical quality across unique valid molecules (legacy) and EYR set (paper)."""
        out: dict[str, Any] = {}

        # Legacy all-unique means (backwards compatible)
        if mol_df.is_empty():
            out["mean_qed"] = 0.0
            out["mean_sa"] = 0.0
        else:
            qed_vals = mol_df["qed"].drop_nulls().to_list()
            out["mean_qed"] = float(np.mean(qed_vals)) if qed_vals else 0.0
            if mol_df["sa"].null_count() > 0:
                out["mean_sa"] = None
            else:
                sa_vals = mol_df["sa"].drop_nulls().to_list()
                out["mean_sa"] = float(np.mean(sa_vals)) if sa_vals else 0.0

        # Paper Section 4.4: EYR-set summaries
        eyr_df = (
            mol_df.filter(pl.col("is_effective_yield"))
            if not mol_df.is_empty() and "is_effective_yield" in mol_df.columns
            else pl.DataFrame()
        )
        for col in (
            "qed",
            "sa",
            "mw",
            "clogp",
            "molskill_score",
            "stoplight_score",
            "aizynthfinder_score",
            "aizynthfinder_state_score",
        ):
            if not eyr_df.is_empty() and col in eyr_df.columns:
                vals = eyr_df[col].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
                vals = vals[np.isfinite(vals)]
                if len(vals) > 0:
                    out[f"eyr_mean_{col}"] = float(np.mean(vals))
                    out[f"eyr_median_{col}"] = float(np.median(vals))
                else:
                    out[f"eyr_mean_{col}"] = None
                    out[f"eyr_median_{col}"] = None
            elif col in ("qed", "sa", "mw", "clogp"):
                out[f"eyr_mean_{col}"] = None
                out[f"eyr_median_{col}"] = None

        return out

    def compute_molecule_metrics(
        self,
        budget: int | None = None,
        *,
        scorers: Sequence[str | QualityScorer | tuple[str, Callable]] | None = None,
        include_sidecar_scores: bool = True,
        save_scores: bool = False,
        force_rescore: bool = False,
        eyr_only: bool = False,
    ) -> pl.DataFrame:
        """
        Compute per-unique-molecule quality table for in-budget molecules.

        Returns a Polars DataFrame with columns:
            ``[smiles, qed, sa, mw, clogp, is_novel, has_fragment, is_effective_yield,
            passes_medchem, best_reward_score, best_docking_score, valid_pose_found]``
            plus any sidecar or requested optional scorer columns (``molskill_score``,
            ``stoplight_score``, ``aizynthfinder_score``, ``aizynthfinder_state_score``).
        """
        effective_budget = budget if budget is not None else self.budget
        df = self.load_results(budget=effective_budget)
        prep = self._prepare_run(df)
        return self._molecule_metrics_from_prepared(
            prep,
            scorers=scorers,
            include_sidecar_scores=include_sidecar_scores,
            save_scores=save_scores,
            force_rescore=force_rescore,
            eyr_only=eyr_only,
        )

    def _molecule_metrics_from_prepared(
        self,
        prep: _PreparedRun,
        *,
        scorers: Sequence[str | QualityScorer | tuple[str, Callable]] | None = None,
        include_sidecar_scores: bool = True,
        save_scores: bool = False,
        force_rescore: bool = False,
        eyr_only: bool = False,
    ) -> pl.DataFrame:
        mol_docking_stats: dict[str, dict[str, Any]] = {}
        df = prep.df
        smiles_col = prep.smiles_col
        if not df.is_empty() and smiles_col in df.columns:
            has_reward = "reward_score" in df.columns
            has_docking = "docking_score" in df.columns
            has_val_pose = "valid_pose_found" in df.columns

            for row in df.iter_rows(named=True):
                raw_s = row[smiles_col]
                can = self._canonicalize_smiles(str(raw_s))
                if can is None:
                    continue
                if can not in mol_docking_stats:
                    mol_docking_stats[can] = {
                        "best_reward": float("-inf"),
                        "best_docking": float("inf"),
                        "valid_pose_found": False,
                    }
                stat = mol_docking_stats[can]
                if has_reward and row["reward_score"] is not None:
                    r_val = float(row["reward_score"])
                    if not np.isnan(r_val) and r_val > stat["best_reward"]:
                        stat["best_reward"] = r_val
                if has_docking and row["docking_score"] is not None:
                    d_val = float(row["docking_score"])
                    if not np.isnan(d_val) and d_val < stat["best_docking"]:
                        stat["best_docking"] = d_val
                if has_val_pose and row["valid_pose_found"] is True:
                    stat["valid_pose_found"] = True

        rows = []
        for can, fres in zip(prep.unique_smiles, prep.filter_results):
            mol = prep.mol_map[can]
            is_novel = can not in prep.ref_smiles_canonical
            has_frag = can in prep.frag_passing_set
            is_eyr = can in prep.eyr_set
            if eyr_only and not is_eyr:
                continue
            stat = mol_docking_stats.get(
                can,
                {
                    "best_reward": float("-inf"),
                    "best_docking": float("inf"),
                    "valid_pose_found": False,
                },
            )
            rows.append(
                {
                    "smiles": can,
                    "qed": float(QED.qed(mol)),
                    "sa": self._sa_score(mol),
                    "mw": float(fres.get("mw", Descriptors.MolWt(mol))),
                    "clogp": float(fres.get("logp", Descriptors.MolLogP(mol))),
                    "is_novel": is_novel,
                    "has_fragment": has_frag,
                    "is_effective_yield": is_eyr,
                    "passes_medchem": bool(fres["pass"]),
                    "best_reward_score": (
                        stat["best_reward"] if stat["best_reward"] != float("-inf") else None
                    ),
                    "best_docking_score": (
                        stat["best_docking"] if stat["best_docking"] != float("inf") else None
                    ),
                    "valid_pose_found": stat["valid_pose_found"],
                }
            )

        schema = {
            "smiles": pl.Utf8,
            "qed": pl.Float64,
            "sa": pl.Float64,
            "mw": pl.Float64,
            "clogp": pl.Float64,
            "is_novel": pl.Boolean,
            "has_fragment": pl.Boolean,
            "is_effective_yield": pl.Boolean,
            "passes_medchem": pl.Boolean,
            "best_reward_score": pl.Float64,
            "best_docking_score": pl.Float64,
            "valid_pose_found": pl.Boolean,
        }
        mol_df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)

        if mol_df.is_empty():
            return mol_df

        # Load any pre-computed sidecar scores from run_dir
        sidecar_dfs = (
            load_sidecar_scores(self.run_dir)
            if include_sidecar_scores and not force_rescore
            else {}
        )
        for sdf in sidecar_dfs.values():
            new_cols = [c for c in sdf.columns if c != "smiles" and c not in mol_df.columns]
            if new_cols:
                mol_df = mol_df.join(sdf.select(["smiles", *new_cols]), on="smiles", how="left")

        # Run any explicitly requested scorers (skipping if already present unless force_rescore)
        if scorers:
            target_smiles = (
                mol_df.filter(pl.col("is_effective_yield"))["smiles"].to_list()
                if not eyr_only
                else mol_df["smiles"].to_list()
            )
            for spec in scorers:
                scorer = resolve_scorer(spec)
                already_present = all(c in mol_df.columns for c in scorer.columns)
                if already_present and not force_rescore:
                    continue
                if not target_smiles:
                    continue
                scored_df = scorer.score(target_smiles)
                if save_scores and self.run_dir is not None and scorer.cache_filename:
                    save_sidecar_scores(self.run_dir, scorer.cache_filename, scored_df)
                drop_cols = [c for c in scorer.columns if c in mol_df.columns]
                if drop_cols:
                    mol_df = mol_df.drop(drop_cols)
                mol_df = mol_df.join(scored_df, on="smiles", how="left")

        return mol_df

    def compute_chemical_quality(
        self,
        budget: int | None = None,
        *,
        scorers: Sequence[str | QualityScorer | tuple[str, Callable]] | None = None,
        eyr_only: bool = True,
        save_scores: bool = False,
        force_rescore: bool = False,
    ) -> pl.DataFrame:
        """
        Compute per-molecule chemical quality metrics (defaulting to the EYR set per Paper Sec 4.4).
        """
        return self.compute_molecule_metrics(
            budget=budget,
            scorers=scorers,
            include_sidecar_scores=True,
            save_scores=save_scores,
            force_rescore=force_rescore,
            eyr_only=eyr_only,
        )

    def compare_to_reference(
        self,
        budget: int | None = None,
        *,
        scorers: Sequence[str | QualityScorer | tuple[str, Callable]] | None = None,
        min_samples: int = 10,
        save_scores: bool = False,
        metrics: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """
        Compare this run's EYR chemical quality distributions against the full experimental
        reference series (Paper Section 4.4, Tables 4 & 5).

        Returns a Polars DataFrame with one row per metric containing Cliff's Delta,
        favorable-oriented effect size, Wasserstein W1, KS test, Mann-Whitney U,
        and generated/reference central tendencies.
        """
        mol_df = self.compute_chemical_quality(
            budget=budget,
            scorers=scorers,
            eyr_only=True,
            save_scores=save_scores,
        )
        return self._compare_df_to_reference(mol_df, min_samples=min_samples, metrics=metrics)

    def _compare_df_to_reference(
        self,
        mol_df: pl.DataFrame,
        *,
        min_samples: int = 10,
        metrics: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        ref_df = self.compute_reference_metrics(
            self.benchmark_name, subset="all", scratch_dir=self.scratch_dir
        )
        eyr_df = (
            mol_df.filter(pl.col("is_effective_yield"))
            if not mol_df.is_empty() and "is_effective_yield" in mol_df.columns
            else mol_df
        )

        metric_specs = (
            [QUALITY_METRIC_MAP[m] for m in metrics if m in QUALITY_METRIC_MAP]
            if metrics is not None
            else list(QUALITY_METRIC_SPECS)
        )

        rows = []
        for spec in metric_specs:
            if spec.name not in eyr_df.columns or spec.name not in ref_df.columns:
                continue
            gen_vals = (
                eyr_df[spec.name].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
                if not eyr_df.is_empty()
                else np.array([], dtype=float)
            )
            ref_vals = (
                ref_df[spec.name].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
                if not ref_df.is_empty()
                else np.array([], dtype=float)
            )
            if len(gen_vals) == 0 and spec.name in (
                "molskill_score",
                "stoplight_score",
                "aizynthfinder_state_score",
            ):
                continue
            stats_dict = compute_distribution_comparison(
                gen_vals,
                ref_vals,
                higher_is_better=spec.higher_is_better,
                min_samples=min_samples,
            )
            rows.append(
                {
                    "benchmark": self.benchmark_name,
                    "model": self._model,
                    "metric": spec.name,
                    "metric_label": spec.label,
                    "higher_is_better": spec.higher_is_better,
                    **stats_dict,
                }
            )

        if not rows:
            return pl.DataFrame()
        return pl.DataFrame(rows)

    # ── Unified Evaluation Entry Points ───────────────────────────────────────

    def evaluate(
        self,
        *,
        budget: int | None = None,
        scorers: Sequence[str | QualityScorer | tuple[str, Callable]] | None = None,
        compare_reference: bool = True,
        min_samples: int = 10,
        save_scores: bool = False,
        output_path: Path | str | None = None,
        save: bool | None = None,
    ) -> EvaluationReport:
        """
        Run the complete paper evaluation suite and return a structured ``EvaluationReport``.
        """
        effective_budget = budget if budget is not None else self.budget
        df = self.load_results(budget=effective_budget)
        prep = self._prepare_run(df)

        sampling = self._sampling_from_prepared(prep)
        optimization = self._optimization_from_df(df, prep.smiles_col, effective_budget)
        mol_df = self._molecule_metrics_from_prepared(
            prep,
            scorers=scorers,
            include_sidecar_scores=True,
            save_scores=save_scores,
            eyr_only=False,
        )
        chemical_quality = self._chemical_quality_summary(mol_df, prep.unique_mols)
        ref_comp = (
            self._compare_df_to_reference(mol_df, min_samples=min_samples)
            if compare_reference
            else None
        )

        report = EvaluationReport(
            benchmark=self.benchmark_name,
            model=self._model,
            budget_total=self.budget_total,
            evaluated_budget=effective_budget,
            n_evaluated_rows=len(df),
            sampling=sampling,
            optimization=optimization,
            chemical_quality=chemical_quality,
            reference_comparison=ref_comp,
        )

        self._maybe_save_report(
            report.to_dict(),
            effective_budget=effective_budget,
            output_path=output_path,
            save=save,
        )
        return report

    def compute_metrics(
        self,
        budget: int | None = None,
        output_path: Path | str | None = None,
        save: bool | None = None,
        *,
        scorers: Sequence[str | QualityScorer | tuple[str, Callable]] | None = None,
        compare_reference: bool = False,
        min_samples: int = 10,
    ) -> dict[str, Any]:
        """
        Compute all benchmark metrics for this run and return a flat dictionary.

        Backwards-compatible with previous versions while exposing all new paper metrics.
        """
        report = self.evaluate(
            budget=budget,
            scorers=scorers,
            compare_reference=compare_reference,
            min_samples=min_samples,
            output_path=output_path,
            save=save,
        )
        return report.to_dict()

    def _maybe_save_report(
        self,
        payload: dict[str, Any],
        *,
        effective_budget: int | None,
        output_path: Path | str | None,
        save: bool | None,
    ) -> None:
        should_save = False
        if save is True:
            should_save = True
        elif save is None:
            if output_path is not None:
                should_save = True
            elif self.run_dir is not None:
                if effective_budget is None:
                    should_save = True
                elif self.budget_total is not None and effective_budget == self.budget_total:
                    should_save = True
                elif self.budget_total is None:
                    should_save = True

        if not should_save:
            return

        if output_path is not None:
            out_file = Path(output_path)
        elif self.run_dir is not None:
            out_file = self.run_dir / "eval_metrics.json"
        elif self._csv_path is not None:
            out_file = self._csv_path.parent / "eval_metrics.json"
        else:
            out_file = Path.cwd() / "eval_metrics.json"

        with open(out_file, "w") as f:
            json.dump(payload, f, indent=2, allow_nan=False)

    def compute_trajectory(
        self,
        k: int = 10,
        budget: int | None = None,
        pad_to_budget: bool = False,
        score_col: str = "reward_score",
    ) -> pl.DataFrame:
        """
        Compute running top-k reward trajectory over cumulative oracle calls in O(N log k).
        """
        effective_budget = budget if budget is not None else self.budget
        df = self.load_results(budget=effective_budget)

        if df.is_empty() or score_col not in df.columns:
            return pl.DataFrame(schema={"oracle_call": pl.Int64, "running_top_k": pl.Float64})

        scores = df[score_col].to_list()
        smiles_col = "smiles" if "smiles" in df.columns else "original_smiles"
        smiles = df[smiles_col].to_list() if smiles_col in df.columns else None
        pad_budget = effective_budget if pad_to_budget else None
        running_max_k = running_top_k_curve(scores, smiles, k=k, effective_budget=pad_budget)
        calls = list(range(1, len(running_max_k) + 1))

        return pl.DataFrame(
            {"oracle_call": calls, "running_top_k": running_max_k},
            schema={"oracle_call": pl.Int64, "running_top_k": pl.Float64},
        )

    def summary(self, metrics: dict | EvaluationReport | None = None) -> str:
        """Format metrics into a concise human-readable summary table."""
        if isinstance(metrics, EvaluationReport):
            return metrics.summary()
        if metrics is None:
            return self.evaluate(compare_reference=False, save=False).summary()

        def _fmt(val, fmt_str=".3f"):
            if val is None:
                return "N/A"
            return f"{val:{fmt_str}}"

        lines = [
            "===========================================================",
            f" mockdock Evaluation Summary: {metrics.get('benchmark', self.benchmark_name)}",
            "===========================================================",
            f" Model:               {metrics.get('model', 'N/A')}",
            f" Budget Total:        {metrics.get('budget_total', 'N/A')}",
            f" Evaluated Budget:    {metrics.get('evaluated_budget', 'N/A')}",
            f" Evaluated Rows:      {metrics.get('n_evaluated_rows', 'N/A')}",
            "-----------------------------------------------------------",
            " Generation:",
            f"   Validity:          {_fmt(metrics.get('validity'), '.1%')}",
            f"   Uniqueness:        {_fmt(metrics.get('uniqueness'), '.1%')}",
            f"   Novelty:           {_fmt(metrics.get('novelty'), '.1%')}",
            f"   Fragment Adherence:{_fmt(metrics.get('fragment_adherence'), '.1%')}",
            f"   Effective Yield:   {_fmt(metrics.get('effective_yield_rate'), '.1%')}",
            "-----------------------------------------------------------",
            " Diversity & Chemical Quality:",
            f"   Internal Diversity:{_fmt(metrics.get('internal_diversity'), '.3f')}",
            f"   Scaffold Diversity:{_fmt(metrics.get('scaffold_diversity'), '.3f')}",
            f"   SNN:               {_fmt(metrics.get('snn'), '.3f')}",
            f"   Mean QED:          {_fmt(metrics.get('mean_qed'), '.3f')}",
            f"   Mean SA:           {_fmt(metrics.get('mean_sa'), '.2f')}",
            f"   MedChem Pass:      {_fmt(metrics.get('fraction_medchem_pass'), '.1%')}",
            f"   Eff. MedChem Pass: {_fmt(metrics.get('effective_medchem_pass'), '.1%')}",
            "-----------------------------------------------------------",
            " Optimization & Docking:",
            f"   Avg Top 1:         {_fmt(metrics.get('avg_top_1'))}",
            f"   Avg Top 10:        {_fmt(metrics.get('avg_top_10'))}",
            f"   Avg Top 100:       {_fmt(metrics.get('avg_top_100'))}",
            f"   AUC Top 10:        {metrics.get('auc_top_10', 0.0):.3f}",
            f"   Valid Pose Rate:   {metrics.get('valid_pose_rate', 0.0):.1%}",
            "===========================================================",
        ]
        return "\n".join(lines)

    # ── Multi-Run / Multi-Replicate Aggregation (Paper Tables 3, 4, 5) ────────

    @classmethod
    def discover_runs(cls, root: str | Path) -> list[Path]:
        """Recursively discover all MDOracle run directories containing status.json and results.csv."""
        root_path = Path(root).resolve()
        if (root_path / "status.json").exists() and (root_path / "results.csv").exists():
            return [root_path]
        return sorted(
            p.parent for p in root_path.rglob("status.json") if (p.parent / "results.csv").exists()
        )

    @classmethod
    def aggregate(
        cls,
        run_dirs: Sequence[str | Path],
        *,
        budget: int | None = None,
        scorers: Sequence[str | QualityScorer | tuple[str, Callable]] | None = None,
        compare_reference: bool = True,
        min_samples: int = 10,
        scratch_dir: Path | str | None = None,
    ) -> dict[str, pl.DataFrame]:
        """
        Aggregate metrics across multiple runs, replicates, models, and targets.

        Accepts either explicit run directories or parent directories (recursively scanned
        for ``status.json`` + ``results.csv``).

        Returns a dict of Polars DataFrames:
            - ``runs``: One row per run with all flat sampling, optimization, and quality metrics.
            - ``summary_by_target``: Mean and std across replicates per ``(model, benchmark)``.
            - ``macro_summary``: Macro-average across targets per ``model``.
            - ``quality_vs_reference``: Per-target and macro-averaged Cliff's Delta & W1 vs.
              the experimental reference series (when ``compare_reference=True``).
        """
        resolved_dirs: list[Path] = []
        for entry in run_dirs:
            resolved_dirs.extend(cls.discover_runs(entry))
        resolved_dirs = list(dict.fromkeys(resolved_dirs))

        if not resolved_dirs:
            empty = pl.DataFrame()
            return {
                "runs": empty,
                "summary_by_target": empty,
                "macro_summary": empty,
                "quality_vs_reference": empty,
            }

        run_rows: list[dict[str, Any]] = []
        ref_frames: list[pl.DataFrame] = []

        for rdir in resolved_dirs:
            ev = cls(rdir, budget=budget, scratch_dir=scratch_dir)
            report = ev.evaluate(
                budget=budget,
                scorers=scorers,
                compare_reference=compare_reference,
                min_samples=min_samples,
                save=False,
            )
            row: dict[str, Any] = {
                "run_dir": str(rdir),
                "benchmark": report.benchmark,
                "model": report.model or "unknown",
                "budget_total": report.budget_total,
                "evaluated_budget": report.evaluated_budget,
                "n_evaluated_rows": report.n_evaluated_rows,
            }
            row.update(report.sampling)
            row.update(report.optimization)
            row.update(report.chemical_quality)
            run_rows.append(row)

            if (
                report.reference_comparison is not None
                and not report.reference_comparison.is_empty()
            ):
                ref_frames.append(
                    report.reference_comparison.with_columns(
                        pl.lit(str(rdir)).alias("run_dir"),
                        pl.lit(report.model or "unknown").alias("model"),
                    )
                )

        runs_df = pl.DataFrame(run_rows)
        numeric_cols = [
            c
            for c, dtype in zip(runs_df.columns, runs_df.dtypes)
            if c not in ("run_dir", "benchmark", "model", "budget_total", "evaluated_budget")
            and dtype.is_numeric()
        ]

        agg_exprs = [pl.len().alias("n_runs")]
        for c in numeric_cols:
            agg_exprs.append(pl.mean(c).alias(f"{c}_mean"))
            agg_exprs.append(pl.std(c).alias(f"{c}_std"))

        summary_by_target = (
            runs_df.group_by(["model", "benchmark"]).agg(agg_exprs).sort(["model", "benchmark"])
        )

        macro_exprs = [pl.len().alias("n_targets")]
        for c in numeric_cols:
            macro_exprs.append(pl.mean(f"{c}_mean").alias(f"{c}_mean"))
        macro_summary = summary_by_target.group_by("model").agg(macro_exprs).sort("model")

        if ref_frames:
            all_ref = pl.concat(ref_frames, how="diagonal_relaxed")
            qualifying = all_ref.filter(~pl.col("insufficient_sample"))
            if not qualifying.is_empty():
                quality_vs_ref = (
                    qualifying.group_by(
                        ["model", "benchmark", "metric", "metric_label", "higher_is_better"]
                    )
                    .agg(
                        pl.len().alias("n_valid_runs"),
                        pl.mean("cliffs_delta").alias("cliffs_delta_mean"),
                        pl.std("cliffs_delta").alias("cliffs_delta_std"),
                        pl.mean("superior_effect").alias("superior_effect_mean"),
                        pl.mean("wasserstein_dist").alias("wasserstein_dist_mean"),
                        pl.mean("gen_median").alias("gen_median_mean"),
                        pl.first("ref_median").alias("ref_median"),
                    )
                    .sort(["model", "benchmark", "metric"])
                )
            else:
                quality_vs_ref = pl.DataFrame()
        else:
            quality_vs_ref = pl.DataFrame()

        return {
            "runs": runs_df,
            "summary_by_target": summary_by_target,
            "macro_summary": macro_summary,
            "quality_vs_reference": quality_vs_ref,
        }

    # ── Backwards-Compatible Static Helpers ───────────────────────────────────

    @staticmethod
    def _pick_first_existing_column(df: pl.DataFrame, candidates: list[str]) -> str:
        for name in candidates:
            if name in df.columns:
                return name
        raise ValueError(
            f"None of the expected columns are present. Expected one of: {candidates}, got {df.columns}"
        )

    @staticmethod
    def _canonicalize_smiles(smiles: str) -> str | None:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)

    @staticmethod
    def _canonicalize_smiles_set(smiles_set: set[str]) -> set[str]:
        canonical = set()
        for s in smiles_set:
            c = MDEvaluator._canonicalize_smiles(s)
            if c is not None:
                canonical.add(c)
        return canonical

    @staticmethod
    def _tanimoto_diversity(
        smiles_list: list[str], max_samples: int = 1000, seed: int = 42
    ) -> float:
        return tanimoto_diversity(smiles_list, max_samples=max_samples, seed=seed)

    @staticmethod
    def _scaffold_diversity(smiles_list: list[str]) -> float:
        return scaffold_diversity(smiles_list)

    @staticmethod
    def _sa_score(mol: Chem.Mol) -> float | None:
        return calculate_sa_score(mol)

    @staticmethod
    def _fragment_passing_set_mols(mol_map: dict[str, Chem.Mol], fragment_smiles: str) -> set[str]:
        if not fragment_smiles or not mol_map:
            return set()
        frag = Chem.MolFromSmiles(fragment_smiles)
        if frag is None:
            frag = Chem.MolFromSmarts(fragment_smiles)
        if frag is None:
            return set()
        return {s for s, m in mol_map.items() if get_robust_match(m, frag)}

    @staticmethod
    def _fragment_passing_set(unique_smiles: list[str], fragment_smiles: str) -> set[str]:
        if not fragment_smiles or not unique_smiles:
            return set()
        mol_map = {}
        for s in unique_smiles:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                mol_map[s] = m
        return MDEvaluator._fragment_passing_set_mols(mol_map, fragment_smiles)

    @staticmethod
    def _novelty(generated: list[str], reference: set[str]) -> float | None:
        return novelty(generated, reference)

    @staticmethod
    def _snn(generated: list[str], reference: list[str]) -> float:
        return snn(generated, reference)

    @staticmethod
    def _auc_top_k(df: pl.DataFrame, k: int = 10, effective_budget: int | None = None) -> float:
        return auc_top_k(df, k=k, effective_budget=effective_budget)


# ─── Backwards-Compatible CLI Entry Point ────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="mockdock Evaluator CLI")
    parser.add_argument("run_dir", type=Path, help="Path to run directory or results.csv")
    parser.add_argument(
        "--benchmark",
        type=str,
        default=None,
        help="Benchmark name (required when passing an external CSV without status.json)",
    )
    parser.add_argument("--budget", type=int, default=None, help="Evaluation budget cutoff")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path")
    parser.add_argument("--scratch-dir", type=Path, default=None, help="mockdock scratch directory")
    parser.add_argument(
        "--compare-ref",
        action="store_true",
        help="Compare EYR chemical quality distributions against the experimental reference series",
    )

    args = parser.parse_args()

    if args.run_dir.is_file() and not (args.run_dir.parent / "status.json").exists():
        if not args.benchmark:
            parser.error(
                "--benchmark is required when evaluating an external CSV without status.json"
            )
        evaluator = MDEvaluator.from_csv(
            args.run_dir,
            benchmark=args.benchmark,
            budget=args.budget,
            scratch_dir=args.scratch_dir,
        )
    else:
        evaluator = MDEvaluator(args.run_dir, budget=args.budget, scratch_dir=args.scratch_dir)

    report = evaluator.evaluate(
        budget=args.budget,
        compare_reference=args.compare_ref,
        output_path=args.output,
    )
    print(report.summary())


if __name__ == "__main__":
    main()
