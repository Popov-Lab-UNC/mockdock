# src/mockdock/cli.py
"""
Unified command-line interface for mockdock.

Commands:
    mockdock list                          List all curated benchmark tasks
    mockdock info <benchmark>              Show detailed info for a benchmark
    mockdock eval <run_dir_or_csv>         Evaluate a single benchmark run
    mockdock score-quality <run_dir>       Run optional chemical quality scorers (MolSkill/STOPLIGHT/AiZynthFinder)
    mockdock aggregate <paths...>          Aggregate metrics across multiple runs/replicates/targets
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .evaluator import MDEvaluator
from .loader import BenchmarkLoader
from .scorers import AiZynthFinderScorer, MolSkillScorer, StoplightScorer


def _cmd_list(_args: argparse.Namespace) -> int:
    benchmarks = BenchmarkLoader.list_benchmarks()
    if not benchmarks:
        print("No bundled benchmarks found.")
        return 0

    header = f"{'Benchmark':<10} {'PDB':<6} {'# Cmpds':>7} {'Bounds [high, low]':<22} {'Fragment SMILES'}"
    print(header)
    print("-" * len(header))
    for name in benchmarks:
        loader = BenchmarkLoader(name)
        df, _, _ = loader.get_full_data_and_threshold()
        bounds = (
            f"[{loader.high_score:.2f}, {loader.low_score:.2f}]"
            if loader.high_score is not None
            else "N/A"
        )
        print(
            f"{name:<10} {loader.structure_id:<6} {len(df):>7} {bounds:<22} {loader.fragment_smiles}"
        )
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    loader = BenchmarkLoader(args.benchmark, scratch_dir=args.scratch_dir)
    full_df, threshold, act_col = loader.get_full_data_and_threshold()
    init_df = loader.get_initial_compounds()
    val_df = loader.get_validation_compounds()
    ref_df = MDEvaluator.compute_reference_metrics(args.benchmark, scratch_dir=args.scratch_dir)

    print(f"Benchmark:          {loader.benchmark_name}")
    print(f"PDB Structure ID:   {loader.structure_id} (ligand: {loader.ligand_resname})")
    print(f"ChEMBL Target ID:   {loader.target_id} (doc: {loader.doc_id})")
    print(f"Fragment SMILES:    {loader.fragment_smiles}")
    if loader.fragment_smiles_with_dummies:
        print(f"Fragment (dummies): {loader.fragment_smiles_with_dummies}")
    if loader.libinvent_scaffold_with_dummies:
        print(f"LibINVENT scaffold: {loader.libinvent_scaffold_with_dummies}")
    print(
        f"Calibration Bounds: high={loader.high_score}, low={loader.low_score} (RMSD <= {loader.rmsd_threshold} A)"
    )
    print(
        f"Bioactivity Split:  total={len(full_df)}, initial(<=25%)={len(init_df)}, "
        f"validation(>25%)={len(val_df)} (p25 {act_col}={threshold:.2f})"
    )
    if not ref_df.is_empty():
        print("Reference Series Medians:")
        for col, label in [
            ("qed", "QED"),
            ("sa", "SA Score"),
            ("mw", "MW (Da)"),
            ("molskill_score", "MolSkill"),
            ("stoplight_score", "STOPLIGHT"),
            ("aizynthfinder_state_score", "AiZynthFinder"),
        ]:
            if col in ref_df.columns and ref_df[col].null_count() < len(ref_df):
                med = ref_df[col].median()
                print(f"  {label:<16s}  {med:.3f}")
    return 0


def _build_scorers(args: argparse.Namespace) -> list:
    if not getattr(args, "scorers", None):
        return []
    names = [s.strip().lower() for s in args.scorers.split(",") if s.strip()]
    built = []
    for name in names:
        if name == "molskill":
            built.append(MolSkillScorer(python_executable=getattr(args, "molskill_python", None)))
        elif name == "stoplight":
            built.append(
                StoplightScorer(
                    stoplight_dir=getattr(args, "stoplight_dir", None),
                    python_executable=getattr(args, "stoplight_python", None),
                )
            )
        elif name == "aizynthfinder":
            built.append(
                AiZynthFinderScorer(
                    config_path=getattr(args, "aizynth_config", None),
                    python_executable=getattr(args, "aizynth_python", None),
                )
            )
        else:
            raise ValueError(
                f"Unknown scorer '{name}'. Choose from: molskill, stoplight, aizynthfinder."
            )
    return built


def _cmd_eval(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if target.is_file() and not (target.parent / "status.json").exists():
        if not args.benchmark:
            print(
                "Error: --benchmark is required when evaluating an external CSV without status.json.",
                file=sys.stderr,
            )
            return 2
        ev = MDEvaluator.from_csv(
            target,
            benchmark=args.benchmark,
            budget=args.budget,
            scratch_dir=args.scratch_dir,
        )
    else:
        ev = MDEvaluator(target, budget=args.budget, scratch_dir=args.scratch_dir)

    scorers = _build_scorers(args)
    save_flag = False if args.no_save else None
    report = ev.evaluate(
        budget=args.budget,
        scorers=scorers or None,
        compare_reference=args.compare_ref,
        min_samples=args.min_samples,
        save_scores=bool(scorers),
        output_path=args.output,
        save=save_flag,
    )
    print(report.summary())
    return 0


def _cmd_score_quality(args: argparse.Namespace) -> int:
    ev = MDEvaluator(args.run_dir, budget=args.budget, scratch_dir=args.scratch_dir)
    scorers = _build_scorers(args)
    if not scorers:
        print(
            "Error: specify at least one scorer via --scorers (e.g. molskill,stoplight,aizynthfinder).",
            file=sys.stderr,
        )
        return 2
    df = ev.compute_chemical_quality(
        budget=args.budget,
        scorers=scorers,
        eyr_only=not args.all_unique,
        save_scores=True,
        force_rescore=args.force,
    )
    print(f"Scored {len(df)} molecules in {ev.run_dir}.")
    return 0


def _cmd_aggregate(args: argparse.Namespace) -> int:
    suite = MDEvaluator.aggregate(
        args.paths,
        budget=args.budget,
        compare_reference=args.compare_ref,
        min_samples=args.min_samples,
        scratch_dir=args.scratch_dir,
    )
    runs_df = suite["runs"]
    if runs_df.is_empty():
        print("No valid mockdock run directories found.")
        return 1

    print(
        f"Aggregated {len(runs_df)} runs across {runs_df['benchmark'].n_unique()} target(s) and {runs_df['model'].n_unique()} model(s)."
    )
    if not suite["macro_summary"].is_empty():
        cols = [
            c
            for c in [
                "model",
                "n_targets",
                "effective_yield_rate_mean",
                "avg_top_10_mean",
                "avg_top_100_mean",
                "auc_top_10_mean",
            ]
            if c in suite["macro_summary"].columns
        ]
        print("\nMacro-Averaged Summary:")
        print(suite["macro_summary"].select(cols))

    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, frame in suite.items():
            if not frame.is_empty():
                frame.write_csv(out_dir / f"{name}.csv")
        print(f"\nSaved summary CSVs to {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mockdock",
        description="MOCKDOCK — Fragment-Constrained Structure-Based Drug Discovery Benchmark CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="List all curated benchmark tasks")
    p_list.set_defaults(func=_cmd_list)

    # info
    p_info = sub.add_parser("info", help="Show detailed metadata for a benchmark")
    p_info.add_argument("benchmark", type=str, help="Benchmark name (e.g. CHK1)")
    p_info.add_argument("--scratch-dir", type=Path, default=None)
    p_info.set_defaults(func=_cmd_info)

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate a single run directory or results CSV")
    p_eval.add_argument("path", type=Path, help="Run directory or results.csv")
    p_eval.add_argument(
        "--benchmark", type=str, default=None, help="Benchmark name (for standalone CSVs)"
    )
    p_eval.add_argument("--budget", type=int, default=None, help="Budget cutoff")
    p_eval.add_argument("--output", type=Path, default=None, help="Output JSON path")
    p_eval.add_argument("--no-save", action="store_true", help="Do not write eval_metrics.json")
    p_eval.add_argument(
        "--compare-ref", action="store_true", help="Include Cliff's Delta vs. reference series"
    )
    p_eval.add_argument(
        "--min-samples", type=int, default=10, help="Min EYR molecules for distribution tests"
    )
    p_eval.add_argument(
        "--scorers",
        type=str,
        default=None,
        help="Comma-separated optional scorers (molskill,stoplight,aizynthfinder)",
    )
    p_eval.add_argument("--molskill-python", type=str, default=None)
    p_eval.add_argument("--stoplight-dir", type=str, default=None)
    p_eval.add_argument("--stoplight-python", type=str, default=None)
    p_eval.add_argument("--aizynth-config", type=str, default=None)
    p_eval.add_argument("--aizynth-python", type=str, default=None)
    p_eval.add_argument("--scratch-dir", type=Path, default=None)
    p_eval.set_defaults(func=_cmd_eval)

    # score-quality
    p_sq = sub.add_parser("score-quality", help="Run optional chemical quality scorers on a run")
    p_sq.add_argument(
        "run_dir", type=Path, help="Run directory containing status.json and results.csv"
    )
    p_sq.add_argument(
        "--scorers",
        type=str,
        required=True,
        help="Comma-separated scorers: molskill,stoplight,aizynthfinder",
    )
    p_sq.add_argument("--budget", type=int, default=None)
    p_sq.add_argument(
        "--all-unique",
        action="store_true",
        help="Score all unique valid molecules instead of EYR-only",
    )
    p_sq.add_argument(
        "--force", action="store_true", help="Recompute even if sidecar scores_*.csv exists"
    )
    p_sq.add_argument("--molskill-python", type=str, default=None)
    p_sq.add_argument("--stoplight-dir", type=str, default=None)
    p_sq.add_argument("--stoplight-python", type=str, default=None)
    p_sq.add_argument("--aizynth-config", type=str, default=None)
    p_sq.add_argument("--aizynth-python", type=str, default=None)
    p_sq.add_argument("--scratch-dir", type=Path, default=None)
    p_sq.set_defaults(func=_cmd_score_quality)

    # aggregate
    p_agg = sub.add_parser(
        "aggregate", help="Aggregate metrics across multiple runs/replicates/targets"
    )
    p_agg.add_argument(
        "paths", nargs="+", type=Path, help="Run directories or parent directories to scan"
    )
    p_agg.add_argument("--budget", type=int, default=None)
    p_agg.add_argument(
        "--compare-ref", action="store_true", help="Include Cliff's Delta vs. reference series"
    )
    p_agg.add_argument("--min-samples", type=int, default=10)
    p_agg.add_argument(
        "--output-dir", type=Path, default=None, help="Directory to write summary CSVs"
    )
    p_agg.add_argument("--scratch-dir", type=Path, default=None)
    p_agg.set_defaults(func=_cmd_aggregate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
