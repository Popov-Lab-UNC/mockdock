#!/usr/bin/env python3
"""
Master Orchestration Script to Recompute All Metrics, Tables, Figures, and Paper PDF.

Executes the full pipeline across mockdock_data and mockdock_paper:
1. Re-analyze exps_capped (force recompute metrics, caches, and SVGs)
2. Re-analyze exps_uncapped (force recompute metrics, caches, and SVGs)
3. Re-analyze exps_capped_no_rmsd (force recompute metrics, caches, and SVGs)
4. Post-hoc RMSD ablation analysis (posthoc_rmsd_validation.py)
5. Statistical distribution tests & effect sizes (calculate_chemical_quality_distribution_tests.py)
6. Generate paper figures & LaTeX tables (mockdock_paper/figure_scripts)
7. Update optimization tables in main.tex & compile main.pdf with pdflatex
8. Update downloadable LibINVENT bundle and Zenodo summary archives
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

MOCKDOCK_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path("/hickory/users/s/h/shuhang/devel/mockdock_data")
PAPER_DIR = Path("/hickory/users/s/h/shuhang/devel/mockdock_paper")
ZENODO_DIR = Path("/hickory/users/s/h/shuhang/devel/mockdock_zenodo_export")
PYTHON_EXEC = sys.executable


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict | None = None, desc: str = "") -> None:
    """Run a subprocess command and stream output with timing and error handling."""
    start_time = time.time()
    print(f"\n======================================================================")
    print(f">> {desc or 'Executing'}: {' '.join(cmd)}")
    print(f"   Working Dir: {cwd or Path.cwd()}")
    print(f"======================================================================")

    eff_env = os.environ.copy()
    eff_env["PYTHONPATH"] = str(MOCKDOCK_DIR / "src") + os.pathsep + eff_env.get("PYTHONPATH", "")
    eff_env["MPLCONFIGDIR"] = "/tmp/matplotlib_" + str(os.getpid())
    if env:
        eff_env.update(env)

    proc = subprocess.run(cmd, cwd=cwd, env=eff_env)
    elapsed = time.time() - start_time
    if proc.returncode != 0:
        print(f"ERROR: Command failed with exit code {proc.returncode} after {elapsed:.1f}s: {' '.join(cmd)}")
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    print(f">> Finished {desc or 'command'} successfully in {elapsed:.1f}s.")


def step_1_analyze_capped(force: bool = True) -> None:
    cmd = [
        PYTHON_EXEC,
        str(MOCKDOCK_DIR / "scripts/analysis/analyze_experiments.py"),
        "--exps-dir",
        str(DATA_DIR / "exps_capped"),
        "--output-dir",
        str(DATA_DIR / "analysis_exps_capped"),
    ]
    if force:
        cmd.append("--force")
    run_cmd(cmd, desc="Step 1: Re-analyzing exps_capped")


def step_2_analyze_uncapped(force: bool = True) -> None:
    cmd = [
        PYTHON_EXEC,
        str(MOCKDOCK_DIR / "scripts/analysis/analyze_experiments.py"),
        "--exps-dir",
        str(DATA_DIR / "exps_uncapped"),
        "--output-dir",
        str(DATA_DIR / "analysis_exps_uncapped"),
    ]
    if force:
        cmd.append("--force")
    run_cmd(cmd, desc="Step 2: Re-analyzing exps_uncapped")


def step_3_analyze_capped_no_rmsd(force: bool = True) -> None:
    cmd = [
        PYTHON_EXEC,
        str(MOCKDOCK_DIR / "scripts/analysis/analyze_experiments.py"),
        "--exps-dir",
        str(DATA_DIR / "exps_capped_no_rmsd"),
        "--output-dir",
        str(DATA_DIR / "analysis_exps_capped_no_rmsd"),
    ]
    if force:
        cmd.append("--force")
    run_cmd(cmd, desc="Step 3: Re-analyzing exps_capped_no_rmsd")


def step_4_posthoc_rmsd_validation(workers: int = 16) -> None:
    cmd = [
        PYTHON_EXEC,
        "-u",
        str(MOCKDOCK_DIR / "scripts/analysis/posthoc_rmsd_validation.py"),
        "--capped-dir",
        str(DATA_DIR / "exps_capped"),
        "--no-rmsd-dir",
        str(DATA_DIR / "exps_capped_no_rmsd"),
        "--output-dir",
        str(DATA_DIR / "analysis_ablation_rmsd"),
        "--workers",
        str(workers),
    ]
    run_cmd(cmd, desc="Step 4: Post-Hoc RMSD Validation")


def step_5_statistical_tests() -> None:
    # 1. Capped distribution tests
    run_cmd(
        [
            PYTHON_EXEC,
            str(MOCKDOCK_DIR / "scripts/analysis/calculate_chemical_quality_distribution_tests.py"),
            "--exps-dir",
            str(DATA_DIR / "exps_capped"),
            "--ref-dir",
            str(DATA_DIR / "reference_set_scores"),
            "--output-dir",
            str(DATA_DIR / "analysis_exps_capped"),
        ],
        desc="Step 5a: Statistical Distribution Tests (exps_capped)",
    )

    # 2. Uncapped distribution tests
    run_cmd(
        [
            PYTHON_EXEC,
            str(MOCKDOCK_DIR / "scripts/analysis/calculate_chemical_quality_distribution_tests.py"),
            "--exps-dir",
            str(DATA_DIR / "exps_uncapped"),
            "--ref-dir",
            str(DATA_DIR / "reference_set_scores"),
            "--output-dir",
            str(DATA_DIR / "analysis_exps_uncapped"),
        ],
        desc="Step 5b: Statistical Distribution Tests (exps_uncapped)",
    )

    # 3. Plot statistical summary figures
    run_cmd(
        [
            PYTHON_EXEC,
            str(MOCKDOCK_DIR / "scripts/analysis/plot_chemical_quality_statistical_summary.py"),
            "--analysis-dir",
            str(DATA_DIR / "analysis_exps_capped"),
            "--paper-fig-dir",
            str(PAPER_DIR / "figures"),
        ],
        desc="Step 5c: Plot Chemical Quality Statistical Summaries",
    )


def step_6_paper_figures_and_tables() -> None:
    fig_scripts = PAPER_DIR / "figure_scripts"
    out_figures = PAPER_DIR / "figures"
    out_figures.mkdir(parents=True, exist_ok=True)

    # 1. Table S (Sampling: Novelty & MedChem)
    run_cmd(
        [
            PYTHON_EXEC,
            str(fig_scripts / "generate_tableS_sampling.py"),
            "--csv",
            str(DATA_DIR / "analysis_exps_capped/metrics_all.csv"),
            "--out-dir",
            str(PAPER_DIR),
        ],
        desc="Step 6a: Generate Table S Novelty & MedChem",
    )

    # 2. Optimization Tables (Top-100, Top-10, AUC-10 in main.tex)
    run_cmd(
        [
            PYTHON_EXEC,
            str(fig_scripts / "generate_optimization_tables.py"),
            "--csv",
            str(DATA_DIR / "analysis_exps_capped/metrics_all.csv"),
            "--out-dir",
            str(PAPER_DIR),
            "--main-tex",
            str(PAPER_DIR / "main.tex"),
        ],
        desc="Step 6b: Generate Optimization Tables & Update main.tex",
    )

    # 3. Figure 3 (Heatmap)
    run_cmd(
        [
            PYTHON_EXEC,
            str(fig_scripts / "generate_figure3.py"),
            "--csv",
            str(DATA_DIR / "analysis_exps_capped/metrics_all.csv"),
            "--out-dir",
            str(out_figures),
        ],
        desc="Step 6c: Generate Figure 3 (Generative Quality Heatmap)",
    )

    # 4. Figure 4 (Quality Distributions)
    run_cmd(
        [
            PYTHON_EXEC,
            str(fig_scripts / "generate_figure4.py"),
            "--source-svg",
            str(DATA_DIR / "analysis_exps_capped/figures/fig3_quality_metrics.svg"),
            "--out-dir",
            str(out_figures),
        ],
        desc="Step 6d: Generate Figure 4 (Chemical Quality Distributions)",
    )

    # 5. Figure 5 (MW & cLogP Correlations)
    run_cmd(
        [
            PYTHON_EXEC,
            str(fig_scripts / "generate_figure5.py"),
            "--mockdock-dir",
            str(DATA_DIR),
            "--out-dir",
            str(out_figures),
            "--all-targets",
        ],
        desc="Step 6e: Generate Figure 5 & SI Correlations",
    )

    # 6. Figure S5 (Optimization Trajectories)
    run_cmd(
        [
            PYTHON_EXEC,
            str(fig_scripts / "generate_figureS5.py"),
            "--exps-dir",
            str(DATA_DIR / "exps_capped"),
            "--out-dir",
            str(out_figures),
        ],
        desc="Step 6f: Generate Figure S5 (Optimization Trajectories)",
    )

    # 7. Figure S6 (Normalization Comparison)
    run_cmd(
        [
            PYTHON_EXEC,
            str(fig_scripts / "generate_figureS6_normalization.py"),
            "--mockdock-dir",
            str(DATA_DIR),
            "--out-dir",
            str(out_figures),
            "--force",
        ],
        desc="Step 6g: Generate Figure S6 (Normalization Comparison)",
    )

    # 8. Figure Pose Ablation & Table Ablation Summary
    run_cmd(
        [
            PYTHON_EXEC,
            str(fig_scripts / "generate_figure_pose_ablation.py"),
        ],
        cwd=PAPER_DIR,
        desc="Step 6h: Generate Pose Ablation Figures & Table",
    )


def step_7_compile_paper() -> None:
    tectonic_bin = Path("/nas/longleaf/home/shuhang/miniconda3/envs/latex/bin/tectonic")
    if not tectonic_bin.exists():
        which_t = shutil.which("tectonic")
        if which_t:
            tectonic_bin = Path(which_t)

    if tectonic_bin.exists():
        print("\n======================================================================")
        print(">> Compiling mockdock_paper/main.tex with tectonic...")
        print("======================================================================")
        run_cmd([str(tectonic_bin), "main.tex"], cwd=PAPER_DIR, desc="tectonic compilation")
        return

    pdflatex_bin = shutil.which("pdflatex") or "/usr/bin/pdflatex"
    if not Path(pdflatex_bin).exists():
        print("WARNING: Neither tectonic nor pdflatex found, skipping PDF compilation.")
        return

    print("\n======================================================================")
    print(">> Compiling mockdock_paper/main.tex with pdflatex (Pass 1 & 2)...")
    print("======================================================================")
    run_cmd([pdflatex_bin, "-interaction=nonstopmode", "main.tex"], cwd=PAPER_DIR, desc="pdflatex pass 1")
    run_cmd([pdflatex_bin, "-interaction=nonstopmode", "main.tex"], cwd=PAPER_DIR, desc="pdflatex pass 2")


def step_8_update_bundles_and_zenodo() -> None:
    print("\n======================================================================")
    print(">> Updating Downloadable LibINVENT Bundle & Zenodo Export...")
    print("======================================================================")
    import polars as pl

    capped_all = pl.read_csv(DATA_DIR / "analysis_exps_capped/metrics_all.csv")
    uncapped_all = pl.read_csv(DATA_DIR / "analysis_exps_uncapped/metrics_all.csv")

    capped_lib = capped_all.filter(pl.col("model").is_in(["libinvent", "LibINVENT"])).with_columns(
        pl.lit("capped").alias("experiment_suite")
    )
    uncapped_lib = uncapped_all.filter(pl.col("model").is_in(["libinvent", "LibINVENT"])).with_columns(
        pl.lit("uncapped").alias("experiment_suite")
    )
    combined = pl.concat([capped_lib, uncapped_lib], how="diagonal")

    out_dir = DATA_DIR / "libinvent_metrics_download"
    out_dir.mkdir(parents=True, exist_ok=True)
    combined.write_csv(out_dir / "libinvent_all_runs_combined.csv")

    # Update zip & tar.gz archives
    shutil.make_archive(
        str(DATA_DIR / "libinvent_metrics_download"),
        "tar",
        root_dir=str(DATA_DIR),
        base_dir="libinvent_metrics_download",
    )
    shutil.make_archive(
        str(DATA_DIR / "libinvent_metrics_download"),
        "zip",
        root_dir=str(DATA_DIR),
        base_dir="libinvent_metrics_download",
    )
    print("  Updated libinvent_metrics_download bundle successfully.")

    # Update Zenodo export summaries if directory exists
    if ZENODO_DIR.exists():
        t1_capped = DATA_DIR / "analysis_exps_capped/table1_macro_summary.csv"
        t1_uncapped = DATA_DIR / "analysis_exps_uncapped/table1_macro_summary.csv"
        t1_no_rmsd = DATA_DIR / "analysis_exps_capped_no_rmsd/table1_macro_summary.csv"

        if t1_capped.exists():
            shutil.copy2(t1_capped, ZENODO_DIR / "table1_macro_summary_capped.csv")
        if t1_uncapped.exists():
            shutil.copy2(t1_uncapped, ZENODO_DIR / "table1_macro_summary_uncapped.csv")
        if t1_no_rmsd.exists():
            shutil.copy2(t1_no_rmsd, ZENODO_DIR / "table1_macro_summary_capped_no_rmsd.csv")

        # Repackage analysis_summary.tar.gz
        with tarfile.open(ZENODO_DIR / "analysis_summary.tar.gz", "w:gz") as tar:
            for fn in ["table1_macro_summary_capped.csv", "table1_macro_summary_uncapped.csv"]:
                p = ZENODO_DIR / fn
                if p.exists():
                    tar.add(p, arcname=fn)
        print("  Updated Zenodo export summaries successfully.")


def main():
    parser = argparse.ArgumentParser(description="Recompute All Metrics, Tables, and Paper Figures.")
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["all"],
        choices=["all", "1", "2", "3", "4", "5", "6", "7", "8"],
        help="Specify which steps to run (default: all)",
    )
    parser.add_argument("--no-force", action="store_true", help="Do not force re-analysis if eval_metrics.json exists")
    parser.add_argument("--workers", type=int, default=16, help="Worker count for parallel steps")
    args = parser.parse_args()

    steps = set(args.steps)
    run_all = "all" in steps
    force = not args.no_force

    total_start = time.time()
    print("======================================================================")
    print(f" Starting Full MOCKDOCK Re-Analysis: {time.ctime()}")
    print(f" Python Executable: {PYTHON_EXEC}")
    print(f" Data Directory:    {DATA_DIR}")
    print(f" Paper Directory:   {PAPER_DIR}")
    print("======================================================================")

    if run_all or "1" in steps:
        step_1_analyze_capped(force=force)
    if run_all or "2" in steps:
        step_2_analyze_uncapped(force=force)
    if run_all or "3" in steps:
        step_3_analyze_capped_no_rmsd(force=force)
    if run_all or "4" in steps:
        step_4_posthoc_rmsd_validation(workers=args.workers)
    if run_all or "5" in steps:
        step_5_statistical_tests()
    if run_all or "6" in steps:
        step_6_paper_figures_and_tables()
    if run_all or "7" in steps:
        step_7_compile_paper()
    if run_all or "8" in steps:
        step_8_update_bundles_and_zenodo()

    total_elapsed = time.time() - total_start
    print("\n======================================================================")
    print(f" ALL REQUESTED STEPS COMPLETED SUCCESSFULLY in {total_elapsed / 60:.2f} minutes!")
    print("======================================================================")


if __name__ == "__main__":
    main()
