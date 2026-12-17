# src/mockdock/scorers.py
"""
Pluggable chemical quality scorers for mockdock post-hoc evaluation.

Supports the five chemical quality metrics from the MOCKDOCK paper:
- QED and SA Score (always available via RDKit)
- AiZynthFinder State Score (optional extra ``mockdock[aizynthfinder]`` or isolated Python env)
- MolSkill (in-process if installed, or isolated Python env via ``MOCKDOCK_MOLSKILL_PYTHON``)
- STOPLIGHT (in-process if importable, or isolated Python env via ``MOCKDOCK_STOPLIGHT_DIR`` / ``MOCKDOCK_STOPLIGHT_PYTHON``)

Also supports loading/saving sibling sidecar CSVs (``scores_molskill.csv``,
``scores_stoplight.csv``, ``scores_aizynthfinder.csv``) and user-defined callable scorers.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

import polars as pl
from rdkit import Chem
from rdkit.Chem import QED, Descriptors

_SASCORE_MODULE = None


def get_sascorer():
    """Lazily locate RDKit's SA_Score module."""
    global _SASCORE_MODULE
    if _SASCORE_MODULE is not None:
        return _SASCORE_MODULE
    try:
        import sascorer

        _SASCORE_MODULE = sascorer
        return sascorer
    except (ImportError, AttributeError):
        pass
    try:
        from rdkit.Chem import RDConfig

        contrib_path = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if contrib_path not in sys.path:
            sys.path.append(contrib_path)
        import sascorer

        _SASCORE_MODULE = sascorer
        return sascorer
    except Exception:
        return None


def calculate_sa_score(mol: Chem.Mol) -> float | None:
    """Calculate Ertl & Schuffenhauer Synthetic Accessibility (SA) score (1-10, lower is better)."""
    try:
        scorer = get_sascorer()
        if scorer is not None and mol is not None:
            return float(scorer.calculateScore(mol))
        if scorer is None:
            warnings.warn(
                "sascorer module unavailable; returning None for SA score.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
        return 0.0
    except Exception as e:
        warnings.warn(f"Error calculating SA score: {e}", RuntimeWarning, stacklevel=2)
        return None


# ── Sidecar CSV Cache Conventions ─────────────────────────────────────────────

SIDECAR_SCORE_FILES: dict[str, tuple[str, tuple[str, ...]]] = {
    "molskill": ("scores_molskill.csv", ("molskill_score",)),
    "stoplight": ("scores_stoplight.csv", ("stoplight_score",)),
    "aizynthfinder": (
        "scores_aizynthfinder.csv",
        ("aizynthfinder_score", "aizynthfinder_state_score"),
    ),
}


def load_sidecar_scores(run_dir: Path | None) -> dict[str, pl.DataFrame]:
    """Load any pre-computed sidecar score CSVs present in ``run_dir``."""
    loaded: dict[str, pl.DataFrame] = {}
    if run_dir is None or not run_dir.exists():
        return loaded

    for scorer_name, (filename, cols) in SIDECAR_SCORE_FILES.items():
        path = run_dir / filename
        if not path.exists():
            continue
        try:
            df = pl.read_csv(path)
            if "smiles" not in df.columns:
                continue
            present = [c for c in cols if c in df.columns]
            if present:
                loaded[scorer_name] = df.select(["smiles", *present]).unique(
                    subset=["smiles"], keep="first", maintain_order=True
                )
        except Exception as exc:
            warnings.warn(
                f"Could not read sidecar score file {path}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
    return loaded


def save_sidecar_scores(run_dir: Path, filename: str, df: pl.DataFrame) -> Path:
    """Save a scorer's output DataFrame to a sidecar CSV in ``run_dir``."""
    out_path = run_dir / filename
    df.write_csv(out_path)
    return out_path


# ── Base QualityScorer Interface ──────────────────────────────────────────────


class QualityScorer(ABC):
    """Abstract base class for pluggable chemical quality scorers."""

    name: str
    columns: tuple[str, ...]
    cache_filename: str | None = None

    @abstractmethod
    def score(self, smiles: list[str]) -> pl.DataFrame:
        """Score a list of canonical SMILES and return a Polars DataFrame with a ``smiles`` column."""


class CallableQualityScorer(QualityScorer):
    """Wrap a user-supplied callable ``fn(smiles_list) -> list[float]`` as a QualityScorer."""

    def __init__(self, name: str, fn: Callable[[list[str]], list[float | None]]):
        self.name = name
        self.columns = (name,)
        self.cache_filename = f"scores_{name}.csv"
        self._fn = fn

    def score(self, smiles: list[str]) -> pl.DataFrame:
        if not smiles:
            return pl.DataFrame(schema={"smiles": pl.Utf8, self.name: pl.Float64})
        vals = [float(v) if v is not None else None for v in self._fn(smiles)]
        return pl.DataFrame(
            {"smiles": smiles, self.name: vals},
            schema={"smiles": pl.Utf8, self.name: pl.Float64},
        )


class RDKitQualityScorer(QualityScorer):
    """Fast built-in RDKit scorer computing QED, SA Score, MW, and cLogP."""

    name = "rdkit"
    columns = ("qed", "sa", "mw", "clogp")
    cache_filename = None

    def score(self, smiles: list[str]) -> pl.DataFrame:
        schema = {
            "smiles": pl.Utf8,
            "qed": pl.Float64,
            "sa": pl.Float64,
            "mw": pl.Float64,
            "clogp": pl.Float64,
        }
        if not smiles:
            return pl.DataFrame(schema=schema)

        rows = []
        for s in smiles:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                rows.append({"smiles": s, "qed": None, "sa": None, "mw": None, "clogp": None})
            else:
                rows.append(
                    {
                        "smiles": s,
                        "qed": float(QED.qed(mol)),
                        "sa": calculate_sa_score(mol),
                        "mw": float(Descriptors.MolWt(mol)),
                        "clogp": float(Descriptors.MolLogP(mol)),
                    }
                )
        return pl.DataFrame(rows, schema=schema)


# ── MolSkill Scorer ───────────────────────────────────────────────────────────

_MOLSKILL_SUBPROCESS_CODE = r"""
import json, sys
from molskill.scorer import MolSkillScorer

payload = json.loads(sys.stdin.read())
smiles = payload["smiles"]
batch_size = int(payload.get("batch_size", 64))
quiet = bool(payload.get("quiet", True))

scorer = MolSkillScorer(verbose=not quiet)
scores = []
for start in range(0, len(smiles), batch_size):
    batch = smiles[start : start + batch_size]
    scores.extend(float(s) for s in scorer.score(batch, batch_size=batch_size))

print(json.dumps({"scores": scores}))
"""


class MolSkillScorer(QualityScorer):
    """
    Adapter for Microsoft's MolSkill medicinal-chemist preference scorer.

    Runs in-process if ``molskill`` is importable in the active Python environment,
    or via subprocess using ``python_executable`` (or ``MOCKDOCK_MOLSKILL_PYTHON``).
    """

    name = "molskill"
    columns = ("molskill_score",)
    cache_filename = "scores_molskill.csv"

    def __init__(
        self,
        *,
        python_executable: str | Path | None = None,
        batch_size: int = 64,
        quiet: bool = True,
    ):
        env_py = os.environ.get("MOCKDOCK_MOLSKILL_PYTHON")
        self.python_executable = (
            str(python_executable or env_py) if (python_executable or env_py) else None
        )
        self.batch_size = batch_size
        self.quiet = quiet

    def score(self, smiles: list[str]) -> pl.DataFrame:
        schema = {"smiles": pl.Utf8, "molskill_score": pl.Float64}
        if not smiles:
            return pl.DataFrame(schema=schema)

        if self.python_executable is None:
            try:
                from molskill.scorer import MolSkillScorer as _UpstreamMolSkill

                scorer = _UpstreamMolSkill(verbose=not self.quiet)
                scores: list[float] = []
                for start in range(0, len(smiles), self.batch_size):
                    batch = smiles[start : start + self.batch_size]
                    scores.extend(float(s) for s in scorer.score(batch, batch_size=self.batch_size))
                return pl.DataFrame({"smiles": smiles, "molskill_score": scores}, schema=schema)
            except ImportError as exc:
                raise ImportError(
                    "MolSkill is not installed in the current environment and no external "
                    "interpreter was configured. Install microsoft/molskill in a dedicated "
                    "environment and pass python_executable=... or set MOCKDOCK_MOLSKILL_PYTHON."
                ) from exc

        proc = subprocess.run(
            [self.python_executable, "-c", _MOLSKILL_SUBPROCESS_CODE],
            input=json.dumps(
                {"smiles": smiles, "batch_size": self.batch_size, "quiet": self.quiet}
            ),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"MolSkill subprocess failed (code {proc.returncode}): {proc.stderr.strip()}"
            )
        # Parse last JSON line (ignoring any library startup prints)
        last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
        scores = json.loads(last_line)["scores"]
        return pl.DataFrame({"smiles": smiles, "molskill_score": scores}, schema=schema)


# ── STOPLIGHT Scorer ──────────────────────────────────────────────────────────

_STOPLIGHT_OPTIONS = {
    "FSP3": True,
    "ALogP": True,
    "Molecular Weight": True,
    "Number of Rotatable Bonds": True,
    "Polar Surface Area": True,
    "Solubility in Water (mg/L)": True,
    "AmpC \u03b2-lactamase aggregation": True,
    "Cysteine protease cruzain aggregation": True,
    "Firefly Luciferase interference": True,
    "Nano Luciferase interference": True,
    "Redox interference": True,
    "Thiol interference": True,
    "BBB Permeability": True,
    "CACO2": True,
    "CNS Activity": True,
    "Hepatic Stability": True,
    "Microsomal Half-life Sub-cellular": True,
    "Microsomal Half-life Tissue": True,
    "Microsomal Intrinsic Clearance": True,
    "Oral Bioavailability": True,
    "Plasma Half-life": True,
    "Plasma Protein Binding": True,
    "Renal Clearance": True,
    "drop_invalid": False,
    "precision": 2,
}

_STOPLIGHT_SUBPROCESS_CODE = r"""
import contextlib, csv, io, json, os, sys

payload = json.loads(sys.stdin.read())
smiles_list = payload["smiles"]
options = payload["options"]
stoplight_dir = payload["stoplight_dir"]

os.chdir(stoplight_dir)
if stoplight_dir not in sys.path:
    sys.path.insert(0, stoplight_dir)

from Stoplight.main import get_csv_from_smiles

with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    csv_text = get_csv_from_smiles(smiles_list=smiles_list, options=options)

rows = list(csv.DictReader(io.StringIO(csv_text)))
scores_map = {}
for row in rows:
    val = row.get("OverallScore")
    try:
        scores_map[row["SMILES"]] = float(val) if val not in (None, "") else None
    except ValueError:
        scores_map[row["SMILES"]] = None

print(json.dumps({"scores": [scores_map.get(s) for s in smiles_list]}))
"""


class StoplightScorer(QualityScorer):
    """
    Adapter for UNC's STOPLIGHT hit-scoring calculator (``jimmyjbling/Stoplight``).

    Runs in-process if ``Stoplight.main`` is importable, or via subprocess using
    ``stoplight_dir`` (``MOCKDOCK_STOPLIGHT_DIR``) and ``python_executable``
    (``MOCKDOCK_STOPLIGHT_PYTHON``).
    """

    name = "stoplight"
    columns = ("stoplight_score",)
    cache_filename = "scores_stoplight.csv"

    def __init__(
        self,
        *,
        stoplight_dir: str | Path | None = None,
        python_executable: str | Path | None = None,
        timeout_sec: int | None = None,
    ):
        env_dir = os.environ.get("MOCKDOCK_STOPLIGHT_DIR")
        env_py = os.environ.get("MOCKDOCK_STOPLIGHT_PYTHON")
        self.stoplight_dir = str(stoplight_dir or env_dir) if (stoplight_dir or env_dir) else None
        self.python_executable = (
            str(python_executable or env_py) if (python_executable or env_py) else None
        )
        self.timeout_sec = timeout_sec

    def score(self, smiles: list[str]) -> pl.DataFrame:
        schema = {"smiles": pl.Utf8, "stoplight_score": pl.Float64}
        if not smiles:
            return pl.DataFrame(schema=schema)

        if self.python_executable is None and self.stoplight_dir is None:
            try:
                from Stoplight.main import get_csv_from_smiles

                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    csv_text = get_csv_from_smiles(smiles_list=smiles, options=_STOPLIGHT_OPTIONS)
                rows = list(csv.DictReader(io.StringIO(csv_text)))
                scores_map = {
                    r["SMILES"]: (float(r["OverallScore"]) if r.get("OverallScore") else None)
                    for r in rows
                }
                return pl.DataFrame(
                    {"smiles": smiles, "stoplight_score": [scores_map.get(s) for s in smiles]},
                    schema=schema,
                )
            except ImportError as exc:
                raise ImportError(
                    "STOPLIGHT is not importable and no repository path was configured. "
                    "Clone https://github.com/jimmyjbling/Stoplight, install its requirements, "
                    "and set MOCKDOCK_STOPLIGHT_DIR (and optionally MOCKDOCK_STOPLIGHT_PYTHON)."
                ) from exc

        if not self.stoplight_dir:
            raise ValueError(
                "stoplight_dir (or MOCKDOCK_STOPLIGHT_DIR) is required when running STOPLIGHT via subprocess."
            )

        py_exe = self.python_executable or sys.executable
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{self.stoplight_dir}:{env.get('PYTHONPATH', '')}"
        proc = subprocess.run(
            [py_exe, "-c", _STOPLIGHT_SUBPROCESS_CODE],
            input=json.dumps(
                {
                    "smiles": smiles,
                    "options": _STOPLIGHT_OPTIONS,
                    "stoplight_dir": self.stoplight_dir,
                }
            ),
            cwd=self.stoplight_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"STOPLIGHT subprocess failed (code {proc.returncode}): {proc.stderr.strip()}"
            )
        last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
        scores = json.loads(last_line)["scores"]
        return pl.DataFrame({"smiles": smiles, "stoplight_score": scores}, schema=schema)


# ── AiZynthFinder Scorer ──────────────────────────────────────────────────────

_AIZYNTH_SUBPROCESS_CODE = r"""
import json, sys
from aizynthfinder.aizynthfinder import AiZynthFinder

payload = json.loads(sys.stdin.read())
smiles_list = payload["smiles"]
config_path = payload["config_path"]

finder = AiZynthFinder(configfile=config_path)
binary_scores = []
state_scores = []

for smi in smiles_list:
    try:
        finder.target_smiles = smi
        finder.expansion_policy.select(finder.expansion_policy.items)
        finder.filter_policy.select(finder.filter_policy.items)
        finder.stock.select(finder.stock.items)
        finder.tree_search()
        finder.build_routes()
        solved = any(rt.is_solved for rt in finder.routes.reaction_trees)
        binary_scores.append(1.0 if solved else 0.0)
        top_score_dict = finder.routes.scores[0] if len(finder.routes) > 0 else {}
        state_scores.append(
            float(top_score_dict.get("state score", 0.0))
            if isinstance(top_score_dict, dict)
            else 0.0
        )
    except Exception:
        binary_scores.append(0.0)
        state_scores.append(0.0)

print(json.dumps({"binary_scores": binary_scores, "state_scores": state_scores}))
"""


class AiZynthFinderScorer(QualityScorer):
    """
    Adapter for AiZynthFinder retrosynthetic feasibility scoring.

    Installable on Python 3.11-3.12 via ``pip install "mockdock[aizynthfinder]"``
    (download public models once via ``download_public_data ~/.mockdock/aizynthfinder``).
    Also supports running via an isolated Python environment (``MOCKDOCK_AIZYNTH_PYTHON``).
    """

    name = "aizynthfinder"
    columns = ("aizynthfinder_score", "aizynthfinder_state_score")
    cache_filename = "scores_aizynthfinder.csv"

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        python_executable: str | Path | None = None,
    ):
        env_cfg = os.environ.get("MOCKDOCK_AIZYNTH_CONFIG")
        default_cfg = Path.home() / ".mockdock" / "aizynthfinder" / "config.yml"
        if config_path is not None:
            self.config_path: Path | None = Path(config_path)
        elif env_cfg:
            self.config_path = Path(env_cfg)
        elif default_cfg.exists():
            self.config_path = default_cfg
        else:
            self.config_path = None

        env_py = os.environ.get("MOCKDOCK_AIZYNTH_PYTHON")
        self.python_executable = (
            str(python_executable or env_py) if (python_executable or env_py) else None
        )

    def score(self, smiles: list[str]) -> pl.DataFrame:
        schema = {
            "smiles": pl.Utf8,
            "aizynthfinder_score": pl.Float64,
            "aizynthfinder_state_score": pl.Float64,
        }
        if not smiles:
            return pl.DataFrame(schema=schema)

        if self.config_path is None or not self.config_path.exists():
            raise FileNotFoundError(
                "AiZynthFinder config.yml not found. Download public models with "
                "`download_public_data ~/.mockdock/aizynthfinder` or pass config_path=... / "
                "set MOCKDOCK_AIZYNTH_CONFIG."
            )

        if self.python_executable is None:
            try:
                from aizynthfinder.aizynthfinder import AiZynthFinder
            except ImportError as exc:
                raise ImportError(
                    "AiZynthFinder is not installed in the current environment. "
                    'Install on Python 3.11-3.12 with `pip install "mockdock[aizynthfinder]"` '
                    "or set MOCKDOCK_AIZYNTH_PYTHON to an isolated environment."
                ) from exc

            finder = AiZynthFinder(configfile=str(self.config_path))
            binary_scores: list[float] = []
            state_scores: list[float] = []
            for smi in smiles:
                try:
                    finder.target_smiles = smi
                    finder.expansion_policy.select(finder.expansion_policy.items)
                    finder.filter_policy.select(finder.filter_policy.items)
                    finder.stock.select(finder.stock.items)
                    finder.tree_search()
                    finder.build_routes()
                    solved = any(rt.is_solved for rt in finder.routes.reaction_trees)
                    binary_scores.append(1.0 if solved else 0.0)
                    top_score_dict = finder.routes.scores[0] if len(finder.routes) > 0 else {}
                    state_scores.append(
                        float(top_score_dict.get("state score", 0.0))
                        if isinstance(top_score_dict, dict)
                        else 0.0
                    )
                except Exception:
                    binary_scores.append(0.0)
                    state_scores.append(0.0)

            return pl.DataFrame(
                {
                    "smiles": smiles,
                    "aizynthfinder_score": binary_scores,
                    "aizynthfinder_state_score": state_scores,
                },
                schema=schema,
            )

        proc = subprocess.run(
            [self.python_executable, "-c", _AIZYNTH_SUBPROCESS_CODE],
            input=json.dumps({"smiles": smiles, "config_path": str(self.config_path)}),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"AiZynthFinder subprocess failed (code {proc.returncode}): {proc.stderr.strip()}"
            )
        last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
        data = json.loads(last_line)
        return pl.DataFrame(
            {
                "smiles": smiles,
                "aizynthfinder_score": data["binary_scores"],
                "aizynthfinder_state_score": data["state_scores"],
            },
            schema=schema,
        )


# ── Scorer Registry ───────────────────────────────────────────────────────────

BUILTIN_SCORERS: dict[str, type[QualityScorer]] = {
    "molskill": MolSkillScorer,
    "stoplight": StoplightScorer,
    "aizynthfinder": AiZynthFinderScorer,
}


def resolve_scorer(
    spec: str | QualityScorer | tuple[str, Callable[[list[str]], list[float | None]]],
) -> QualityScorer:
    """Resolve a scorer name, QualityScorer instance, or ``(name, callable)`` tuple."""
    if isinstance(spec, QualityScorer):
        return spec
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in BUILTIN_SCORERS:
            return BUILTIN_SCORERS[key]()
        raise ValueError(
            f"Unknown scorer '{spec}'. Built-in optional scorers: {sorted(BUILTIN_SCORERS)}."
        )
    if isinstance(spec, tuple) and len(spec) == 2 and callable(spec[1]):
        return CallableQualityScorer(name=str(spec[0]), fn=spec[1])
    raise TypeError(
        f"Unsupported scorer specification: {spec!r}. Expected str, QualityScorer, or (name, callable)."
    )
