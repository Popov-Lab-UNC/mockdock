# src/mockdock/metrics.py
"""
Pure, stateless metric computation utilities for mockdock evaluation.

Covers the three metric families from the MOCKDOCK paper:
- Sampling metrics (validity, uniqueness, fragment adherence, novelty, EYR, MedChem pass rate, diversity)
- Optimization metrics (O(N log k) running top-k, avg_top_k, auc_top_k, capped & uncapped, pose validity)
- Chemical quality distribution tests vs. experimental reference series (Cliff's Delta, W1, KS, MWU)
"""

from __future__ import annotations

import bisect
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import stats


@dataclass(frozen=True)
class QualityMetricSpec:
    """Metadata describing a chemical quality metric and its favorable direction."""

    name: str
    label: str
    higher_is_better: bool
    fmt: str = ".3f"


QUALITY_METRIC_SPECS: tuple[QualityMetricSpec, ...] = (
    QualityMetricSpec("qed", "QED", higher_is_better=True, fmt=".3f"),
    QualityMetricSpec("sa", "SA Score", higher_is_better=False, fmt=".3f"),
    QualityMetricSpec("molskill_score", "MolSkill", higher_is_better=False, fmt=".2f"),
    QualityMetricSpec("stoplight_score", "STOPLIGHT", higher_is_better=False, fmt=".3f"),
    QualityMetricSpec(
        "aizynthfinder_state_score", "AiZynthFinder", higher_is_better=True, fmt=".3f"
    ),
    QualityMetricSpec("mw", "MW (Da)", higher_is_better=False, fmt=".1f"),
    QualityMetricSpec("clogp", "cLogP", higher_is_better=False, fmt=".2f"),
)

QUALITY_METRIC_MAP: dict[str, QualityMetricSpec] = {m.name: m for m in QUALITY_METRIC_SPECS}


# ── Diversity & Novelty Helpers ───────────────────────────────────────────────


def compute_morgan_fingerprints(mols: list[Chem.Mol], radius: int = 2, n_bits: int = 2048) -> list:
    """Compute Morgan bit-vector fingerprints for a list of RDKit molecules."""
    return [AllChem.GetMorganFingerprintAsBitVect(m, radius, n_bits) for m in mols if m is not None]


def tanimoto_diversity_from_fps(fps: list, max_samples: int = 1000, seed: int = 42) -> float:
    """Compute average pairwise Tanimoto distance among precomputed fingerprints."""
    n = len(fps)
    if n < 2:
        return 0.0

    if n > max_samples:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(n), max_samples))
        fps = [fps[i] for i in indices]
        n = len(fps)

    total_sim = 0.0
    total_pairs = 0
    for i in range(n - 1):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        total_sim += sum(sims)
        total_pairs += len(sims)

    if total_pairs == 0:
        return 0.0
    return float(1.0 - (total_sim / total_pairs))


def tanimoto_diversity(smiles_list: list[str], max_samples: int = 1000, seed: int = 42) -> float:
    """Compute average pairwise Tanimoto distance among SMILES strings."""
    if len(smiles_list) < 2:
        return 0.0
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    fps = compute_morgan_fingerprints([m for m in mols if m is not None])
    return tanimoto_diversity_from_fps(fps, max_samples=max_samples, seed=seed)


def scaffold_diversity(smiles_list: list[str]) -> float:
    """Fraction of unique Bemis-Murcko scaffolds among valid SMILES."""
    if not smiles_list:
        return 0.0
    scaffolds = set()
    for s in smiles_list:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False)
        if scaffold:
            scaffolds.add(scaffold)
    return len(scaffolds) / len(smiles_list)


def novelty(generated: list[str], reference: set[str]) -> float | None:
    """Fraction of generated canonical SMILES absent from the reference set (None if empty)."""
    if not generated:
        return None
    if not reference:
        return 1.0
    novel = sum(1 for s in generated if s not in reference)
    return novel / len(generated)


def snn_from_fps(gen_fps: list, ref_fps: list) -> float:
    """Average maximum Tanimoto similarity to the nearest neighbor in reference fingerprints."""
    if not gen_fps or not ref_fps:
        return 0.0
    max_sims = [max(DataStructs.BulkTanimotoSimilarity(g_fp, ref_fps)) for g_fp in gen_fps]
    return float(np.mean(max_sims))


def snn(generated: list[str], reference: list[str]) -> float:
    """Average maximum Tanimoto similarity between generated and reference SMILES."""
    if not generated or not reference:
        return 0.0
    gen_mols = [Chem.MolFromSmiles(s) for s in generated]
    ref_mols = [Chem.MolFromSmiles(s) for s in reference]
    gen_fps = compute_morgan_fingerprints([m for m in gen_mols if m is not None])
    ref_fps = compute_morgan_fingerprints([m for m in ref_mols if m is not None])
    return snn_from_fps(gen_fps, ref_fps)


# ── Optimization Metrics (O(N log k)) ─────────────────────────────────────────


def running_top_k_curve(
    scores: list[float | None],
    smiles: list[str | None] | None = None,
    *,
    k: int = 10,
    effective_budget: int | None = None,
    floor_zero: bool = True,
) -> list[float]:
    """
    Compute the running top-k average score over unique molecules in O(N log k).

    Each step maintains the top-k highest scores seen so far across unique SMILES,
    zero-padded to length k. If ``effective_budget`` exceeds ``len(scores)``, the
    final running score is carried forward to ``effective_budget``.
    """
    if not scores or k <= 0:
        return []

    if smiles is None:
        smiles = [None] * len(scores)

    # Maintain sorted ascending list of at most k top scores
    top_k_asc: list[float] = []
    top_k_sum = 0.0
    unique_seen: dict[str | int, float] = {}
    running_avg: list[float] = []

    for idx, (raw_s, sm) in enumerate(zip(scores, smiles)):
        key: str | int = sm if sm is not None else idx
        if raw_s is None or (isinstance(raw_s, float) and np.isnan(raw_s)):
            score_val = 0.0
        else:
            score_val = float(raw_s)
            if floor_zero and score_val < 0.0:
                score_val = 0.0

        prev = unique_seen.get(key)
        if prev is None:
            unique_seen[key] = score_val
            if len(top_k_asc) < k:
                bisect.insort(top_k_asc, score_val)
                top_k_sum += score_val
            elif score_val > top_k_asc[0]:
                removed = top_k_asc.pop(0)
                top_k_sum -= removed
                bisect.insort(top_k_asc, score_val)
                top_k_sum += score_val
        elif score_val > prev:
            unique_seen[key] = score_val
            # If prev was inside top_k_asc, replace it; otherwise check if score_val enters
            if len(top_k_asc) < k or prev >= top_k_asc[0]:
                pos = bisect.bisect_left(top_k_asc, prev)
                if pos < len(top_k_asc) and top_k_asc[pos] == prev:
                    top_k_asc.pop(pos)
                    top_k_sum -= prev
                    bisect.insort(top_k_asc, score_val)
                    top_k_sum += score_val
                elif len(top_k_asc) < k:
                    bisect.insort(top_k_asc, score_val)
                    top_k_sum += score_val
                elif score_val > top_k_asc[0]:
                    removed = top_k_asc.pop(0)
                    top_k_sum -= removed
                    bisect.insort(top_k_asc, score_val)
                    top_k_sum += score_val
            elif score_val > top_k_asc[0]:
                removed = top_k_asc.pop(0)
                top_k_sum -= removed
                bisect.insort(top_k_asc, score_val)
                top_k_sum += score_val

        running_avg.append(float(top_k_sum / k))

    if effective_budget is not None and effective_budget > len(running_avg):
        last_val = running_avg[-1] if running_avg else 0.0
        running_avg.extend([last_val] * (effective_budget - len(running_avg)))

    return running_avg


def auc_from_curve(curve: list[float]) -> float:
    """Normalized trapezoidal area under a uniform-step curve on x = 1..N."""
    n_pts = len(curve)
    if n_pts == 0:
        return 0.0
    if n_pts == 1:
        return float(curve[0])
    area = 0.5 * (curve[0] + curve[-1]) + sum(curve[1:-1])
    return float(area / (n_pts - 1))


def auc_top_k(
    df: pl.DataFrame,
    *,
    k: int = 10,
    effective_budget: int | None = None,
    score_col: str = "reward_score",
) -> float:
    """Compute AUC of the running top-k average score over cumulative oracle calls."""
    if df.is_empty() or score_col not in df.columns:
        return 0.0

    scores = df[score_col].to_list()
    smiles_col = "smiles" if "smiles" in df.columns else "original_smiles"
    smiles = df[smiles_col].to_list() if smiles_col in df.columns else None
    curve = running_top_k_curve(scores, smiles, k=k, effective_budget=effective_budget)
    return auc_from_curve(curve)


# ── Distribution Comparison vs. Reference Series (Paper Section 4.4) ──────────


def compute_distribution_comparison(
    gen_vals: np.ndarray | list[float],
    ref_vals: np.ndarray | list[float],
    *,
    higher_is_better: bool = True,
    min_samples: int = 10,
) -> dict[str, Any]:
    """
    Compare a generated molecule property distribution against an experimental reference series.

    Computes central tendencies (median, IQR, mean, std), Cliff's Delta effect size
    (``delta in [-1, 1]``), favorable-oriented effect size (``superior_effect``),
    Wasserstein-1 distance, two-sample Kolmogorov-Smirnov test, and Mann-Whitney U test.

    If ``len(gen_clean) < min_samples``, distribution tests are skipped (returned as ``None``)
    and ``insufficient_sample`` is set to ``True``.
    """
    gen_arr = np.asarray(gen_vals, dtype=float)
    ref_arr = np.asarray(ref_vals, dtype=float)
    gen_clean = gen_arr[np.isfinite(gen_arr)]
    ref_clean = ref_arr[np.isfinite(ref_arr)]

    n_gen = int(len(gen_clean))
    n_ref = int(len(ref_clean))

    result: dict[str, Any] = {
        "n_gen": n_gen,
        "n_ref": n_ref,
        "insufficient_sample": n_gen < min_samples,
        "ref_median": None,
        "ref_iqr": None,
        "ref_mean": None,
        "ref_std": None,
        "gen_median": None,
        "gen_iqr": None,
        "gen_mean": None,
        "gen_std": None,
        "median_diff": None,
        "mean_diff": None,
        "cliffs_delta": None,
        "superior_effect": None,
        "wasserstein_dist": None,
        "ks_statistic": None,
        "ks_pvalue": None,
        "mwu_pvalue": None,
    }

    if n_ref == 0:
        return result

    ref_med = float(np.median(ref_clean))
    ref_iqr = float(np.percentile(ref_clean, 75) - np.percentile(ref_clean, 25))
    ref_mean = float(np.mean(ref_clean))
    ref_std = float(np.std(ref_clean, ddof=1)) if n_ref > 1 else 0.0
    result.update(
        {
            "ref_median": ref_med,
            "ref_iqr": ref_iqr,
            "ref_mean": ref_mean,
            "ref_std": ref_std,
        }
    )

    if n_gen == 0:
        return result

    gen_med = float(np.median(gen_clean))
    gen_iqr = float(np.percentile(gen_clean, 75) - np.percentile(gen_clean, 25))
    gen_mean = float(np.mean(gen_clean))
    gen_std = float(np.std(gen_clean, ddof=1)) if n_gen > 1 else 0.0
    result.update(
        {
            "gen_median": gen_med,
            "gen_iqr": gen_iqr,
            "gen_mean": gen_mean,
            "gen_std": gen_std,
            "median_diff": gen_med - ref_med,
            "mean_diff": gen_mean - ref_mean,
        }
    )

    if n_gen < min_samples:
        return result

    w1 = float(stats.wasserstein_distance(gen_clean, ref_clean))
    ks_res = stats.ks_2samp(gen_clean, ref_clean)
    mwu_res = stats.mannwhitneyu(gen_clean, ref_clean, alternative="two-sided")
    u_stat = float(mwu_res.statistic)
    cliffs_delta = float((2.0 * u_stat) / (n_gen * n_ref) - 1.0)
    superior_effect = cliffs_delta if higher_is_better else -cliffs_delta

    result.update(
        {
            "cliffs_delta": cliffs_delta,
            "superior_effect": superior_effect,
            "wasserstein_dist": w1,
            "ks_statistic": float(ks_res.statistic),
            "ks_pvalue": float(ks_res.pvalue),
            "mwu_pvalue": float(mwu_res.pvalue),
        }
    )
    return result
