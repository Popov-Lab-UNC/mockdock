"""Unified initial-compound selection and warm-up helpers for MOCKDOCK experiments."""

from __future__ import annotations

import logging
import math
import pathlib

log = logging.getLogger(__name__)


def select_initial_compounds(
    oracle,
    n_warmup: int = 25,
    output_dir: pathlib.Path | None = None,
) -> list[tuple[str, float]]:
    """Select positive-scoring initial compounds consistently across all models.

    Behaviour:
      1. If ``n_warmup <= 0``, returns ``[]`` without touching the oracle.
      2. Reads ``oracle.get_initial_compounds()``.
      3. Uses pre-computed ``reward_score`` or ``score`` when available so no
         oracle docking budget is consumed; falls back to ``oracle.score()``
         only if neither column is present.
      4. Filters to finite ``score > 0``, deduplicates by ``canonical_smiles``
         keeping the highest score, sorts descending by score (breaking ties
         deterministically by SMILES), and returns up to ``n_warmup`` entries.
      5. Optionally writes ``output_dir / "initial_compounds_warmup.csv"``.
    """
    if n_warmup <= 0:
        log.info("Initial-compound warm-up disabled (n_warmup=%d).", n_warmup)
        return []

    initial_df = oracle.get_initial_compounds()
    if initial_df.is_empty():
        log.info("No initial compounds available for warm-up.")
        return []

    smiles_col = (
        "canonical_smiles"
        if "canonical_smiles" in initial_df.columns
        else "smiles"
    )
    score_col = None
    for candidate in ("reward_score", "score"):
        if candidate in initial_df.columns:
            score_col = candidate
            break

    raw_scores: dict[str, float] = {}
    if score_col is not None:
        log.info(
            "Using pre-computed '%s' column for %d initial compounds.",
            score_col,
            len(initial_df),
        )
        for row in initial_df.iter_rows(named=True):
            smi = row[smiles_col]
            val = row[score_col]
            if (
                smi
                and val is not None
                and not (isinstance(val, float) and math.isnan(val))
            ):
                fval = float(val)
                if smi not in raw_scores or fval > raw_scores[smi]:
                    raw_scores[smi] = fval
    else:
        subset = initial_df.head(n_warmup)
        smiles_list = [s for s in subset[smiles_col].to_list() if s]
        log.info(
            "No pre-computed scores found; scoring %d initial compounds via oracle …",
            len(smiles_list),
        )
        scored = oracle.score(smiles_list)
        for smi, val in scored.items():
            if val is not None and not math.isnan(float(val)):
                raw_scores[smi] = float(val)

    # Filter to score > 0, sort descending by score (tie-break by SMILES)
    positive = [(smi, sc) for smi, sc in raw_scores.items() if sc > 0.0]
    positive.sort(key=lambda pair: (-pair[1], pair[0]))
    selected = positive[:n_warmup]

    log.info(
        "Selected %d/%d initial compounds with score > 0 (max_n=%d, best=%.4f).",
        len(selected),
        len(raw_scores),
        n_warmup,
        selected[0][1] if selected else 0.0,
    )

    if output_dir is not None:
        output_dir = pathlib.Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        warmup_csv = output_dir / "initial_compounds_warmup.csv"
        with open(warmup_csv, "w", encoding="utf-8") as fh:
            fh.write("smiles,score\n")
            for smi, sc in selected:
                fh.write(f"{smi},{sc}\n")
        log.info("Warm-up compounds saved to %s", warmup_csv)

    return selected
