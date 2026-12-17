from __future__ import annotations

import numpy as np
import pytest

from mockdock.metrics import (
    auc_from_curve,
    compute_distribution_comparison,
    running_top_k_curve,
)


@pytest.mark.unit
def test_running_top_k_matches_bruteforce():
    scores = [0.2, 0.8, 0.5, 0.9, 0.3, 0.95, 0.1, 0.85, 0.7]
    smiles = ["A", "B", "C", "A", "D", "B", "E", "F", "C"]
    k = 3

    fast = running_top_k_curve(scores, smiles, k=k)

    # Brute-force reference
    seen: dict[str, float] = {}
    expected = []
    for s, sm in zip(scores, smiles):
        if sm not in seen or s > seen[sm]:
            seen[sm] = s
        top = (sorted(seen.values(), reverse=True) + [0.0] * k)[:k]
        expected.append(sum(top) / k)

    assert np.allclose(fast, expected, atol=1e-12)
    assert 0.0 <= auc_from_curve(fast) <= 1.0


@pytest.mark.unit
def test_distribution_comparison_cliffs_delta_and_direction():
    ref = np.linspace(0.2, 0.4, 20)
    gen = np.linspace(0.6, 0.8, 20)

    # Completely separated: every gen > every ref -> Cliff's Delta = +1.0
    res_higher = compute_distribution_comparison(gen, ref, higher_is_better=True, min_samples=10)
    assert res_higher["insufficient_sample"] is False
    assert res_higher["cliffs_delta"] == pytest.approx(1.0)
    assert res_higher["superior_effect"] == pytest.approx(1.0)
    assert res_higher["wasserstein_dist"] > 0.0
    assert res_higher["ks_pvalue"] < 0.01
    assert res_higher["mwu_pvalue"] < 0.01

    # When lower is better, superior_effect flips sign
    res_lower = compute_distribution_comparison(gen, ref, higher_is_better=False, min_samples=10)
    assert res_lower["cliffs_delta"] == pytest.approx(1.0)
    assert res_lower["superior_effect"] == pytest.approx(-1.0)


@pytest.mark.unit
def test_distribution_comparison_min_samples_guard():
    ref = [0.5] * 20
    gen = [0.6, 0.7, 0.8]
    res = compute_distribution_comparison(gen, ref, higher_is_better=True, min_samples=10)
    assert res["insufficient_sample"] is True
    assert res["n_gen"] == 3
    assert res["cliffs_delta"] is None
    assert res["wasserstein_dist"] is None
    assert res["gen_median"] == pytest.approx(0.7)
