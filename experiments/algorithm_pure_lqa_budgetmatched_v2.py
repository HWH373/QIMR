"""
algorithm_pure_lqa_budgetmatched_v2.py

Compute-budget-matched Pure LQA baseline.

Definition
----------
For each MIMO frame:
  1) draw K independent random +/-1 spin references;
  2) run K LQA paths in parallel;
  3) each path runs n_iter_total = 160 * 500 = 80,000 LQA iterations;
  4) hard-decision each path;
  5) select the path with minimum exact ML energy.

With K=5, the total LQA path-iteration budget per frame is:
    5 * 80,000 = 400,000
which matches the proposed detector's:
    500 generations * 5 LQA paths/generation * 160 iterations/path = 400,000.

No population evolution, reproduction, mutation, diversity selection, or
LQA-result injection is used.
"""
from __future__ import annotations

import cupy as cp

from algorithm_adaptive_mutation_v1 import (
    GPUDtypes,
    BatchedFactorizedModel,
    BatchedReferenceLQAAdam,
    objective_population,
)


def pure_lqa_budgetmatched_detector(
    H: cp.ndarray,
    y: cp.ndarray,
    M: int,
    *,
    n_starts: int = 5,
    n_iter_total: int = 160 * 500,
    gamma: float = 4.0,
    lr: float = 0.34,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    init_scale: float = 0.05,
    reference_strength: float = 1.0,
    add_lqa_noise: bool = False,
    seed: int = 0,
    return_diagnostics: bool = False,
):
    if n_starts <= 0:
        raise ValueError("n_starts must be positive.")
    if n_iter_total <= 0:
        raise ValueError("n_iter_total must be positive.")

    dtypes = GPUDtypes.from_precision(False)
    model = BatchedFactorizedModel(H, y, M, dtypes=dtypes)
    rng = cp.random.RandomState(int(seed))

    refs01 = rng.randint(
        0, 2, size=(model.T, int(n_starts), model.n_spins), dtype=cp.int8
    )
    references = refs01 * 2 - 1

    lqa = BatchedReferenceLQAAdam(
        model,
        n_iter=int(n_iter_total),
        gamma=gamma,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        init_scale=init_scale,
        rng=rng,
    )
    lqa.set_references(
        references,
        reference_strength=reference_strength,
        add_noise=add_lqa_noise,
    )

    # (T, K, Ns)
    q_all = lqa.run_final_spins()

    # Exact ML energy for all K outputs, then select the best path per frame.
    e_all = objective_population(q_all, model.H, model.y, M, dtypes=dtypes)
    best_idx = cp.argmin(e_all, axis=1)
    rows = cp.arange(model.T)
    q_best = q_all[rows, best_idx, :]
    best_energy = e_all[rows, best_idx]

    if not return_diagnostics:
        return q_best

    return q_best, {
        "best_energy": best_energy,
        "all_path_energy": e_all,
        "n_starts": int(n_starts),
        "n_iter_total_per_start": int(n_iter_total),
        "total_lqa_path_iterations_per_frame": int(n_starts) * int(n_iter_total),
    }


__all__ = ["pure_lqa_budgetmatched_detector"]
