from __future__ import annotations

"""
algorithm_adaptive_mutation_v1.py

Self-contained GPU adaptive-mutation detector used by the current MIMO experiments.

Runtime project-file dependencies
---------------------------------
For detection with already prepared H/y: none beyond this file and Python packages.
For the built-in synthetic SNR test CLI: H_Ising_ensemble_snr.py.

This file intentionally inlines the exact factorized Gray-QAM / LQA core that the
current experiments used, so it does NOT depend on algorithm_alns_v1_5.py,
algorithm_alns_v2_2.py, or mps_factorized_topk_v3.py.

Per generation
--------------
    population
      -> greedy diverse Top-K references (best-energy first)
      -> K-path LQA
      -> inject K LQA outputs into K worst population members
      -> select R lowest-energy exact-distinct reproduction parents
      -> retain all R parents
      -> fill P-R slots by Bernoulli bit mutation of parents (round-robin)
      -> mutation probability follows a stage schedule
      -> update per-trial global best

The mutation schedule can be parameterized either by raw probabilities, e.g.
    mutation_ps=(0.04, 0.02, 0.01)
or by expected flipped bits, e.g.
    mutation_bits=(8, 4, 2)
which is converted internally as p = bits / Ns.

Current schedule-ratio presets:
    A = 1:1:1
    B = 3:2:1
    C = 6:3:1

The defaults preserve the current experimental baseline: p=.04 -> .02 -> .01
with A (1:1:1), P=96, K=5, G=500 and the current LQA hyperparameters.
"""

import math
from dataclasses import dataclass
from math import log2
from typing import Optional

try:
    import cupy as cp
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "CuPy is required. For CUDA 12.x install: pip install cupy-cuda12x"
    ) from exc


# -----------------------------------------------------------------------------
# Validation and dtypes
# -----------------------------------------------------------------------------

def check_square_mqam(M: int) -> tuple[int, int]:
    if M <= 0:
        raise ValueError("M must be positive.")
    m_float = log2(M)
    if int(m_float) != m_float:
        raise ValueError("M must be a power of two.")
    m = int(m_float)
    if m % 2:
        raise ValueError("Square M-QAM requires an even log2(M).")
    return m, m // 2


@dataclass(frozen=True)
class GPUDtypes:
    real: object
    complex: object

    @classmethod
    def from_precision(cls, use_float64: bool) -> "GPUDtypes":
        return cls(cp.float64, cp.complex128) if use_float64 else cls(cp.float32, cp.complex64)


# -----------------------------------------------------------------------------
# Gray-QAM prefix-chain primitives
# -----------------------------------------------------------------------------

def _reshape_spin_axes(q: cp.ndarray, Nt: int, m: int) -> cp.ndarray:
    """Convert (..., Nt*m) into (..., Nt, 2, L)."""
    if q.shape[-1] != Nt * m:
        raise ValueError(f"Expected last dimension {Nt*m}, got {q.shape[-1]}.")
    L = m // 2
    return q.reshape(*q.shape[:-1], Nt, 2, L)


def gray_axis_value(z_axis: cp.ndarray, weights: cp.ndarray) -> cp.ndarray:
    """Evaluate one or many Gray prefix chains.

    z_axis: (..., L), output: (...)
    """
    return cp.sum(cp.cumprod(z_axis, axis=-1) * weights, axis=-1)


def gray_symbols(
    q: cp.ndarray,
    Nt: int,
    M: int,
    *,
    dtypes: GPUDtypes,
) -> cp.ndarray:
    """Map continuous/discrete spins to complex QAM symbols.

    q: (..., Ns), output: (..., Nt)
    """
    m, L = check_square_mqam(M)
    z = _reshape_spin_axes(q.astype(dtypes.real, copy=False), Nt, m)
    weights = (2 ** cp.arange(L - 1, -1, -1)).astype(dtypes.real)
    axis_values = gray_axis_value(z, weights)  # (..., Nt, 2)
    return (axis_values[..., 0] + 1j * axis_values[..., 1]).astype(
        dtypes.complex, copy=False
    )


def batched_ml_energy_from_symbols(
    x: cp.ndarray,
    H: cp.ndarray,
    y: cp.ndarray,
) -> cp.ndarray:
    """Exact ML energy for arbitrary candidate dimensions.

    H: (T,Nr,Nt), y: (T,Nr), x: (T,...,Nt), result: (T,...)
    """
    if H.ndim != 3 or y.ndim != 2 or y.shape != H.shape[:2]:
        raise ValueError("H/y shapes must be (T,Nr,Nt) and (T,Nr).")
    if x.shape[0] != H.shape[0] or x.shape[-1] != H.shape[-1]:
        raise ValueError("x trial or transmit dimension does not match H.")

    # H[t,r,n] x[t,...,n] -> hx[t,...,r]
    hx = cp.einsum("trn,t...n->t...r", H, x, optimize=True)
    expand = (slice(None),) + (None,) * (x.ndim - 2) + (slice(None),)
    residual = y[expand] - hx
    return cp.sum(residual.real * residual.real + residual.imag * residual.imag, axis=-1)


def objective_population(
    population: cp.ndarray,
    H: cp.ndarray,
    y: cp.ndarray,
    M: int,
    *,
    dtypes: GPUDtypes,
) -> cp.ndarray:
    """Exact ML energy. population: (T,P,Ns), result: (T,P)."""
    x = gray_symbols(population, H.shape[-1], M, dtypes=dtypes)
    return batched_ml_energy_from_symbols(x, H, y)


# -----------------------------------------------------------------------------
# Factorized model and fused VJP
# -----------------------------------------------------------------------------
class BatchedFactorizedModel:
    def __init__(self, H: cp.ndarray, y: cp.ndarray, M: int, *, dtypes: GPUDtypes):
        self.dtypes = dtypes
        self.H = cp.asarray(H, dtype=dtypes.complex)
        self.y = cp.asarray(y, dtype=dtypes.complex)
        if self.H.ndim != 3:
            raise ValueError("H must have shape (T,Nr,Nt).")
        if self.y.shape != self.H.shape[:2]:
            raise ValueError(f"y must have shape {self.H.shape[:2]}, got {self.y.shape}.")

        self.Hh = self.H.conj().transpose(0, 2, 1)
        self.T, self.Nr, self.Nt = self.H.shape
        self.M = int(M)
        self.m, self.L = check_square_mqam(M)
        self.n_spins = self.Nt * self.m
        self.weights = (2 ** cp.arange(self.L - 1, -1, -1)).astype(dtypes.real)

    def energy(self, z: cp.ndarray) -> cp.ndarray:
        x = gray_symbols(z, self.Nt, self.M, dtypes=self.dtypes)
        return batched_ml_energy_from_symbols(x, self.H, self.y)

    def symbols_and_local_field(self, z: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
        """Compute x(z) and dE/dz for all references in parallel.

        z: (T,K,Ns), x: (T,K,Nt), gradient: (T,K,Ns)
        """
        if z.ndim != 3 or z.shape[0] != self.T or z.shape[-1] != self.n_spins:
            raise ValueError(f"z must have shape (T,K,{self.n_spins}), got {z.shape}.")

        T, K, _ = z.shape
        axes = z.reshape(T, K, self.Nt, 2, self.L)

        # Forward chain values for all trials, references, antennas and R/I axes.
        prefix = cp.cumprod(axes, axis=-1)
        axis_values = cp.sum(prefix * self.weights, axis=-1)  # (T,K,Nt,2)
        x = (axis_values[..., 0] + 1j * axis_values[..., 1]).astype(
            self.dtypes.complex, copy=False
        )

        hx = cp.einsum("trn,tkn->tkr", self.H, x, optimize=True)
        residual = self.y[:, None, :] - hx
        u = cp.einsum("tnr,tkr->tkn", self.Hh, residual, optimize=True)

        # Prefix before k: [1, z0, z0*z1, ...].
        prefix_before = cp.empty_like(axes, dtype=self.dtypes.real)
        prefix_before[..., 0] = 1
        if self.L > 1:
            prefix_before[..., 1:] = cp.cumprod(axes[..., :-1], axis=-1)

        # Reverse recurrence R_k = w_k + z_{k+1} R_{k+1}.
        reverse = cp.empty_like(axes, dtype=self.dtypes.real)
        reverse[..., -1] = self.weights[-1]
        for k in range(self.L - 2, -1, -1):
            reverse[..., k] = self.weights[k] + axes[..., k + 1] * reverse[..., k + 1]

        # Fused VJP. No separately returned/stored Jacobian tensor.
        sensitivity = cp.empty((T, K, self.Nt, 2), dtype=self.dtypes.real)
        sensitivity[..., 0] = -2 * u.real
        sensitivity[..., 1] = -2 * u.imag
        gradient_axes = sensitivity[..., None] * prefix_before * reverse
        return x, gradient_axes.reshape(T, K, self.n_spins)


# -----------------------------------------------------------------------------
# LQA: K is the batch/reference dimension
# -----------------------------------------------------------------------------
class BatchedReferenceLQAAdam:
    """Run K independent GA-seeded LQA paths per trial in one GPU batch."""

    def __init__(
        self,
        model: BatchedFactorizedModel,
        *,
        n_iter: int,
        gamma: float,
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-7,
        init_scale: float = 0.02,
        rng: Optional[cp.random.RandomState] = None,
    ) -> None:
        if n_iter <= 0:
            raise ValueError("n_iter must be positive.")
        self.model = model
        self.n_iter = int(n_iter)
        r = model.dtypes.real
        self.gamma = r(gamma)
        self.lr = r(lr)
        self.beta1 = r(beta1)
        self.beta2 = r(beta2)
        self.eps = r(eps)
        self.init_scale = r(init_scale)
        self.rng = rng if rng is not None else cp.random.RandomState()

        self.w: Optional[cp.ndarray] = None
        self.m1: Optional[cp.ndarray] = None
        self.m2: Optional[cp.ndarray] = None

    def set_references(
        self,
        references: cp.ndarray,
        *,
        reference_strength: float,
        add_noise: bool,
    ) -> None:
        """Initialize from references with shape (T,K,Ns)."""
        if (
            references.ndim != 3
            or references.shape[0] != self.model.T
            or references.shape[-1] != self.model.n_spins
        ):
            raise ValueError(
                f"references must have shape (T,K,{self.model.n_spins}), got {references.shape}."
            )
        shape = references.shape
        if self.w is None or self.w.shape != shape:
            self.w = cp.empty(shape, dtype=self.model.dtypes.real)
            self.m1 = cp.empty_like(self.w)
            self.m2 = cp.empty_like(self.w)

        self.w[...] = self.model.dtypes.real(reference_strength) * references
        if add_noise:
            noise = self.rng.random_sample(shape, dtype=self.model.dtypes.real) - 0.5
            self.w += self.init_scale * noise
        self.m1.fill(0)
        self.m2.fill(0)

    def run_final_spins(self) -> cp.ndarray:
        """Return all K LQA results as (T,K,Ns); no CPU synchronization."""
        if self.w is None or self.m1 is None or self.m2 is None:
            raise RuntimeError("set_references() must be called before run_final_spins().")

        r = self.model.dtypes.real
        one = r(1.0)
        half_pi = r(0.5 * cp.pi)

        for step in range(1, self.n_iter + 1):
            t = r(step / self.n_iter)
            tanh_w = cp.tanh(self.w)
            theta = half_pi * tanh_w
            z = cp.sin(theta)
            driver_x = cp.cos(theta)
            _, local = self.model.symbols_and_local_field(z)
            anneal = one - tanh_w * tanh_w
            grad = half_pi * (
                t * self.gamma * driver_x * local + (one - t) * z
            ) * anneal

            self.m1 *= self.beta1
            self.m1 += (one - self.beta1) * grad
            self.m2 *= self.beta2
            self.m2 += (one - self.beta2) * (grad * grad)

            # Bias-correction scalars remain device-side arithmetic.
            b1_corr = one - self.beta1 ** step
            b2_corr = one - self.beta2 ** step
            self.w -= self.lr * (self.m1 / b1_corr) / (
                cp.sqrt(self.m2 / b2_corr) + self.eps
            )

        z = cp.sin(half_pi * cp.tanh(self.w))
        return cp.where(z >= 0, 1, -1).astype(cp.int8)



# -----------------------------------------------------------------------------
# Diverse reference and reproduction-parent selection
# -----------------------------------------------------------------------------

def _select_topk_diverse_full(
    population: cp.ndarray,
    energies: cp.ndarray,
    K: int,
) -> cp.ndarray:
    """Greedy max-min Hamming Top-K over the full population.

    Slot 0 is always the exact minimum-energy individual. Remaining slots
    maximize their minimum normalized Hamming distance to selected references.
    """
    T, P, _ = population.shape
    rows = cp.arange(T)

    if K <= 0 or K > P:
        raise ValueError("K must satisfy 1 <= K <= population size.")
    if K == 1:
        return cp.argmin(energies, axis=1)[:, None]

    pool_idx = cp.argsort(energies, axis=1)
    pool_population = population[rows[:, None], pool_idx, :]

    selected_local = cp.empty((T, K), dtype=cp.int64)
    selected_local[:, 0] = 0
    available = cp.ones((T, P), dtype=cp.bool_)
    available[:, 0] = False

    min_distance = cp.mean(
        pool_population != pool_population[:, 0:1, :],
        axis=-1,
    )
    for slot in range(1, K):
        score = cp.where(available, min_distance, -1.0)
        chosen = cp.argmax(score, axis=1)
        selected_local[:, slot] = chosen
        available[rows, chosen] = False

        chosen_q = pool_population[rows, chosen, :]
        d = cp.mean(pool_population != chosen_q[:, None, :], axis=-1)
        min_distance = cp.minimum(min_distance, d)

    return pool_idx[rows[:, None], selected_local]


def _select_low_energy_distinct_parents(
    population: cp.ndarray,
    energies: cp.ndarray,
    R: int,
) -> tuple[cp.ndarray, cp.ndarray]:
    """Select R lowest-energy exact-distinct parents per trial.

    If fewer than R exact-unique states exist, remaining slots fall back to the
    current best state. This matches the behavior used in the current experiments.
    """
    T, P, _ = population.shape
    rows = cp.arange(T)

    if not 1 <= R <= P:
        raise ValueError("R must satisfy 1 <= R <= population size.")

    pool_idx = cp.argsort(energies, axis=1)
    pool_q = population[rows[:, None], pool_idx, :]
    selected_local = cp.zeros((T, R), dtype=cp.int64)
    invalid = cp.zeros((T, P), dtype=cp.bool_)

    for slot in range(R):
        valid = ~invalid
        has_valid = cp.any(valid, axis=1)
        chosen = cp.argmax(valid, axis=1)
        chosen = cp.where(has_valid, chosen, cp.zeros_like(chosen))
        selected_local[:, slot] = chosen

        chosen_q = pool_q[rows, chosen, :]
        invalid |= cp.all(pool_q == chosen_q[:, None, :], axis=-1)

    selected_idx = pool_idx[rows[:, None], selected_local]
    selected_q = population[rows[:, None], selected_idx, :]
    return selected_idx, selected_q


# -----------------------------------------------------------------------------
# Adaptive mutation schedule helpers
# -----------------------------------------------------------------------------

SCHEDULE_RATIOS = {
    "A": (1.0, 1.0, 1.0),
    "B": (3.0, 2.0, 1.0),
    "C": (6.0, 3.0, 1.0),
}


def _normalize_schedule_inputs(
    Ns: int,
    mutation_ps,
    mutation_bits,
    stage_ratio,
):
    if mutation_ps is not None and mutation_bits is not None:
        raise ValueError("Specify only one of mutation_ps or mutation_bits.")

    if mutation_ps is None and mutation_bits is None:
        mutation_ps = (0.04, 0.02, 0.01)

    if mutation_bits is not None:
        bits = tuple(float(v) for v in mutation_bits)
        if not bits:
            raise ValueError("mutation_bits must not be empty.")
        if any((not math.isfinite(v)) or v < 0.0 or v > Ns for v in bits):
            raise ValueError(f"Each mutation_bits value must be finite and in [0,{Ns}].")
        ps = tuple(v / Ns for v in bits)
        mode = "bits"
    else:
        ps = tuple(float(v) for v in mutation_ps)
        if not ps:
            raise ValueError("mutation_ps must not be empty.")
        if any((not math.isfinite(v)) or v < 0.0 or v > 1.0 for v in ps):
            raise ValueError("Each mutation probability must be finite and in [0,1].")
        bits = tuple(v * Ns for v in ps)
        mode = "probability"

    if isinstance(stage_ratio, str):
        key = stage_ratio.upper()
        if key not in SCHEDULE_RATIOS:
            raise ValueError(f"Unknown schedule preset {stage_ratio!r}; use A, B, C, or a numeric sequence.")
        ratio = SCHEDULE_RATIOS[key]
    else:
        ratio = tuple(float(v) for v in stage_ratio)

    if len(ratio) != len(ps):
        raise ValueError(
            f"stage_ratio has {len(ratio)} entries but mutation schedule has {len(ps)} stages."
        )
    if not ratio or any((not math.isfinite(v)) or v < 0.0 for v in ratio):
        raise ValueError("stage_ratio entries must be finite and non-negative.")
    if sum(ratio) <= 0.0:
        raise ValueError("At least one stage_ratio entry must be positive.")

    return mode, ps, bits, ratio


def stage_lengths(generations: int, stage_ratio) -> tuple[int, ...]:
    """Allocate integer generation counts with deterministic largest remainder.

    Examples at G=500:
      1:1:1 -> 167,167,166
      3:2:1 -> 250,167,83
      6:3:1 -> 300,150,50
    """
    if generations <= 0:
        raise ValueError("generations must be positive.")
    ratio = tuple(float(v) for v in stage_ratio)
    if not ratio or any((not math.isfinite(v)) or v < 0.0 for v in ratio):
        raise ValueError("stage_ratio entries must be finite and non-negative.")
    total = sum(ratio)
    if total <= 0.0:
        raise ValueError("At least one stage_ratio entry must be positive.")

    raw = [v / total * generations for v in ratio]
    lengths = [int(math.floor(v)) for v in raw]
    remain = generations - sum(lengths)
    # Python sort is stable, so equal fractional parts favor earlier stages.
    order = sorted(range(len(raw)), key=lambda i: raw[i] - lengths[i], reverse=True)
    for i in order[:remain]:
        lengths[i] += 1
    return tuple(lengths)


def stage_ranges(generations: int, stage_ratio) -> tuple[tuple[int, int, int], ...]:
    """Return (stage_index_1based, generation_start, generation_end) tuples."""
    lengths = stage_lengths(generations, stage_ratio)
    out = []
    start = 0
    for stage, n in enumerate(lengths, start=1):
        if n > 0:
            out.append((stage, start, start + n - 1))
        start += n
    return tuple(out)


def _stage_index(generation: int, lengths: tuple[int, ...]) -> int:
    cursor = 0
    for i, n in enumerate(lengths):
        cursor += n
        if generation < cursor:
            return i
    return len(lengths) - 1


# -----------------------------------------------------------------------------
# Main adaptive-mutation detector
# -----------------------------------------------------------------------------

def adaptive_mutation_detector(
    H: cp.ndarray,
    y: cp.ndarray,
    M: int,
    *,
    n_iter: int = 160,
    population_size: int = 96,
    generations: int = 500,
    n_references: int = 5,
    n_reproduction_parents: int = 4,
    mutation_ps=None,
    mutation_bits=None,
    stage_ratio="A",
    gamma: float = 2.0,
    lr: float = 0.7,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    init_scale: float = 0.05,
    reference_strength: float = 1.0,
    add_lqa_noise: bool = False,
    use_lqa: bool = True,
    use_diversity: bool = True,
    seed: int = 0,
    use_float64: bool = False,
    return_diagnostics: bool = False,
):
    """Run the current Top-K LQA + multi-parent adaptive-mutation detector.

    Parameters
    ----------
    H, y:
        Batched MIMO instances with shapes (T,Nr,Nt) and (T,Nr).
    M:
        Square-QAM order.
    mutation_ps:
        Raw Bernoulli bit-flip probabilities for each stage. Example:
        (0.04, 0.02, 0.01).
    mutation_bits:
        Alternative stage parameterization by expected flipped bits. Internally
        p_i = mutation_bits[i] / Ns. Do not specify together with mutation_ps.
    stage_ratio:
        Either preset "A"/"B"/"C" or a numeric sequence matching the number
        of mutation stages. Presets are A=1:1:1, B=3:2:1, C=6:3:1.

    Returns
    -------
    q_best : cp.ndarray, shape (T,Ns)
        Best spin vector found for each trial.
    (q_best, diagnostics) if return_diagnostics=True.

    Notes
    -----
    Children are assigned to retained parents round-robin. Each child then flips
    every spin independently with the current stage probability p. All R parents
    are retained unchanged in the next population.
    """
    if population_size <= 0 or generations <= 0:
        raise ValueError("population_size and generations must be positive.")
    if not 1 <= n_references <= population_size:
        raise ValueError("n_references must be in [1,population_size].")
    if not 1 <= n_reproduction_parents <= population_size:
        raise ValueError("n_reproduction_parents must be in [1,population_size].")
    if n_reproduction_parents >= population_size:
        raise ValueError("n_reproduction_parents must be < population_size so mutation children exist.")

    dtypes = GPUDtypes.from_precision(use_float64)
    model = BatchedFactorizedModel(H, y, M, dtypes=dtypes)
    rng = cp.random.RandomState(seed)
    T, Ns = model.T, model.n_spins
    P = int(population_size)
    K = int(n_references)
    R = int(n_reproduction_parents)
    rows = cp.arange(T)

    schedule_mode, ps, expected_bits, ratio = _normalize_schedule_inputs(
        Ns, mutation_ps, mutation_bits, stage_ratio
    )
    lengths = stage_lengths(generations, ratio)

    population = rng.randint(0, 2, size=(T, P, Ns), dtype=cp.int8) * 2 - 1
    energies = objective_population(population, model.H, model.y, M, dtypes=dtypes)
    bidx = cp.argmin(energies, axis=1)
    best_energy = energies[rows, bidx].copy()
    q_best = population[rows, bidx, :].copy()

    lqa = BatchedReferenceLQAAdam(
        model,
        n_iter=n_iter,
        gamma=gamma,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        init_scale=init_scale,
        rng=rng,
    )

    n_children = P - R
    source_ids = cp.arange(n_children, dtype=cp.int64) % R

    for generation in range(generations):
        # 1) Select references, optionally run LQA, and inject into K worst slots.
        # The switches are used only for controlled ablations; defaults preserve
        # the original algorithm exactly.
        if use_lqa:
            if use_diversity:
                ref_idx = _select_topk_diverse_full(population, energies, K)
            else:
                ref_idx = cp.argsort(energies, axis=1)[:, :K]
            references = population[rows[:, None], ref_idx, :]
            lqa.set_references(
                references,
                reference_strength=reference_strength,
                add_noise=add_lqa_noise,
            )
            lqa_q = lqa.run_final_spins()
            lqa_e = objective_population(lqa_q, model.H, model.y, M, dtypes=dtypes)

            if K == 1:
                worst_idx = cp.argmax(energies, axis=1)[:, None]
            else:
                worst_idx = cp.argpartition(energies, kth=P - K, axis=1)[:, -K:]
            population[rows[:, None], worst_idx, :] = lqa_q
            energies[rows[:, None], worst_idx] = lqa_e

        # 2) Retain R low-energy exact-distinct parents.
        _, parents = _select_low_energy_distinct_parents(population, energies, R)
        next_population = cp.empty_like(population)
        next_population[:, :R, :] = parents

        # 3) Round-robin parent expansion + stage-wise Bernoulli mutation.
        children = parents[:, source_ids, :].copy()
        p_mut = ps[_stage_index(generation, lengths)]
        if p_mut > 0.0:
            mask = rng.random_sample((T, n_children, Ns)) < p_mut
            children[mask] *= -1
        next_population[:, R:, :] = children

        # 4) Exact ML energy and global-best update.
        next_energy = objective_population(
            next_population, model.H, model.y, M, dtypes=dtypes
        )
        bidx = cp.argmin(next_energy, axis=1)
        be = next_energy[rows, bidx]
        bq = next_population[rows, bidx, :]
        improved = be < best_energy
        best_energy = cp.where(improved, be, best_energy)
        q_best = cp.where(improved[:, None], bq, q_best)

        population, energies = next_population, next_energy

    if not return_diagnostics:
        return q_best

    diagnostics = {
        "best_energy": best_energy,
        "schedule_mode": schedule_mode,
        "mutation_ps": tuple(float(v) for v in ps),
        "expected_flipped_bits": tuple(float(v) for v in expected_bits),
        "stage_ratio": tuple(float(v) for v in ratio),
        "stage_lengths": tuple(int(v) for v in lengths),
        "stage_ranges": stage_ranges(generations, ratio),
        "population_size": P,
        "n_references": K,
        "n_reproduction_parents": R,
        "use_lqa": bool(use_lqa),
        "use_diversity": bool(use_diversity),
        "generations": int(generations),
    }
    return q_best, diagnostics


# Short aliases for experiment code.
adaptive_mutation = adaptive_mutation_detector
algorithm_adaptive_mutation_v1 = adaptive_mutation_detector


# -----------------------------------------------------------------------------
# Built-in synthetic benchmark (needs only H_Ising_ensemble_snr.py)
# -----------------------------------------------------------------------------

def _build_problem_batch(*, trials, Nt, Nr, M, snr_db, seed):
    import numpy as np
    from H_Ising_ensemble_snr import generate_mimo_problem

    rng = np.random.default_rng(seed)
    Hs, ys, qs = [], [], []
    for _ in range(trials):
        H, q_true, y = generate_mimo_problem(
            Nr=Nr, Nt=Nt, M=M, snr_db=snr_db, rng=rng
        )
        Hs.append(H)
        ys.append(y)
        qs.append(q_true)
    return (
        cp.asarray(np.stack(Hs), dtype=cp.complex64),
        cp.asarray(np.stack(ys), dtype=cp.complex64),
        cp.asarray(np.stack(qs), dtype=cp.int8),
    )


def _final_metrics(q_hat, q_true, best_energy):
    errors = cp.sum(q_hat != q_true, axis=1)
    return {
        "BER": float(cp.asnumpy(cp.mean(errors) / q_true.shape[1])),
        "exact_rate": float(cp.asnumpy(cp.mean(errors == 0))),
        "mean_errors_per_frame": float(cp.asnumpy(cp.mean(errors))),
        "mean_best_energy": float(cp.asnumpy(cp.mean(best_energy))),
        "rate_D_le_1": float(cp.asnumpy(cp.mean(errors <= 1))),
        "rate_D_le_3": float(cp.asnumpy(cp.mean(errors <= 3))),
        "rate_D_le_5": float(cp.asnumpy(cp.mean(errors <= 5))),
        "rate_D_le_10": float(cp.asnumpy(cp.mean(errors <= 10))),
    }


def _parse_cli():
    import argparse

    p = argparse.ArgumentParser(
        description="Self-contained Top-K LQA + adaptive-mutation MIMO detector benchmark"
    )
    p.add_argument("--Nt", type=int, default=32)
    p.add_argument("--Nr", type=int, default=None)
    p.add_argument("--M", type=int, default=64)
    p.add_argument("--snr", type=float, default=30.0)
    p.add_argument("--trials", type=int, default=2000)
    p.add_argument("--population", type=int, default=96)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--R", type=int, default=4)
    p.add_argument("--generations", type=int, default=500)
    p.add_argument("--n-iter", type=int, default=160)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=0.7)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--init-scale", type=float, default=0.05)
    p.add_argument("--reference-strength", type=float, default=1.0)
    p.add_argument("--add-lqa-noise", action="store_true")
    p.add_argument("--seed", type=int, default=12345,
                   help="Base seed; benchmark derives problem/detector seeds exactly as current experiments.")
    p.add_argument("--schedule", choices=("A", "B", "C"), default="A")

    g = p.add_mutually_exclusive_group()
    g.add_argument("--mutation-ps", type=float, nargs="+", default=None,
                   help="Stage probabilities, e.g. --mutation-ps .04 .02 .01")
    g.add_argument("--mutation-bits", type=float, nargs="+", default=None,
                   help="Expected flipped bits per stage, e.g. --mutation-bits 8 4 2")

    p.add_argument("--stage-ratio", type=float, nargs="+", default=None,
                   help="Custom ratio; overrides --schedule. Example: --stage-ratio 3 2 1")
    p.add_argument("--smoke", action="store_true",
                   help="Quick functional check: trials=16, generations=20, n_iter=5.")
    return p.parse_args()


def _main():
    import time

    args = _parse_cli()
    Nr = args.Nt if args.Nr is None else args.Nr
    trials = 16 if args.smoke else args.trials
    generations = 20 if args.smoke else args.generations
    n_iter = 5 if args.smoke else args.n_iter
    ratio = tuple(args.stage_ratio) if args.stage_ratio is not None else args.schedule

    # Same seed formulas used by the current paired experiments.
    problem_seed = (
        args.seed
        + 1_000_000 * args.M
        + 10_000 * args.Nt
        + int(round(10 * args.snr)) * 1_000
    )
    detector_seed = (
        args.seed
        + 777_777 * args.M
        + 10_000 * args.Nt
        + int(round(args.snr)) * 100
    )

    H, y, q_true = _build_problem_batch(
        trials=trials,
        Nt=args.Nt,
        Nr=Nr,
        M=args.M,
        snr_db=args.snr,
        seed=problem_seed,
    )

    mutation_ps = args.mutation_ps
    mutation_bits = args.mutation_bits
    if mutation_ps is None and mutation_bits is None:
        mutation_ps = (0.04, 0.02, 0.01)

    print("=" * 100)
    print("algorithm_adaptive_mutation_v1")
    print(
        f"MIMO={args.Nt}x{Nr} M={args.M} SNR={args.snr:g}dB trials={trials} "
        f"P={args.population} K={args.K} R={args.R} G={generations} n_iter={n_iter}"
    )
    print(f"schedule={ratio} mutation_ps={mutation_ps} mutation_bits={mutation_bits}")
    print(f"problem_seed={problem_seed} detector_seed={detector_seed}")
    print("=" * 100)

    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    q_hat, diag = adaptive_mutation_detector(
        H,
        y,
        args.M,
        n_iter=n_iter,
        population_size=args.population,
        generations=generations,
        n_references=args.K,
        n_reproduction_parents=args.R,
        mutation_ps=mutation_ps,
        mutation_bits=mutation_bits,
        stage_ratio=ratio,
        gamma=args.gamma,
        lr=args.lr,
        beta1=args.beta1,
        beta2=args.beta2,
        eps=args.eps,
        init_scale=args.init_scale,
        reference_strength=args.reference_strength,
        add_lqa_noise=args.add_lqa_noise,
        seed=detector_seed,
        return_diagnostics=True,
    )
    cp.cuda.Stream.null.synchronize()
    elapsed = time.perf_counter() - t0

    metrics = _final_metrics(q_hat, q_true, diag["best_energy"])
    print(
        f"stage_lengths={diag['stage_lengths']} "
        f"p={diag['mutation_ps']} expected_bits={diag['expected_flipped_bits']}"
    )
    print(
        f"BER={metrics['BER']:.8e} exact={metrics['exact_rate']:.6f} "
        f"meanE={metrics['mean_best_energy']:.6f} meanD={metrics['mean_errors_per_frame']:.4f}"
    )
    print(
        f"D<=1={metrics['rate_D_le_1']:.6f} D<=3={metrics['rate_D_le_3']:.6f} "
        f"D<=5={metrics['rate_D_le_5']:.6f} D<=10={metrics['rate_D_le_10']:.6f}"
    )
    print(f"elapsed={elapsed:.2f}s")


__version__ = "adaptive-mutation-v1-2026-09-14"

__all__ = [
    "cp",
    "GPUDtypes",
    "check_square_mqam",
    "gray_symbols",
    "objective_population",
    "BatchedFactorizedModel",
    "BatchedReferenceLQAAdam",
    "SCHEDULE_RATIOS",
    "stage_lengths",
    "stage_ranges",
    "adaptive_mutation_detector",
    "adaptive_mutation",
    "algorithm_adaptive_mutation_v1",
]


if __name__ == "__main__":
    _main()
