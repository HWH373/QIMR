from __future__ import annotations

"""
Classic MIMO detector baselines for the same BER-SNR report protocol used by
benchmark_snr_v1.py.

Baselines:
  - ZF     : Zero-Forcing linear detector + hard Gray-QAM slicing
  - LMMSE  : Linear MMSE detector + hard Gray-QAM slicing
  - AMP    : damped complex Bayesian AMP with a uniform square-QAM prior

The problem-generation seed convention is intentionally identical to
benchmark_snr_v1.py. With the same --problem-seed, config and SNR,
this script therefore evaluates exactly the same H, q_true and noise realization
as the adaptive-mutation detector script.

No plots are generated. The script writes summary.csv, batch_details.csv and
manifest.json for later figure/table generation.
"""

import argparse
import itertools
import math
import time
from dataclasses import dataclass
from pathlib import Path

from sweep_results import SweepResults

import cupy as cp
import numpy as np

from H_Ising_ensemble_snr import generate_mimo_problem


# =============================================================================
# Report protocol: keep identical to benchmark_snr_v1.py
# =============================================================================
N_SAMPLES = 10_000
BATCH_SIZE = 2_000
N_BATCHES = N_SAMPLES // BATCH_SIZE

# AMP defaults. The raw H in the project is CN(0,1), so AMP internally uses
# A = H/sqrt(Nr), y_amp = y/sqrt(Nr), which gives the standard O(1/Nr) matrix
# variance expected by AMP.
AMP_ITERS = 30
AMP_DAMPING = 0.50       # weight of the new AMP iterate; 1.0 = undamped AMP
AMP_TAU_FLOOR = 1e-8


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    Nt: int
    Nr: int
    M: int
    default_snrs: tuple[float, ...]


CONFIGS = {
    "16qam_16x16": ExperimentConfig(
        "16qam_16x16", Nt=16, Nr=16, M=16,
        default_snrs=(10, 15, 20, 25, 30),
    ),
    "64qam_16x16": ExperimentConfig(
        "64qam_16x16", Nt=16, Nr=16, M=64,
        default_snrs=(15, 20, 25, 30, 35),
    ),
    "64qam_32x32": ExperimentConfig(
        "64qam_32x32", Nt=32, Nr=32, M=64,
        default_snrs=(15, 20, 25, 30, 35),
    ),
    "256qam_16x16": ExperimentConfig(
        "256qam_16x16", Nt=16, Nr=16, M=256,
        default_snrs=(20, 25, 30, 35, 40),
    ),
    "256qam_32x32": ExperimentConfig(
        "256qam_32x32", Nt=32, Nr=32, M=256,
        default_snrs=(20, 25, 30, 35, 40),
    ),
}

ALGORITHMS = ("zf", "lmmse", "amp")

SUMMARY_FIELDS = [
    "algorithm", "config", "Nt", "Nr", "M", "snr_db",
    "n_frames", "bits_per_frame", "total_bits",
    "bit_errors", "ber", "bit_accuracy",
    "exact_frames", "exact_accuracy", "elapsed_sec",
    "noise_variance", "symbol_energy",
    "lmmse_lambda", "amp_iters", "amp_damping",
]

BATCH_FIELDS = [
    "algorithm", "config", "Nt", "Nr", "M", "snr_db", "batch",
    "batch_frames", "bits_per_frame", "batch_bit_errors", "batch_ber",
    "batch_exact_frames", "batch_exact_accuracy",
    "batch_elapsed_sec", "problem_seed",
]


# =============================================================================
# Utilities
# =============================================================================
def safe_clear_gpu() -> None:
    try:
        cp.cuda.Stream.null.synchronize()
    except Exception:
        pass
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def stable_config_code(cfg: ExperimentConfig) -> int:
    # Must match benchmark_snr_v1.py exactly.
    return cfg.M * 100_000 + cfg.Nt * 1_000 + cfg.Nr


def problem_seed(base_seed: int, cfg: ExperimentConfig, batch_idx: int) -> int:
    # Must match benchmark_snr_v1.py exactly and is intentionally
    # independent of SNR so each SNR uses paired H/q/noise draws.
    return base_seed + stable_config_code(cfg) * 17 + batch_idx * 1_000_003


def build_batch(cfg: ExperimentConfig, snr_db: float, seed: int):
    rng = np.random.default_rng(seed)
    m = int(math.log2(cfg.M))
    bits_per_frame = cfg.Nt * m

    H = np.empty((BATCH_SIZE, cfg.Nr, cfg.Nt), dtype=np.complex64)
    y = np.empty((BATCH_SIZE, cfg.Nr), dtype=np.complex64)
    q = np.empty((BATCH_SIZE, bits_per_frame), dtype=np.int8)

    for i in range(BATCH_SIZE):
        Hi, qi, yi = generate_mimo_problem(
            Nr=cfg.Nr,
            Nt=cfg.Nt,
            M=cfg.M,
            snr_db=snr_db,
            rng=rng,
        )
        H[i] = Hi.astype(np.complex64, copy=False)
        y[i] = yi.astype(np.complex64, copy=False)
        q[i] = qi

    return H, y, q


def qam_raw_average_symbol_energy(M: int) -> float:
    return 2.0 * (M - 1) / 3.0


def ensemble_noise_variance(Nt: int, M: int, snr_db: float) -> float:
    Es = qam_raw_average_symbol_energy(M)
    return Nt * Es / (10.0 ** (float(snr_db) / 10.0))


# =============================================================================
# Gray-QAM hard slicing back to the project's Ising-spin bit representation
# =============================================================================
def _gray_axis_value(spins: tuple[int, ...]) -> int:
    value = 0
    prefix = 1
    L = len(spins)
    for a, s in enumerate(spins):
        prefix *= int(s)
        value += (2 ** (L - 1 - a)) * prefix
    return int(value)


def build_axis_lookup(M: int):
    m = int(math.log2(M))
    if m % 2 != 0:
        raise ValueError("Square QAM requires even log2(M).")
    L = m // 2

    pairs = []
    for spins in itertools.product((-1, 1), repeat=L):
        pairs.append((_gray_axis_value(spins), spins))
    pairs.sort(key=lambda t: t[0])

    levels = np.asarray([p[0] for p in pairs], dtype=np.float32)
    labels = np.asarray([p[1] for p in pairs], dtype=np.int8)
    return levels, labels


def hard_slice_symbols_to_spins(x_hat: cp.ndarray, M: int) -> cp.ndarray:
    """
    x_hat: (T, Nt) complex continuous estimates.
    Return q_hat: (T, Nt*log2(M)) in {-1,+1}, using exactly the same Gray
    prefix-chain mapping as H_Ising_ensemble_snr.py.
    """
    levels_np, labels_np = build_axis_lookup(M)
    levels = cp.asarray(levels_np)
    labels = cp.asarray(labels_np)

    T, Nt = x_hat.shape
    m = int(math.log2(M))
    L = m // 2

    ridx = cp.argmin(cp.abs(x_hat.real[..., None] - levels), axis=-1)
    iidx = cp.argmin(cp.abs(x_hat.imag[..., None] - levels), axis=-1)

    q = cp.empty((T, Nt, m), dtype=cp.int8)
    q[..., :L] = labels[ridx]
    q[..., L:] = labels[iidx]
    return q.reshape(T, Nt * m)


# =============================================================================
# Classic detectors
# =============================================================================
def zf_detect(H: cp.ndarray, y: cp.ndarray, M: int) -> cp.ndarray:
    """Zero-Forcing / least-squares detector followed by hard QAM slicing."""
    T, Nr, Nt = H.shape

    # All report configurations are square. Solving Hx=y directly avoids
    # squaring the condition number via H^H H.
    if Nr == Nt:
        x_hat = cp.linalg.solve(H, y[..., None]).squeeze(-1)
    else:
        Hh = H.conj().transpose(0, 2, 1)
        gram = cp.matmul(Hh, H)
        rhs = cp.matmul(Hh, y[..., None])
        x_hat = cp.linalg.solve(gram, rhs).squeeze(-1)

    return hard_slice_symbols_to_spins(x_hat, M)


def lmmse_detect(
    H: cp.ndarray,
    y: cp.ndarray,
    M: int,
    noise_variance: float,
) -> cp.ndarray:
    """
    Linear MMSE detector for x ~ zero-mean with E|x_n|^2 = Es:

        x_hat = (H^H H + (sigma_n^2 / Es) I)^(-1) H^H y

    followed by hard Gray-QAM slicing.
    """
    _, _, Nt = H.shape
    Es = qam_raw_average_symbol_energy(M)
    reg = float(noise_variance / Es)

    Hh = H.conj().transpose(0, 2, 1)
    gram = cp.matmul(Hh, H)
    rhs = cp.matmul(Hh, y[..., None])

    diag = cp.arange(Nt)
    gram[:, diag, diag] += cp.asarray(reg, dtype=gram.real.dtype)

    x_hat = cp.linalg.solve(gram, rhs).squeeze(-1)
    return hard_slice_symbols_to_spins(x_hat, M)


def _axis_posterior_mean_variance(
    z: cp.ndarray,
    tau: cp.ndarray,
    levels: cp.ndarray,
) -> tuple[cp.ndarray, cp.ndarray]:
    """
    Posterior mean/variance for one real QAM axis under a uniform discrete prior.

    Complex effective noise is CN(0,tau). Because square QAM factorizes across
    real/imaginary axes, p(a | z_real) is proportional to
        exp(-(z_real-a)^2 / tau).
    """
    dist2 = (z[..., None] - levels[None, None, :]) ** 2
    logw = -dist2 / tau[:, None, None]
    logw -= cp.max(logw, axis=-1, keepdims=True)
    w = cp.exp(logw)
    w /= cp.sum(w, axis=-1, keepdims=True)

    mean = cp.sum(w * levels[None, None, :], axis=-1)
    second = cp.sum(w * (levels[None, None, :] ** 2), axis=-1)
    var = cp.maximum(second - mean * mean, 0.0)
    return mean, var


def amp_detect(
    H: cp.ndarray,
    y: cp.ndarray,
    M: int,
    noise_variance: float,
    *,
    n_iter: int = AMP_ITERS,
    damping: float = AMP_DAMPING,
) -> cp.ndarray:
    """
    Damped complex Bayesian AMP with a uniform square-QAM prior.

    Project model: H_ij ~ CN(0,1), y = Hx+n.
    AMP convention: A_ij ~ CN(0,1/Nr), therefore internally

        A = H / sqrt(Nr),   y_amp = y / sqrt(Nr),
        sigma_amp^2 = sigma_n^2 / Nr.

    The scalar denoiser is the exact posterior mean for the raw square-QAM
    alphabet. The Onsager coefficient uses posterior_variance / tau.
    """
    if n_iter <= 0:
        raise ValueError("AMP n_iter must be positive.")
    if not (0.0 < damping <= 1.0):
        raise ValueError("AMP damping must be in (0,1].")

    T, Nr, Nt = H.shape
    real_dtype = H.real.dtype
    complex_dtype = H.dtype

    scale = cp.asarray(math.sqrt(Nr), dtype=real_dtype)
    A = H / scale
    ya = y / scale
    Ah = A.conj().transpose(0, 2, 1)

    levels_np, _ = build_axis_lookup(M)
    levels = cp.asarray(levels_np, dtype=real_dtype)

    sigma2 = cp.asarray(float(noise_variance) / Nr, dtype=real_dtype)
    floor = cp.asarray(max(float(noise_variance) / Nr * 1e-6, AMP_TAU_FLOOR), dtype=real_dtype)
    damp = cp.asarray(float(damping), dtype=real_dtype)
    one_minus_damp = cp.asarray(1.0 - float(damping), dtype=real_dtype)
    beta = cp.asarray(float(Nt) / float(Nr), dtype=real_dtype)

    x = cp.zeros((T, Nt), dtype=complex_dtype)
    r = ya.copy()

    for _ in range(n_iter):
        # Pseudo-observation: x + A^H r.
        z = x + cp.matmul(Ah, r[..., None]).squeeze(-1)

        # Per-frame effective complex variance. Residual energy is the standard
        # AMP estimate; the known thermal-noise floor prevents overconfidence.
        tau = cp.mean(r.real * r.real + r.imag * r.imag, axis=1)
        tau = cp.maximum(tau, sigma2)
        tau = cp.maximum(tau, floor)

        mean_r, var_r = _axis_posterior_mean_variance(z.real, tau, levels)
        mean_i, var_i = _axis_posterior_mean_variance(z.imag, tau, levels)
        x_bayes = (mean_r + 1j * mean_i).astype(complex_dtype, copy=False)
        post_var = var_r + var_i

        # For the complex posterior-mean denoiser, the average Wirtinger
        # derivative is posterior_variance / tau.
        div = cp.mean(post_var / tau[:, None], axis=1)
        onsager = beta * div

        residual_bayes = (
            ya
            - cp.matmul(A, x_bayes[..., None]).squeeze(-1)
            + r * onsager[:, None]
        )

        if damping < 1.0:
            x = one_minus_damp * x + damp * x_bayes
            r = one_minus_damp * r + damp * residual_bayes
        else:
            x = x_bayes
            r = residual_bayes

    return hard_slice_symbols_to_spins(x, M)


# =============================================================================
# Evaluation
# =============================================================================
def compute_metrics(q_hat: cp.ndarray, q_true: cp.ndarray) -> dict:
    errors_per_frame = cp.sum(q_hat != q_true, axis=1)
    bit_errors = int(cp.asnumpy(cp.sum(errors_per_frame)))
    exact_frames = int(cp.asnumpy(cp.sum(errors_per_frame == 0)))
    frames = int(q_true.shape[0])
    bits_per_frame = int(q_true.shape[1])
    total_bits = frames * bits_per_frame

    return {
        "batch_frames": frames,
        "bits_per_frame": bits_per_frame,
        "batch_bit_errors": bit_errors,
        "batch_ber": bit_errors / total_bits,
        "batch_exact_frames": exact_frames,
        "batch_exact_accuracy": exact_frames / frames,
    }


def run_condition(
    cfg: ExperimentConfig,
    snr_db: float,
    algorithms: tuple[str, ...],
    *,
    base_problem_seed: int,
    amp_iters: int,
    amp_damping: float,
    results: SweepResults,
) -> dict[str, dict]:
    Es = qam_raw_average_symbol_energy(cfg.M)
    noise_var = ensemble_noise_variance(cfg.Nt, cfg.M, snr_db)
    lmmse_lambda = noise_var / Es

    totals = {
        alg: {
            "bit_errors": 0,
            "total_bits": 0,
            "exact_frames": 0,
            "frames": 0,
            "elapsed": 0.0,
        }
        for alg in algorithms
    }

    print("\n" + "=" * 104, flush=True)
    print(
        f"[{cfg.name}] SNR={snr_db:g} dB | {cfg.Nt}x{cfg.Nr}, {cfg.M}-QAM | "
        f"N={N_SAMPLES} ({N_BATCHES}x{BATCH_SIZE}) | algorithms={','.join(algorithms)}",
        flush=True,
    )
    print(
        f"noise_var={noise_var:.6g}, Es={Es:.6g}, "
        f"LMMSE lambda=sigma2/Es={lmmse_lambda:.6g}",
        flush=True,
    )
    if "amp" in algorithms:
        print(f"AMP: iterations={amp_iters}, damping={amp_damping:g}", flush=True)
    print("=" * 104, flush=True)

    for batch_idx in range(N_BATCHES):
        pseed = problem_seed(base_problem_seed, cfg, batch_idx)
        H_cpu, y_cpu, q_cpu = build_batch(cfg, snr_db, pseed)
        H_gpu = y_gpu = q_gpu = None

        try:
            H_gpu = cp.asarray(H_cpu, dtype=cp.complex64)
            y_gpu = cp.asarray(y_cpu, dtype=cp.complex64)
            q_gpu = cp.asarray(q_cpu, dtype=cp.int8)

            for alg in algorithms:
                cp.cuda.Stream.null.synchronize()
                t0 = time.perf_counter()

                if alg == "zf":
                    q_hat = zf_detect(H_gpu, y_gpu, cfg.M)
                elif alg == "lmmse":
                    q_hat = lmmse_detect(H_gpu, y_gpu, cfg.M, noise_var)
                elif alg == "amp":
                    q_hat = amp_detect(
                        H_gpu,
                        y_gpu,
                        cfg.M,
                        noise_var,
                        n_iter=amp_iters,
                        damping=amp_damping,
                    )
                else:  # defensive; argparse already constrains this
                    raise ValueError(f"Unknown algorithm {alg!r}")

                cp.cuda.Stream.null.synchronize()
                elapsed = time.perf_counter() - t0
                met = compute_metrics(q_hat, q_gpu)
                del q_hat

                total = totals[alg]
                total["bit_errors"] += met["batch_bit_errors"]
                total["total_bits"] += met["batch_frames"] * met["bits_per_frame"]
                total["exact_frames"] += met["batch_exact_frames"]
                total["frames"] += met["batch_frames"]
                total["elapsed"] += elapsed

                results.record_batch({
                    "algorithm": alg,
                    "config": cfg.name,
                    "Nt": cfg.Nt,
                    "Nr": cfg.Nr,
                    "M": cfg.M,
                    "snr_db": snr_db,
                    "batch": batch_idx + 1,
                    **met,
                    "batch_elapsed_sec": elapsed,
                    "problem_seed": pseed,
                })

                cumulative_ber = total["bit_errors"] / total["total_bits"]
                cumulative_exact = total["exact_frames"] / total["frames"]
                print(
                    f"  batch {batch_idx + 1}/{N_BATCHES} {alg:5s}: "
                    f"BER={cumulative_ber:.10e}, exact={cumulative_exact:.6f}, "
                    f"time={elapsed:.3f}s",
                    flush=True,
                )

        finally:
            del H_gpu, y_gpu, q_gpu
            del H_cpu, y_cpu, q_cpu
            safe_clear_gpu()

    out: dict[str, dict] = {}
    for alg in algorithms:
        total = totals[alg]
        ber = total["bit_errors"] / total["total_bits"]
        exact_acc = total["exact_frames"] / total["frames"]
        out[alg] = {
            "algorithm": alg,
            "config": cfg.name,
            "Nt": cfg.Nt,
            "Nr": cfg.Nr,
            "M": cfg.M,
            "snr_db": snr_db,
            "n_frames": total["frames"],
            "bits_per_frame": total["total_bits"] // total["frames"],
            "total_bits": total["total_bits"],
            "bit_errors": total["bit_errors"],
            "ber": ber,
            "bit_accuracy": 1.0 - ber,
            "exact_frames": total["exact_frames"],
            "exact_accuracy": exact_acc,
            "elapsed_sec": total["elapsed"],
            "noise_variance": noise_var,
            "symbol_energy": Es,
            "lmmse_lambda": lmmse_lambda if alg == "lmmse" else "",
            "amp_iters": amp_iters if alg == "amp" else "",
            "amp_damping": amp_damping if alg == "amp" else "",
        }

    return out


def build_manifest(args) -> dict:
    return {
        "purpose": "Classic detector BER-SNR / exact-accuracy-SNR baselines",
        "paired_with": "benchmark_snr_v1.py",
        "n_samples_per_snr": N_SAMPLES,
        "batch_size": BATCH_SIZE,
        "n_batches": N_BATCHES,
        "problem_generation": {
            "model": "y = H x_raw + n",
            "H": "CN(0,1), unnormalized",
            "qam": "raw square Gray-QAM",
            "snr": "ensemble-average receive-antenna SNR",
            "problem_seed_formula_matches_main_sweep": True,
            "base_problem_seed": args.problem_seed,
            "paired_across_snr": True,
        },
        "algorithms": {
            "zf": {
                "description": "Zero-Forcing / LS + hard Gray-QAM slicing",
            },
            "lmmse": {
                "description": "(H^H H + sigma_n^2/Es I)^-1 H^H y + hard slicing",
            },
            "amp": {
                "description": "Damped complex Bayesian AMP, uniform square-QAM prior",
                "normalization": "A=H/sqrt(Nr), y_amp=y/sqrt(Nr)",
                "iterations": args.amp_iters,
                "damping": args.amp_damping,
            },
        },
        "configs": {
            k: {
                "Nt": v.Nt,
                "Nr": v.Nr,
                "M": v.M,
                "default_snrs": v.default_snrs,
            }
            for k, v in CONFIGS.items()
        },
        "selected_algorithms": args.algorithms,
        "selected_configs": args.configs,
        "global_snr_override": args.snrs,
    }


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Generate ZF/LMMSE/AMP BER-SNR and exact-frame-accuracy-SNR baseline data "
            "using the same MIMO samples as benchmark_snr_v1.py. No plots."
        )
    )
    p.add_argument(
        "--algorithms",
        nargs="+",
        choices=ALGORITHMS,
        default=list(ALGORITHMS),
        help="Classic detectors to evaluate.",
    )
    p.add_argument(
        "--configs",
        nargs="+",
        choices=list(CONFIGS),
        default=list(CONFIGS),
        help="Experiment configurations to run.",
    )
    p.add_argument(
        "--snrs",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Optional global SNR list (dB) for every selected config. "
            "If omitted, each config uses the same default coarse grid as the main sweep."
        ),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("classic_baseline_snr_data"),
    )
    p.add_argument(
        "--problem-seed",
        type=int,
        default=12345,
        help="Use the same value as benchmark_snr_v1.py for exact pairing.",
    )
    p.add_argument("--amp-iters", type=int, default=AMP_ITERS)
    p.add_argument("--amp-damping", type=float, default=AMP_DAMPING)
    p.add_argument(
        "--rerun",
        action="store_true",
        help="Re-run algorithm/config/SNR entries already present in summary.csv.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    if N_SAMPLES % BATCH_SIZE != 0:
        raise ValueError("N_SAMPLES must be divisible by BATCH_SIZE.")
    if args.amp_iters <= 0:
        raise ValueError("--amp-iters must be positive.")
    if not (0.0 < args.amp_damping <= 1.0):
        raise ValueError("--amp-damping must be in (0,1].")

    results = SweepResults(
        args.output_dir, build_manifest(args), SUMMARY_FIELDS, BATCH_FIELDS,
        sources=["benchmark_classic_detectors_snr.py"], rerun=args.rerun,
    )
    algorithms = tuple(dict.fromkeys(args.algorithms))

    for config_name in args.configs:
        cfg = CONFIGS[config_name]
        snrs = tuple(args.snrs) if args.snrs is not None else cfg.default_snrs

        for snr_db in snrs:
            pending = tuple(
                alg for alg in algorithms
                if (alg, cfg.name, float(snr_db)) not in results.completed
            )
            if not pending:
                print(
                    f"[skip] {cfg.name} SNR={snr_db:g} dB: all selected baselines already done",
                    flush=True,
                )
                continue

            rows = run_condition(
                cfg,
                float(snr_db),
                pending,
                base_problem_seed=args.problem_seed,
                amp_iters=args.amp_iters,
                amp_damping=args.amp_damping,
                results=results,
            )

            for alg, row in rows.items():
                results.commit(row)
                print(
                    f"[done] {alg:5s} {cfg.name} SNR={snr_db:g}: "
                    f"BER={row['ber']:.10e}, exact={row['exact_accuracy']:.6f}",
                    flush=True,
                )

    print(f"\nSummary CSV: {results.summary_path}")
    print(f"Batch CSV:   {results.batch_path}")
    print(f"Manifest:    {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
