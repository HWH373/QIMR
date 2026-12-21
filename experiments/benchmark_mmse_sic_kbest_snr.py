from __future__ import annotations

"""
Strong nonlinear MIMO baselines for the same BER-SNR protocol used by
benchmark_snr_v1.py and benchmark_classic_detectors_snr.py.

Algorithms
----------
- mmse_sic : ordered MMSE successive interference cancellation (V-BLAST style)
             with greedy post-MMSE reliability ordering.
- kbest    : real-valued QR K-best tree search with a fixed list size.

Pairing
-------
The script imports CONFIGS, build_batch(), problem_seed(), and metric helpers
from benchmark_classic_detectors_snr.py. Therefore, with the same
--problem-seed, config, SNR, and unchanged benchmark constants, it evaluates
exactly the same H, q_true, and noise realizations as the existing baselines
and the proposed-detector benchmark.

Outputs
-------
- summary.csv
- batch_details.csv
- manifest.json

Place this file in the same directory as benchmark_classic_detectors_snr.py.
"""

import argparse
import math
import time
from pathlib import Path

from sweep_results import SweepResults

import cupy as cp

from benchmark_classic_detectors_snr import (
    BATCH_SIZE,
    CONFIGS,
    N_BATCHES,
    N_SAMPLES,
    ExperimentConfig,
    build_axis_lookup,
    build_batch,
    compute_metrics,
    ensemble_noise_variance,
    hard_slice_symbols_to_spins,
    problem_seed,
    qam_raw_average_symbol_energy,
    safe_clear_gpu,
)


ALGORITHMS = ("mmse_sic", "kbest")
DEFAULT_KBEST_LIST_SIZE = 32

SUMMARY_FIELDS = [
    "algorithm", "config", "Nt", "Nr", "M", "snr_db",
    "n_frames", "bits_per_frame", "total_bits",
    "bit_errors", "ber", "bit_accuracy",
    "exact_frames", "exact_accuracy", "elapsed_sec",
    "noise_variance", "symbol_energy",
    "mmse_sic_ordering", "kbest_list_size", "kbest_tree",
]

BATCH_FIELDS = [
    "algorithm", "config", "Nt", "Nr", "M", "snr_db", "batch",
    "batch_frames", "bits_per_frame", "batch_bit_errors", "batch_ber",
    "batch_exact_frames", "batch_exact_accuracy",
    "batch_elapsed_sec", "problem_seed",
    "mmse_sic_ordering", "kbest_list_size", "kbest_tree",
]


# =============================================================================
# Shared hard slicing to actual QAM symbols
# =============================================================================
def hard_slice_complex_symbols(x_hat: cp.ndarray, M: int) -> cp.ndarray:
    """Nearest-neighbor slicing to the raw square-QAM constellation."""
    levels_np, _ = build_axis_lookup(M)
    levels = cp.asarray(levels_np, dtype=x_hat.real.dtype)

    ridx = cp.argmin(cp.abs(x_hat.real[..., None] - levels), axis=-1)
    iidx = cp.argmin(cp.abs(x_hat.imag[..., None] - levels), axis=-1)
    return (levels[ridx] + 1j * levels[iidx]).astype(x_hat.dtype, copy=False)


# =============================================================================
# Ordered MMSE-SIC
# =============================================================================
def mmse_sic_detect(
    H: cp.ndarray,
    y: cp.ndarray,
    M: int,
    noise_variance: float,
) -> cp.ndarray:
    """
    Ordered MMSE-SIC with greedy post-MMSE reliability ordering.

    For the current remaining channel H_r, define

        C = (H_r^H H_r + lambda I)^(-1),
        lambda = sigma_n^2 / E_s.

    At each stage, the stream with the smallest real diagonal entry of C is
    detected first. For equal-power streams this is the standard greedy
    post-MMSE reliability ordering (equivalently, highest post-detection SINR).

    After detecting and cancelling one stream, the inverse for the reduced
    system is updated by a Schur-complement downdate instead of recomputing a
    full inverse from scratch.
    """
    T, Nr, Nt = H.shape
    if Nt <= 0:
        raise ValueError("Nt must be positive.")

    real_dtype = H.real.dtype
    complex_dtype = H.dtype
    rows = cp.arange(T)

    Es = qam_raw_average_symbol_energy(M)
    reg = cp.asarray(float(noise_variance / Es), dtype=real_dtype)

    # Current reduced system; columns may be permuted independently per frame.
    Hcur = H.copy()
    yres = y.copy()
    order = cp.broadcast_to(cp.arange(Nt, dtype=cp.int32), (T, Nt)).copy()

    Hh = Hcur.conj().transpose(0, 2, 1)
    gram = cp.matmul(Hh, Hcur)
    diag = cp.arange(Nt)
    gram[:, diag, diag] += reg
    C = cp.linalg.inv(gram)

    x_detected = cp.empty((T, Nt), dtype=complex_dtype)

    for n_active in range(Nt, 0, -1):
        # Greedy ordered MMSE-SIC: smallest diagonal of inverse Gram.
        cdiag = cp.real(cp.diagonal(C, axis1=1, axis2=2))
        chosen = cp.argmin(cdiag, axis=1)

        # Only the selected MMSE output is needed:
        # x_j = e_j^T C H^H y_res.
        rhs = cp.matmul(Hcur.conj().transpose(0, 2, 1), yres[..., None]).squeeze(-1)
        crow = C[rows, chosen, :]
        x_soft = cp.sum(crow * rhs, axis=1)
        x_hard = hard_slice_complex_symbols(x_soft[:, None], M)[:, 0]

        original_idx = order[rows, chosen]
        x_detected[rows, original_idx] = x_hard

        # Interference cancellation in the observation domain.
        h_sel = Hcur[rows, :, chosen]
        yres = yres - h_sel * x_hard[:, None]

        if n_active == 1:
            break

        # Move the detected stream to the final active position independently
        # for every frame, then truncate it. The same permutation is applied
        # to H, order, and both axes of C.
        perm = cp.broadcast_to(
            cp.arange(n_active, dtype=cp.int32), (T, n_active)
        ).copy()
        last = n_active - 1
        tmp = perm[rows, chosen].copy()
        perm[rows, chosen] = perm[:, last]
        perm[:, last] = tmp

        Hcur = cp.take_along_axis(Hcur, perm[:, None, :], axis=2)
        order = cp.take_along_axis(order, perm, axis=1)

        Cperm = cp.take_along_axis(C, perm[:, :, None], axis=1)
        Cperm = cp.take_along_axis(Cperm, perm[:, None, :], axis=2)

        # If Cperm = Gperm^{-1} and the last variable is removed, then
        # G11^{-1} = C11 - c12*c21/c22.
        C11 = Cperm[:, :last, :last]
        c12 = Cperm[:, :last, last]
        c21 = Cperm[:, last, :last]
        c22 = Cperm[:, last, last]
        C = C11 - (c12[:, :, None] * c21[:, None, :]) / c22[:, None, None]

        Hcur = Hcur[:, :, :last]
        order = order[:, :last]

    return hard_slice_symbols_to_spins(x_detected, M)


# =============================================================================
# Real-valued QR K-best tree search
# =============================================================================
def _complex_to_real_system(H: cp.ndarray, y: cp.ndarray):
    """
    Convert y = Hx + n to the equivalent real model

        [Re(y)]   [ Re(H) -Im(H) ] [Re(x)]
        [Im(y)] = [ Im(H)  Re(H) ] [Im(x)] + n_r.
    """
    Hr_top = cp.concatenate((H.real, -H.imag), axis=2)
    Hr_bot = cp.concatenate((H.imag, H.real), axis=2)
    Hr = cp.concatenate((Hr_top, Hr_bot), axis=1)
    yr = cp.concatenate((y.real, y.imag), axis=1)
    return Hr, yr


def kbest_detect(
    H: cp.ndarray,
    y: cp.ndarray,
    M: int,
    *,
    list_size: int = DEFAULT_KBEST_LIST_SIZE,
) -> cp.ndarray:
    """
    Fixed-list K-best detector using a real-valued QR tree search.

    The real tree has D=2*Nt levels and sqrt(M) branches per level. At each
    level, all children of the current retained paths are expanded and the
    globally best `list_size` partial Euclidean-distance paths are kept.

    This is an exact K-best breadth-limited search for the chosen real-valued
    tree ordering; it is not a sphere decoder and does not claim ML optimality
    for finite list_size.
    """
    if list_size <= 0:
        raise ValueError("K-best list_size must be positive.")

    T, Nr, Nt = H.shape
    Hr, yr = _complex_to_real_system(H, y)
    real_dtype = Hr.dtype

    # Reduced QR is sufficient for Nr >= Nt. The benchmark configurations are
    # square, so the real system is also square.
    Q, R = cp.linalg.qr(Hr, mode="reduced")
    y_tilde = cp.matmul(Q.transpose(0, 2, 1), yr[..., None]).squeeze(-1)

    levels_np, _ = build_axis_lookup(M)
    levels = cp.asarray(levels_np, dtype=real_dtype)
    n_levels = int(levels.size)  # sqrt(M)
    D = 2 * Nt
    rows = cp.arange(T)

    # paths stores real symbol amplitudes in the ordering
    # [Re(x_1..x_Nt), Im(x_1..x_Nt)].
    paths = cp.zeros((T, 1, D), dtype=real_dtype)
    metrics = cp.zeros((T, 1), dtype=real_dtype)

    for d in range(D - 1, -1, -1):
        kcur = metrics.shape[1]

        if d + 1 < D:
            interference = cp.sum(
                paths[:, :, d + 1:] * R[:, None, d, d + 1:],
                axis=-1,
            )
        else:
            interference = cp.zeros((T, kcur), dtype=real_dtype)

        center = y_tilde[:, None, d] - interference
        residual = (
            center[:, :, None]
            - R[:, d, d][:, None, None] * levels[None, None, :]
        )
        cand_metric = metrics[:, :, None] + residual * residual
        flat_metric = cand_metric.reshape(T, kcur * n_levels)

        nkeep = min(int(list_size), kcur * n_levels)
        if nkeep < flat_metric.shape[1]:
            keep_idx = cp.argpartition(flat_metric, kth=nkeep - 1, axis=1)[:, :nkeep]
        else:
            keep_idx = cp.broadcast_to(
                cp.arange(flat_metric.shape[1], dtype=cp.int32),
                (T, flat_metric.shape[1]),
            ).copy()

        keep_metric = cp.take_along_axis(flat_metric, keep_idx, axis=1)

        # Sort the retained list for deterministic ordering and to make the
        # final best path simply slot zero.
        sort_idx = cp.argsort(keep_metric, axis=1)
        keep_idx = cp.take_along_axis(keep_idx, sort_idx, axis=1)
        metrics = cp.take_along_axis(keep_metric, sort_idx, axis=1)

        parent_idx = keep_idx // n_levels
        symbol_idx = keep_idx % n_levels

        paths = cp.take_along_axis(paths, parent_idx[:, :, None], axis=1)
        paths[:, :, d] = levels[symbol_idx]

    best_real = paths[:, 0, :]
    x_hat = (
        best_real[:, :Nt] + 1j * best_real[:, Nt:]
    ).astype(H.dtype, copy=False)

    return hard_slice_symbols_to_spins(x_hat, M)


# =============================================================================
# Evaluation protocol
# =============================================================================
def run_condition(
    cfg: ExperimentConfig,
    snr_db: float,
    algorithms: tuple[str, ...],
    *,
    base_problem_seed: int,
    kbest_list_size: int,
    results: SweepResults,
) -> dict[str, dict]:
    Es = qam_raw_average_symbol_energy(cfg.M)
    noise_var = ensemble_noise_variance(cfg.Nt, cfg.M, snr_db)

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

    print("\n" + "=" * 112, flush=True)
    print(
        f"[{cfg.name}] SNR={snr_db:g} dB | {cfg.Nt}x{cfg.Nr}, {cfg.M}-QAM | "
        f"N={N_SAMPLES} ({N_BATCHES}x{BATCH_SIZE}) | algorithms={','.join(algorithms)}",
        flush=True,
    )
    print(
        f"noise_var={noise_var:.6g}, Es={Es:.6g}, "
        f"MMSE-SIC ordering=greedy-post-MMSE, K-best list={kbest_list_size}",
        flush=True,
    )
    print("=" * 112, flush=True)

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

                if alg == "mmse_sic":
                    q_hat = mmse_sic_detect(H_gpu, y_gpu, cfg.M, noise_var)
                elif alg == "kbest":
                    q_hat = kbest_detect(
                        H_gpu,
                        y_gpu,
                        cfg.M,
                        list_size=kbest_list_size,
                    )
                else:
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
                    "mmse_sic_ordering": "greedy-post-MMSE" if alg == "mmse_sic" else "",
                    "kbest_list_size": kbest_list_size if alg == "kbest" else "",
                    "kbest_tree": "real-QR" if alg == "kbest" else "",
                })

                cumulative_ber = total["bit_errors"] / total["total_bits"]
                cumulative_exact = total["exact_frames"] / total["frames"]
                print(
                    f"  batch {batch_idx + 1}/{N_BATCHES} {alg:8s}: "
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
            "mmse_sic_ordering": "greedy-post-MMSE" if alg == "mmse_sic" else "",
            "kbest_list_size": kbest_list_size if alg == "kbest" else "",
            "kbest_tree": "real-QR" if alg == "kbest" else "",
        }

    return out


def build_manifest(args) -> dict:
    return {
        "purpose": "Strong nonlinear MIMO BER-SNR / exact-accuracy baselines",
        "paired_with": [
            "benchmark_snr_v1.py",
            "benchmark_classic_detectors_snr.py",
        ],
        "n_samples_per_snr": N_SAMPLES,
        "batch_size": BATCH_SIZE,
        "n_batches": N_BATCHES,
        "problem_generation": {
            "inherited_from": "benchmark_classic_detectors_snr.py",
            "base_problem_seed": args.problem_seed,
            "paired_across_snr": True,
            "exact_pairing_with_existing_benchmarks": True,
        },
        "algorithms": {
            "mmse_sic": {
                "description": "Ordered MMSE-SIC / V-BLAST-style successive cancellation",
                "regularization": "lambda=sigma_n^2/Es",
                "ordering": "greedy smallest diagonal of inverse regularized Gram (highest post-MMSE reliability)",
                "inverse_update": "Schur-complement downdate after each cancellation",
            },
            "kbest": {
                "description": "Fixed-list K-best breadth-limited tree search",
                "tree": "real-valued equivalent channel + reduced QR",
                "real_tree_depth": "2*Nt",
                "branching_factor": "sqrt(M)",
                "list_size": args.kbest_list_size,
                "metric": "partial Euclidean distance",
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
            "Generate MMSE-SIC and K-best BER-SNR / exact-frame-accuracy data "
            "using the same MIMO samples as the existing report benchmarks."
        )
    )
    p.add_argument(
        "--algorithms",
        nargs="+",
        choices=ALGORITHMS,
        default=list(ALGORITHMS),
    )
    p.add_argument(
        "--configs",
        nargs="+",
        choices=list(CONFIGS),
        default=list(CONFIGS),
    )
    p.add_argument(
        "--snrs",
        nargs="+",
        type=float,
        default=None,
        help="Optional global SNR list. If omitted, each config uses its default grid.",
    )
    p.add_argument(
        "--kbest-list-size",
        type=int,
        default=DEFAULT_KBEST_LIST_SIZE,
        help="Number of retained partial paths for K-best (default: 32).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("strong_baseline_snr_data"),
    )
    p.add_argument(
        "--problem-seed",
        type=int,
        default=12345,
        help="Must match the existing benchmark for exact sample pairing.",
    )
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
    if args.kbest_list_size <= 0:
        raise ValueError("--kbest-list-size must be positive.")

    results = SweepResults(
        args.output_dir, build_manifest(args), SUMMARY_FIELDS, BATCH_FIELDS,
        sources=["benchmark_mmse_sic_kbest_snr.py",
                 "benchmark_classic_detectors_snr.py"], rerun=args.rerun,
    )
    algorithms = tuple(dict.fromkeys(args.algorithms))

    for config_name in args.configs:
        cfg = CONFIGS[config_name]
        snrs = tuple(args.snrs) if args.snrs is not None else cfg.default_snrs

        for snr_db in snrs:
            pending = tuple(
                alg
                for alg in algorithms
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
                kbest_list_size=args.kbest_list_size,
                results=results,
            )

            for alg, row in rows.items():
                results.commit(row)
                print(
                    f"[done] {alg:8s} {cfg.name} SNR={snr_db:g}: "
                    f"BER={row['ber']:.10e}, exact={row['exact_accuracy']:.6f}",
                    flush=True,
                )

    print(f"\nSummary CSV: {results.summary_path}")
    print(f"Batch CSV:   {results.batch_path}")
    print(f"Manifest:    {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
