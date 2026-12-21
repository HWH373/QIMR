from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

from sweep_results import SweepResults

import cupy as cp
import numpy as np

from algorithm_pure_lqa_budgetmatched_v2 import pure_lqa_budgetmatched_detector
from H_Ising_ensemble_snr import generate_mimo_problem


# Same LQA hyperparameters used inside the proposed detector.
GAMMA = 4.0
LR = 0.34
REFERENCE_STRENGTH = 1.0
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
INIT_SCALE = 0.05
ADD_LQA_NOISE = False

# Compute-budget match:
# Proposed = 500 generations * 5 paths * 160 LQA iterations
# Pure LQA = 5 independent starts * (500*160) iterations/start
N_STARTS = 5
N_ITER_PER_START = 160 * 500

N_SAMPLES = 10_000
BATCH_SIZE = 2_000
N_BATCHES = N_SAMPLES // BATCH_SIZE


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    Nt: int
    Nr: int
    M: int
    default_snrs: tuple[float, ...]


CONFIGS = {
    "16qam_16x16": ExperimentConfig("16qam_16x16", 16, 16, 16, (10, 15, 20, 25, 30)),
    "64qam_16x16": ExperimentConfig("64qam_16x16", 16, 16, 64, (15, 20, 25, 30, 35)),
    "64qam_32x32": ExperimentConfig("64qam_32x32", 32, 32, 64, (15, 20, 25, 30, 35)),
    "256qam_16x16": ExperimentConfig("256qam_16x16", 16, 16, 256, (20, 25, 30, 35, 40)),
    "256qam_32x32": ExperimentConfig("256qam_32x32", 32, 32, 256, (20, 25, 30, 35, 40)),
}


SUMMARY_FIELDS = [
    "algorithm", "config", "Nt", "Nr", "M", "snr_db",
    "n_frames", "bits_per_frame", "total_bits",
    "bit_errors", "ber", "bit_accuracy",
    "exact_frames", "exact_accuracy", "elapsed_sec",
    "gamma", "lr", "reference_strength",
    "n_starts", "n_iter_per_start", "total_lqa_path_iterations_per_frame",
    "initialization",
]

BATCH_FIELDS = [
    "algorithm", "config", "snr_db", "batch",
    "batch_frames", "bits_per_frame",
    "batch_bit_errors", "batch_ber",
    "batch_exact_frames", "batch_exact_accuracy",
    "cumulative_frames", "cumulative_bit_errors", "cumulative_ber",
    "cumulative_exact_frames", "cumulative_exact_accuracy",
    "batch_elapsed_sec", "problem_seed", "detector_seed",
]


def safe_clear_gpu():
    try:
        cp.cuda.Stream.null.synchronize()
    except Exception:
        pass
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def stable_config_code(cfg):
    return cfg.M * 100_000 + cfg.Nt * 1_000 + cfg.Nr


def problem_seed(base_seed, cfg, batch_idx):
    # Exactly the same problem seed rule as the original BER-SNR sweep.
    return base_seed + stable_config_code(cfg) * 17 + batch_idx * 1_000_003


def detector_seed(base_seed, cfg, batch_idx):
    return base_seed + stable_config_code(cfg) * 31 + batch_idx * 2_000_033


def build_batch(cfg, snr_db, seed, batch_size):
    rng = np.random.default_rng(seed)
    bits_per_frame = cfg.Nt * int(math.log2(cfg.M))

    H = np.empty((batch_size, cfg.Nr, cfg.Nt), dtype=np.complex64)
    y = np.empty((batch_size, cfg.Nr), dtype=np.complex64)
    q = np.empty((batch_size, bits_per_frame), dtype=np.int8)

    for i in range(batch_size):
        Hi, qi, yi = generate_mimo_problem(
            Nr=cfg.Nr, Nt=cfg.Nt, M=cfg.M, snr_db=snr_db, rng=rng
        )
        H[i] = Hi.astype(np.complex64, copy=False)
        y[i] = yi.astype(np.complex64, copy=False)
        q[i] = qi

    return H, y, q


def run_condition(cfg, snr_db, args, results):
    n_batches = 1 if args.quick else N_BATCHES
    batch_size = args.quick_frames if args.quick else BATCH_SIZE

    total_bit_errors = 0
    total_bits = 0
    total_exact = 0
    total_frames = 0
    condition_start = time.perf_counter()

    print("\n" + "=" * 100, flush=True)
    print(
        f"[Pure LQA budget-matched] {cfg.name} | SNR={snr_db:g} dB | "
        f"N={n_batches * batch_size} | starts={args.n_starts} | "
        f"iters/start={args.n_iter_per_start}",
        flush=True,
    )
    print(
        f"LQA path-iterations/frame = {args.n_starts * args.n_iter_per_start}",
        flush=True,
    )
    print("=" * 100, flush=True)

    for batch_idx in range(n_batches):
        pseed = problem_seed(args.problem_seed, cfg, batch_idx)
        dseed = detector_seed(args.detector_seed, cfg, batch_idx)

        H_cpu, y_cpu, q_cpu = build_batch(cfg, snr_db, pseed, batch_size)
        H_gpu = y_gpu = q_gpu = q_hat = diag = None

        try:
            H_gpu = cp.asarray(H_cpu, dtype=cp.complex64)
            y_gpu = cp.asarray(y_cpu, dtype=cp.complex64)
            q_gpu = cp.asarray(q_cpu, dtype=cp.int8)

            cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()

            q_hat, diag = pure_lqa_budgetmatched_detector(
                H_gpu,
                y_gpu,
                cfg.M,
                n_starts=args.n_starts,
                n_iter_total=args.n_iter_per_start,
                gamma=GAMMA,
                lr=LR,
                beta1=BETA1,
                beta2=BETA2,
                eps=EPS,
                init_scale=INIT_SCALE,
                reference_strength=REFERENCE_STRENGTH,
                add_lqa_noise=ADD_LQA_NOISE,
                seed=dseed,
                return_diagnostics=True,
            )

            cp.cuda.Stream.null.synchronize()
            batch_elapsed = time.perf_counter() - t0

            errors_per_frame = cp.sum(q_hat != q_gpu, axis=1)
            batch_bit_errors = int(cp.asnumpy(cp.sum(errors_per_frame)))
            batch_exact = int(cp.asnumpy(cp.sum(errors_per_frame == 0)))
            frames = int(q_gpu.shape[0])
            bits_per_frame = int(q_gpu.shape[1])
            bits = frames * bits_per_frame

            total_bit_errors += batch_bit_errors
            total_bits += bits
            total_exact += batch_exact
            total_frames += frames

            results.record_batch({
                "algorithm": "pure_lqa_budgetmatched",
                "config": cfg.name,
                "snr_db": snr_db,
                "batch": batch_idx + 1,
                "batch_frames": frames,
                "bits_per_frame": bits_per_frame,
                "batch_bit_errors": batch_bit_errors,
                "batch_ber": batch_bit_errors / bits,
                "batch_exact_frames": batch_exact,
                "batch_exact_accuracy": batch_exact / frames,
                "cumulative_frames": total_frames,
                "cumulative_bit_errors": total_bit_errors,
                "cumulative_ber": total_bit_errors / total_bits,
                "cumulative_exact_frames": total_exact,
                "cumulative_exact_accuracy": total_exact / total_frames,
                "batch_elapsed_sec": batch_elapsed,
                "problem_seed": pseed,
                "detector_seed": dseed,
            })

            print(
                f"  batch {batch_idx+1}/{n_batches}: "
                f"BER={total_bit_errors/total_bits:.10e}, "
                f"exact={total_exact/total_frames:.6f}, "
                f"time={batch_elapsed:.1f}s",
                flush=True,
            )

        finally:
            del H_gpu, y_gpu, q_gpu, q_hat, diag
            del H_cpu, y_cpu, q_cpu
            safe_clear_gpu()

    elapsed = time.perf_counter() - condition_start
    ber = total_bit_errors / total_bits

    return {
        "algorithm": "pure_lqa_budgetmatched",
        "config": cfg.name,
        "Nt": cfg.Nt, "Nr": cfg.Nr, "M": cfg.M,
        "snr_db": snr_db,
        "n_frames": total_frames,
        "bits_per_frame": total_bits // total_frames,
        "total_bits": total_bits,
        "bit_errors": total_bit_errors,
        "ber": ber,
        "bit_accuracy": 1.0 - ber,
        "exact_frames": total_exact,
        "exact_accuracy": total_exact / total_frames,
        "elapsed_sec": elapsed,
        "gamma": GAMMA,
        "lr": LR,
        "reference_strength": REFERENCE_STRENGTH,
        "n_starts": args.n_starts,
        "n_iter_per_start": args.n_iter_per_start,
        "total_lqa_path_iterations_per_frame": args.n_starts * args.n_iter_per_start,
        "initialization": "independent_random_spin_references",
    }


def parse_args():
    p = argparse.ArgumentParser(
        description="Compute-budget-matched Pure LQA BER-SNR baseline."
    )
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    p.add_argument("--snrs", nargs="+", type=float, default=None)
    p.add_argument("--output-dir", type=Path, default=Path("pure_lqa_budgetmatched_v2"))
    p.add_argument("--problem-seed", type=int, default=12345)
    p.add_argument("--detector-seed", type=int, default=54321)

    p.add_argument("--n-starts", type=int, default=N_STARTS)
    p.add_argument("--n-iter-per-start", type=int, default=N_ITER_PER_START)

    p.add_argument("--rerun", action="store_true", help="Recompute matching conditions without appending duplicates.")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--quick-frames", type=int, default=16,
                   help="Small frame count for a functional smoke test.")
    p.add_argument("--quick-iters", type=int, default=320,
                   help="When --quick is used, override LQA iterations/start for fast testing.")
    return p.parse_args()


def main():
    args = parse_args()

    # A real 80,000-iteration run is intentionally not used for --quick.
    if args.quick:
        args.n_iter_per_start = args.quick_iters
    batch_size = args.quick_frames if args.quick else BATCH_SIZE
    n_batches = 1 if args.quick else N_BATCHES
    if min(batch_size, n_batches, args.n_starts, args.n_iter_per_start) <= 0:
        raise ValueError("Batch size, starts and iterations must be positive.")

    manifest = {
        "purpose": "Compute-budget-matched Pure LQA BER-SNR baseline",
        "definition": (
            "K independent random spin starts; each runs one continuous long-horizon "
            "LQA trajectory; choose the exact-ML-energy-best output. No population, "
            "mutation, reproduction, diversity selection, generations, or injection."
        ),
        "budget": {
            "n_starts": args.n_starts,
            "n_iter_per_start": args.n_iter_per_start,
            "total_lqa_path_iterations_per_frame":
                args.n_starts * args.n_iter_per_start,
            "proposed_reference_budget":
                "500 generations * 5 paths/generation * 160 iterations/path = 400000",
        },
        "fixed_lqa": {
            "gamma": GAMMA,
            "lr": LR,
            "reference_strength": REFERENCE_STRENGTH,
            "beta1": BETA1,
            "beta2": BETA2,
            "eps": EPS,
            "init_scale": INIT_SCALE,
            "add_lqa_noise": ADD_LQA_NOISE,
        },
        "quick": args.quick,
        "n_samples_per_snr": batch_size * n_batches,
        "batch_size": batch_size,
        "n_batches": n_batches,
        "selected_configs": args.configs,
        "global_snr_override": args.snrs,
        "base_problem_seed": args.problem_seed,
        "base_detector_seed": args.detector_seed,
        "same_problem_seed_rule_as_main_ber_snr": True,
    }
    results = SweepResults(
        args.output_dir, manifest, SUMMARY_FIELDS, BATCH_FIELDS,
        sources=["benchmark_pure_lqa_snr_budgetmatched_v2.py",
                 "algorithm_adaptive_mutation_v1.py",
                 "algorithm_pure_lqa_budgetmatched_v2.py"], rerun=args.rerun,
    )

    for config_name in args.configs:
        cfg = CONFIGS[config_name]
        snrs = tuple(args.snrs) if args.snrs is not None else cfg.default_snrs

        for snr_db in snrs:
            key = ("pure_lqa_budgetmatched", cfg.name, float(snr_db))
            if key in results.completed:
                print(f"[skip] {cfg.name} SNR={snr_db:g}", flush=True)
                continue

            row = run_condition(cfg, float(snr_db), args, results)
            results.commit(row)

            print(
                f"[done] {cfg.name} SNR={snr_db:g}: "
                f"BER={row['ber']:.10e}, exact={row['exact_accuracy']:.6f}",
                flush=True,
            )

    print(f"\nSummary: {results.summary_path}", flush=True)
    print(f"Batch:   {results.batch_path}", flush=True)


if __name__ == "__main__":
    main()
