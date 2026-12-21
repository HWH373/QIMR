from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

from sweep_results import SweepResults

import cupy as cp
import numpy as np

from algorithm_adaptive_mutation_v1 import adaptive_mutation_detector
from H_Ising_ensemble_snr import generate_mimo_problem


# =============================================================================
# Fixed detector settings for the report sweep
# =============================================================================
GAMMA = 4.0
LR = 0.34
REFERENCE_STRENGTH = 1.0
POPULATION_SIZE = 300

N_ITER = 160
GENERATIONS = 500
N_REFERENCES = 5
N_REPRODUCTION_PARENTS = 4
MUTATION_BITS = (8.0, 4.0, 2.0)
STAGE_RATIO = "C"
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
INIT_SCALE = 0.05
ADD_LQA_NOISE = False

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


# Coarse report grids. Override globally with --snrs if desired.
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

SUMMARY_FIELDS = [
    "config", "Nt", "Nr", "M", "snr_db",
    "n_frames", "bits_per_frame", "total_bits",
    "bit_errors", "ber", "bit_accuracy",
    "exact_frames", "exact_accuracy",
    "elapsed_sec",
    "gamma", "lr", "reference_strength", "population_size",
    "n_iter", "generations", "n_references", "n_reproduction_parents",
    "mutation_bits", "stage_ratio",
]

BATCH_FIELDS = [
    "config", "Nt", "Nr", "M", "snr_db", "batch",
    "batch_frames", "bits_per_frame", "batch_bit_errors",
    "batch_ber", "batch_exact_frames", "batch_exact_accuracy",
    "cumulative_frames", "cumulative_bit_errors", "cumulative_ber",
    "cumulative_exact_frames", "cumulative_exact_accuracy",
    "batch_elapsed_sec", "problem_seed", "detector_seed",
]


def safe_clear_gpu() -> None:
    try:
        cp.cuda.Stream.null.synchronize()
    except Exception:
        pass
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def stable_config_code(cfg: ExperimentConfig) -> int:
    # Small deterministic integer independent of Python's randomized hash().
    return cfg.M * 100_000 + cfg.Nt * 1_000 + cfg.Nr


def problem_seed(base_seed: int, cfg: ExperimentConfig, batch_idx: int) -> int:
    # IMPORTANT: intentionally independent of SNR.
    # Re-running the same config/batch at a different SNR therefore uses the
    # same H, q_true and underlying standard-normal noise draws; only noise
    # scaling changes through snr_db.
    return base_seed + stable_config_code(cfg) * 17 + batch_idx * 1_000_003


def detector_seed(base_seed: int, cfg: ExperimentConfig, batch_idx: int) -> int:
    # Also independent of SNR for paired algorithmic randomness across the curve.
    return base_seed + stable_config_code(cfg) * 31 + batch_idx * 2_000_033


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


def run_condition(
    cfg: ExperimentConfig,
    snr_db: float,
    *,
    base_problem_seed: int,
    base_detector_seed: int,
    results: SweepResults,
) -> dict:
    total_bit_errors = 0
    total_bits = 0
    total_exact_frames = 0
    total_frames = 0
    condition_start = time.perf_counter()

    print("\n" + "=" * 100, flush=True)
    print(
        f"[{cfg.name}] SNR={snr_db:g} dB | "
        f"{cfg.Nt}x{cfg.Nr}, {cfg.M}-QAM | "
        f"N={N_SAMPLES} ({N_BATCHES}x{BATCH_SIZE})",
        flush=True,
    )
    print(
        f"fixed: gamma={GAMMA}, lr={LR}, ref={REFERENCE_STRENGTH}, P={POPULATION_SIZE}",
        flush=True,
    )
    print("=" * 100, flush=True)

    for batch_idx in range(N_BATCHES):
        pseed = problem_seed(base_problem_seed, cfg, batch_idx)
        dseed = detector_seed(base_detector_seed, cfg, batch_idx)

        H_cpu, y_cpu, q_cpu = build_batch(cfg, snr_db, pseed)
        H_gpu = y_gpu = q_gpu = q_hat = diag = None

        try:
            H_gpu = cp.asarray(H_cpu, dtype=cp.complex64)
            y_gpu = cp.asarray(y_cpu, dtype=cp.complex64)
            q_gpu = cp.asarray(q_cpu, dtype=cp.int8)

            cp.cuda.Stream.null.synchronize()
            batch_start = time.perf_counter()

            q_hat, diag = adaptive_mutation_detector(
                H_gpu,
                y_gpu,
                cfg.M,
                n_iter=N_ITER,
                population_size=POPULATION_SIZE,
                generations=GENERATIONS,
                n_references=N_REFERENCES,
                n_reproduction_parents=N_REPRODUCTION_PARENTS,
                mutation_bits=MUTATION_BITS,
                stage_ratio=STAGE_RATIO,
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
            batch_elapsed = time.perf_counter() - batch_start

            errors_per_frame = cp.sum(q_hat != q_gpu, axis=1)
            batch_bit_errors = int(cp.asnumpy(cp.sum(errors_per_frame)))
            batch_exact_frames = int(cp.asnumpy(cp.sum(errors_per_frame == 0)))
            batch_frames = int(q_gpu.shape[0])
            bits_per_frame = int(q_gpu.shape[1])

            batch_total_bits = batch_frames * bits_per_frame
            batch_ber = batch_bit_errors / batch_total_bits
            batch_exact_accuracy = batch_exact_frames / batch_frames

            total_bit_errors += batch_bit_errors
            total_bits += batch_total_bits
            total_exact_frames += batch_exact_frames
            total_frames += batch_frames

            cumulative_ber = total_bit_errors / total_bits
            cumulative_exact_accuracy = total_exact_frames / total_frames

            results.record_batch({
                "config": cfg.name,
                "Nt": cfg.Nt,
                "Nr": cfg.Nr,
                "M": cfg.M,
                "snr_db": snr_db,
                "batch": batch_idx + 1,
                "batch_frames": batch_frames,
                "bits_per_frame": bits_per_frame,
                "batch_bit_errors": batch_bit_errors,
                "batch_ber": batch_ber,
                "batch_exact_frames": batch_exact_frames,
                "batch_exact_accuracy": batch_exact_accuracy,
                "cumulative_frames": total_frames,
                "cumulative_bit_errors": total_bit_errors,
                "cumulative_ber": cumulative_ber,
                "cumulative_exact_frames": total_exact_frames,
                "cumulative_exact_accuracy": cumulative_exact_accuracy,
                "batch_elapsed_sec": batch_elapsed,
                "problem_seed": pseed,
                "detector_seed": dseed,
            })

            print(
                f"  batch {batch_idx + 1}/{N_BATCHES}: "
                f"BER={cumulative_ber:.10e}, "
                f"exact={cumulative_exact_accuracy:.6f}, "
                f"batch_time={batch_elapsed:.1f}s",
                flush=True,
            )

        finally:
            del H_gpu, y_gpu, q_gpu, q_hat, diag
            del H_cpu, y_cpu, q_cpu
            safe_clear_gpu()

    elapsed = time.perf_counter() - condition_start
    ber = total_bit_errors / total_bits
    exact_accuracy = total_exact_frames / total_frames

    return {
        "config": cfg.name,
        "Nt": cfg.Nt,
        "Nr": cfg.Nr,
        "M": cfg.M,
        "snr_db": snr_db,
        "n_frames": total_frames,
        "bits_per_frame": total_bits // total_frames,
        "total_bits": total_bits,
        "bit_errors": total_bit_errors,
        "ber": ber,
        "bit_accuracy": 1.0 - ber,
        "exact_frames": total_exact_frames,
        "exact_accuracy": exact_accuracy,
        "elapsed_sec": elapsed,
        "gamma": GAMMA,
        "lr": LR,
        "reference_strength": REFERENCE_STRENGTH,
        "population_size": POPULATION_SIZE,
        "n_iter": N_ITER,
        "generations": GENERATIONS,
        "n_references": N_REFERENCES,
        "n_reproduction_parents": N_REPRODUCTION_PARENTS,
        "mutation_bits": json.dumps(MUTATION_BITS),
        "stage_ratio": STAGE_RATIO,
    }


def build_manifest(args) -> dict:
    return {
        "purpose": "BER-SNR and exact-accuracy-SNR report data",
        "n_samples_per_snr": N_SAMPLES,
        "batch_size": BATCH_SIZE,
        "n_batches": N_BATCHES,
        "detector": {
            "gamma": GAMMA,
            "lr": LR,
            "reference_strength": REFERENCE_STRENGTH,
            "population_size": POPULATION_SIZE,
            "n_iter": N_ITER,
            "generations": GENERATIONS,
            "n_references": N_REFERENCES,
            "n_reproduction_parents": N_REPRODUCTION_PARENTS,
            "mutation_bits": MUTATION_BITS,
            "stage_ratio": STAGE_RATIO,
            "beta1": BETA1,
            "beta2": BETA2,
            "eps": EPS,
            "init_scale": INIT_SCALE,
            "add_lqa_noise": ADD_LQA_NOISE,
        },
        "configs": {
            k: {
                "Nt": v.Nt,
                "Nr": v.Nr,
                "M": v.M,
                "default_snrs": v.default_snrs,
                "n_spins": v.Nt * int(math.log2(v.M)),
                "expected_mutated_bits": MUTATION_BITS,
            }
            for k, v in CONFIGS.items()
        },
        "selected_configs": args.configs,
        "global_snr_override": args.snrs,
        "base_problem_seed": args.problem_seed,
        "base_detector_seed": args.detector_seed,
        "paired_across_snr": True,
    }


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Generate raw BER-SNR and exact-frame-accuracy-SNR data for report figures. "
            "No plots are generated."
        )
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
            "If omitted, each config uses its default coarse grid."
        ),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("snr_report_data"),
    )
    p.add_argument("--problem-seed", type=int, default=12345)
    p.add_argument("--detector-seed", type=int, default=54321)
    p.add_argument(
        "--rerun",
        action="store_true",
        help="Re-run conditions already present in summary.csv.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    if N_SAMPLES % BATCH_SIZE != 0:
        raise ValueError("N_SAMPLES must be divisible by BATCH_SIZE.")

    results = SweepResults(
        args.output_dir, build_manifest(args), SUMMARY_FIELDS, BATCH_FIELDS,
        sources=["benchmark_snr_v1.py",
                 "algorithm_adaptive_mutation_v1.py"], rerun=args.rerun,
    )

    for config_name in args.configs:
        cfg = CONFIGS[config_name]
        snrs = tuple(args.snrs) if args.snrs is not None else cfg.default_snrs

        for snr_db in snrs:
            key = ("", cfg.name, float(snr_db))
            if key in results.completed:
                print(f"[skip] {cfg.name} SNR={snr_db:g} dB already in summary.csv", flush=True)
                continue

            row = run_condition(
                cfg,
                float(snr_db),
                base_problem_seed=args.problem_seed,
                base_detector_seed=args.detector_seed,
                results=results,
            )
            results.commit(row)

            print(
                f"[done] {cfg.name} SNR={snr_db:g}: "
                f"BER={row['ber']:.10e}, exact={row['exact_accuracy']:.6f}",
                flush=True,
            )

    print(f"\nSummary CSV: {results.summary_path}")
    print(f"Batch CSV:   {results.batch_path}")
    print(f"Manifest:    {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
