"""Paired component ablations for the v4_2 adaptive-mutation detector.

The same generated frames and detector seed are reused across variants. Completed
conditions are skipped on restart; an interrupted condition is recomputed.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from sweep_results import SweepResults

import cupy as cp
import numpy as np

from algorithm_adaptive_mutation_v1 import adaptive_mutation_detector
from H_Ising_ensemble_snr import generate_mimo_problem

GAMMA = 4.0
LR = 0.34
REFERENCE_STRENGTH = 1.0
POPULATION_SIZE = 300
N_ITER = 160
GENERATIONS = 500
STAGE_RATIO = "C"
BETA1, BETA2, EPS, INIT_SCALE = 0.9, 0.999, 1e-8, 0.05
ADD_LQA_NOISE = False
N_SAMPLES, BATCH_SIZE = 10_000, 2_000
BASE_MUTATION_BITS = (8.0, 4.0, 2.0)
# C=6:3:1 weighted mean of (8,4,2), for the fixed-mutation ablation.
FIXED_MUTATION_BITS = (6.2, 6.2, 6.2)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    Nt: int
    Nr: int
    M: int
    snr_db: float


@dataclass(frozen=True)
class Variant:
    name: str
    K: int = 5
    R: int = 4
    mutation_bits: tuple[float, ...] = BASE_MUTATION_BITS
    use_lqa: bool = True
    use_diversity: bool = True


CONFIGS = {
    "64qam_32x32_30dB": ExperimentConfig("64qam_32x32_30dB", 32, 32, 64, 30.0),
    "256qam_32x32_35dB": ExperimentConfig("256qam_32x32_35dB", 32, 32, 256, 35.0),
}
# Keep CONFIGS unchanged: the original sensitivity runner imports it.
# Each modulation/size pair has a transition-region and a higher-SNR point,
# except the supplementary 16-QAM control.
ABLATION_CONFIGS = {
    "16qam_16x16_20dB": ExperimentConfig("16qam_16x16_20dB", 16, 16, 16, 20.0),
    "64qam_16x16_25dB": ExperimentConfig("64qam_16x16_25dB", 16, 16, 64, 25.0),
    "64qam_16x16_30dB": ExperimentConfig("64qam_16x16_30dB", 16, 16, 64, 30.0),
    "64qam_32x32_25dB": ExperimentConfig("64qam_32x32_25dB", 32, 32, 64, 25.0),
    "64qam_32x32_30dB": CONFIGS["64qam_32x32_30dB"],
    "256qam_16x16_30dB": ExperimentConfig("256qam_16x16_30dB", 16, 16, 256, 30.0),
    "256qam_16x16_35dB": ExperimentConfig("256qam_16x16_35dB", 16, 16, 256, 35.0),
    "256qam_32x32_30dB": ExperimentConfig("256qam_32x32_30dB", 32, 32, 256, 30.0),
    "256qam_32x32_35dB": CONFIGS["256qam_32x32_35dB"],
}
VARIANTS = {
    "full": Variant("full"),
    "no_multi_reference": Variant("no_multi_reference", K=1),
    "no_multi_parent": Variant("no_multi_parent", R=1),
    "no_adaptive_mutation": Variant("no_adaptive_mutation", mutation_bits=FIXED_MUTATION_BITS),
    "no_lqa": Variant("no_lqa", use_lqa=False),
    "no_diversity": Variant("no_diversity", use_diversity=False),
}

SUMMARY_FIELDS = [
    "config", "variant", "Nt", "Nr", "M", "snr_db", "n_frames",
    "bits_per_frame", "total_bits", "bit_errors", "ber", "bit_accuracy",
    "exact_frames", "exact_accuracy", "elapsed_sec", "mean_best_energy",
    "gamma", "lr", "reference_strength", "population_size", "n_iter",
    "generations", "n_references", "n_reproduction_parents", "mutation_bits",
    "stage_ratio", "use_lqa", "use_diversity",
]
BATCH_FIELDS = [
    "config", "variant", "batch", "batch_frames", "bits_per_frame",
    "batch_bit_errors", "batch_ber", "batch_exact_frames", "batch_exact_accuracy",
    "cumulative_frames", "cumulative_bit_errors", "cumulative_ber",
    "cumulative_exact_frames", "cumulative_exact_accuracy", "batch_elapsed_sec",
    "batch_mean_best_energy", "problem_seed", "detector_seed",
]


def _stable_code(cfg):
    return cfg.M * 100_000 + cfg.Nt * 1_000 + cfg.Nr


def _problem_seed(base, cfg, batch):
    return base + _stable_code(cfg) * 17 + batch * 1_000_003


def _detector_seed(base, cfg, batch):
    return base + _stable_code(cfg) * 31 + batch * 2_000_033


def _build_batch(cfg, seed, batch_size):
    rng = np.random.default_rng(seed)
    bpf = cfg.Nt * int(math.log2(cfg.M))
    H = np.empty((batch_size, cfg.Nr, cfg.Nt), dtype=np.complex64)
    y = np.empty((batch_size, cfg.Nr), dtype=np.complex64)
    q = np.empty((batch_size, bpf), dtype=np.int8)
    for i in range(batch_size):
        hi, qi, yi = generate_mimo_problem(cfg.Nr, cfg.Nt, cfg.M, cfg.snr_db, rng)
        H[i], y[i], q[i] = hi, yi, qi
    return H, y, q


def _clear_gpu():
    cp.cuda.Stream.null.synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def run_condition(cfg, variant, args, results, batch_size, n_batches):
    errors = bits = exact = frames = 0
    energy_sum = 0.0
    started = time.perf_counter()
    for b in range(n_batches):
        pseed, dseed = _problem_seed(args.problem_seed, cfg, b), _detector_seed(args.detector_seed, cfg, b)
        H, y, q = _build_batch(cfg, pseed, batch_size)
        hg = yg = qg = qhat = diag = None
        try:
            hg, yg, qg = cp.asarray(H), cp.asarray(y), cp.asarray(q)
            cp.cuda.Stream.null.synchronize(); t0 = time.perf_counter()
            qhat, diag = adaptive_mutation_detector(
                hg, yg, cfg.M, n_iter=args.n_iter, population_size=args.population,
                generations=args.generations, n_references=variant.K,
                n_reproduction_parents=variant.R, mutation_bits=variant.mutation_bits,
                stage_ratio=args.stage_ratio, gamma=args.gamma, lr=args.lr,
                beta1=BETA1, beta2=BETA2, eps=EPS, init_scale=INIT_SCALE,
                reference_strength=REFERENCE_STRENGTH, add_lqa_noise=ADD_LQA_NOISE,
                use_lqa=variant.use_lqa, use_diversity=variant.use_diversity,
                seed=dseed, return_diagnostics=True)
            cp.cuda.Stream.null.synchronize(); elapsed = time.perf_counter() - t0
            d = cp.sum(qhat != qg, axis=1)
            bf, bpf = int(qg.shape[0]), int(qg.shape[1])
            berr, bexact = int(cp.asnumpy(cp.sum(d))), int(cp.asnumpy(cp.sum(d == 0)))
            mean_e = float(cp.asnumpy(cp.mean(diag["best_energy"])))
            errors += berr; bits += bf * bpf; exact += bexact; frames += bf; energy_sum += mean_e * bf
            results.record_batch({
                "config": cfg.name, "variant": variant.name, "batch": b + 1,
                "batch_frames": bf, "bits_per_frame": bpf, "batch_bit_errors": berr,
                "batch_ber": berr / (bf * bpf), "batch_exact_frames": bexact,
                "batch_exact_accuracy": bexact / bf, "cumulative_frames": frames,
                "cumulative_bit_errors": errors, "cumulative_ber": errors / bits,
                "cumulative_exact_frames": exact, "cumulative_exact_accuracy": exact / frames,
                "batch_elapsed_sec": elapsed, "batch_mean_best_energy": mean_e,
                "problem_seed": pseed, "detector_seed": dseed})
            print(f"  batch {b+1}/{n_batches}: BER={errors/bits:.4e} exact={exact/frames:.6f}", flush=True)
        finally:
            del H, y, q, hg, yg, qg, qhat, diag
            _clear_gpu()
    ber = errors / bits
    return {
        "config": cfg.name, "variant": variant.name, "Nt": cfg.Nt, "Nr": cfg.Nr,
        "M": cfg.M, "snr_db": cfg.snr_db, "n_frames": frames,
        "bits_per_frame": bits // frames, "total_bits": bits, "bit_errors": errors,
        "ber": ber, "bit_accuracy": 1 - ber, "exact_frames": exact,
        "exact_accuracy": exact / frames, "elapsed_sec": time.perf_counter() - started,
        "mean_best_energy": energy_sum / frames, "gamma": args.gamma, "lr": args.lr,
        "reference_strength": REFERENCE_STRENGTH, "population_size": args.population,
        "n_iter": args.n_iter, "generations": args.generations, "n_references": variant.K,
        "n_reproduction_parents": variant.R, "mutation_bits": json.dumps(variant.mutation_bits),
        "stage_ratio": args.stage_ratio, "use_lqa": variant.use_lqa,
        "use_diversity": variant.use_diversity,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--configs", nargs="+", choices=list(ABLATION_CONFIGS), default=list(ABLATION_CONFIGS))
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument("--output-dir", type=Path, default=Path("ablation_results_v1"))
    p.add_argument("--problem-seed", type=int, default=12345)
    p.add_argument("--detector-seed", type=int, default=54321)
    p.add_argument("--population", type=int, default=POPULATION_SIZE)
    p.add_argument("--generations", type=int, default=GENERATIONS)
    p.add_argument("--n-iter", type=int, default=N_ITER)
    p.add_argument("--gamma", type=float, default=GAMMA)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--stage-ratio", default=STAGE_RATIO)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--batches", type=int, default=None)
    p.add_argument("--quick", action="store_true", help="Use 16 frames, 20 generations and 5 LQA steps.")
    p.add_argument("--rerun", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.batch_size, args.batches, args.generations, args.n_iter = 16, 1, 20, 5
    if args.batch_size <= 0 or (args.batches is not None and args.batches <= 0):
        p.error("batch-size and batches must be positive")
    n_batches = args.batches or max(1, math.ceil(N_SAMPLES / args.batch_size))
    manifest = {"purpose": "v4_2 component ablation", "configs": {k: asdict(v) for k, v in ABLATION_CONFIGS.items()},
                "variants": {k: asdict(v) for k, v in VARIANTS.items()}, "paired_seeds": True,
                "run_arguments": {k: v for k, v in vars(args).items() if k not in ("output_dir", "rerun")},
                "batch_size": args.batch_size, "n_batches": n_batches,
                "n_samples_per_snr": args.batch_size * n_batches,
                "n_frames_per_condition": args.batch_size * n_batches,
                "fixed": {"beta1": BETA1, "beta2": BETA2, "eps": EPS, "init_scale": INIT_SCALE}}
    results = SweepResults(
        args.output_dir, manifest, SUMMARY_FIELDS, BATCH_FIELDS,
        sources=["benchmark_ablation_v1.py", "algorithm_adaptive_mutation_v1.py"],
        rerun=args.rerun,
    )
    for cname in args.configs:
        for vname in args.variants:
            if (cname, vname) in results.completed:
                print(f"[skip] {cname} {vname}"); continue
            cfg, variant = ABLATION_CONFIGS[cname], VARIANTS[vname]
            print(f"\n[{cname}] {vname}: K={variant.K} R={variant.R} LQA={variant.use_lqa} diversity={variant.use_diversity}", flush=True)
            row = run_condition(cfg, variant, args, results, args.batch_size, n_batches)
            results.commit(row)
            print(f"[done] BER={row['ber']:.6e} exact={row['exact_accuracy']:.6f}", flush=True)
    print(f"Summary: {results.summary_path}\nBatch: {results.batch_path}")


if __name__ == "__main__":
    main()
