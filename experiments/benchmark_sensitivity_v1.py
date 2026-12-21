"""K/R and mutation-schedule sensitivity using the v4_2 detector."""
from __future__ import annotations

import argparse
from pathlib import Path

from sweep_results import SweepResults

from benchmark_ablation_v1 import (
    ABLATION_CONFIGS as CONFIGS, Variant, run_condition,
    SUMMARY_FIELDS, BATCH_FIELDS,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=("K", "R", "schedule", "mutation"), default="K")
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    p.add_argument("--output-dir", type=Path, default=Path("sensitivity_results_v1"))
    p.add_argument("--problem-seed", type=int, default=12345)
    p.add_argument("--detector-seed", type=int, default=54321)
    p.add_argument("--population", type=int, default=300)
    p.add_argument("--generations", type=int, default=500)
    p.add_argument("--n-iter", type=int, default=160)
    p.add_argument("--gamma", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=0.34)
    p.add_argument("--batch-size", type=int, default=2000)
    p.add_argument("--batches", type=int, default=5)
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--quick", action="store_true", help="16 frames, 20 generations, 5 LQA steps; use a separate output directory.")
    args = p.parse_args()
    if args.quick:
        args.batch_size, args.batches, args.generations, args.n_iter = 16, 1, 20, 5
    if args.batch_size <= 0 or args.batches <= 0:
        p.error("batch-size and batches must be positive")
    if args.study == "K":
        variants = [Variant(f"K{k}", K=k) for k in (1, 2, 3, 5, 8)]
    elif args.study == "R":
        variants = [Variant(f"R{r}", R=r) for r in (1, 2, 4, 8)]
    elif args.study == "schedule":
        variants = [Variant(f"schedule_{s}") for s in ("A", "B", "C")]
    else:
        variants = [
            Variant("bits_2_1_0p5", mutation_bits=(2, 1, 0.5)),
            Variant("bits_4_2_1", mutation_bits=(4, 2, 1)),
            Variant("bits_8_4_2", mutation_bits=(8, 4, 2)),
            Variant("bits_12_6_3", mutation_bits=(12, 6, 3)),
            Variant("fixed_4", mutation_bits=(4, 4, 4)),
            Variant("fixed_6p2", mutation_bits=(6.2, 6.2, 6.2)),
            Variant("fixed_8", mutation_bits=(8, 8, 8)),
            # Reverse the baseline's chronological sequence, including lengths:
            # 50 generations at 2, 150 at 4, 300 at 8 (same mean 6.2).
            Variant("reversed_budget_matched", mutation_bits=(2, 4, 8)),
        ]
    def ratio_for(name):
        if args.study == "schedule":
            return name.split("schedule_", 1)[1]
        return (1.0, 3.0, 6.0) if name == "reversed_budget_matched" else "C"
    manifest = {
        "batch_size": args.batch_size, "n_batches": args.batches,
        "n_samples_per_snr": args.batch_size * args.batches,
        "study": args.study, "configs": args.configs,
        "variants": [v.__dict__ for v in variants], "paired_seeds": True,
        "run_arguments": {k: v for k, v in vars(args).items() if k not in ("output_dir", "rerun")},
        "config_definitions": {k: v.__dict__ for k, v in CONFIGS.items()},
        "stage_ratios": {v.name: ratio_for(v.name) for v in variants},
        "mutation_note": "A/B/C change mean mutation strength. Baseline, fixed_6p2 and reversed_budget_matched have equal mean flips at G=500; they isolate chronology more directly.",
        "budget_note": "K/R sweeps keep P, G, and n_iter fixed; use budget-matched follow-up for strict cost comparison.",
    }
    results = SweepResults(
        args.output_dir, manifest, SUMMARY_FIELDS, BATCH_FIELDS,
        sources=["benchmark_sensitivity_v1.py", "benchmark_ablation_v1.py",
                 "algorithm_adaptive_mutation_v1.py"],
        rerun=args.rerun,
    )
    for cname in args.configs:
        for base_variant in variants:
            name = base_variant.name
            key = (cname, name)
            if key in results.completed:
                print(f"[skip] {cname} {name}"); continue
            cfg = CONFIGS[cname]
            # run_condition reads the schedule from args; use one schedule per run.
            args.stage_ratio = ratio_for(name)
            print(f"[{cname}] {name}: K={base_variant.K} R={base_variant.R} bits={base_variant.mutation_bits} ratio={args.stage_ratio}", flush=True)
            row = run_condition(cfg, base_variant, args, results, args.batch_size, args.batches)
            results.commit(row)
            print(f"[done] {cname} {name}: BER={row['ber']:.6e}", flush=True)
    print(f"Summary: {results.summary_path}\nBatch: {results.batch_path}")


if __name__ == "__main__":
    main()
