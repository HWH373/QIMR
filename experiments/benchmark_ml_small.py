"""Exhaustive ML reference on small MIMO/QAM instances.

This script is intentionally restricted to cases with a tractable spin space.
It reports detector BER, exact recovery, ML agreement, and the detector energy
gap to the exhaustive optimum.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import cupy as cp
import numpy as np

from algorithm_adaptive_mutation_v1 import (
    GPUDtypes,
    adaptive_mutation_detector,
    batched_ml_energy_from_symbols,
    gray_symbols,
)
from H_Ising_ensemble_snr import generate_mimo_problem


def exhaustive_ml(H, y, M, chunk=1 << 20):
    """Return exact ML spins and energies for one frame on the GPU."""
    T, Nr, Nt = H.shape
    m = int(math.log2(M))
    ns = Nt * m
    if ns > 24:
        raise ValueError(f"Refusing exhaustive ML for Ns={ns}; use Ns<=24 or override deliberately.")
    total = 1 << ns
    best_e = cp.full((T,), cp.inf, dtype=cp.float32)
    best_q = cp.empty((T, ns), dtype=cp.int8)
    dtypes = GPUDtypes.from_precision(False)
    for start in range(0, total, chunk):
        stop = min(start + chunk, total)
        ids = cp.arange(start, stop, dtype=cp.uint32)
        q = ((ids[:, None] >> cp.arange(ns, dtype=cp.uint32)) & 1).astype(cp.int8)
        q = q * 2 - 1
        q = cp.broadcast_to(q[None, :, :], (T, q.shape[0], ns))
        x = gray_symbols(q, Nt, M, dtypes=dtypes)
        e = batched_ml_energy_from_symbols(x, H, y)
        idx = cp.argmin(e, axis=1)
        val = e[cp.arange(T), idx]
        improved = val < best_e
        best_e = cp.where(improved, val, best_e)
        best_q = cp.where(improved[:, None], q[cp.arange(T), idx, :], best_q)
    return best_q, best_e


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--snr", type=float, default=25.0)
    p.add_argument("--output", type=Path, default=Path("ml_small_results.csv"))
    p.add_argument("--seed", type=int, default=20261011)
    p.add_argument("--population", type=int, default=96)
    p.add_argument("--generations", type=int, default=500)
    p.add_argument("--n-iter", type=int, default=160)
    p.add_argument("--chunk", type=int, default=1 << 20)
    args = p.parse_args()
    scenarios = ((2, 2, 16), (4, 4, 16), (2, 2, 64))
    rows = []
    for Nt, Nr, M in scenarios:
        ns = Nt * int(math.log2(M))
        if ns > 24:
            continue
        rng = np.random.default_rng(args.seed + M * 100 + Nt)
        Hs, ys, qs = [], [], []
        for _ in range(args.trials):
            h, q, y = generate_mimo_problem(Nr, Nt, M, args.snr, rng)
            Hs.append(h.astype(np.complex64)); ys.append(y.astype(np.complex64)); qs.append(q)
        H = cp.asarray(np.stack(Hs)); y = cp.asarray(np.stack(ys)); qtrue = cp.asarray(np.stack(qs))
        cp.cuda.Stream.null.synchronize(); t0 = time.perf_counter()
        qml, eml = exhaustive_ml(H, y, M, args.chunk)
        cp.cuda.Stream.null.synchronize(); ml_time = time.perf_counter() - t0
        cp.cuda.Stream.null.synchronize(); t0 = time.perf_counter()
        qhat, diag = adaptive_mutation_detector(
            H, y, M, population_size=args.population, generations=args.generations,
            n_iter=args.n_iter, n_references=5, n_reproduction_parents=4,
            mutation_bits=(8, 4, 2), stage_ratio="C", gamma=4.0, lr=0.34,
            seed=args.seed + 999 + M * 100 + Nt, return_diagnostics=True)
        cp.cuda.Stream.null.synchronize(); detector_time = time.perf_counter() - t0
        dtrue = cp.sum(qhat != qtrue, axis=1)
        dml = cp.sum(qhat != qml, axis=1)
        gap = diag["best_energy"] - eml
        rows.append({"Nt": Nt, "Nr": Nr, "M": M, "Ns": ns, "snr_db": args.snr,
                     "trials": args.trials, "detector_ber": float(cp.asnumpy(cp.mean(dtrue) / ns)),
                     "detector_exact_rate": float(cp.asnumpy(cp.mean(dtrue == 0))),
                     "ml_exact_rate": float(cp.asnumpy(cp.mean(cp.all(qml == qtrue, axis=1)))),
                     "detector_ml_agreement": float(cp.asnumpy(cp.mean(dml == 0))),
                     "mean_energy_gap": float(cp.asnumpy(cp.mean(gap))),
                     "max_energy_gap": float(cp.asnumpy(cp.max(gap))),
                     "ml_time_sec": ml_time, "detector_time_sec": detector_time})
        print(rows[-1], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    args_payload = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    args.output.with_suffix(".json").write_text(
        json.dumps({"args": args_payload, "rows": rows}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
