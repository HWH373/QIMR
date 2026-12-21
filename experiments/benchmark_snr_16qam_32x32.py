"""Paired 16-QAM 32x32 supplement using unchanged manuscript detectors."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cupy as cp
import numpy as np

import benchmark_snr_v1 as proposed
import benchmark_pure_lqa_snr_budgetmatched_v2 as pure
import benchmark_classic_detectors_snr as classic
from benchmark_mmse_sic_kbest_snr import mmse_sic_detect


ROOT = Path(__file__).resolve().parent
CONFIG = pure.ExperimentConfig('16qam_32x32', 32, 32, 16, (10, 15, 20, 25, 30))
ALGORITHMS = ('zf', 'lmmse', 'amp', 'mmse_sic',
              'proposed_expected_flips_8_4_2', 'pure_lqa_budgetmatched')
PROBLEM_SEED = 12345
DETECTOR_SEED = 54321
SOURCE_NAMES = (
    'H_Ising_ensemble_snr.py', 'algorithm_adaptive_mutation_v1.py',
    'algorithm_pure_lqa_budgetmatched_v2.py', 'benchmark_snr_v1.py',
    'benchmark_pure_lqa_snr_budgetmatched_v2.py',
    'benchmark_classic_detectors_snr.py', 'benchmark_mmse_sic_kbest_snr.py',
    'sweep_results.py', Path(__file__).name,
)
COMMON_LQA = dict(gamma=proposed.GAMMA, lr=proposed.LR,
                  reference_strength=proposed.REFERENCE_STRENGTH,
                  beta1=proposed.BETA1, beta2=proposed.BETA2,
                  eps=proposed.EPS, init_scale=proposed.INIT_SCALE,
                  add_lqa_noise=proposed.ADD_LQA_NOISE)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def require(ok, message):
    """Batch validation must also run under python -O."""
    if not ok:
        raise ValueError(message)


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def call_detector(algorithm, H, y, noise_variance, seed, smoke):
    if algorithm == 'zf':
        return classic.zf_detect(H, y, CONFIG.M)
    if algorithm == 'lmmse':
        return classic.lmmse_detect(H, y, CONFIG.M, noise_variance)
    if algorithm == 'amp':
        return classic.amp_detect(H, y, CONFIG.M, noise_variance,
                                  n_iter=classic.AMP_ITERS,
                                  damping=classic.AMP_DAMPING)
    if algorithm == 'mmse_sic':
        return mmse_sic_detect(H, y, CONFIG.M, noise_variance)
    if algorithm == 'proposed_expected_flips_8_4_2':
        return proposed.adaptive_mutation_detector(
            H, y, CONFIG.M, population_size=proposed.POPULATION_SIZE,
            generations=3 if smoke else proposed.GENERATIONS,
            n_iter=4 if smoke else proposed.N_ITER,
            n_references=proposed.N_REFERENCES,
            n_reproduction_parents=proposed.N_REPRODUCTION_PARENTS,
            mutation_bits=proposed.MUTATION_BITS,
            stage_ratio=proposed.STAGE_RATIO, seed=seed, **COMMON_LQA)
    if algorithm == 'pure_lqa_budgetmatched':
        return pure.pure_lqa_budgetmatched_detector(
            H, y, CONFIG.M, n_starts=pure.N_STARTS,
            n_iter_total=12 if smoke else pure.N_ITER_PER_START,
            seed=seed, **COMMON_LQA)
    raise ValueError(algorithm)


def summarize(out, smoke):
    records = []
    for path in sorted((out / 'batches').glob('*.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        require(record['smoke'] == smoke, 'Mixed smoke and formal batches.')
        expected_size = 8 if smoke else 2000
        require(record['n_vectors'] == expected_size and record['total_bits'] == 128 * expected_size,
                'Unexpected batch size or bit count.')
        require(record['problem_seed'] == pure.problem_seed(PROBLEM_SEED, CONFIG, record['batch'] - 1)
                and record['detector_seed'] == pure.detector_seed(DETECTOR_SEED, CONFIG, record['batch'] - 1),
                'Stored batch seeds differ from the run settings.')
        raw = path.with_suffix('.npz')
        require(sha(raw) == record['raw_sha256'], 'Raw batch checksum mismatch.')
        records.append(record)
    columns = ['algorithm', 'config', 'Nt', 'Nr', 'M', 'snr_db', 'batch',
               'n_vectors', 'bits_per_vector', 'total_bits', 'bit_errors',
               'vector_errors', 'ber', 'ver', 'detector_elapsed_sec',
               'problem_seed', 'detector_seed', 'H_sha256', 'y_sha256',
               'q_true_sha256', 'raw_file', 'raw_sha256']
    write_csv(out / 'batch_details.csv', [{k: r[k] for k in columns} for r in records])
    summary = []
    target_batches = 1 if smoke else 5
    for snr in ((20,) if smoke else CONFIG.default_snrs):
        for algorithm in ALGORITHMS:
            group = [r for r in records if r['snr_db'] == snr and r['algorithm'] == algorithm]
            if len(group) != target_batches:
                continue
            require(sorted(r['batch'] for r in group) == list(range(1, target_batches + 1)), 'Duplicate or missing batch index.')
            n = sum(r['n_vectors'] for r in group)
            bits = sum(r['total_bits'] for r in group)
            bit_errors = sum(r['bit_errors'] for r in group)
            vector_errors = sum(r['vector_errors'] for r in group)
            elapsed = sum(r['detector_elapsed_sec'] for r in group)
            summary.append(dict(algorithm=algorithm, config=CONFIG.name,
                Nt=CONFIG.Nt, Nr=CONFIG.Nr, M=CONFIG.M, snr_db=snr,
                n_vectors=n, bits_per_vector=128, total_bits=bits,
                bit_errors=bit_errors, ber=bit_errors / bits,
                vector_errors=vector_errors, ver=vector_errors / n,
                exact_vectors=n - vector_errors,
                detector_elapsed_sec=elapsed, detector_ms_per_vector=1000 * elapsed / n,
                batches=len(group), smoke=smoke))
    write_csv(out / 'summary.csv', summary)
    return records, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    (out / 'batches').mkdir(parents=True, exist_ok=True)
    settings = dict(config=CONFIG.name, Nt=32, Nr=32, M=16,
        snrs=[20] if args.smoke else list(CONFIG.default_snrs),
        n_vectors_per_snr=8 if args.smoke else 10000,
        batch_size=8 if args.smoke else 2000, batches=1 if args.smoke else 5,
        algorithms=list(ALGORITHMS), common_lqa=COMMON_LQA,
        proposed=dict(population_size=300, generations=3 if args.smoke else 500,
            n_iter=4 if args.smoke else 160, n_references=5,
            n_reproduction_parents=4, mutation_bits=[8, 4, 2], stage_ratio='C'),
        pure_lqa=dict(n_starts=5, n_iter_per_start=12 if args.smoke else 80000),
        amp=dict(n_iter=30, damping=0.5), mmse_sic_ordering='greedy-post-MMSE',
        base_problem_seed=PROBLEM_SEED, base_detector_seed=DETECTOR_SEED,
        smoke=args.smoke, channel='iid complex Rayleigh CN(0,1), perfect CSI',
        raw_qam_average_symbol_energy=10,
        noise_variance='Nt * (2*(M-1)/3) / 10**(snr_db/10)',
        metric_definition=dict(ber='bit_errors / total_bits',
            ver='number of incorrect detected symbol vectors / n_vectors'),
        timing_scope='synchronized detector call, excludes generation, transfer and metrics',
        paired_across_algorithms=True, problem_seeds_independent_of_snr=True,
        source_sha256={name: sha(ROOT / name) for name in SOURCE_NAMES})
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        require(old['settings'] == settings, 'Settings or sources changed. Use a fresh output directory.')
    else:
        if any((out / 'batches').glob('*.json')) or (out / 'summary.csv').exists():
            raise ValueError('Existing results without manifest. Use a fresh output directory.')
        gpu = cp.cuda.runtime.getDeviceProperties(0)['name']
        if isinstance(gpu, bytes):
            gpu = gpu.decode()
        atomic_json(manifest_path, dict(settings=settings,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            environment=dict(python=sys.version, executable=sys.executable,
                numpy=np.__version__, cupy=cp.__version__, gpu=gpu,
                platform=platform.platform())))
    require(proposed.GENERATIONS * proposed.N_REFERENCES * proposed.N_ITER == 400000, 'Incorrect QIMR budget.')
    require(pure.N_STARTS * pure.N_ITER_PER_START == 400000, 'Incorrect standalone LQA budget.')
    records, summary = summarize(out, args.smoke)
    print(json.dumps(dict(event='started', settings=settings, completed_batches=len(records))), flush=True)
    for snr in settings['snrs']:
        for batch in range(settings['batches']):
            paths = {a: out / 'batches' / f'{a}_snr{snr:g}_batch{batch+1}.json' for a in ALGORITHMS}
            if all(p.exists() for p in paths.values()):
                continue
            pseed = pure.problem_seed(PROBLEM_SEED, CONFIG, batch)
            dseed = pure.detector_seed(DETECTOR_SEED, CONFIG, batch)
            require(pseed == proposed.problem_seed(PROBLEM_SEED, CONFIG, batch), 'Problem seeds differ.')
            require(dseed == proposed.detector_seed(DETECTOR_SEED, CONFIG, batch), 'Detector seeds differ.')
            H_cpu, y_cpu, q_true = pure.build_batch(CONFIG, snr, pseed, settings['batch_size'])
            require(H_cpu.shape == (settings['batch_size'], 32, 32), 'Invalid channel shape.')
            require(q_true.shape == (settings['batch_size'], 128), 'Invalid truth shape.')
            hashes = dict(H_sha256=array_sha(H_cpu), y_sha256=array_sha(y_cpu),
                          q_true_sha256=array_sha(q_true))
            H = cp.asarray(H_cpu); y = cp.asarray(y_cpu)
            noise = classic.ensemble_noise_variance(32, 16, snr)
            for algorithm in ALGORITHMS:
                record_path = paths[algorithm]
                if record_path.exists():
                    old = json.loads(record_path.read_text(encoding='utf-8'))
                    require(all(old[k] == v for k, v in hashes.items()), 'Inputs differ from the stored batch.')
                    continue
                print(json.dumps(dict(event='batch_started', algorithm=algorithm,
                                      snr_db=snr, batch=batch+1)), flush=True)
                cp.cuda.Stream.null.synchronize()
                start = time.perf_counter()
                q_hat = call_detector(algorithm, H, y, noise, dseed, args.smoke)
                cp.cuda.Stream.null.synchronize()
                elapsed = time.perf_counter() - start
                predicted = cp.asnumpy(q_hat).astype(np.int8)
                require(predicted.shape == q_true.shape and np.isin(predicted, [-1, 1]).all(), 'Invalid detector output.')
                errors = np.count_nonzero(predicted != q_true, axis=1).astype(np.uint16)
                n = len(errors); bits = n * 128
                bit_errors = int(errors.sum()); vector_errors = int(np.count_nonzero(errors))
                raw_path = record_path.with_suffix('.npz')
                with raw_path.with_suffix('.npz.tmp').open('wb') as f:
                    np.savez_compressed(f, q_true=q_true, q_hat=predicted,
                        errors_per_vector=errors, problem_seed=np.int64(pseed),
                        detector_seed=np.int64(dseed), snr_db=np.float64(snr))
                os.replace(raw_path.with_suffix('.npz.tmp'), raw_path)
                record = dict(algorithm=algorithm, config=CONFIG.name, Nt=32, Nr=32, M=16,
                    snr_db=snr, batch=batch+1, n_vectors=n, bits_per_vector=128,
                    total_bits=bits, bit_errors=bit_errors, vector_errors=vector_errors,
                    ber=bit_errors/bits, ver=vector_errors/n, detector_elapsed_sec=elapsed,
                    problem_seed=pseed, detector_seed=dseed, smoke=args.smoke,
                    **hashes, raw_file=str(raw_path.relative_to(out)), raw_sha256=sha(raw_path))
                atomic_json(record_path, record)
                records, summary = summarize(out, args.smoke)
                atomic_json(out/'progress.json', dict(completed_batches=len(records),
                    expected_batches=len(ALGORITHMS)*len(settings['snrs'])*settings['batches'],
                    complete_conditions=len(summary), last_batch=record,
                    updated_at_utc=datetime.now(timezone.utc).isoformat()))
                print(json.dumps(dict(event='batch_done', **record)), flush=True)
                del q_hat
                cp.get_default_memory_pool().free_all_blocks()
            del H, y
            cp.get_default_memory_pool().free_all_blocks()
    records, summary = summarize(out, args.smoke)
    require(len(summary) == len(ALGORITHMS)*len(settings['snrs']), 'Missing conditions.')
    atomic_json(out/'completed.json', dict(conditions=len(summary), batches=len(records),
        completed_at_utc=datetime.now(timezone.utc).isoformat(), smoke=args.smoke,
        summary_sha256=sha(out/'summary.csv')))
    print(json.dumps(dict(event='completed', conditions=len(summary), batches=len(records))), flush=True)


if __name__ == '__main__':
    main()
