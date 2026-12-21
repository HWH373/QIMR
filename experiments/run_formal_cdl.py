"""Frozen-parameter CDL-A/D 32x32 confirmation on new independent channel banks.

Formal mode: 16 SNR conditions, 10,000 vectors each, five algorithms, five
2,000-vector batches. Each algorithm has an atomic completion record, so a
candidate interruption never causes an already completed baseline to be rerun.
The unchanged detector is called directly. No parameter selection occurs here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parent
PROTOCOL = 'cdl-formal-v1'
CHANNEL_SEED = 2026102901
DATA_SEED = 2026102902
DETECTOR_SEED = 2026102903
ALGORITHMS = ['baseline', 'long_trajectory', 'zf', 'lmmse', 'mmse_sic']
SNRS = {64: [20, 25, 30, 35], 256: [25, 30, 35, 40]}
BASE = dict(population_size=300, generations=500, n_iter=160,
            n_references=5, n_reproduction_parents=4, gamma=4., lr=.34,
            reference_strength=1., mutation_bits=[8, 4, 2], stage_ratio='C')
LONG = dict(BASE, generations=100, n_iter=800, lr=.08)
EXPLICIT_DEFAULTS = dict(beta1=.9, beta2=.999, eps=1e-8, init_scale=.05,
                         add_lqa_noise=False, use_lqa=True,
                         use_diversity=True, use_float64=False)
SOURCES = ['run_formal_cdl.py', 'algorithm_adaptive_mutation_v1.py',
           'benchmark_3gpp_v1.py', 'benchmark_classic_detectors_snr.py',
           'benchmark_mmse_sic_kbest_snr.py', 'channel3gpp_common.py',
           'H_Ising_ensemble_snr.py', 'generate_3gpp_channels.py']


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def atomic_npz(path, **arrays):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def write_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix(path.suffix + '.tmp')
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def conditions():
    # Highest SNR first, while keeping both complete original SNR grids.
    return [dict(case=case, Nt=32, Nr=32, M=M, snr_db=SNRS[M][-rank-1])
            for rank in range(4) for case in ['su_cdl_d', 'su_cdl_a']
            for M in [256, 64]]


def input_id(condition, start):
    return (f"{condition['case']}_32_{condition['M']}_snr"
            f"{condition['snr_db']:g}_start{start:05d}")


def cpu_energy(H, y, prediction, M):
    from H_Ising_ensemble_snr import spins_to_symbols
    x = np.stack([spins_to_symbols(q, H.shape[-1], M) for q in prediction])
    residual = y.astype(np.complex128) - np.einsum(
        'trn,tn->tr', H.astype(np.complex128), x)
    return np.sum(residual.real**2 + residual.imag**2, axis=1).astype(np.float64)


def metric_counts(prediction, truth, energy):
    errors = np.sum(prediction != truth, axis=1).astype(np.int64)
    return errors, dict(bit_errors=int(errors.sum()), total_bits=int(truth.size),
        vector_errors=int(np.count_nonzero(errors)), ber=float(errors.sum()/truth.size),
        ver=float(np.mean(errors > 0)), mean_energy=float(np.mean(energy)))


def frozen_configurations(path):
    selection = read_json(path)
    actual = {}
    for algorithm, field, expected in [('baseline', 'baseline', BASE),
                                       ('long_trajectory', 'selected_cdl_d', LONG)]:
        selected = selection.get(field)
        if selected is None:
            raise ValueError(f'Frozen selection lacks {field}')
        config = dict(selected['topology'], **selected['params'])
        if config != expected:
            raise ValueError(f'Frozen {algorithm} differs from the fixed confirmation configuration')
        actual[algorithm] = config
    return actual


def bank_metadata(path, smoke):
    with np.load(path, allow_pickle=False) as data:
        shape = data['H'].shape
        metadata = json.loads(str(data['metadata'].item()))
    settings = metadata['settings']
    expected_case = path.name.split('_32x32')[0]
    if shape[1:] != (32, 32) or shape[0] < (4 if smoke else 10000):
        raise ValueError(f'Incompatible bank shape: {path}, {shape}')
    required = dict(case=expected_case, Nt=32, Nr=32, sionna_version='2.1.0',
        carrier_hz=3.5e9, delay_spread_ns=100., subcarrier_spacing_hz=30000.,
        calibration_frames=1024, spec_version='19.2', pathloss=False, shadow_fading=False,
        array='horizontal ULA; half-wavelength; single V polarization; omni elements',
        normalization='one scalar estimated on independent calibration frames; no per-frame/per-column normalization')
    if not smoke:
        required.update(seed=CHANNEL_SEED, frames=10000)
    for key, value in required.items():
        if settings.get(key) != value:
            raise ValueError(f'Bank setting {key} differs: {path}: {settings.get(key)!r}')
    if not np.isfinite(metadata['normalization_scale']) or metadata['normalization_scale'] <= 0:
        raise ValueError(f'Invalid calibration scalar: {path}')
    return metadata


def prepare_input(out, banks, condition, start, n, manifest_sha):
    from benchmark_3gpp_v1 import build_observation
    from channel3gpp_common import stable_seed
    name = f"{condition['case']}_32x32.npz"
    H = banks[name]['H'][start:start+n]
    data_seed = stable_seed(DATA_SEED, condition['case'], 32, condition['M'], start)
    detector_seed = stable_seed(DETECTOR_SEED, condition['case'], 32, condition['M'], start)
    H, y, truth, noise = build_observation(H, condition['M'], condition['snr_db'], data_seed)
    if not np.isfinite(H).all() or not np.isfinite(y).all():
        raise ValueError('Non-finite observation')
    ident = input_id(condition, start)
    path = out/'inputs'/(ident+'.json')
    raw_path = path.with_suffix('.npz')
    indices = np.arange(start, start+n, dtype=np.int64)
    expected = dict(protocol=PROTOCOL, smoke=banks[name]['smoke'], condition=condition,
        batch_start=start, frames=n, data_seed=data_seed, detector_seed=detector_seed,
        bank_file=name, bank_sha256=banks[name]['sha256'], manifest_sha256=manifest_sha,
        input_hashes=dict(H=array_sha(H), y=array_sha(y), q_true=array_sha(truth)),
        noise_variance=noise)
    if path.exists():
        previous = read_json(path)
        if any(previous.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f'Existing input metadata differs: {path}')
        if not raw_path.is_file() or sha(raw_path) != previous['raw_npz_sha256']:
            raise RuntimeError(f'Existing input checksum differs: {raw_path}')
        with np.load(raw_path, allow_pickle=False) as raw:
            for key, array in [('y', y), ('q_true', truth), ('bank_indices', indices)]:
                if not np.array_equal(raw[key], array):
                    raise RuntimeError(f'Rebuilt input {key} differs: {raw_path}')
            if float(raw['noise_variance'].item()) != noise:
                raise RuntimeError(f'Input noise differs: {raw_path}')
    else:
        atomic_npz(raw_path, y=y, q_true=truth, bank_indices=indices,
                   noise_variance=np.array(noise, dtype=np.float64))
        atomic_json(path, dict(expected, raw_npz_sha256=sha(raw_path), created_at=now()))
    return H, y, truth, noise, path, sha(path), sha(raw_path), detector_seed


def verify_record(path, expected, H, y, truth):
    record = read_json(path)
    if any(record.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f'Existing algorithm record differs: {path}')
    raw_path = path.with_suffix('.npz')
    if not raw_path.is_file() or sha(raw_path) != record['raw_npz_sha256']:
        raise RuntimeError(f'Existing prediction checksum differs: {raw_path}')
    with np.load(raw_path, allow_pickle=False) as raw:
        prediction = raw['prediction']
        energy = raw['energy_per_vector']
        if prediction.shape != truth.shape or not np.isin(prediction, [-1, 1]).all():
            raise RuntimeError(f'Invalid saved prediction: {raw_path}')
        exact_energy = cpu_energy(H, y, prediction, expected['condition']['M'])
        if energy.shape != (len(truth),) or not np.isfinite(energy).all() or not np.allclose(
                energy, exact_energy, rtol=1e-10, atol=1e-10):
            raise RuntimeError(f'Saved objective energy differs: {raw_path}')
        errors, metrics = metric_counts(prediction, truth, energy)
        if not np.array_equal(errors, raw['errors_per_vector']):
            raise RuntimeError(f'Saved vector errors differ: {raw_path}')
        for key, value in metrics.items():
            if not np.isclose(record['metrics'][key], value, rtol=1e-10, atol=1e-12):
                raise RuntimeError(f'Saved metric {key} differs: {path}')
        if 'detector_energy' in raw and (raw['detector_energy'].shape != (len(truth),)
                or not np.isfinite(raw['detector_energy']).all()):
            raise RuntimeError(f'Invalid detector energy diagnostic: {raw_path}')
    elapsed = record['metrics']['elapsed_sec']
    if not np.isfinite(elapsed) or elapsed < 0 or not np.isclose(
            record['metrics']['ms_per_vector'], 1000*elapsed/len(truth)):
        raise RuntimeError(f'Saved timing differs: {path}')


def summarize(out, manifest, manifest_sha):
    groups, completed = {}, 0
    allowed_conditions = {json.dumps(c, sort_keys=True) for c in manifest['conditions']}
    for path in sorted((out/'records').glob('*.json')):
        r = read_json(path)
        if (r.get('manifest_sha256') != manifest_sha or r.get('algorithm') not in ALGORITHMS
                or json.dumps(r.get('condition'), sort_keys=True) not in allowed_conditions):
            raise RuntimeError(f'Foreign record in output: {path}')
        c, algorithm, m = r['condition'], r['algorithm'], r['metrics']
        key = (c['case'], c['M'], c['snr_db'], algorithm)
        g = groups.setdefault(key, dict(condition=c, algorithm=algorithm,
            frames=0, total_bits=0, bit_errors=0, vector_errors=0,
            elapsed_sec=0., energy_sum=0., batches=0))
        for field in ['total_bits', 'bit_errors', 'vector_errors', 'elapsed_sec']:
            g[field] += m[field]
        g['frames'] += r['frames']
        g['energy_sum'] += m['mean_energy']*r['frames']
        g['batches'] += 1
        completed += 1
    rows = []
    for key, g in sorted(groups.items()):
        rows.append(dict(**g['condition'], algorithm=g['algorithm'],
            frames=g['frames'], batches=g['batches'], total_bits=g['total_bits'],
            bit_errors=g['bit_errors'], vector_errors=g['vector_errors'],
            ber=g['bit_errors']/g['total_bits'], ver=g['vector_errors']/g['frames'],
            mean_energy=g['energy_sum']/g['frames'], elapsed_sec=g['elapsed_sec'],
            ms_per_vector=1000*g['elapsed_sec']/g['frames'],
            complete=g['frames'] == manifest['frames_per_condition']))
    write_csv(out/'summary.csv', rows)
    per_condition = {}
    for r in rows:
        key = (r['case'], r['M'], r['snr_db'])
        per_condition.setdefault(key, []).append(r)
    complete_conditions = sum(len(rs) == len(ALGORITHMS) and all(r['complete'] for r in rs)
                              for rs in per_condition.values())
    progress = dict(at=now(), smoke=manifest['smoke'],
        completed_algorithm_batches=completed,
        total_algorithm_batches=len(manifest['conditions'])*len(ALGORITHMS)*math.ceil(
            manifest['frames_per_condition']/manifest['batch_size']),
        completed_conditions=complete_conditions, total_conditions=len(manifest['conditions']),
        completed_input_batches=len(list((out/'inputs').glob('*.json'))))
    atomic_json(out/'progress.json', progress)
    return progress


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--selection-file', type=Path, default=ROOT/'frozen_selection.json')
    p.add_argument('--frames', type=int, default=10000)
    p.add_argument('--batch-size', type=int, default=2000)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if not a.smoke and (a.frames, a.batch_size) != (10000, 2000):
        p.error('Formal protocol requires --frames 10000 --batch-size 2000')
    frames, batch_size = (4, 4) if a.smoke else (a.frames, a.batch_size)
    banks_path, selection_path = a.bank_dir.resolve(), a.selection_file.resolve()
    out = (a.output_dir or ROOT/('smoke_results' if a.smoke else 'results')).resolve()
    (out/'inputs').mkdir(parents=True, exist_ok=True)
    (out/'records').mkdir(exist_ok=True)
    frozen = frozen_configurations(selection_path)
    configs = {key: dict(value, **EXPLICIT_DEFAULTS) for key, value in frozen.items()}
    if a.smoke:
        configs = {key: dict(value, generations=2, n_iter=4) for key, value in configs.items()}
    configs.update(zf=dict(implementation='zf_detect'),
        lmmse=dict(implementation='lmmse_detect', regularization='thermal_noise_variance / Es'),
        mmse_sic=dict(implementation='mmse_sic_detect', ordering='greedy post-MMSE',
                      regularization='thermal_noise_variance / Es'))
    banks = {}
    for case in ['su_cdl_a', 'su_cdl_d']:
        name = f'{case}_32x32.npz'
        path = banks_path/name
        metadata = bank_metadata(path, a.smoke)
        with np.load(path, allow_pickle=False) as raw:
            H = raw['H'].copy()
        if not np.isfinite(H).all():
            raise ValueError(f'Bank contains non-finite values: {path}')
        banks[name] = dict(H=H, sha256=sha(path), metadata=metadata, smoke=a.smoke)
    source_hashes = {name: sha(ROOT/name) for name in SOURCES}
    import cupy as cp
    from algorithm_adaptive_mutation_v1 import adaptive_mutation_detector
    from benchmark_classic_detectors_snr import zf_detect, lmmse_detect
    from benchmark_mmse_sic_kbest_snr import mmse_sic_detect
    gpu_name = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())['name']
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode()
    manifest = dict(protocol=PROTOCOL, smoke=a.smoke, frames_per_condition=frames,
        batch_size=batch_size, conditions=conditions(), algorithms=ALGORITHMS,
        configurations=configs, frozen_configurations=frozen,
        frozen_selection_file=str(selection_path), frozen_selection_sha256=sha(selection_path),
        bank_directory=str(banks_path), bank_hashes={k:v['sha256'] for k,v in banks.items()},
        banks={k:dict(sha256=v['sha256'], metadata=v['metadata']) for k,v in banks.items()},
        channel_seed=None if a.smoke else CHANNEL_SEED, calibration_frames=1024,
        data_seed_base=DATA_SEED, detector_seed_base=DETECTOR_SEED,
        seed_protocol='stable_seed(base, case, Nt, M, batch_start); SNR omitted for paired sweeps',
        source_hashes=source_hashes, python=sys.version, numpy=np.__version__, cupy=cp.__version__,
        gpu=str(gpu_name), statistical_unit='MIMO vector',
        timing='Synchronized original detector call only; input transfer and CPU metric calculation excluded',
        energy='Recomputed float64 Euclidean energy from saved prediction, immutable H bank and saved y',
        note='Frozen parameters; no selection based on formal results. Fresh channel banks in formal mode. '
             'All algorithms use identical H/y/q; baseline and long trajectory use the same detector seed.')
    manifest_path = out/'manifest.json'
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise RuntimeError('Manifest differs; choose a separate output directory')
    if not manifest_path.exists():
        atomic_json(manifest_path, manifest)
    manifest_sha = sha(manifest_path)
    progress = summarize(out, manifest, manifest_sha)
    state = dict(status='running', at=now(), pid=os.getpid(), smoke=a.smoke, **{
        k:v for k,v in progress.items() if k not in ['at', 'smoke']})
    atomic_json(out/'status.json', state)
    try:
        for condition in manifest['conditions']:
            for start in range(0, frames, batch_size):
                n = min(batch_size, frames-start)
                H, y, truth, noise, input_path, input_sha, input_raw_sha, detector_seed = prepare_input(
                    out, banks, condition, start, n, manifest_sha)
                hg, yg = cp.asarray(H), cp.asarray(y)
                for algorithm in ALGORITHMS:
                    config = configs[algorithm]
                    ident = input_id(condition, start)
                    path = out/'records'/(ident+'__'+algorithm+'.json')
                    updates = (config['generations']*config['n_references']*config['n_iter']
                               if algorithm in frozen else 0)
                    expected = dict(protocol=PROTOCOL, smoke=a.smoke, condition=condition,
                        algorithm=algorithm, batch_start=start, frames=n, configuration=config,
                        manifest_sha256=manifest_sha, input_file=input_path.relative_to(out).as_posix(),
                        input_sha256=input_sha, input_raw_sha256=input_raw_sha,
                        data_seed=read_json(input_path)['data_seed'], detector_seed=detector_seed,
                        lqa_path_updates_per_vector=updates)
                    if path.exists():
                        verify_record(path, expected, H, y, truth)
                        print('SKIP_VERIFIED', path.stem, flush=True)
                        continue
                    atomic_json(out/'current.json', dict(condition=condition, algorithm=algorithm,
                        batch_start=start, frames=n, started_at=now(), smoke=a.smoke))
                    cp.cuda.Stream.null.synchronize()
                    begin = time.perf_counter()
                    diagnostic = None
                    if algorithm in frozen:
                        prediction, diagnostic = adaptive_mutation_detector(hg, yg, condition['M'],
                            **config, seed=detector_seed, return_diagnostics=True)
                    elif algorithm == 'zf':
                        prediction = zf_detect(hg, yg, condition['M'])
                    elif algorithm == 'lmmse':
                        prediction = lmmse_detect(hg, yg, condition['M'], noise)
                    else:
                        prediction = mmse_sic_detect(hg, yg, condition['M'], noise)
                    cp.cuda.Stream.null.synchronize()
                    elapsed = time.perf_counter()-begin
                    pred = cp.asnumpy(prediction)
                    if pred.shape != truth.shape or not np.isin(pred, [-1, 1]).all():
                        raise RuntimeError(f'Invalid detector prediction: {algorithm}')
                    energy = cpu_energy(H, y, pred, condition['M'])
                    if not np.isfinite(energy).all():
                        raise RuntimeError('Non-finite reconstructed energy')
                    errors, metrics = metric_counts(pred, truth, energy)
                    metrics.update(elapsed_sec=elapsed, ms_per_vector=1000*elapsed/n)
                    arrays = dict(prediction=pred.astype(np.int8), errors_per_vector=errors,
                                  energy_per_vector=energy)
                    if diagnostic is not None:
                        de = cp.asnumpy(diagnostic['best_energy'])
                        if de.shape != (n,) or not np.isfinite(de).all():
                            raise RuntimeError('Invalid detector energy diagnostic')
                        arrays['detector_energy'] = de
                    raw_path = path.with_suffix('.npz')
                    atomic_npz(raw_path, **arrays)
                    atomic_json(path, dict(expected, raw_npz_sha256=sha(raw_path), metrics=metrics,
                                           finished_at=now()))
                    verify_record(path, expected, H, y, truth)
                    progress = summarize(out, manifest, manifest_sha)
                    atomic_json(out/'status.json', dict(state, **progress, status='running',
                        current_record=path.name))
                    print('DONE', path.stem, f"BER={metrics['ber']:.8g}",
                          f"VER={metrics['ver']:.8g}", f'{elapsed:.2f}s', flush=True)
                    del prediction, diagnostic
                del hg, yg
                cp.get_default_memory_pool().free_all_blocks()
        progress = summarize(out, manifest, manifest_sha)
        if (progress['completed_algorithm_batches'] != progress['total_algorithm_batches']
                or progress['completed_conditions'] != len(manifest['conditions'])):
            raise RuntimeError('Completion counts differ from the protocol')
        atomic_json(out/'status.json', dict(state, **progress, status='complete', finished_at=now()))
        print('FORMAL_CDL_COMPLETE' if not a.smoke else 'SMOKE_CDL_COMPLETE', flush=True)
    except Exception as exc:
        atomic_json(out/'status.json', dict(state, status='failed', at=now(), error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
