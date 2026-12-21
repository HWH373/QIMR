"""Paired iid/Kronecker fading and additive imperfect-CSI experiments."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import cupy as cp
import numpy as np
from benchmark_ablation_v1 import ABLATION_CONFIGS, _build_batch, _problem_seed, _detector_seed
from benchmark_classic_detectors_snr import zf_detect, lmmse_detect
from benchmark_mmse_sic_kbest_snr import mmse_sic_detect
from H_Ising_ensemble_snr import spins_to_symbols
from algorithm_adaptive_mutation_v1 import adaptive_mutation_detector

ALGORITHMS = ('proposed', 'zf', 'lmmse', 'mmse_sic')


def correlation_root(n, rho):
    r = rho ** np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    vals, vecs = np.linalg.eigh(r)
    return (vecs * np.sqrt(np.maximum(vals, 0))) @ vecs.T


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--configs', nargs='+', choices=list(ABLATION_CONFIGS),
                   default=['64qam_16x16_25dB', '64qam_32x32_30dB',
                            '256qam_16x16_35dB', '256qam_32x32_35dB'])
    p.add_argument('--rhos', nargs='+', type=float, default=[0, .3, .7])
    p.add_argument('--nmse-db', nargs='+', default=['perfect', '-30', '-20', '-10'])
    p.add_argument('--batch-size', type=int, default=2000)
    p.add_argument('--batches', type=int, default=5)
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--detector-seed', type=int, default=54321)
    p.add_argument('--output-dir', type=Path, default=Path('results/robustness'))
    p.add_argument('--quick', action='store_true')
    a = p.parse_args()
    if any(not 0 <= v < 1 for v in a.rhos): p.error('rho must be in [0,1)')
    if a.batch_size < 1 or a.batches < 1: p.error('batch size/batches must be positive')
    # Check all levels before starting a long run.
    levels = [(s, 0. if s == 'perfect' else 10. ** (float(s) / 10)) for s in a.nmse_db]
    if any(not np.isfinite(v) for _, v in levels): p.error('NMSE must be finite')
    if a.quick: a.batch_size, a.batches = 4, 1
    a.output_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}
    config.update(algorithms=list(ALGORITHMS),
                  csi_model='Hhat=H+sqrt(10**(NMSE_dB/10))*E; E independent CN(0,1)',
                  channel_model='H=Rr**0.5 W Rt**0.5; R_ij=rho**abs(i-j)',
                  mutation_bits=[8,4,2], stage_ratio='C', K=5, R=4, P=300,
                  n_iter=5 if a.quick else 160, generations=20 if a.quick else 500,
                  gamma=4., lr=.34)
    manifest = a.output_dir/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        p.error('Output directory has another configuration; choose a new directory')
    manifest.write_text(json.dumps(config, indent=2), encoding='utf-8')
    for name in a.configs:
        cfg = ABLATION_CONFIGS[name]
        for rho in a.rhos:
            lr, lt = correlation_root(cfg.Nr, rho), correlation_root(cfg.Nt, rho)
            for label, variance in levels:
                for b in range(a.batches):
                    key = f'{name}|{rho}|{label}|{b}'
                    path = a.output_dir/(hashlib.sha256(key.encode()).hexdigest()[:20]+'.json')
                    if path.exists(): print('[skip]', key, flush=True); continue
                    seed = _problem_seed(a.seed, cfg, b)
                    h, y, q = _build_batch(cfg, seed, a.batch_size)
                    x = np.stack([spins_to_symbols(qi, cfg.Nt, cfg.M) for qi in q])
                    # Reuse exactly the same thermal noise across rho/NMSE.
                    noise = y.astype(np.complex128) - np.einsum('trn,tn->tr', h, x)
                    hc = np.einsum('rs,tsn,nm->trm', lr, h, lt)
                    yc = np.einsum('trn,tn->tr', hc, x) + noise
                    erng = np.random.default_rng(seed + 431)
                    e0 = (erng.normal(size=h.shape)+1j*erng.normal(size=h.shape))/np.sqrt(2)
                    he = hc + np.sqrt(variance)*e0
                    hg, yg = cp.asarray(he, dtype=cp.complex64), cp.asarray(yc, dtype=cp.complex64)
                    nv = cfg.Nt * (2*(cfg.M-1)/3) / 10**(cfg.snr_db/10)
                    results = []
                    for alg in ALGORITHMS:
                        cp.cuda.Stream.null.synchronize(); start = time.perf_counter()
                        if alg == 'proposed':
                            pred = adaptive_mutation_detector(hg, yg, cfg.M, population_size=300,
                                generations=config['generations'], n_iter=config['n_iter'],
                                n_references=5, n_reproduction_parents=4, gamma=4, lr=.34,
                                mutation_bits=(8,4,2), stage_ratio='C',
                                seed=_detector_seed(a.detector_seed,cfg,b))
                        elif alg == 'zf': pred = zf_detect(hg,yg,cfg.M)
                        elif alg == 'lmmse': pred = lmmse_detect(hg,yg,cfg.M,nv)
                        else: pred = mmse_sic_detect(hg,yg,cfg.M,nv)
                        cp.cuda.Stream.null.synchronize(); elapsed = time.perf_counter()-start
                        errors = np.sum(cp.asnumpy(pred)!=q,axis=1)
                        results.append(dict(algorithm=alg, bit_errors=int(errors.sum()),
                            total_bits=int(q.size), frames=len(q), exact_frames=int(np.sum(errors==0)),
                            ber=float(errors.sum()/q.size), elapsed_sec=elapsed,
                            errors_per_frame=errors.tolist()))
                    payload = dict(config=name,rho=rho,nmse_db=label,batch=b,seed=seed,
                        realized_nmse=float(np.sum(abs(he-hc)**2)/np.sum(abs(hc)**2)),results=results)
                    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(payload),encoding='utf-8'); tmp.replace(path)
                    print('[done]',key,[(r['algorithm'],r['ber']) for r in results],flush=True)
                    del hg, yg, pred
                    cp.get_default_memory_pool().free_all_blocks()
    # Rebuild summary from completed atomic batch records.
    import csv
    groups = {}
    for path in a.output_dir.glob('*.json'):
        if path.name=='manifest.json': continue
        rec=json.loads(path.read_text())
        for r in rec['results']:
            k=(rec['config'],rec['rho'],rec['nmse_db'],r['algorithm'])
            s=groups.setdefault(k,dict(frames=0,total_bits=0,bit_errors=0,exact_frames=0,elapsed_sec=0.))
            for field in s: s[field]+=r[field]
    rows=[dict(config=k[0],rho=k[1],nmse_db=k[2],algorithm=k[3],**v,
               ber=v['bit_errors']/v['total_bits'],exact_rate=v['exact_frames']/v['frames']) for k,v in groups.items()]
    if rows:
        with (a.output_dir/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__=='__main__': main()
