"""Evaluate paired 3GPP UMi channel banks with QIMR and linear/SIC baselines.

Defaults: perfect CSI, paired SNR sweep, unchanged K=5/R=4/(8,4,2)/C baseline.
No Sionna/Torch dependency is imported in this process.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from channel3gpp_common import stable_seed,atomic_json
from H_Ising_ensemble_snr import spins_to_symbols,check_square_mqam

UMI_CASES = ('mu_umi_nlos', 'mu_umi_mixed')
ALGORITHMS = ('proposed', 'zf', 'lmmse', 'mmse_sic')


def hash_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def build_observation(h,M,snr,seed,csi_variance=0.):
    """Noise uses ensemble-unit channel gain; never realized ||Hx|| power."""
    rng=np.random.default_rng(seed)
    b,nr,nt=h.shape;m,_=check_square_mqam(M)
    q=rng.choice(np.array([-1,1],np.int8),size=(b,nt*m))
    x=np.stack([spins_to_symbols(qi,nt,M) for qi in q])
    unit=(rng.standard_normal((b,nr))+1j*rng.standard_normal((b,nr)))/np.sqrt(2)
    nv=nt*2*(M-1)/3/10**(snr/10)
    y=np.einsum('trn,tn->tr',h.astype(np.complex128),x)+np.sqrt(nv)*unit
    # Always consume CSI-error draws for common-random-number pairing.
    e=(rng.standard_normal(h.shape)+1j*rng.standard_normal(h.shape))/np.sqrt(2)
    he=h+np.sqrt(csi_variance)*e
    return he.astype(np.complex64),y.astype(np.complex64),q,float(nv)


def summary(output):
    groups={}
    for path in (output/'batches').glob('*.json'):
        obj=json.loads(path.read_text(encoding='utf-8'))
        for r in obj['results']:
            key=(obj['case'],obj['Nt'],obj['M'],obj['snr_db'],obj['csi_nmse_db'],r['algorithm'])
            accum=groups.setdefault(key,dict(frames=0,total_bits=0,bit_errors=0,exact_frames=0,elapsed_sec=0.,batches=0))
            for field in ['frames','total_bits','bit_errors','exact_frames','elapsed_sec']:accum[field]+=r[field]
            accum['batches']+=1
    rows=[dict(case=k[0],Nt=k[1],Nr=k[1],M=k[2],snr_db=k[3],csi_nmse_db=k[4],algorithm=k[5],**v,
               ber=v['bit_errors']/v['total_bits'],fer=1-v['exact_frames']/v['frames']) for k,v in sorted(groups.items())]
    if rows:
        path=output/'summary.csv';tmp=path.with_suffix('.tmp')
        with tmp.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank-dir',type=Path,default=Path('channel_banks/3gpp'))
    p.add_argument('--cases',nargs='+',choices=UMI_CASES,default=list(UMI_CASES))
    p.add_argument('--sizes',type=int,nargs='+',default=[16,32])
    p.add_argument('--orders',type=int,nargs='+',default=[64,256])
    p.add_argument('--snrs',type=float,nargs='+',default=None,help='Override default 64-QAM:20/25/30/35, 256-QAM:25/30/35/40')
    p.add_argument('--nmse-db',nargs='+',default=['perfect'])
    p.add_argument('--frames',type=int,default=10000)
    p.add_argument('--batch-size',type=int,default=2000)
    p.add_argument('--seed',type=int,default=12345)
    p.add_argument('--detector-seed',type=int,default=54321)
    p.add_argument('--output-dir',type=Path,default=Path('results/3gpp'))
    p.add_argument('--quick',action='store_true')
    a=p.parse_args()
    if min(a.sizes+[a.frames,a.batch_size])<=0:p.error('sizes and counts must be positive')
    for M in a.orders:
        check_square_mqam(M)
        if M not in [64,256] and a.snrs is None:p.error('Specify --snrs for orders other than 64/256')
    levels=[(s,0. if s=='perfect' else 10**(float(s)/10)) for s in a.nmse_db]
    if any(not np.isfinite(v) for _,v in levels):p.error('CSI NMSE must be finite')
    if a.snrs is not None and any(not np.isfinite(v) for v in a.snrs):p.error('SNR must be finite')
    if a.quick:a.frames,a.batch_size=4,4
    # Validate all files/metadata before starting a long GPU run.
    banks={}
    for case in a.cases:
        for size in a.sizes:
            path=a.bank_dir/f'{case}_{size}x{size}.npz'
            if not path.exists():p.error(f'Missing channel bank: {path}')
            with np.load(path,allow_pickle=False) as data:
                h=data['H'];meta=json.loads(str(data['metadata'].item()))
                if h.shape[0]<a.frames or h.shape[1:]!=(size,size):p.error(f'Invalid bank shape {h.shape}: {path}')
                if meta['settings']['case']!=case or meta['settings']['Nt']!=size:p.error(f'Incompatible bank metadata: {path}')
            banks[f'{case}_{size}']=dict(path=str(path.resolve()),sha256=hash_file(path),metadata=meta)
    a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/'batches').mkdir(exist_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(banks=banks,protocol='3gpp-bank-v1',algorithms=list(ALGORITHMS),P=300,K=5,R=4,
                  gamma=4.,lr=.34,mutation_bits=[8,4,2],stage_ratio='C',
                  generations=20 if a.quick else 500,n_iter=5 if a.quick else 160,
                  default_snrs={'64':[20,25,30,35],'256':[25,30,35,40]},
                  SNR='Nt*2*(M-1)/3 divided by thermal complex noise variance; independent calibration scalar')
    root=Path(__file__).resolve().parent
    config['source_hashes']={name:hash_file(root/name) for name in [
        'benchmark_3gpp_v1.py','channel3gpp_common.py','algorithm_adaptive_mutation_v1.py',
        'H_Ising_ensemble_snr.py','benchmark_classic_detectors_snr.py',
        'benchmark_mmse_sic_kbest_snr.py']}
    manifest=a.output_dir/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8'))!=config:
        p.error('Output directory configuration differs; choose a new directory')
    atomic_json(manifest,config)
    import cupy as cp
    from algorithm_adaptive_mutation_v1 import adaptive_mutation_detector
    from benchmark_classic_detectors_snr import zf_detect,lmmse_detect
    from benchmark_mmse_sic_kbest_snr import mmse_sic_detect
    for case in a.cases:
        for size in a.sizes:
            with np.load(banks[f'{case}_{size}']['path'],allow_pickle=False) as data:h=data['H'][:a.frames]
            for M in a.orders:
                snrs=a.snrs if a.snrs is not None else config['default_snrs'][str(M)]
                for snr in snrs:
                    for label,variance in levels:
                        for start in range(0,a.frames,a.batch_size):
                            n=min(a.batch_size,a.frames-start)
                            key=f'{case}|{size}|{M}|{snr:g}|{label}|{start}'
                            path=a.output_dir/'batches'/f'{hashlib.sha256(key.encode()).hexdigest()[:24]}.json'
                            if path.exists():print('[skip]',key,flush=True);continue
                            seed=stable_seed(a.seed,case,size,M,start)
                            he,y,q,nv=build_observation(h[start:start+n],M,snr,seed,variance)
                            hg,yg=cp.asarray(he),cp.asarray(y)
                            results=[]
                            for alg in ALGORITHMS:
                                cp.cuda.Stream.null.synchronize();t0=time.perf_counter()
                                if alg=='proposed':
                                    pred=adaptive_mutation_detector(hg,yg,M,population_size=300,
                                        n_iter=config['n_iter'],generations=config['generations'],
                                        n_references=5,n_reproduction_parents=4,gamma=4.,lr=.34,
                                        mutation_bits=(8,4,2),stage_ratio='C',
                                        seed=stable_seed(a.detector_seed,case,size,M,start))
                                elif alg=='zf':pred=zf_detect(hg,yg,M)
                                elif alg=='lmmse':pred=lmmse_detect(hg,yg,M,nv)
                                else:pred=mmse_sic_detect(hg,yg,M,nv)
                                cp.cuda.Stream.null.synchronize();elapsed=time.perf_counter()-t0
                                errors=np.sum(cp.asnumpy(pred)!=q,axis=1)
                                results.append(dict(algorithm=alg,frames=n,total_bits=q.size,
                                    bit_errors=int(errors.sum()),exact_frames=int(np.sum(errors==0)),
                                    elapsed_sec=elapsed,errors_per_frame=errors.tolist()))
                            atomic_json(path,dict(case=case,Nt=size,M=M,snr_db=snr,csi_nmse_db=label,
                                start=start,seed=seed,noise_variance=nv,results=results))
                            summary(a.output_dir)
                            print('[done]',key,[(r['algorithm'],r['bit_errors']/r['total_bits']) for r in results],flush=True)
                            del hg,yg,pred;cp.get_default_memory_pool().free_all_blocks()
    summary(a.output_dir)
    print('3GPP detection completed',flush=True)

if __name__=='__main__':main()
