"""Paired 16-QAM 32x32 / 20 dB parameter and component supplement.

Original detector and sampling code are frozen byte-for-byte. Identical settings
shared by several studies are evaluated once and mapped to their study aliases.
"""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone
from zipfile import ZipFile, ZIP_DEFLATED
import argparse, csv, hashlib, json, os, platform, sys, time
import numpy as np
import cupy as cp
from benchmark_ablation_v1 import ExperimentConfig, _build_batch, _problem_seed, _detector_seed
from algorithm_adaptive_mutation_v1 import adaptive_mutation_detector

ROOT=Path(__file__).resolve().parent
CFG=ExperimentConfig('16qam_32x32_20dB',32,32,16,20.0)
SOURCES=['algorithm_adaptive_mutation_v1.py','H_Ising_ensemble_snr.py','benchmark_ablation_v1.py','sweep_results.py',Path(__file__).name]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
array_sha=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
now=lambda:datetime.now(timezone.utc).isoformat()

def require(ok, message):
    """Batch validation must also run under python -O."""
    if not ok:
        raise ValueError(message)


def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)

def write_csv(path,rows):
    if not rows:return
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,path)

def definitions():
    jobs={}
    def add(name,**kw):
        jobs[name]=dict(K=5,R=4,mutation_bits=[8,4,2],stage_ratio='C',use_lqa=True,use_diversity=True,**{})
        jobs[name].update(kw)
    add('full');add('single_reference',K=1);add('single_parent',R=1)
    add('fixed_6p2',mutation_bits=[6.2,6.2,6.2]);add('no_lqa',use_lqa=False);add('energy_only',use_diversity=False)
    for k in [2,3,8]:add(f'K{k}',K=k)
    for r in [2,8]:add(f'R{r}',R=r)
    for s in ['A','B']:add(f'schedule_{s}',stage_ratio=s)
    for name,bits in [('bits_2_1_0p5',[2,1,.5]),('bits_4_2_1',[4,2,1]),('bits_12_6_3',[12,6,3])]:add(name,mutation_bits=bits)
    add('reversed_budget_matched',mutation_bits=[2,4,8],stage_ratio=[1.,3.,6.])
    aliases={
        'ablation_results':dict(full='full',no_multi_reference='single_reference',no_multi_parent='single_parent',no_adaptive_mutation='fixed_6p2',no_lqa='no_lqa',no_diversity='energy_only'),
        'sensitivity_K':dict(K1='single_reference',K2='K2',K3='K3',K5='full',K8='K8'),
        'sensitivity_R':dict(R1='single_parent',R2='R2',R4='full',R8='R8'),
        'sensitivity_schedule':dict(schedule_A='schedule_A',schedule_B='schedule_B',schedule_C='full'),
        'sensitivity_mutation':dict(bits_2_1_0p5='bits_2_1_0p5',bits_4_2_1='bits_4_2_1',bits_8_4_2='full',bits_12_6_3='bits_12_6_3',fixed_6p2='fixed_6p2',reversed_budget_matched='reversed_budget_matched'),
    }
    require(len(jobs)==17 and sum(map(len,aliases.values()))==24, 'Unexpected study definitions.')
    return jobs,aliases

def summarize(out,settings):
    records=[json.loads(p.read_text()) for p in sorted((out/'batches').glob('*.json'))]
    rows=[]
    for job in settings['jobs']:
        group=[r for r in records if r['job']==job]
        if len(group)!=settings['batches']:continue
        require(sorted(r['batch'] for r in group)==list(range(settings['batches'])), 'Duplicate or missing batch index.')
        n=sum(r['n_vectors'] for r in group);bits=sum(r['total_bits'] for r in group)
        be=sum(r['bit_errors'] for r in group);ve=sum(r['vector_errors'] for r in group)
        elapsed=sum(r['detector_elapsed_sec'] for r in group)
        rows.append(dict(config=CFG.name,job=job,Nt=32,Nr=32,M=16,snr_db=20,
            n_frames=n,bits_per_frame=128,total_bits=bits,bit_errors=be,ber=be/bits,
            exact_frames=n-ve,vector_errors=ve,ver=ve/n,elapsed_sec=elapsed,
            mean_best_energy=sum(r['mean_best_energy']*r['n_vectors'] for r in group)/n if all(r['mean_best_energy'] is not None for r in group) else None,
            n_references=settings['jobs'][job]['K'],n_reproduction_parents=settings['jobs'][job]['R'],
            mutation_bits=json.dumps(settings['jobs'][job]['mutation_bits']),
            stage_ratio=json.dumps(settings['jobs'][job]['stage_ratio']),
            use_lqa=settings['jobs'][job]['use_lqa'],use_diversity=settings['jobs'][job]['use_diversity'],
            population_size=300,generations=settings['generations'],n_iter=settings['n_iter'],gamma=4.,lr=.34,
            reused_batches=sum(r['provenance']=='reused_verified_baseline' for r in group)))
    write_csv(out/'summary.csv',rows)
    for study,aliases in settings['aliases'].items():
        mapped=[]
        for variant,job in aliases.items():
            for r in rows:
                if r['job']==job:mapped.append(dict(variant=variant,**r))
        path=out/study;path.mkdir(exist_ok=True);write_csv(path/'summary.csv',mapped)
    return records,rows

def validate_records(out,settings,partial=False):
    records,rows=summarize(out,settings)
    pairs={}
    for r in records:
        require(r['smoke'] == settings['smoke'] and r['job'] in settings['jobs']
                and 0 <= r['batch'] < settings['batches'], 'Unexpected batch or mode.')
        require(r['n_vectors'] == settings['batch_size'] and r['total_bits'] == 128 * settings['batch_size'],
                'Unexpected batch size or bit count.')
        raw=out/r['raw_file']
        require(sha(raw)==r['raw_sha256'], 'Raw batch checksum mismatch.')
        with np.load(raw,allow_pickle=False) as z:
            q,p,e=z['q_true'],z['q_hat'],z['errors_per_vector']
            require(q.shape==p.shape==(settings['batch_size'],128), 'Unexpected batch shape.')
            require(np.isin(q,[-1,1]).all() and np.isin(p,[-1,1]).all(), 'Invalid spin values.')
            require(np.array_equal(e,np.count_nonzero(q!=p,axis=1)), 'Per-vector error counts differ.')
            require(int(e.sum())==r['bit_errors'] and int(np.count_nonzero(e))==r['vector_errors'], 'Batch error totals differ.')
            require(array_sha(q)==r['q_true_sha256'], 'Truth checksum mismatch.')
        require(r['problem_seed']==_problem_seed(12345,CFG,r['batch']), 'Problem seed mismatch.')
        require(r['detector_seed']==_detector_seed(54321,CFG,r['batch']), 'Detector seed mismatch.')
        hashes=tuple(r[k] for k in ['H_sha256','y_sha256','q_true_sha256'])
        require(r['batch'] not in pairs or pairs[r['batch']]==hashes, 'Unpaired batch inputs.')
        pairs[r['batch']]=hashes
    if not partial:
        require(len(records)==len(settings['jobs'])*settings['batches'] and len(rows)==len(settings['jobs']), 'Missing jobs or batches.')
    return dict(status='passed',partial=partial,smoke=settings['smoke'],conditions=len(rows),
                unique_conditions_expected=len(settings['jobs']),algorithm_batches=len(records),
                expected_batches=len(settings['jobs'])*settings['batches'],summary_sha256=sha(out/'summary.csv') if rows else None)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--baseline-root',type=Path)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args();out=args.output_dir.resolve();(out/'batches').mkdir(parents=True,exist_ok=True)
    jobs,aliases=definitions()
    settings=dict(config=asdict(CFG),jobs=jobs,aliases=aliases,batch_size=8 if args.smoke else 2000,
        batches=1 if args.smoke else 5,generations=3 if args.smoke else 500,n_iter=4 if args.smoke else 160,
        smoke=args.smoke,base_problem_seed=12345,base_detector_seed=54321,source_sha256={n:sha(ROOT/n) for n in SOURCES},
        baseline_root=str(args.baseline_root.resolve()) if args.baseline_root and not args.smoke else None,
        protocol='P=300,K=5,R=4,gamma=4,lr=.34,rho=1,beta1=.9,beta2=.999,eps=1e-8,init_scale=.05,no extra LQA noise; controlled variant switches',
        sampling='paired independent Rayleigh, raw Gray QAM, 20 dB, same seed mapping as existing experiments',
        reuse_policy='Identical detector settings shared across studies are not independent repeated samples')
    manifest=out/'manifest.json'
    if manifest.exists():
        require(json.loads(manifest.read_text())['settings']==settings, 'Settings or sources changed. Use a fresh output directory.')
    else:
        if any((out / 'batches').glob('*.json')) or (out / 'summary.csv').exists():
            raise ValueError('Existing results without manifest. Use a fresh output directory.')
        atomic_json(manifest,dict(settings=settings,created_at_utc=now(),environment=dict(python=sys.version,
            executable=sys.executable,numpy=np.__version__,cupy=cp.__version__,platform=platform.platform(),
            gpu=str(cp.cuda.runtime.getDeviceProperties(0)['name']))))
    baseline=None
    if settings['baseline_root']:
        baseline=Path(settings['baseline_root']);old=json.loads((baseline/'manifest.json').read_text())['settings']
        for name in SOURCES[:2]:
            require(old['source_sha256'][name]==settings['source_sha256'][name], 'Baseline source mismatch.')
        require(old['proposed']==dict(population_size=300,generations=500,n_iter=160,n_references=5,n_reproduction_parents=4,mutation_bits=[8,4,2],stage_ratio='C'), 'Unexpected baseline QIMR settings.')
        require(old['common_lqa']==dict(gamma=4.,lr=.34,reference_strength=1.,beta1=.9,beta2=.999,eps=1e-8,init_scale=.05,add_lqa_noise=False), 'Unexpected baseline LQA settings.')
    if any((out / 'batches').glob('*.json')):
        validate_records(out, settings, partial=True)
    start=time.monotonic()
    for job,variant in jobs.items():
        for batch in range(settings['batches']):
            path=out/'batches'/f'{job}_batch{batch}.json'
            if path.exists():continue
            atomic_json(out/'current.json',dict(status='running',job=job,batch=batch,started_at_utc=now()))
            pseed=_problem_seed(12345,CFG,batch);dseed=_detector_seed(54321,CFG,batch)
            h,y,q=_build_batch(CFG,pseed,settings['batch_size'])
            hashes=dict(H_sha256=array_sha(h),y_sha256=array_sha(y),q_true_sha256=array_sha(q))
            provenance='new_computation';extra={}
            if job=='full' and baseline is not None:
                oldpath=baseline/'batches'/f'proposed_expected_flips_8_4_2_snr20_batch{batch+1}.json'
                old=json.loads(oldpath.read_text())
                require(old['smoke'] is False and old['problem_seed']==pseed and old['detector_seed']==dseed, 'Wrong baseline seeds or mode.')
                require(old['n_vectors']==settings['batch_size'], 'Incorrect baseline batch size.')
                require(all(old[k]==v for k,v in hashes.items()), 'Baseline inputs do not match exactly.')
                raw=baseline/old['raw_file']
                require(sha(raw)==old['raw_sha256'], 'Baseline checksum mismatch.')
                with np.load(raw,allow_pickle=False) as z:
                    require(np.array_equal(z['q_true'],q), 'Baseline truth mismatch.')
                    pred=z['q_hat'].copy()
                elapsed=old['detector_elapsed_sec'];mean_energy=None
                provenance='reused_verified_baseline'
                extra=dict(source_record=str(oldpath),source_record_sha256=sha(oldpath),source_raw_sha256=old['raw_sha256'])
            else:
                hg,yg=cp.asarray(h),cp.asarray(y)
                cp.cuda.Stream.null.synchronize();t0=time.perf_counter()
                pred_gpu,diag=adaptive_mutation_detector(hg,yg,16,population_size=300,
                    generations=settings['generations'],n_iter=settings['n_iter'],
                    n_references=variant['K'],n_reproduction_parents=variant['R'],
                    mutation_bits=variant['mutation_bits'],stage_ratio=variant['stage_ratio'],
                    use_lqa=variant['use_lqa'],use_diversity=variant['use_diversity'],
                    gamma=4.,lr=.34,reference_strength=1.,beta1=.9,beta2=.999,eps=1e-8,
                    init_scale=.05,add_lqa_noise=False,seed=dseed,return_diagnostics=True)
                cp.cuda.Stream.null.synchronize();elapsed=time.perf_counter()-t0
                pred=cp.asnumpy(pred_gpu).astype(np.int8);mean_energy=float(cp.asnumpy(cp.mean(diag['best_energy'])))
                del hg,yg,pred_gpu,diag;cp.get_default_memory_pool().free_all_blocks()
            require(array_sha(h)==hashes['H_sha256'] and array_sha(y)==hashes['y_sha256'], 'Detector modified the observations.')
            errors=np.count_nonzero(pred!=q,axis=1).astype(np.uint16)
            raw=path.with_suffix('.npz');tmp=raw.with_suffix('.npz.tmp')
            with tmp.open('wb') as f:np.savez_compressed(f,q_true=q,q_hat=pred,errors_per_vector=errors)
            os.replace(tmp,raw)
            rec=dict(job=job,config=CFG.name,Nt=32,Nr=32,M=16,snr_db=20,batch=batch,
                n_vectors=len(q),total_bits=int(q.size),bits_per_vector=128,bit_errors=int(errors.sum()),
                vector_errors=int(np.count_nonzero(errors)),ber=float(errors.sum()/q.size),ver=float(np.count_nonzero(errors)/len(q)),
                detector_elapsed_sec=elapsed,mean_best_energy=mean_energy,problem_seed=pseed,detector_seed=dseed,
                raw_file=str(raw.relative_to(out)),raw_sha256=sha(raw),provenance=provenance,smoke=args.smoke,
                finished_at_utc=now(),**hashes,**extra)
            atomic_json(path,rec)
            records,summary=summarize(out,settings)
            atomic_json(out/'progress.json',dict(status='running',completed_batches=len(records),expected_batches=len(jobs)*settings['batches'],
                completed_conditions=len(summary),expected_conditions=len(jobs),latest=dict(job=job,batch=batch,ber=rec['ber'],ver=rec['ver'],elapsed_sec=elapsed,provenance=provenance),
                wall_sec=time.monotonic()-start,updated_at_utc=now()))
            print(json.dumps(dict(event='batch_complete',**rec)),flush=True)
    verification=validate_records(out,settings)
    atomic_json(out/'verification.json',verification)
    atomic_json(out/'completed.json',dict(verification,status='complete',finished_at_utc=now()))
    atomic_json(out/'current.json',dict(status='complete',finished_at_utc=now()))
    atomic_json(out/'progress.json',dict(status='complete',completed_batches=len(jobs)*settings['batches'],expected_batches=len(jobs)*settings['batches'],updated_at_utc=now()))
    bundle=out.with_name(out.name + '.zip')
    with ZipFile(bundle.with_suffix('.zip.tmp'),'w',compression=ZIP_DEFLATED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file():z.write(path,str(path.relative_to(out.parent)))
    os.replace(bundle.with_suffix('.zip.tmp'),bundle)
    print(json.dumps(dict(event='complete',bundle=str(bundle),sha256=sha(bundle))),flush=True)

if __name__=='__main__':main()
