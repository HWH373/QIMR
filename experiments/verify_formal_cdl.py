"""Independent CPU verification of formal paired CDL detector results.

No CuPy, Sionna or detector module is imported. Completed JSON files are the
atomic record markers; unfinished NPZ/temp files are never counted as results.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ALGORITHMS = ['baseline', 'long_trajectory', 'zf', 'lmmse', 'mmse_sic']
COMMON = dict(population_size=300, n_references=5, n_reproduction_parents=4,
              gamma=4., reference_strength=1., mutation_bits=[8,4,2], stage_ratio='C')
EXPECTED = {'baseline': dict(COMMON, generations=500, n_iter=160, lr=.34),
            'long_trajectory': dict(COMMON, generations=100, n_iter=800, lr=.08)}

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def stable_seed(seed,*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,(seed,)+parts)).encode()).digest()[:4],'little')

def write(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)

def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r));tmp=Path(str(path)+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)

def key(c):
    return (c['case'],int(c['Nt']),int(c['M']),float(c['snr_db']))

def condition_list():
    return [dict(case=c,Nt=32,Nr=32,M=m,snr_db=s) for c in ['su_cdl_a','su_cdl_d']
            for m,ss in [(64,[20,25,30,35]),(256,[25,30,35,40])] for s in ss]

def near(a,b):
    return bool(np.isclose(a,b,rtol=1e-10,atol=1e-11))

def energy(prediction,h,y,m):
    nt=h.shape[-1];bits=int(round(math.log2(m)));length=bits//2
    axes=prediction.astype(np.float64).reshape(len(prediction),nt,2,length)
    values=np.sum(np.cumprod(axes,axis=-1)*(2.**np.arange(length-1,-1,-1)),axis=-1)
    symbols=values[...,0]+1j*values[...,1]
    residual=y.astype(np.complex128)-np.einsum('brn,bn->br',h.astype(np.complex128),symbols)
    return np.sum(residual.real**2+residual.imag**2,axis=-1)

class Invalid(Exception):pass

class Audit:
    def __init__(self):self.checks=[]
    def check(self,name,passed,detail=None,required=False):
        x=dict(check=name,passed=bool(passed))
        if detail is not None:x['detail']=detail
        self.checks.append(x)
        if required and not passed:raise Invalid(name)
        return bool(passed)
    def require(self,name,passed,detail=None):return self.check(name,passed,detail,True)
    @property
    def passed(self):return all(x['passed'] for x in self.checks)

def resolve_file(value,root,fallback=None):
    if value is not None:
        p=Path(value)
        for x in [p,root/p,root/p.name]:
            if x.is_file():return x
    if fallback is not None and fallback.is_file():return fallback
    raise FileNotFoundError(str(value))

def verify(results,allow_partial=False,allow_smoke=False,bank_dir=None):
    out=Path(results).resolve();audit=Audit();groups={};inputs={};banks={}
    records_count=0;expected_records=400;complete=False;smoke=False;summary=[]
    if not (out/'manifest.json').is_file():
        result=dict(status='not_ready' if allow_partial else 'failed',complete=False,
                    checked_at=datetime.now(timezone.utc).isoformat(),checks_count=0,
                    failed_checks=[] if allow_partial else [dict(check='manifest_exists',passed=False)],
                    valid_records=0,expected_records=400,note='No completed manifest exists yet')
        out.mkdir(parents=True,exist_ok=True);write(out/'verification.json',result)
        return result,groups
    try:
        manifest=read(out/'manifest.json');manifest_sha=sha(out/'manifest.json')
        audit.require('protocol',manifest.get('protocol')=='cdl-formal-v1')
        smoke=bool(manifest.get('smoke'))
        audit.require('smoke_is_explicit_bool',type(manifest.get('smoke')) is bool)
        audit.require('formal_or_authorized_smoke',not smoke or allow_smoke)
        frames=int(manifest['frames_per_condition']);batch_size=int(manifest['batch_size'])
        audit.require('frame_protocol',(frames,batch_size)==((4,4) if smoke else (10000,2000)))
        audit.require('seed_protocol',manifest['data_seed_base']==2026102902 and manifest['detector_seed_base']==2026102903)
        audit.require('calibration_protocol',manifest['calibration_frames']==1024)
        if not smoke:audit.require('channel_seed_protocol',manifest['channel_seed']==2026102901)
        audit.require('algorithm_protocol',manifest['algorithms']==ALGORITHMS)
        conditions=manifest['conditions'];expected_cond={key(c):c for c in condition_list()}
        audit.require('all_16_conditions',len(conditions)==16 and {key(c) for c in conditions}==set(expected_cond))
        audit.require('square_full_load',all(c.get('Nt')==32 and c.get('Nr')==32 for c in conditions))
        expected_records=len(conditions)*len(ALGORITHMS)*math.ceil(frames/batch_size)
        starts=list(range(0,frames,batch_size))
        configs=manifest['configurations']
        for algorithm,wanted in EXPECTED.items():
            cfg=configs[algorithm]
            for field,value in wanted.items():
                actual=cfg.get(field)
                if smoke and field=='generations':value=2
                if smoke and field=='n_iter':value=4
                audit.require(f'config:{algorithm}:{field}',actual==value)
            for field,value in dict(beta1=.9,beta2=.999,eps=1e-8,init_scale=.05,
                                    add_lqa_noise=False,use_float64=False,use_lqa=True,use_diversity=True).items():
                audit.require(f'config:{algorithm}:{field}',cfg.get(field)==value)
        classic_configs=dict(zf=dict(implementation='zf_detect'),
            lmmse=dict(implementation='lmmse_detect',regularization='thermal_noise_variance / Es'),
            mmse_sic=dict(implementation='mmse_sic_detect',ordering='greedy post-MMSE',regularization='thermal_noise_variance / Es'))
        for algorithm,value in classic_configs.items():audit.require('config:'+algorithm,configs[algorithm]==value)
        source_root=Path(__file__).resolve().parent
        for name,expected_hash in manifest.get('source_hashes',{}).items():
            p=resolve_file(name,source_root)
            audit.require('source:'+name,sha(p)==expected_hash)
        selection=resolve_file(manifest.get('frozen_selection_file'),source_root,
                               source_root/'frozen_selection.json')
        audit.require('frozen_selection_hash',sha(selection)==manifest['frozen_selection_sha256'])
        frozen=read(selection)
        for algorithm,source_name in [('baseline','baseline'),('long_trajectory','selected_cdl_d')]:
            original=frozen[source_name]
            flattened=dict(original['topology'],**original['params'])
            for field,value in flattened.items():
                if smoke and field in ['generations','n_iter']:continue
                audit.require(f'frozen:{algorithm}:{field}',configs[algorithm].get(field)==value)
        bank_root=Path(bank_dir) if bank_dir else Path(manifest['bank_directory'])
        if not bank_root.is_dir():bank_root=source_root/'channel_banks'
        audit.require('bank_directory_exists',bank_root.is_dir(),str(bank_root))
        for name,digest in manifest['bank_hashes'].items():
            p=bank_root/Path(name).name
            audit.require('bank_hash:'+name,p.is_file() and sha(p)==digest)
            with np.load(p,allow_pickle=False) as raw:
                h=raw['H'];metadata=json.loads(str(raw['metadata'].item()))
                audit.require('bank_shape:'+name,h.ndim==3 and h.shape[1:]==(32,32) and len(h)>=frames)
                audit.require('bank_finite:'+name,np.isfinite(h).all())
                banks[p.name]=h.copy()
            settings=metadata['settings']
            audit.require('bank_case:'+name,settings['case']==name.split('_32x32')[0])
            audit.require('bank_manifest_metadata:'+name,manifest['banks'][name]['metadata']==metadata)
            audit.require('bank_scale:'+name,np.isfinite(metadata['normalization_scale']) and metadata['normalization_scale']>0)
            if not smoke:
                audit.require('bank_new_seed:'+name,settings['seed']==2026102901)
                audit.require('bank_calibration:'+name,settings['calibration_frames']==1024)
                audit.require('bank_10000:'+name,settings['frames']==10000)
            for field,wanted in dict(Nt=32,Nr=32,carrier_hz=3.5e9,delay_spread_ns=100.,
                                     subcarrier_spacing_hz=30000.,sionna_version='2.1.0',
                                     spec_version='19.2',pathloss=False,shadow_fading=False).items():
                audit.require(f'bank_settings:{name}:{field}',settings.get(field)==wanted)
            audit.require('bank_no_per_frame_scaling:'+name,
                          settings['normalization']=='one scalar estimated on independent calibration frames; no per-frame/per-column normalization')
            audit.require('bank_array:'+name,settings['array']=='horizontal ULA; half-wavelength; single V polarization; omni elements')
        input_paths=sorted((out/'inputs').glob('*.json'))
        for path in input_paths:
            tag='input:'+path.stem
            try:
                r=read(path);c=r['condition'];k=key(c);start=int(r['batch_start']);n=int(r['frames'])
                audit.require(tag+':condition',k in expected_cond and c==expected_cond[k])
                audit.require(tag+':batch',start in starts and n==min(batch_size,frames-start))
                audit.require(tag+':protocol',r.get('protocol')=='cdl-formal-v1' and r.get('smoke')==smoke)
                audit.require(tag+':manifest_hash',r['manifest_sha256']==manifest_sha)
                expected_noise=c['Nt']*2*(c['M']-1)/3/10**(c['snr_db']/10)
                audit.require(tag+':noise',near(r['noise_variance'],expected_noise))
                for field,base in [('data_seed',manifest['data_seed_base']),('detector_seed',manifest['detector_seed_base'])]:
                    audit.require(tag+':'+field,r[field]==stable_seed(base,c['case'],c['Nt'],c['M'],start))
                raw_path=path.with_suffix('.npz')
                audit.require(tag+':raw_hash',raw_path.is_file() and sha(raw_path)==r['raw_npz_sha256'])
                with np.load(raw_path,allow_pickle=False) as raw:
                    y,q,indices=raw['y'].copy(),raw['q_true'].copy(),raw['bank_indices'].copy()
                    audit.require(tag+':raw_noise',near(float(raw['noise_variance']),expected_noise))
                ns=c['Nt']*int(round(math.log2(c['M'])))
                audit.require(tag+':y_shape',y.shape==(n,32) and np.isfinite(y).all())
                audit.require(tag+':q_shape',q.shape==(n,ns) and np.isin(q,[-1,1]).all())
                audit.require(tag+':indices',np.array_equal(indices,np.arange(start,start+n)))
                bank_name=Path(r['bank_file']).name
                audit.require(tag+':bank_reference',bank_name in banks and r['bank_sha256']==manifest['bank_hashes'][bank_name])
                h=banks[bank_name][indices]
                for field,value in [('H',h),('y',y),('q_true',q)]:
                    audit.require(tag+':array_hash:'+field,array_sha(value)==r['input_hashes'][field])
                identifier=(k,start)
                audit.require(tag+':unique_batch',identifier not in inputs)
                inputs[identifier]=dict(record=r,path=path,y=y,q=q,indices=indices,bank_name=bank_name)
            except (OSError,ValueError,TypeError,KeyError,Invalid) as exc:
                if not isinstance(exc,Invalid):audit.check(tag+':read',False,repr(exc))
        for path in sorted((out/'records').glob('*.json')):
            tag='record:'+path.stem
            try:
                r=read(path);c=r['condition'];k=key(c);start=int(r['batch_start']);n=int(r['frames']);algorithm=r['algorithm']
                audit.require(tag+':condition_algorithm',k in expected_cond and c==expected_cond[k] and algorithm in ALGORITHMS)
                audit.require(tag+':input_exists',(k,start) in inputs)
                inp=inputs[(k,start)];ir=inp['record']
                audit.require(tag+':protocol',r.get('protocol')=='cdl-formal-v1' and r.get('smoke')==smoke)
                audit.require(tag+':manifest_hash',r['manifest_sha256']==manifest_sha)
                audit.require(tag+':frames',n==ir['frames'])
                referenced=(out/r['input_file']).resolve()
                audit.require(tag+':input_reference',referenced==inp['path'].resolve())
                audit.require(tag+':input_hash',r['input_sha256']==sha(inp['path']))
                audit.require(tag+':input_raw_hash',r['input_raw_sha256']==ir['raw_npz_sha256'])
                for field in ['data_seed','detector_seed']:
                    audit.require(tag+':paired_'+field,r[field]==ir[field])
                audit.require(tag+':configuration',r['configuration']==configs[algorithm])
                if algorithm in EXPECTED:
                    expected_updates=configs[algorithm]['generations']*configs[algorithm]['n_iter']*configs[algorithm]['n_references']
                else:expected_updates=0
                audit.require(tag+':path_updates',r['lqa_path_updates_per_vector']==expected_updates)
                raw_path=path.with_suffix('.npz')
                audit.require(tag+':raw_hash',raw_path.is_file() and sha(raw_path)==r['raw_npz_sha256'])
                with np.load(raw_path,allow_pickle=False) as raw:
                    pred=raw['prediction'];errors=raw['errors_per_vector'];energies=raw['energy_per_vector']
                    audit.require(tag+':prediction',pred.shape==inp['q'].shape and np.isin(pred,[-1,1]).all())
                    actual_errors=np.sum(pred!=inp['q'],axis=-1)
                    audit.require(tag+':errors',np.array_equal(errors,actual_errors))
                    audit.require(tag+':energy_shape',energies.shape==(n,) and np.isfinite(energies).all() and np.all(energies>=0))
                    h=banks[inp['bank_name']][inp['indices']]
                    actual_energy=energy(pred,h,inp['y'],c['M'])
                    audit.require(tag+':independent_energy',np.allclose(energies,actual_energy,rtol=1e-9,atol=1e-8))
                    if 'detector_energy' in raw:
                        audit.require(tag+':detector_energy_finite',raw['detector_energy'].shape==(n,) and np.isfinite(raw['detector_energy']).all())
                    errors=actual_errors.copy();energies=energies.copy()
                metrics=r['metrics'];bit_errors=int(errors.sum());vector_errors=int(np.count_nonzero(errors));bits=int(inp['q'].size)
                for field,wanted in dict(bit_errors=bit_errors,total_bits=bits,vector_errors=vector_errors).items():
                    audit.require(tag+':'+field,metrics[field]==wanted)
                for field,wanted in dict(ber=bit_errors/bits,ver=vector_errors/n,mean_energy=float(energies.mean())).items():
                    audit.require(tag+':'+field,near(metrics[field],wanted))
                audit.require(tag+':elapsed',np.isfinite(metrics['elapsed_sec']) and metrics['elapsed_sec']>=0)
                audit.require(tag+':timing_units',near(metrics['ms_per_vector'],metrics['elapsed_sec']*1000/n))
                group=groups.setdefault((k,algorithm),{})
                audit.require(tag+':unique_record',start not in group)
                group[start]=dict(record=r,errors=errors,energies=energies,indices=inp['indices'].copy())
                records_count+=1
            except (OSError,ValueError,TypeError,KeyError,Invalid) as exc:
                if not isinstance(exc,Invalid):audit.check(tag+':read',False,repr(exc))
        expected_inputs=len(conditions)*len(starts)
        complete=(len(inputs)==expected_inputs and records_count==expected_records
                  and all(set(groups.get((k,a),{}))==set(starts) for k in expected_cond for a in ALGORITHMS))
        if not allow_partial:audit.check('all_inputs_and_records_complete',complete,
                                         dict(inputs=len(inputs),expected_inputs=expected_inputs,records=records_count,expected_records=expected_records))
        for (k,algorithm),batches in sorted(groups.items()):
            rr=[batches[s]['record'] for s in sorted(batches)]
            n=sum(x['frames'] for x in rr);bits=sum(x['metrics']['total_bits'] for x in rr)
            be=sum(x['metrics']['bit_errors'] for x in rr);ve=sum(x['metrics']['vector_errors'] for x in rr)
            elapsed=sum(x['metrics']['elapsed_sec'] for x in rr)
            summary.append(dict(case=k[0],Nt=k[1],Nr=k[1],M=k[2],snr_db=k[3],algorithm=algorithm,
                                frames=n,batches=len(rr),complete=n==frames,total_bits=bits,bit_errors=be,vector_errors=ve,
                                ber=be/bits,ver=ve/n,mean_energy=sum(x['metrics']['mean_energy']*x['frames'] for x in rr)/n,
                                elapsed_sec=elapsed,ms_per_vector=elapsed*1000/n))
    except (OSError,ValueError,TypeError,KeyError,Invalid) as exc:
        if not isinstance(exc,Invalid):audit.check('metadata_read',False,repr(exc))
    status='failed' if not audit.passed else ('passed_smoke' if smoke else 'passed') if complete else 'incomplete'
    result=dict(status=status,complete=bool(complete),formal=not smoke,checked_at=datetime.now(timezone.utc).isoformat(),
                valid_records=records_count,expected_records=expected_records,valid_inputs=len(inputs),
                complete_groups=sum(r['complete'] for r in summary),expected_groups=80,
                checks_count=len(audit.checks),failed_checks=[x for x in audit.checks if not x['passed']],checks=audit.checks,
                independent_cpu_energy_recomputed=True,statistical_unit='MIMO vector')
    write(out/'verification.json',result);write_csv(out/'verified_summary.csv',summary)
    return result,groups

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir',type=Path,required=True)
    p.add_argument('--bank-dir',type=Path)
    p.add_argument('--allow-partial',action='store_true')
    p.add_argument('--allow-smoke',action='store_true')
    a=p.parse_args();result,_=verify(a.results_dir,a.allow_partial,a.allow_smoke,a.bank_dir)
    print(json.dumps({k:result[k] for k in ['status','complete','valid_records','expected_records','checks_count']},ensure_ascii=False))
    if result['status']=='failed':raise SystemExit(2)
    if not a.allow_partial and not result['complete']:raise SystemExit(2)

if __name__=='__main__':main()
