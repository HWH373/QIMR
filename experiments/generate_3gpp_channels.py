"""Generate independent 3GPP channel banks with Sionna 2.1.0 on CPU.

Separate from CuPy detection so Sionna/Torch need not alter the detector env.
One independent CIR and one random subcarrier per stored frame; no waveform.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
from channel3gpp_common import CASES, stable_seed, atomic_json, cir_frequency_response, channel_diagnostics


class SionnaSampler:
    def __init__(self,case,nt,nr,args):
        import torch
        from sionna.phy import config
        from sionna.phy.channel.tr38901 import CDL, UMi, PanelArray
        self.torch,self.config=torch,config
        self.case,self.nt,self.nr,self.args=case,nt,nr,args
        config.device='cpu';config.precision='single'
        torch.set_num_threads(args.threads)
        def array(n):
            return PanelArray(num_rows_per_panel=1,num_cols_per_panel=n,
                polarization='single',polarization_type='V',antenna_pattern='omni',
                carrier_frequency=args.carrier_hz,element_horizontal_spacing=.5,
                precision='single',device='cpu')
        bs=array(nr);ut=array(1 if case.startswith('mu_') else nt)
        if case.startswith('su_'):
            self.model=CDL(model='A' if case=='su_cdl_a' else 'D',
                delay_spread=args.delay_spread_ns*1e-9,carrier_frequency=args.carrier_hz,
                ut_array=ut,bs_array=bs,direction='uplink',min_speed=0.,max_speed=0.,
                precision='single',device='cpu',spec_version='19.2')
        else:
            self.model=UMi(carrier_frequency=args.carrier_hz,o2i_model='low',
                ut_array=ut,bs_array=bs,direction='uplink',enable_pathloss=False,
                enable_shadow_fading=False,always_generate_lsp=True,
                precision='single',device='cpu',spec_version='19.2')

    def draw(self,n,seed):
        torch=self.torch;self.config.seed=int(seed)
        rng=np.random.default_rng(seed)
        topology={}
        if self.case.startswith('mu_'):
            # Each draw is a new independent topology, not a moving snapshot.
            # Reset also permits the final batch to have a smaller shape.
            self.model.reset_topology()
            # Uniform area drop in a 120-degree outdoor sector, 10-200 m.
            radius=np.sqrt(rng.uniform(10.**2,200.**2,(n,self.nt)))
            angle=rng.uniform(-np.pi/3,np.pi/3,(n,self.nt))
            ut=np.stack((radius*np.cos(angle),radius*np.sin(angle),np.full_like(radius,1.5)),axis=-1)
            bs=np.zeros((n,1,3),np.float32);bs[:,:,2]=10.
            uto=np.zeros_like(ut);uto[:,:,0]=rng.uniform(-np.pi,np.pi,(n,self.nt))
            as_tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cpu')
            self.model.set_topology(ut_loc=as_tensor(ut),bs_loc=as_tensor(bs),
                ut_orientations=as_tensor(uto),bs_orientations=as_tensor(np.zeros_like(bs)),
                ut_velocities=as_tensor(np.zeros_like(ut)),
                in_state=torch.zeros((n,self.nt),dtype=torch.bool),
                los=False if self.case=='mu_umi_nlos' else 'random')
            topology={'ut_loc':ut.astype(np.float32),'ut_orientation':uto.astype(np.float32)}
            with torch.no_grad():a,tau=self.model(num_time_samples=1,sampling_frequency=30e3)
        else:
            with torch.no_grad():a,tau=self.model(batch_size=n,num_time_steps=1,sampling_frequency=30e3)
        subcarrier=rng.integers(-32,32,n)
        h=cir_frequency_response(a.detach().cpu().numpy(),tau.detach().cpu().numpy(),
                                 subcarrier*self.args.subcarrier_spacing_hz,self.case.startswith('mu_'))
        if h.shape!=(n,self.nr,self.nt) or not np.isfinite(h).all():
            raise ValueError(f'Invalid channel output: {h.shape}')
        return h,subcarrier,topology


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    p.add_argument('--sizes',nargs='+',type=int,default=[16,32])
    p.add_argument('--frames',type=int,default=10000)
    p.add_argument('--calibration-frames',type=int,default=1024)
    p.add_argument('--generation-batch',type=int,default=16)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--seed',type=int,default=20261020)
    p.add_argument('--carrier-hz',type=float,default=3.5e9)
    p.add_argument('--delay-spread-ns',type=float,default=100.)
    p.add_argument('--subcarrier-spacing-hz',type=float,default=30000.)
    p.add_argument('--output-dir',type=Path,default=Path('channel_banks/3gpp'))
    args=p.parse_args()
    if min(args.sizes+[args.frames,args.calibration_frames,args.generation_batch,args.threads])<=0:p.error('sizes/counts must be positive')
    if min(args.carrier_hz,args.delay_spread_ns,args.subcarrier_spacing_hz)<=0:p.error('physical scales must be positive')
    try:version=importlib.metadata.version('sionna-no-rt')
    except importlib.metadata.PackageNotFoundError:
        try:version=importlib.metadata.version('sionna')
        except importlib.metadata.PackageNotFoundError:p.error('Install sionna-no-rt==2.1.0 in the channel-generation environment')
    if version!='2.1.0':p.error(f'Expected Sionna 2.1.0, found {version}')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for case in args.cases:
        for size in args.sizes:
            path=args.output_dir/f'{case}_{size}x{size}.npz'
            settings={k:v for k,v in vars(args).items() if k not in ['output_dir','cases','sizes']}
            settings.update(case=case,Nt=size,Nr=size,sionna_version=version,
                array='horizontal ULA; half-wavelength; single V polarization; omni elements',
                normalization='one scalar estimated on independent calibration frames; no per-frame/per-column normalization',
                spec_version='19.2',sampling='one t=0 sample and one uniform random subcarrier in [-32,31] per independent CIR',
                equal_large_scale_gain=case.startswith('mu_'),pathloss=False,shadow_fading=False)
            root=Path(__file__).resolve().parent
            settings['source_hashes']={name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                for name in ['generate_3gpp_channels.py','channel3gpp_common.py']}
            if path.exists():
                with np.load(path,allow_pickle=False) as old:
                    if json.loads(str(old['metadata'].item()))['settings']!=settings:p.error(f'Existing bank differs: {path}; choose another output directory')
                print('[skip bank]',path,flush=True);continue
            sampler=SionnaSampler(case,size,size,args)
            raw_power=0.;count=0
            for start in range(0,args.calibration_frames,args.generation_batch):
                n=min(args.generation_batch,args.calibration_frames-start)
                h,_,_=sampler.draw(n,stable_seed(args.seed,case,size,'calibration',start))
                raw_power+=float(np.sum(abs(h.astype(np.complex128))**2));count+=h.size
            mean=raw_power/count
            if not np.isfinite(mean) or mean<=0:raise ValueError('Invalid calibration power')
            scale=1/np.sqrt(mean)
            hs=[];ks=[];positions=[];orientations=[]
            for start in range(0,args.frames,args.generation_batch):
                n=min(args.generation_batch,args.frames-start)
                h,k,top=sampler.draw(n,stable_seed(args.seed,case,size,'evaluation',start))
                hs.append((h*scale).astype(np.complex64));ks.append(k)
                if top:positions.append(top['ut_loc']);orientations.append(top['ut_orientation'])
                if start==0 or start//args.generation_batch%50==0:print(case,size,f'{start+n}/{args.frames}',flush=True)
            h=np.concatenate(hs)
            import torch
            meta=dict(settings=settings,normalization_scale=float(scale),calibration_entry_power=mean,
                      torch_version=torch.__version__,numpy_version=np.__version__,diagnostics=channel_diagnostics(h))
            payload=dict(H=h,subcarrier=np.concatenate(ks),metadata=np.array(json.dumps(meta,allow_nan=False)))
            if positions:payload.update(ut_loc=np.concatenate(positions),ut_orientation=np.concatenate(orientations))
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez_compressed(f,**payload)
            tmp.replace(path);atomic_json(path.with_suffix('.json'),meta)
            print('[done bank]',path,meta['diagnostics'],flush=True)

if __name__=='__main__':main()
