"""Microbenchmark: factorized VJP vs unmerged polynomial expansion.

Both evaluate the SAME continuous objective ||y-H x(z)||^2 and gradient.
Repeated spins retain exponent 2; no z^2=1 simplification is allowed for LQA.
This is a transparent, chunked reference expansion, not a best-possible
optimized polynomial kernel or a quadratized Ising model.
"""
from __future__ import annotations
import argparse
import csv
import json
import time
from pathlib import Path
import cupy as cp
import numpy as np
from algorithm_adaptive_mutation_v1 import BatchedFactorizedModel, GPUDtypes


class ExplicitPolynomial:
    def __init__(self, H, y, M, chunk=2048):
        self.T, _, nt = H.shape
        L = int(np.log2(M))//2
        ns = nt*2*L
        self.ns, self.chunk = ns, chunk
        # Each weighted prefix is one feature. Real design columns correspond
        # to the same antenna/real-imag ordering as gray_symbols.
        A = cp.concatenate((cp.concatenate((H.real,-H.imag),axis=2),
                            cp.concatenate((H.imag,H.real),axis=2)),axis=1)
        yr = cp.concatenate((y.real,y.imag),axis=1)
        columns=[]; supports=[]
        for antenna in range(nt):
            for axis in range(2):
                for k in range(L):
                    columns.append(A[:,:,antenna+axis*nt]*(2**(L-1-k)))
                    supports.append(list(range(antenna*2*L+axis*L,antenna*2*L+axis*L+k+1)))
        B=cp.stack(columns,axis=-1)
        gram=cp.einsum('trf,trg->tfg',B,B)
        linear=-2*cp.einsum('trf,tr->tf',B,yr)
        ii,jj=np.triu_indices(ns)
        self.coeff=cp.concatenate((linear,gram[:,ii,jj]*cp.asarray(np.where(ii==jj,1,2),dtype=H.real.dtype)[None,:]),axis=1)
        terms=supports+[supports[i]+supports[j] for i,j in zip(ii,jj)]
        width=2*L
        indices=np.zeros((len(terms),width),dtype=np.int32)
        powers=np.zeros_like(indices)
        for t,term in enumerate(terms):
            unique,counts=np.unique(term,return_counts=True)
            indices[t,:len(unique)]=unique; powers[t,:len(unique)]=counts
        self.indices=cp.asarray(indices); self.powers=cp.asarray(powers)
        self.constant=cp.sum(yr*yr,axis=1)
        self.nterms=len(terms)

    def energy_gradient(self,z):
        T,K,ns=z.shape
        energy=cp.broadcast_to(self.constant[:,None],(T,K)).copy()
        grad=cp.zeros_like(z)
        for start in range(0,self.nterms,self.chunk):
            end=min(start+self.chunk,self.nterms)
            idx=self.indices[start:end]; ex=self.powers[start:end]
            zz=z[:,:,idx]
            values=zz**ex[None,None,:,:]
            coeff=self.coeff[:,None,start:end]
            energy+=cp.sum(coeff*cp.prod(values,axis=-1),axis=-1)
            # Prefix/suffix products avoid division by z, including at z=0.
            before=cp.ones_like(values); after=cp.ones_like(values)
            before[:,:,:,1:]=cp.cumprod(values[:,:,:,:-1],axis=-1)
            after[:,:,:,:-1]=cp.cumprod(values[:,:,:,:0:-1],axis=-1)[:,:,:,::-1]
            for j in range(idx.shape[1]):
                exponent=ex[:,j]
                derivative=exponent[None,None,:]*zz[:,:,:,j]**cp.maximum(exponent-1,0)[None,None,:]
                contribution=coeff*before[:,:,:,j]*after[:,:,:,j]*derivative
                cp.add.at(grad,(cp.arange(T)[:,None,None],cp.arange(K)[None,:,None],idx[:,j][None,None,:]),contribution)
        return energy,grad


def timed(fn,repeats):
    fn(); cp.cuda.Stream.null.synchronize()
    times=[]
    for _ in range(repeats):
        cp.cuda.Stream.null.synchronize(); start=time.perf_counter(); fn()
        cp.cuda.Stream.null.synchronize(); times.append(time.perf_counter()-start)
    return float(np.median(times))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nts',nargs='+',type=int,default=[4,16,32])
    p.add_argument('--orders',nargs='+',type=int,default=[16,64,256])
    p.add_argument('--trials',type=int,default=4)
    p.add_argument('--K',type=int,default=5)
    p.add_argument('--chunk',type=int,default=2048)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--float64',action='store_true')
    p.add_argument('--output-dir',type=Path,default=Path('results/factorized_explicit'))
    a=p.parse_args()
    if min(a.nts+[a.trials,a.K,a.chunk,a.repeats])<=0: p.error('sizes must be positive')
    if any(m<4 or (m & (m-1)) or int(np.log2(m))%2 for m in a.orders): p.error('square QAM orders required')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    cfg.update(reference='unmerged polynomial; repeated exponents retained',
               timing='warmed median host wall time with GPU synchronization; both energy and gradient',
               memory='persistent array bytes only, NOT peak device memory',
               device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    mf=a.output_dir/'manifest.json'
    if mf.exists() and json.loads(mf.read_text())!=cfg: p.error('use a new output directory for different settings')
    mf.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    d=GPUDtypes.from_precision(a.float64); rng=np.random.default_rng(20261016); rows=[]
    for nt in a.nts:
        for M in a.orders:
            H=cp.asarray((rng.normal(size=(a.trials,nt,nt))+1j*rng.normal(size=(a.trials,nt,nt)))/np.sqrt(2),dtype=d.complex)
            y=cp.asarray(rng.normal(size=(a.trials,nt))+1j*rng.normal(size=(a.trials,nt)),dtype=d.complex)
            z=cp.asarray(rng.uniform(-.9,.9,size=(a.trials,a.K,nt*int(np.log2(M)))),dtype=d.real)
            z[:,:,0]=0 # correctness at zero also exercises the no-division gradient.
            model=BatchedFactorizedModel(H,y,M,dtypes=d)
            cp.cuda.Stream.null.synchronize(); start=time.perf_counter()
            explicit=ExplicitPolynomial(H,y,M,a.chunk)
            cp.cuda.Stream.null.synchronize(); setup=time.perf_counter()-start
            def factor():
                _,g=model.symbols_and_local_field(z)
                return model.energy(z),g
            ef,gf=factor(); ee,ge=explicit.energy_gradient(z)
            er=float(cp.asnumpy(cp.max(abs(ef-ee))/cp.maximum(cp.max(abs(ef)),1)))
            gr=float(cp.asnumpy(cp.max(abs(gf-ge))/cp.maximum(cp.max(abs(gf)),1)))
            tol=1e-10 if a.float64 else 5e-4
            if er>tol or gr>tol: raise AssertionError(f'nt={nt} M={M} energy={er} gradient={gr}')
            row=dict(Nt=nt,Nr=nt,M=M,trials=a.trials,K=a.K,terms=explicit.nterms,
                energy_relative_error=er,gradient_relative_error=gr,
                explicit_setup_sec=setup,factorized_sec=timed(factor,a.repeats),
                explicit_sec=timed(lambda:explicit.energy_gradient(z),a.repeats),
                explicit_persistent_bytes=sum(v.nbytes for v in vars(explicit).values() if isinstance(v,cp.ndarray)))
            row['speedup']=row['explicit_sec']/row['factorized_sec']; rows.append(row)
            with (a.output_dir/'summary.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerows(rows)
            print(row,flush=True)

if __name__=='__main__': main()
