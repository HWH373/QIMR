"""Framework-independent utilities for the 3GPP channel-bank protocol."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

CASES = ('su_cdl_a', 'su_cdl_d', 'mu_umi_nlos', 'mu_umi_mixed')


def stable_seed(seed, *parts):
    tag='|'.join(map(str,(seed,)+parts))
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:4],'little')


def atomic_json(path, data):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)


def cir_frequency_response(a, tau, frequency_hz, multi_user):
    """Select t=0, evaluate one frequency per independent CIR.

    a: (B,1,Nr,Ntx,Nta,P,1), tau: (B,1,Ntx,P).
    SU: Ntx=1, Nta=Nt; MU uplink: Ntx=users, Nta=1.
    """
    if a.ndim!=7 or tau.ndim!=4 or a.shape[1]!=1 or a.shape[-1]!=1:
        raise ValueError(f'Unexpected CIR shapes {a.shape}, {tau.shape}')
    frequency_hz=np.asarray(frequency_hz)
    if frequency_hz.shape!=(a.shape[0],):raise ValueError('One frequency per frame required')
    coeff=a[:,0,:,:,:,:,0].astype(np.complex128)
    phase=np.exp(-2j*np.pi*frequency_hz[:,None,None]*tau[:,0,:,:])
    response=np.sum(coeff*phase[:,None,:,None,:],axis=-1)
    if multi_user:
        if response.shape[-1]!=1:raise ValueError('MU requires single-antenna users')
        return response[:,:,:,0].astype(np.complex64)
    if response.shape[2]!=1:raise ValueError('SU requires one multiantenna transmitter')
    return response[:,:,0,:].astype(np.complex64)


def channel_diagnostics(h):
    """Compute Section IV-F energy effective rank over every matrix in the bank."""
    if h.ndim != 3 or min(h.shape) == 0:
        raise ValueError("Expected a nonempty array of shape (frames, Nr, Nt).")
    # Keep the SVD workspace bounded. Pool all per-frame results before
    # taking quantiles, including the last (possibly shorter) block.
    spectra = []
    energy = 0.0
    for start in range(0, len(h), 256):
        block = h[start:start + 256].astype(np.complex128, copy=False)
        if not np.isfinite(block).all():
            raise ValueError("Non-finite channel matrix.")
        energy += float(np.sum(np.abs(block) ** 2))
        spectra.append(np.linalg.svd(block, compute_uv=False))
    s = np.concatenate(spectra)
    power = s ** 2
    total = power.sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("Effective rank is undefined for a zero-energy matrix.")
    weights = power / total
    log_weights = np.log(weights, where=weights > 0, out=np.zeros_like(weights))
    erank = np.exp(-np.sum(weights * log_weights, axis=1))
    cond = s[:, 0] / np.maximum(s[:, -1], 1e-300)
    return dict(
        mean_entry_power=energy / h.size,
        diagnostic_frames=len(s),
        condition_median=float(np.median(cond)),
        condition_p90=float(np.quantile(cond, .9)),
        effective_rank_median=float(np.median(erank)),
        relative_rank_threshold=1e-4,
        numerical_rank_median=float(np.median(np.sum(s > s[:, :1] * 1e-4, axis=1))),
    )
