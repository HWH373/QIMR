from __future__ import annotations

"""
Minimal square-QAM MIMO signal model using ensemble-average SNR while preserving
the detector's original numerical scale.

Model
-----
The detector uses raw square-QAM levels (e.g. 64-QAM I/Q in +/-1,+/-3,+/-5,+/-7)
and an unnormalized Rayleigh channel H_ij ~ CN(0,1):

    y = H x_raw + n

For uniformly distributed square M-QAM,

    E_s_raw = E[|x_raw|^2] = 2/3 * (M - 1).

For H_ij ~ CN(0,1), the ensemble-average received signal power per receive
antenna is

    E[ |(H x_raw)_r|^2 ] = Nt * E_s_raw.

Define SNR by this ensemble-average received power:

    SNR = (Nt * E_s_raw) / noise_variance

so that

    noise_variance = Nt * E_s_raw / 10^(SNR_dB/10).

Unlike the old realization-wise model, the noise power is NOT adapted to each
individual H/x realization. Unlike the previous normalized-H model, H and y
remain on the detector's original numerical scale, so existing LQA hyperparameters
remain meaningful.
"""

from math import log2
import numpy as np


def check_square_mqam(M: int) -> tuple[int, int]:
    if M <= 0:
        raise ValueError("M must be positive.")
    m_float = log2(M)
    if int(m_float) != m_float:
        raise ValueError("M must be a power of two.")
    m = int(m_float)
    if m % 2:
        raise ValueError("Square M-QAM requires an even log2(M).")
    return m, m // 2


def qam_raw_average_symbol_energy(M: int) -> float:
    """Average symbol energy of raw square M-QAM."""
    check_square_mqam(M)
    return 2.0 * (M - 1) / 3.0


def gray_axis_from_spins(spins: np.ndarray) -> int:
    spins = np.asarray(spins, dtype=np.int8)
    if spins.ndim != 1:
        raise ValueError("spins must be 1D.")
    if not np.all(np.isin(spins, (-1, 1))):
        raise ValueError("All spin entries must be in {-1,+1}.")

    value = 0
    prefix = 1
    L = spins.size
    for a in range(L):
        prefix *= int(spins[a])
        value += (2 ** (L - 1 - a)) * prefix
    return int(value)


def spins_to_symbols(q: np.ndarray, Nt: int, M: int) -> np.ndarray:
    """Convert Ising spins to the detector's raw Gray-QAM symbols."""
    q = np.asarray(q, dtype=np.int8)
    m, L = check_square_mqam(M)

    if q.shape != (Nt * m,):
        raise ValueError(f"q must have shape ({Nt * m},), got {q.shape}.")
    if not np.all(np.isin(q, (-1, 1))):
        raise ValueError("All spin entries must be in {-1,+1}.")

    x = np.empty(Nt, dtype=np.complex128)
    for i in range(Nt):
        block = q[i * m:(i + 1) * m]
        xr = gray_axis_from_spins(block[:L])
        xi = gray_axis_from_spins(block[L:])
        x[i] = xr + 1j * xi
    return x


def ensemble_received_signal_power(Nt: int, M: int) -> float:
    """
    Ensemble-average received signal power per receive antenna for
    H_ij ~ CN(0,1) and raw square-QAM symbols.
    """
    if Nt <= 0:
        raise ValueError("Nt must be positive.")
    return Nt * qam_raw_average_symbol_energy(M)


def generate_y_from_H_q_M_SNR(
    H: np.ndarray,
    q: np.ndarray,
    M: int,
    snr_db: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Generate y with ensemble-average per-receive-antenna SNR.

    H is NOT normalized and should be passed unchanged to the detector.

        y = H @ x_raw + n

        noise_variance
          = Nt * E_s_raw / 10^(snr_db/10)

        n ~ CN(0, noise_variance I)
    """
    H = np.asarray(H, dtype=np.complex128)
    if H.ndim != 2:
        raise ValueError("H must be 2D.")

    Nr, Nt = H.shape
    x_raw = spins_to_symbols(q, Nt, M)

    if rng is None:
        rng = np.random.default_rng()

    signal = H @ x_raw

    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    avg_signal_power = ensemble_received_signal_power(Nt, M)
    noise_variance = avg_signal_power / snr_linear
    noise_std = np.sqrt(noise_variance / 2.0)

    noise = noise_std * (
        rng.standard_normal(Nr) + 1j * rng.standard_normal(Nr)
    )

    return signal + noise


def generate_mimo_problem(
    Nr: int,
    Nt: int,
    M: int,
    snr_db: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (H, q_true, y), with H ready to pass directly to the detector."""
    if rng is None:
        rng = np.random.default_rng()

    m, _ = check_square_mqam(M)

    H = (
        rng.normal(0.0, np.sqrt(0.5), (Nr, Nt))
        + 1j * rng.normal(0.0, np.sqrt(0.5), (Nr, Nt))
    )

    q_true = rng.choice((-1, 1), size=Nt * m).astype(np.int8)

    y = generate_y_from_H_q_M_SNR(
        H=H,
        q=q_true,
        M=M,
        snr_db=snr_db,
        rng=rng,
    )

    return H, q_true, y


__all__ = [
    "check_square_mqam",
    "qam_raw_average_symbol_energy",
    "gray_axis_from_spins",
    "spins_to_symbols",
    "ensemble_received_signal_power",
    "generate_y_from_H_q_M_SNR",
    "generate_mimo_problem",
]
