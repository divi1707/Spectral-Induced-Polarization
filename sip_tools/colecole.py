"""Cole-Cole (Pelton) fitting of SIP phase spectra.

Pelton et al. (1978):  rho*(w) = rho0 * [1 - m * (1 - 1 / (1 + (i w tau)^c))]
"""

import numpy as np
from scipy.optimize import curve_fit


def pelton(freq, rho0, m, tau, c):
    iwt = (1j * 2 * np.pi * np.asarray(freq) * tau) ** c
    return rho0 * (1 - m * (1 - 1 / (1 + iwt)))


def neg_phase(freq, m, tau, c):
    """-phase in rad (positive for normal polarisation, same sign as .phia files)."""
    return -np.angle(pelton(freq, 1.0, m, tau, c))


def fit_spectrum(freq, phia, fmin=None, fmax=None, max_rmse=None):
    """Fit one phase spectrum. ``phia`` is -phase in rad, as stored in .phia files.

    Returns dict(m, tau, c, rmse, freq, obs, model) or None if the fit fails.
    """
    freq = np.asarray(freq, float)
    phia = np.asarray(phia, float)
    sel = np.isfinite(phia)
    if fmin is not None:
        sel &= freq >= fmin
    if fmax is not None:
        sel &= freq <= fmax
    f, p = freq[sel], phia[sel]
    if len(f) < 4 or np.max(np.abs(p)) < 1e-5:
        return None

    # start tau at the frequency of the phase peak
    tau0 = 1 / (2 * np.pi * f[np.argmax(p)])
    p0 = [0.05, np.clip(tau0, 1e-5, 10), 0.5]
    bounds = ([1e-4, 1e-5, 0.05], [1.0, 10.0, 1.0])
    try:
        popt, _ = curve_fit(neg_phase, f, p, p0=p0, bounds=bounds, maxfev=10000)
    except (RuntimeError, ValueError):
        return None
    model = neg_phase(f, *popt)
    rmse = float(np.sqrt(np.mean((p - model) ** 2)))
    if max_rmse is not None and rmse > max_rmse:
        return None
    m, tau, c = popt
    return dict(m=m, tau=tau, c=c, rmse=rmse, freq=f, obs=p, model=model)


def r2(obs, model):
    obs, model = np.asarray(obs), np.asarray(model)
    ss_res = np.sum((obs - model) ** 2)
    ss_tot = np.sum((obs - obs.mean()) ** 2)
    return float(1 - ss_res / ss_tot)
