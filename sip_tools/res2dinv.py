"""Write SIP data to the RES2DINV *general array* (array type 11) data format.

One RES2DINV file holds one frequency: apparent resistivity plus, optionally,
the phase angle as IP data (unit mrad, positive values as RES2DINV expects).
"""

import numpy as np


def nearest_frequency_index(freq, target):
    return int(np.argmin(np.abs(np.log10(freq) - np.log10(target))))


def unit_spacing(electrodes):
    x = np.unique(np.round(electrodes[:, 0], 6))
    d = np.diff(x)
    return float(np.min(d[d > 0])) if len(d) else 1.0


def write_res2dinv(ds, path, freq_hz=None, with_ip=True, title=None, max_phase_mrad=None):
    """Write one frequency of ``ds`` (a SIPDataset) to ``path``.

    freq_hz        frequency to export; default is the lowest one (closest to DC).
    with_ip        include phase as IP data ("Phase Angle", mrad).
    max_phase_mrad drop readings whose |phase| exceeds this (outlier filter).

    Returns (frequency actually written, number of data points written).
    """
    k = 0 if freq_hz is None else nearest_frequency_index(ds.freq, freq_hz)
    f = ds.freq[k]
    rho = ds.rhoa[:, k]
    phase_mrad = ds.phia[:, k] * 1000.0  # file stores -phase in rad -> positive mrad

    keep = np.isfinite(rho) & (rho > 0)
    if with_ip:
        keep &= np.isfinite(phase_mrad)
        if max_phase_mrad is not None:
            keep &= np.abs(phase_mrad) <= max_phase_mrad

    xz = ds.electrodes[:, [0, 2]]
    abmn = ds.abmn[keep]
    rho = rho[keep]
    phase_mrad = phase_mrad[keep]
    has_topo = np.any(np.abs(ds.electrodes[:, 2]) > 0)

    lines = [
        title or f"{ds.name} SIP256C, f = {f:g} Hz",
        f"{unit_spacing(ds.electrodes):g}",
        "11",
        "0",
        "Type of measurement (0=app. resistivity,1=resistance)",
        "0",
        str(len(abmn)),
        "1",  # x-location: true horizontal distance
        "1" if with_ip else "0",
    ]
    if with_ip:
        lines += ["Phase Angle", "mrad", f"{f:g},{f:g}"]

    for i, q in enumerate(abmn):
        coords = " ".join(f"{xz[e - 1, 0]:g} {xz[e - 1, 1]:g}" for e in q)
        row = f"4 {coords} {rho[i]:.4f}"
        if with_ip:
            row += f" {phase_mrad[i]:.4f}"
        lines.append(row)

    if has_topo:
        lines += ["Topography in separate list", "1", str(len(xz))]
        lines += [f"{x:g},{z:g}" for x, z in xz]
        lines.append("1")

    lines += ["0", "0", "0", "0", "0"]
    with open(path, "w", newline="\r\n") as fh:  # RES2DINV is a Windows program
        fh.write("\n".join(lines) + "\n")
    return f, len(abmn)
