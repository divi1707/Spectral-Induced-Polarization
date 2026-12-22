"""Readers for SIP256C data exported as ``<name>.shm`` + ``<name>.rhoa`` + ``<name>.phia``.

File layout (as found in this project's data):

``.shm``  (unified electrode/quadrupole format, 1-based electrode numbers)::

    42                  <- number of electrodes
    # x y z
    0   0   0           <- one line per electrode
    ...
    522                 <- number of quadrupoles
    # a b m n
    1   2   3   4       <- one line per measurement (A B M N)
    ...
    0                   <- topography/extra block count (unused)

``.rhoa`` / ``.phia``  (one matrix per file)::

    f1     f2     ...   fK      <- first row: frequencies in Hz
    v11    v12    ...   v1K     <- one row per quadrupole, same order as the .shm

``.rhoa`` holds apparent resistivity in Ohm·m and ``.phia`` holds the
(negative) phase angle in **radians**, stored as a positive number
(e.g. 0.0036 = -3.6 mrad).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SIPDataset:
    name: str
    electrodes: np.ndarray  # (n_elec, 3) x, y, z in metres
    abmn: np.ndarray        # (n_data, 4) 1-based electrode numbers
    freq: np.ndarray        # (n_freq,) Hz
    rhoa: np.ndarray        # (n_data, n_freq) Ohm·m
    phia: np.ndarray        # (n_data, n_freq) rad, positive = -phase

    @property
    def n_data(self):
        return len(self.abmn)

    def positions(self):
        """x coordinates of A, B, M, N for every quadrupole, shape (n_data, 4)."""
        return self.electrodes[self.abmn - 1, 0]


def _data_lines(path):
    with open(path, "r") as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]


def read_shm(path):
    lines = _data_lines(path)
    n_elec = int(lines[0])
    elec = np.array([list(map(float, ln.split()[:3])) for ln in lines[1:1 + n_elec]])
    n_data = int(lines[1 + n_elec])
    rows = lines[2 + n_elec:2 + n_elec + n_data]
    abmn = np.array([list(map(int, ln.split()[:4])) for ln in rows], dtype=int)
    return elec, abmn


def read_matrix(path):
    lines = _data_lines(path)
    freq = np.array(lines[0].split(), dtype=float)
    data = np.array([np.array(ln.split(), dtype=float) for ln in lines[1:]])
    return freq, data


def load_dataset(basename):
    """Load ``basename.shm``, ``basename.rhoa`` and ``basename.phia``."""
    base = Path(basename)
    if base.suffix in (".shm", ".rhoa", ".phia"):
        base = base.with_suffix("")
    elec, abmn = read_shm(f"{base}.shm")
    freq, rhoa = read_matrix(f"{base}.rhoa")
    freq_p, phia = read_matrix(f"{base}.phia")
    if not np.allclose(freq, freq_p):
        raise ValueError("Frequencies in .rhoa and .phia do not match")
    n = min(len(abmn), len(rhoa), len(phia))
    if n != len(abmn) or n != len(rhoa) or n != len(phia):
        print(f"[warn] {base.name}: shm={len(abmn)} rhoa={len(rhoa)} phia={len(phia)} rows, using first {n}")
    return SIPDataset(base.name, elec, abmn[:n], freq, rhoa[:n], phia[:n])
