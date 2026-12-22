"""Small toolkit for SIP256C spectral induced polarization data."""

from .io import SIPDataset, load_dataset, read_matrix, read_shm
from .colecole import fit_spectrum, neg_phase, pelton, r2
from .res2dinv import write_res2dinv

__all__ = [
    "SIPDataset", "load_dataset", "read_matrix", "read_shm",
    "fit_spectrum", "neg_phase", "pelton", "r2", "write_res2dinv",
]
