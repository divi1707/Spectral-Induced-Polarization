#!/usr/bin/env python3
"""Convert SIP256C data (.shm + .rhoa + .phia) to RES2DINV general-array .dat files.

Examples
--------
  # lowest frequency (closest to DC), resistivity + phase
  python scripts/sip_to_res2dinv.py data/IP1_SIP256C

  # one file at 1.25 Hz
  python scripts/sip_to_res2dinv.py data/IP5_SIP256C --freq 1.25

  # one file per frequency, resistivity only
  python scripts/sip_to_res2dinv.py data/IP5_SIP256C --all-freqs --no-ip
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sip_tools import load_dataset, write_res2dinv  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("basename", help="path without extension, e.g. data/IP1_SIP256C")
    ap.add_argument("--freq", type=float, help="frequency in Hz (nearest is used); default lowest")
    ap.add_argument("--all-freqs", action="store_true", help="write one file per frequency")
    ap.add_argument("--no-ip", action="store_true", help="write resistivity only")
    ap.add_argument("--max-phase", type=float, default=None, help="drop readings with |phase| > this (mrad)")
    ap.add_argument("-o", "--outdir", default="outputs/res2dinv")
    a = ap.parse_args()

    ds = load_dataset(a.basename)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    freqs = list(ds.freq) if a.all_freqs else [a.freq]

    print(f"{ds.name}: {len(ds.electrodes)} electrodes, {ds.n_data} quadrupoles, "
          f"frequencies {ds.freq.min():g}-{ds.freq.max():g} Hz")
    for fr in freqs:
        f_used = ds.freq[0] if fr is None else fr
        path = out / f"{ds.name}_{f_used:g}Hz.dat"
        f_written, n = write_res2dinv(ds, path, freq_hz=fr, with_ip=not a.no_ip,
                                      max_phase_mrad=a.max_phase)
        print(f"  wrote {path}  ({n} points, f = {f_written:g} Hz)")


if __name__ == "__main__":
    main()
