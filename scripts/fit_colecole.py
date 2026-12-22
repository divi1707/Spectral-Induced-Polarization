#!/usr/bin/env python3
"""Fit a Cole-Cole (Pelton) model to every quadrupole and plot m, tau, c pseudosections.

  python scripts/fit_colecole.py data/IP1_SIP256C --fmin 2 --fmax 100
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sip_tools import fit_spectrum, load_dataset, r2  # noqa: E402


def pseudo_position(ds):
    """Midpoint and a simple pseudo-depth (half the AB-MN centre distance), as in the legacy scripts."""
    x = ds.positions()
    xab = (x[:, 0] + x[:, 1]) / 2
    xmn = (x[:, 2] + x[:, 3]) / 2
    return (xab + xmn) / 2, np.abs(xmn - xab) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("basename")
    ap.add_argument("--fmin", type=float, default=2)
    ap.add_argument("--fmax", type=float, default=100)
    ap.add_argument("--max-rmse", type=float, default=0.005,
                    help="reject fits with RMSE above this, in rad (default 0.005 = 5 mrad); 0 keeps all")
    ap.add_argument("-o", "--outdir", default="outputs/colecole")
    a = ap.parse_args()

    ds = load_dataset(a.basename)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    xs, zs = pseudo_position(ds)

    rows, obs, mod = [], [], []
    for i in range(ds.n_data):
        res = fit_spectrum(ds.freq, ds.phia[i], a.fmin, a.fmax, a.max_rmse or None)
        if res is None:
            continue
        a_, b_, m_, n_ = ds.abmn[i]
        rows.append(dict(index=i, A=a_, B=b_, M=m_, N=n_, x=xs[i], z=zs[i],
                         m=res["m"], tau=res["tau"], c=res["c"], rmse=res["rmse"]))
        obs.extend(res["obs"])
        mod.extend(res["model"])

    print(f"{ds.name}: fitted {len(rows)} of {ds.n_data} quadrupoles, R² = {r2(obs, mod):.3f}")
    csv_path = out / f"{ds.name}_colecole.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {csv_path}")

    x = np.array([r["x"] for r in rows])
    z = np.array([r["z"] for r in rows])
    for key, label, log in [("m", "chargeability m", False), ("tau", "τ (s)", True), ("c", "exponent c", False)]:
        v = np.array([r[key] for r in rows])
        fig, ax = plt.subplots(figsize=(12, 4))
        sc = ax.scatter(x, z, c=np.log10(v) if log else v, s=40, cmap="viridis", marker="s")
        ax.invert_yaxis()
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Pseudo-depth (m)")
        ax.set_title(f"{ds.name}: {label} ({a.fmin:g}-{a.fmax:g} Hz)")
        fig.colorbar(sc, ax=ax, label=f"log10 {label}" if log else label)
        fig.tight_layout()
        fig.savefig(out / f"{ds.name}_{key}.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(np.array(obs) * 1e3, np.array(mod) * 1e3, s=4, alpha=0.4)
    lim = [0, max(max(obs), max(mod)) * 1e3]
    ax.plot(lim, lim, "r--")
    ax.set_xlabel("observed -phase (mrad)")
    ax.set_ylabel("model -phase (mrad)")
    ax.set_title(f"{ds.name} Cole-Cole fit, R² = {r2(obs, mod):.3f}")
    fig.tight_layout()
    fig.savefig(out / f"{ds.name}_fit.png", dpi=150)
    print(f"  plots in {out}/")


if __name__ == "__main__":
    main()
