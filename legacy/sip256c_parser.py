import numpy as np
import matplotlib.pyplot as plt


# -------------------------------------------------
# DEBUG
# -------------------------------------------------
def log(msg):
    print(f"[DEBUG] {msg}")
def compute_k(a, n):
    return np.pi * n * (n + 1) * (n + 2) * a

# -------------------------------------------------
# PARSE LAYOUT
# -------------------------------------------------
def parse_layout(lines):
    electrodes = {}
    active = False

    for line in lines:
        if "[Begin Layout]" in line:
            active = True
            log("Parsing Layout...")
            continue
        if "[End Layout]" in line:
            log(f"Total electrodes: {len(electrodes)}")
            break

        if active:
            parts = line.split()
            if len(parts) >= 4:
                try:
                    electrodes[int(parts[1])] = (float(parts[2]), float(parts[3]))
                except:
                    pass

    return electrodes


# -------------------------------------------------
# PARSE FREQUENCIES
# -------------------------------------------------
def parse_frequencies(lines):
    freqs = []
    active = False

    for line in lines:
        if "[Begin FrequencyParameter]" in line:
            active = True
            log("Parsing Frequencies...")
            continue
        if "[End FrequencyParameter]" in line:
            log(f"Active frequencies: {len(freqs)}")
            break

        if active:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    if int(parts[-1]) == 1:
                        freqs.append(float(parts[0]))
                except:
                    pass

    return freqs


# -------------------------------------------------
# PARSE READINGS
# -------------------------------------------------
def parse_readings(lines):
    readings = []
    active = False

    for line in lines:
        if "[Begin Readings]" in line:
            active = True
            log("Parsing Readings...")
            continue
        if "[Messdaten SIP256]" in line:
            log(f"Total readings parsed: {len(readings)}")
            break

        if active:
            try:
                parts = list(map(int, line.split()))
                if len(parts) >= 3:
                    readings.append({
                        "id": parts[0],
                        "A": parts[1],
                        "B": parts[2],
                        "RU_map": parts[3:]
                    })
            except:
                pass

    return readings


# -------------------------------------------------
# PARSE MEASUREMENTS (ROBUST)
# -------------------------------------------------
def parse_measurements(lines):
    log("Parsing Measurements...")
    all_rus = []
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("Remote Unit"):
            ru = {"freq": [], "rho": [], "phi": []}
            i += 2

            while i < len(lines):
                row = lines[i].strip()

                if row.startswith("Remote Unit"):
                    break

                if row == "":
                    i += 1
                    continue

                parts = row.split()

                try:
                    f = float(parts[0])
                    rho = float(parts[1])
                    phi = float(parts[2])

                    # Reject unrealistic values
                    if abs(phi) > 100:
                        i += 1
                        continue

                    ru["freq"].append(f)
                    ru["rho"].append(rho)
                    ru["phi"].append(phi)

                except:
                    pass

                i += 1

            all_rus.append(ru)
            continue

        i += 1

    log(f"Total RUs found: {len(all_rus)}")
    return all_rus


# -------------------------------------------------
# ASSIGN RUs
# -------------------------------------------------
def assign_rus_to_readings(readings, all_rus):
    log("Assigning RUs using RU_map...")

    ru_lookup = {i + 1: ru for i, ru in enumerate(all_rus)}
    assigned = []

    for r in readings:
        rus = [ru_lookup[x] for x in r["RU_map"] if x in ru_lookup]

        assigned.append({
            "id": r["id"],
            "remote_units": rus
        })

    log(f"Assigned readings: {len(assigned)}")
    return assigned


# -------------------------------------------------
# BUILD DATASET
# -------------------------------------------------
def build_dataset(filepath):
    log(f"\nLoading file: {filepath}")

    with open(filepath, 'r') as f:
        lines = f.readlines()

    electrodes = parse_layout(lines)
    freqs = parse_frequencies(lines)
    readings = parse_readings(lines)
    all_rus = parse_measurements(lines)
    measurements = assign_rus_to_readings(readings, all_rus)

    log("Dataset build complete\n")

    return {
        "electrodes": electrodes,
        "readings": readings,
        "measurements": measurements
    }


# -------------------------------------------------
# BUILD QUADRUPLES (FINAL GEOMETRY)
# -------------------------------------------------
def build_quadrupoles(dataset):
    electrodes = dataset["electrodes"]
    readings = dataset["readings"]
    measurements = dataset["measurements"]

    # Sort electrodes by x position
    sorted_elec = sorted(electrodes.items(), key=lambda x: x[1][0])
    ids = [e[0] for e in sorted_elec]
    id_to_idx = {eid: i for i, eid in enumerate(ids)}

    quads = []

    log("Building quadrupoles...")

    for m in measurements:
        r = next(x for x in readings if x["id"] == m["id"])

        A = r["A"]
        B = r["B"]

        if A not in id_to_idx or B not in id_to_idx:
            continue

        A_idx = id_to_idx[A]
        B_idx = id_to_idx[B]
        a_idx = B_idx - A_idx

        # electrode spacing (in meters)
        a = abs(electrodes[B][0] - electrodes[A][0])

        for idx, ru in enumerate(m["remote_units"]):

            n = idx + 1

            # =========================
            # RIGHT SIDE (standard)
            # =========================
            M_idx = B_idx + n
            N_idx = M_idx + a_idx

            if N_idx < len(ids):
                M = ids[M_idx]
                N = ids[N_idx]

                quads.append({
                    "A": A, "B": B, "M": M, "N": N,
                    "a": a,
                    "n": n,
                    "freq": ru["freq"],
                    "rho": ru["rho"],
                    "phi": ru["phi"],
                    "electrodes": electrodes,
                })

            # =========================
            # LEFT SIDE (reverse)
            # =========================
            M_idx = A_idx - n
            N_idx = M_idx - a_idx

            if N_idx >= 0:
                M = ids[M_idx]
                N = ids[N_idx]

                quads.append({
                    "A": A, "B": B, "M": M, "N": N,
                    "a": a,
                    "n": n,
                    "freq": ru["freq"],
                    "rho": ru["rho"],
                    "phi": ru["phi"],
                    "electrodes": electrodes,
                })

    log(f"Total quadrupoles built: {len(quads)}")
    return quads
def build_quadrupoles_from_shm(dataset, shm_quads, shm_electrodes):

    measurements = dataset["measurements"]

    quads = []
    idx = 0

    for m in measurements:

        for ru_idx, ru in enumerate(m["remote_units"]):

            if idx >= len(shm_quads):
                break

            A, B, M, N = shm_quads[idx]

            Ax = shm_electrodes[A][0]
            Bx = shm_electrodes[B][0]

            a = abs(Bx - Ax)
            n = ru_idx + 1

            # DO NOT APPLY GEOMETRIC FACTOR
            # ru["rho"] is already apparent or normalized

            freq = np.array(ru["freq"])
            rho  = np.array(ru["rho"])
            phi  = np.array(ru["phi"])

            # ensure alignment
            npts = min(len(freq), len(rho), len(phi))

            freq = freq[:npts]
            rho  = rho[:npts]
            phi  = phi[:npts]

            # sort by frequency
            idx_sort = np.argsort(freq)

            freq = freq[idx_sort]
            rho  = rho[idx_sort]
            phi  = phi[idx_sort]

            quads.append({
                "A": A,
                "B": B,
                "M": M,
                "N": N,
                "freq": freq,
                "rho": rho,
                "phi": phi,
                "electrodes": shm_electrodes,
                "a": a,
                "n": n
            })

            idx += 1

    log(f"SHM quadrupoles used: {len(quads)}")
    return quads
# -------------------------------------------------
# REMOVE BAD FREQUENCY (CRITICAL FIX)
# -------------------------------------------------
def remove_bad_frequencies_auto(quads, threshold=1e-6):
    log("Removing quantized / bad frequencies automatically...")

    # collect all frequencies
    freq_values = {}

    for q in quads:
        for f, p in zip(q["freq"], q["phi"]):
            if f not in freq_values:
                freq_values[f] = []
            freq_values[f].append(p)

    bad_freqs = []

    for f, values in freq_values.items():
        unique_vals = np.unique(np.round(values, 6))

        # detect quantization (few unique values)
        if len(unique_vals) < 5:
            bad_freqs.append(f)

    log(f"Detected bad frequencies: {bad_freqs}")

    # remove them
    cleaned = []

    for q in quads:
        freq = []
        rho = []
        phi = []

        for f, r, p in zip(q["freq"], q["rho"], q["phi"]):
            if f in bad_freqs:
                continue

            freq.append(f)
            rho.append(r)
            phi.append(p)

        if len(freq) > 0:
            q["freq"] = freq
            q["rho"] = rho
            q["phi"] = phi
            cleaned.append(q)

    return cleaned


# -------------------------------------------------
# EXTRACT IP1
# -------------------------------------------------
def extract_ip1(quads):
    ip1 = [q for q in quads if abs(q["a"] - 1.0) < 1e-6 and q["n"] == 1]
    log(f"IP1 count: {len(ip1)}")
    return ip1


# -------------------------------------------------
# PLOT
# -------------------------------------------------
def plot_phase(quads):

    if not quads:
        log("No data to plot!")
        return

    plt.figure()

    for q in quads[:50]:

        f = np.array(q["freq"])
        phi = np.array(q["phi"])   # still in degrees

        # safety: match lengths
        n = min(len(f), len(phi))
        f = f[:n]
        phi = phi[:n]

        if n < 5:
            continue

        # sort
        idx = np.argsort(f)
        f = f[idx]
        phi = phi[idx]

        # enforce SIP convention (negative phase)
        phi = -np.abs(phi)

        # remove DC offset
        phi = phi - phi[0]

        plt.semilogx(f, phi, alpha=0.5)

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase (degrees)")
    plt.title("Phase Spectra (Cleaned, SIP Convention)")

    plt.grid(which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def bandpass_filter(quads, fmin=None, fmax=None):
    log(f"Applying bandpass filter: {fmin}–{fmax} Hz")

    filtered = []

    for q in quads:

        freq, rho, phi = [], [], []

        for f, r, p in zip(q["freq"], q["rho"], q["phi"]):

            if fmin is not None and f < fmin:
                continue
            if fmax is not None and f > fmax:
                continue

            freq.append(f)
            rho.append(r)
            phi.append(p)

        if len(freq) > 0:
            # DO NOT modify original q
            new_q = q.copy()
            new_q["freq"] = freq
            new_q["rho"] = rho
            new_q["phi"] = phi

            filtered.append(new_q)

    return filtered
def plot_rho(quads):
     
    if not quads:
        log("No data to plot!")
        return

    plt.figure()

    for i,q in enumerate(quads[:5]):

        f = np.array(q["freq"])
        rho = np.array(q["rho"])
        print(f"\n--- Quad {i} ---")
        print("Freq:", f[:5])
        print("Rho :", rho[:5])
        print("Unique rho values:", np.unique(np.round(rho, 6)))
        # safety: enforce equal length
        n = min(len(f), len(rho))
        f = f[:n]
        rho = rho[:n]

        if n < 5:
            continue

        # sort by frequency
        idx = np.argsort(f)
        f = f[idx]
        rho = rho[idx]

        plt.loglog(f, rho, alpha=0.5)

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Normalized Resistivity (ρ / ρ₀)")
    plt.title("Normalized Resistivity Spectra")

    plt.grid(which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()
    print("Sample rho values:", rho[:5])

# -------------------------------------------------
# COLE-COLE (PHASE FITTING)
# -------------------------------------------------
from scipy.optimize import curve_fit

def cole_cole_phase(freq, m, tau, c):
    omega = 2 * np.pi * freq
    iwt = (1j * omega * tau) ** c
    rho_complex = 1 + m / (1 + iwt)
    return np.angle(rho_complex)  # radians


def fit_cole_cole(freq, phi):

    freq = np.array(freq)
    phi = np.array(phi)

    # match lengths
    n = min(len(freq), len(phi))
    freq = freq[:n]
    phi = phi[:n]

    if n < 5:
        return None

    # sort
    idx = np.argsort(freq)
    freq = freq[idx]
    phi = phi[idx]

    # convert to radians
    phi = np.deg2rad(phi)

    # enforce SIP convention
    phi = -np.abs(phi)

    # reject weak signals
    if np.max(np.abs(phi)) < 5e-5:
        return None

    p0 = [0.02, 0.01, 0.7]
    bounds = ([0.0001, 1e-3, 0.3], [0.2, 1.0, 1.0])

    try:
        popt, _ = curve_fit(
            cole_cole_phase,
            freq,
            phi,
            p0=p0,
            bounds=bounds,
            maxfev=5000
        )

        m, tau, c = popt

        # parameter sanity
        if not (0.001 < m < 0.2):
            return None
        if not (0.3 <= c <= 1.0):
            return None

        # RMSE filtering
        model = cole_cole_phase(freq, *popt)
        rmse = np.sqrt(np.mean((phi - model)**2))

        if rmse > 0.002:
            return None

        return popt, freq, phi

    except:
        return None


def plot_cole_cole_fit(freq, phi, params, title=""):

    plt.figure(figsize=(6, 4))

    # scatter (data)
    plt.scatter(freq, phi, label="Data")

    # smooth curve
    f_smooth = np.logspace(np.log10(min(freq)), np.log10(max(freq)), 200)

    m, tau, c = params
    phi_fit = cole_cole_phase(f_smooth, m, tau, c)

    plt.plot(f_smooth, phi_fit, label="Cole–Cole Fit")

    plt.xscale("log")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase (rad)")
    plt.title(f"{title}\nm={m:.3f}, tau={tau:.3f}, c={c:.2f}")

    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def parse_shm(path):
    with open(path, 'r') as f:
        lines = [l.strip() for l in f if l.strip()]

    # electrodes
    n_elec = int(lines[0])
    elec_lines = lines[2:2+n_elec]

    electrodes = {}
    for i, l in enumerate(elec_lines):
        x, y, z = map(float, l.split())
        electrodes[i+1] = (x, y, z)

    # quadrupoles
    start = 2 + n_elec
    n_quads = int(lines[start])
    quad_lines = lines[start+2:start+2+n_quads]

    quads = []
    for l in quad_lines:
        a, b, m, n = map(int, l.split())
        quads.append((a, b, m, n))

    return electrodes, quads
def run_cole_cole(quads):

    log("Running Cole–Cole fitting...")

    results = []
    all_data = []
    all_model = []

    for i, q in enumerate(quads):

        out = fit_cole_cole(q["freq"], q["phi"])

        if out is None:
            continue

        params, freq, phi = out

        m, tau, c = params

        # compute model
        model = cole_cole_phase(freq, *params)

        all_data.extend(phi)
        all_model.extend(model)

        Ax = q["electrodes"][q["A"]][0]
        Bx = q["electrodes"][q["B"]][0]
        Mx = q["electrodes"][q["M"]][0]
        Nx = q["electrodes"][q["N"]][0]

        xAB = (Ax + Bx) / 2
        xMN = (Mx + Nx) / 2

        # midpoint
        x = (xAB + xMN) / 2

        # pseudo-depth
        z = abs(xMN - xAB) / 2

        results.append({
            "x": x,
            "z": z,
            "m": m,
            "tau": tau,
            "c": c
        })

    log(f"Cole–Cole fitted: {len(results)}")

    return results, all_data, all_model
def plot_pseudosection(results, key="m"):

    x = [r["x"] for r in results]
    z = [r["z"] for r in results]
    v = [r[key] for r in results]

    plt.figure(figsize=(10,4))

    sc = plt.scatter(x, z, c=v)

    plt.gca().invert_yaxis()
    plt.colorbar(sc, label=key)

    plt.xlabel("Distance (m)")
    plt.ylabel("Pseudo-depth")
    plt.title(f"{key} pseudosection")

    plt.show()
# -------------------------------------------------
# MAIN
# -------------------------------------------------
shm_electrodes, shm_quads = parse_shm("IP1_SIP256C.shm")
files = [
    "Schleiz-Profile4-1m-skip0part1.RES",
    "Schleiz-Profile4-1m-skip3part1.RES",
    "Schleiz-Profile4-1m-part2-skip0skip3.RES"
]

all_quads = []

for f in files:
    dataset = build_dataset(f)
    quads = build_quadrupoles_from_shm(dataset, shm_quads , shm_electrodes)
    all_quads.extend(quads)

log(f"TOTAL QUADS: {len(all_quads)}")

all_quads = bandpass_filter(all_quads , 2, 100)

ip = all_quads

plot_rho(ip)
plot_phase(ip)
results , all_data , all_model = run_cole_cole(ip )
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

from scipy.interpolate import Rbf
from scipy.ndimage import gaussian_filter
import numpy as np
import matplotlib.pyplot as plt


def plot_interpolated(results, key="m"):

    x = np.array([r["x"] for r in results])
    z = np.array([r["z"] for r in results])
    v = np.array([r[key] for r in results])

    # GRID
    xi = np.linspace(min(x), max(x), 400)
    zi = np.linspace(min(z), max(z), 200)
    Xi, Zi = np.meshgrid(xi, zi)

    # RBF INTERPOLATION
    rbf = Rbf(x, z, v, function='multiquadric', smooth=0.01)
    Vi = rbf(Xi, Zi)

    # OPTIONAL LIGHT SMOOTH
    from scipy.ndimage import gaussian_filter
    Vi = gaussian_filter(Vi, sigma=0.8)

    # MASK (same as before)
    Zmax = {}

    for xi_val in xi:
        m = np.abs(x - xi_val) < 0.5
        if np.any(m):
            Zmax[xi_val] = max(z[m])
        else:
            Zmax[xi_val] = 0

    mask = np.zeros_like(Zi, dtype=bool)

    for i in range(len(xi)):
        mask[:, i] = Zi[:, i] > Zmax[xi[i]]

    Vi[mask] = np.nan

    # LEVELS
    levels = np.linspace(np.nanmin(Vi), np.nanmax(Vi), 60)

    # PLOT
    plt.figure(figsize=(12,4))

    im = plt.contourf(Xi, Zi, Vi, levels=levels, cmap="viridis")

    plt.scatter(x, z, c='k', s=5, alpha=0.5)

    plt.gca().invert_yaxis()
    plt.colorbar(im, label=key)

    plt.xlabel("Distance (m)")
    plt.ylabel("Pseudo-depth")
    plt.title(f"{key} pseudosection (RBF smoothed)")

    plt.tight_layout()
    plt.show()
import matplotlib.pyplot as plt
import numpy as np

def plot_global_fit(all_data, all_model):

    all_data = np.array(all_data)
    all_model = np.array(all_model)

    plt.figure(figsize=(6,6))

    plt.scatter(all_data, all_model, alpha=0.3)

    # 1:1 line
    mn = min(all_data.min(), all_model.min())
    mx = max(all_data.max(), all_model.max())

    plt.plot([mn, mx], [mn, mx], 'r--')

    plt.xlabel("Observed Phase (rad)")
    plt.ylabel("Model Phase (rad)")
    plt.title("Global Cole–Cole Fit")

    plt.grid()
    plt.show()
plot_interpolated(results, "m")
plot_interpolated(results, "tau")
plot_interpolated(results, "c")
plot_global_fit(all_data, all_model)
from sklearn.metrics import r2_score 

r2 = r2_score(all_data, all_model)
print("R² =", r2)