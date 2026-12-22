import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.interpolate import Rbf
from scipy.ndimage import gaussian_filter
from sklearn.metrics import r2_score
from scipy.spatial import Delaunay

import alphashape # type: ignore
from shapely.geometry import Point

def build_concave_mask(x, z, Xi, Zi, alpha=0.15):

    points = list(zip(x, z))

    shape = alphashape.alphashape(points, alpha)

    mask = np.zeros_like(Xi, dtype=bool)

    for i in range(Xi.shape[0]):
        for j in range(Xi.shape[1]):

            p = Point(Xi[i, j], Zi[i, j])

            if shape.buffer(0.01).contains(p):
                mask[i, j] = True

    return mask

def log(msg):
    print(f"[DEBUG] {msg}")


def load_matrix(path):
    data = []

    with open(path, 'r') as f:
        lines = [l.strip() for l in f if l.strip()]


    freq = np.array(list(map(float, lines[0].split())))


    for line in lines[1:]:
        row = np.array(list(map(float, line.split())))
        data.append(row)

    data = np.array(data)

    log(f"{path}: {data.shape[0]} quads, {data.shape[1]} freqs")

    return freq, data



def parse_shm(path):
    with open(path, 'r') as f:
        lines = [l.strip() for l in f if l.strip()]

    n_elec = int(lines[0])
    elec_lines = lines[2:2+n_elec]

    electrodes = {}
    for i, l in enumerate(elec_lines):
        x, y, z = map(float, l.split())
        electrodes[i+1] = (x, y, z)

    start = 2 + n_elec
    n_quads = int(lines[start])
    quad_lines = lines[start+2:start+2+n_quads]

    quads = []
    for l in quad_lines:
        a, b, m, n = map(int, l.split())
        quads.append((a, b, m, n))

    log(f"SHM quads: {len(quads)}")

    return electrodes, quads



def build_quadrupoles(freq, rhoa_matrix, phia_matrix, shm_quads, electrodes):

    quads = []

    n_quads = min(len(shm_quads), len(phia_matrix))

    for i in range(n_quads):

        A, B, M, N = shm_quads[i]

        rho = rhoa_matrix[i]
        phi = phia_matrix[i]

        npts = min(len(freq), len(rho), len(phi))

        f = freq[:npts]
        rho = rho[:npts]
        phi = phi[:npts]

        idx = np.argsort(f)
        f = f[idx]
        rho = rho[idx]
        phi = phi[idx]

        Ax = electrodes[A][0]
        Bx = electrodes[B][0]
        Mx = electrodes[M][0]
        Nx = electrodes[N][0]

        xAB = (Ax + Bx) / 2
        xMN = (Mx + Nx) / 2

        x = (xAB + xMN) / 2
        z = abs(xMN - xAB) / 2

        quads.append({
            "freq": f,
            "rho": rho,
            "phi": phi,
            "x": x,
            "z": z
        })

    log(f"Quadrupoles built: {len(quads)}")
    return quads


def bandpass_filter(quads, fmin=2, fmax=100):

    filtered = []

    for q in quads:

        f, rho, phi = [], [], []

        for fi, ri, pi in zip(q["freq"], q["rho"], q["phi"]):

            if fi < fmin or fi > fmax:
                continue

            f.append(fi)
            rho.append(ri)
            phi.append(pi)

        if len(f) >= 5:
            new_q = q.copy()
            new_q["freq"] = np.array(f)
            new_q["rho"] = np.array(rho)
            new_q["phi"] = np.array(phi)
            filtered.append(new_q)

    log(f"After bandpass: {len(filtered)}")
    return filtered


def cole_cole_phase(freq, m, tau, c):
    omega = 2 * np.pi * freq
    iwt = (1j * omega * tau) ** c
    rho_complex = 1 + m / (1 + iwt)
    return np.angle(rho_complex)


def fit_cole_cole(freq, phi):

    phi = np.deg2rad(phi)
    phi = -np.abs(phi)

    if np.max(np.abs(phi)) < 1e-5:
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

        model = cole_cole_phase(freq, *popt)
        rmse = np.sqrt(np.mean((phi - model)**2))

        if rmse > 0.005:
            return None

        return popt, phi, model

    except:
        return None


def run_cole_cole(quads):

    def safe(val, default):
        if not np.isfinite(val):
            return default
        return val

    results = []
    all_data = []
    all_model = []

    for q in quads:

        out = fit_cole_cole(q["freq"], q["phi"])

        if out is None:
    
            phi = np.deg2rad(q["phi"])
            phi = -np.abs(phi)

            if len(phi) < 3:
                continue

            m = np.clip(np.max(phi) - np.min(phi), 0.001, 0.2)
            peak_idx = np.argmax(np.abs(phi))
            tau = 1 / (q["freq"][peak_idx] + 1e-6)
            c = 0.6

        else:
            params, phi, model = out
            m, tau, c = params
            all_data.extend(phi)
            all_model.extend(model)

        m = safe(m, 0.01)
        tau = safe(tau, 0.01)
        c = safe(c, 0.6)

        results.append({
            "x": q["x"],
            "z": q["z"],
            "m": m,
            "tau": tau,
            "c": c
        })

    log(f"Fitted quads (including fallback): {len(results)}")

    return results, np.array(all_data), np.array(all_model)


def compute_derived_parameters(results):

    D = 1e-9
    derived = []


    m_vals = np.array([r["m"] for r in results])
    tau_vals = np.array([r["tau"] for r in results])

    m_vals = m_vals[np.isfinite(m_vals)]
    tau_vals = tau_vals[np.isfinite(tau_vals)]

    m_max = np.max(m_vals) if len(m_vals) > 0 else 1e-6
    tau_max = np.max(tau_vals) if len(tau_vals) > 0 else 1e-6

    if m_max <= 0:
        m_max = 1e-6
    if tau_max <= 0:
        tau_max = 1e-6

    for r in results:

        m = r["m"]
        tau = r["tau"]
        c = r["c"]

        if not np.isfinite(m): m = 0.01
        if not np.isfinite(tau): tau = 0.01

        pore_radius = np.sqrt(D * tau)
        grain_size = 2 * pore_radius

        m_norm = m / (m_max + 1e-6)
        tau_norm = tau / (tau_max + 1e-6)

        porosity = 0.1 + 0.5 * (0.6 * tau_norm + 0.4 * m_norm)
        porosity = np.clip(porosity, 0.05, 0.6)

        if not np.isfinite(porosity):
            porosity = 0.1


        hydraulic_K = pore_radius**2

        derived.append({
            "x": r["x"],
            "z": r["z"],
            "grain_size": grain_size,
            "porosity": porosity,
            "K": hydraulic_K,
            "m": m,
            "tau": tau,
            "c": c
        })

    print("[DEBUG] Derived parameters computed:", len(derived))

    return derived

def plot_interpolated(results, key="m"):

    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.interpolate import Rbf
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    x = np.array([r["x"] for r in results])
    z = np.array([r["z"] for r in results])
    v = np.array([r[key] for r in results])

    mask_valid = np.isfinite(x) & np.isfinite(z) & np.isfinite(v)
    x, z, v = x[mask_valid], z[mask_valid], v[mask_valid]

    print(f"[DEBUG] Clean points: {len(v)}")

    if len(v) < 10:
        return

    xi = np.linspace(min(x), max(x), 400)
    zi = np.linspace(min(z), max(z), 200)
    Xi, Zi = np.meshgrid(xi, zi)


    rbf = Rbf(x, z, v, function='multiquadric', smooth=3.0)
    Vi = rbf(Xi, Zi)

    Vi = gaussian_filter(Vi, sigma=1.0)

    tree = cKDTree(np.c_[x, z])

    dist, _ = tree.query(np.c_[Xi.flatten(), Zi.flatten()], k=1)
    dist = dist.reshape(Xi.shape)

    dx = np.median(np.diff(np.sort(x)))
    dz = np.median(np.diff(np.sort(z)))

    if not np.isfinite(dx) or dx == 0:
        dx = (max(x) - min(x)) / 50

    if not np.isfinite(dz) or dz == 0:
        dz = (max(z) - min(z)) / 50

    threshold = 2.2 * max(dx, dz)


    margin = threshold * 0.5

    mask_core = dist < threshold
    mask_soft = (dist >= threshold) & (dist < threshold + margin)


    Vi[~mask_core] = np.nan

    Vi[mask_soft] *= (1 - (dist[mask_soft] - threshold) / margin)

   

    vmin = np.percentile(v, 2)
    vmax = np.percentile(v, 98)
    Vi = np.clip(Vi, vmin, vmax)

    print("[DEBUG] Vi stats:",
          np.nanmin(Vi), np.nanmax(Vi))

    plt.figure(figsize=(12,4))

    levels = np.linspace(vmin, vmax, 60)
    im = plt.contourf(Xi, Zi, Vi, levels=levels, cmap="turbo")

    plt.scatter(x, z, c='k', s=6, alpha=0.5)

    plt.gca().invert_yaxis()
    plt.colorbar(im, label=key)

    plt.xlabel("Distance (m)")
    plt.ylabel("Pseudo-depth")
    plt.title(f"{key} pseudosection (smooth + boundary masked)")

    plt.tight_layout()
    plt.show()

def plot_global_fit(data, model):

    plt.figure(figsize=(6,6))

    plt.scatter(data, model, alpha=0.3)

    mn = min(data.min(), model.min())
    mx = max(data.max(), model.max())

    plt.plot([mn, mx], [mn, mx], 'r--')

    plt.xlabel("Observed")
    plt.ylabel("Model")
    plt.title("Global Cole–Cole Fit")

    plt.grid()
    plt.show()


freq, phia = load_matrix("IP5_SIP256C.phia")
_, rhoa = load_matrix("IP5_SIP256C.rhoa")

electrodes, shm_quads = parse_shm("IP5_SIP256C.shm")

quads = build_quadrupoles(freq, rhoa, phia, shm_quads, electrodes)

#quads = bandpass_filter(quads, 2, 100)

results, data, model = run_cole_cole(quads)

plot_interpolated(results, "m")
plot_interpolated(results, "tau")
plot_interpolated(results, "c")

plot_global_fit(data, model)

print("R² =", r2_score(data, model))
def plot_rho_spectra(quads, n_show=20):

    plt.figure(figsize=(7,5))

    for q in quads[:n_show]:

        f = np.array(q["freq"])
        rho = np.array(q["rho"])

        if len(f) < 5:
            continue

    
        rho = rho / rho[0]

        plt.loglog(f, rho, alpha=0.6)

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Normalized Resistivity (ρ / ρ₀)")
    plt.title("Resistivity Spectra")

    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.show()
def plot_phase_spectra_deg(quads, n_show=20):

    plt.figure(figsize=(7,5))

    for q in quads[:n_show]:

        f = np.array(q["freq"])
        phi = np.array(q["phi"])

        if len(f) < 5:
            continue

        phi = -np.abs(phi)

        phi_deg = np.rad2deg(phi)

        phi_deg = phi_deg - phi_deg[0]

        plt.semilogx(f, phi_deg, alpha=0.7)

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase (degrees)")
    plt.title("Phase Spectra (SIP convention)")

    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.show()
plot_rho_spectra(quads)
plot_phase_spectra_deg(quads)
def plot_quad_fits(quads, n_show=6):

    plt.figure(figsize=(12,6))

    count = 0

    for i, q in enumerate(quads):

        if count >= n_show:
            break

        out = fit_cole_cole(q["freq"], q["phi"])
        if out is None:
            continue

        params, phi_obs, phi_model = out
        m, tau, c = params

        f = q["freq"]

        phi_obs_deg = np.rad2deg(phi_obs)
        phi_model_deg = np.rad2deg(phi_model)

        plt.subplot(2, 3, count+1)

        plt.semilogx(f, phi_obs_deg, 'o', label="Data")
        plt.semilogx(f, phi_model_deg, '-', label="Fit")

        plt.title(f"Quad {i}\nm={m:.3f}, τ={tau:.3f}, c={c:.2f}")
        plt.xlabel("Hz")
        plt.ylabel("Phase (°)")
        plt.grid(True)

        if count == 0:
            plt.legend()

        count += 1

    plt.tight_layout()
    plt.show()

plot_quad_fits(quads)
derived = compute_derived_parameters(results)

plot_interpolated(derived, "grain_size")
plot_interpolated(derived, "porosity")
plot_interpolated(derived, "K")