"""Initial cloud presets in physical units.

Each preset returns positions [AU], velocities [km/s], a per-particle mass
[M_sun], the suggested box size [AU] and metadata.  Parameters are physical
(mass in M_sun, temperature in K, beta = rotational / gravitational energy,
Mach number of turbulence, perturbation amplitude, metallicity).
"""
import numpy as np
from .constants import G, k_B, m_H, M_sun, AU, pc

MU0 = 2.33                         # molecular gas mean molecular weight


def cs_kms(T, mu=MU0):
    return np.sqrt(k_B * T / (mu * m_H)) / 1e5


def _lane_emden_isothermal(xi_max, n=20000):
    """Isothermal Lane-Emden: psi'' + 2/xi psi' = exp(-psi)."""
    xi = np.linspace(1e-6, xi_max, n)
    psi = np.zeros(n); dpsi = np.zeros(n)
    psi[0] = xi[0] ** 2 / 6; dpsi[0] = xi[0] / 3
    h = xi[1] - xi[0]
    for i in range(n - 1):                      # RK2 is plenty at this resolution
        def f(x, p, dp):
            return dp, np.exp(-p) - 2 * dp / x
        k1 = f(xi[i], psi[i], dpsi[i])
        k2 = f(xi[i] + h, psi[i] + h * k1[0], dpsi[i] + h * k1[1])
        psi[i + 1] = psi[i] + 0.5 * h * (k1[0] + k2[0])
        dpsi[i + 1] = dpsi[i] + 0.5 * h * (k1[1] + k2[1])
    return xi, psi, dpsi


def _sample_radial(r_grid, m_enc, n, rng):
    u = rng.random(n) * m_enc[-1]
    r = np.interp(u, m_enc, r_grid)
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    return d * r[:, None]


def _rotate(x, v, beta, M_tot, R):
    """Solid-body rotation about z with E_rot/|E_grav| = beta (uniform-sphere estimate)."""
    if beta <= 0:
        return v
    Eg = 0.6 * G * (M_tot * M_sun) ** 2 / (R * AU)
    I = 0.4 * M_tot * M_sun * (R * AU) ** 2
    Om = np.sqrt(2 * beta * Eg / I)            # rad/s
    xc = x * AU
    vrot = np.stack([-Om * xc[:, 1], Om * xc[:, 0], np.zeros(len(x))], 1) / 1e5
    return v + vrot


def _turbulence(x, mach, cs, rng, kmin=1, kmax=8, slope=-4.0, L=None):
    """Gaussian random velocity field with P(k) ~ k^slope, sampled at particle
    positions by summing Fourier modes; rescaled to rms = mach * cs."""
    if mach <= 0:
        return np.zeros_like(x)
    L = L or 2 * np.abs(x).max()
    v = np.zeros_like(x)
    modes = 0
    for kx in range(-kmax, kmax + 1):
        for ky in range(-kmax, kmax + 1):
            for kz in range(0, kmax + 1):
                k = np.sqrt(kx * kx + ky * ky + kz * kz)
                if k < kmin or k > kmax:
                    continue
                kv = 2 * np.pi * np.array([kx, ky, kz]) / L
                amp = k ** (slope / 2 - 1)            # 3D: P(k) d^3k
                a = rng.normal(size=3) * amp; ph = rng.random() * 2 * np.pi
                a -= kv * a.dot(kv) / kv.dot(kv)      # solenoidal
                v += np.cos(x @ kv + ph)[:, None] * a[None, :]
                modes += 1
    v -= v.mean(0)
    v *= mach * cs / np.sqrt((v ** 2).sum(1).mean())
    return v


def bonnor_ebert(n, mass=1.0, T=10.0, xi_max=6.9, overdensity=1.1, beta=0.0, mach=0.0, seed=0):
    rng = np.random.default_rng(seed)
    xi, psi, dpsi = _lane_emden_isothermal(xi_max)
    cs = cs_kms(T) * 1e5
    m_dimless = xi[-1] ** 2 * dpsi[-1]
    rho_c = (cs ** 3 * m_dimless / (mass * M_sun)) ** 2 / (4 * np.pi * G ** 3)
    rho_c *= overdensity ** 2                       # same mass, squeezed: unstable
    a = cs / np.sqrt(4 * np.pi * G * rho_c)
    r = xi * a / AU
    menc = xi ** 2 * dpsi
    x = _sample_radial(r, menc, n, rng)
    R = r[-1]
    v = _turbulence(x, mach, cs / 1e5, rng)
    v = _rotate(x, v, beta, mass, R)
    return dict(x=x, v=v, m=np.full(n, mass / n), L=3.2 * R, R=R, T=T, rho_c=rho_c,
                info=f"Bonnor-Ebert sphere {mass} M_sun, T={T} K, xi_max={xi_max}, R={R:.0f} AU, "
                     f"rho_c={rho_c:.2e} g/cm^3")


def singular_isothermal(n, mass=1.0, T=10.0, beta=0.0, seed=0):
    rng = np.random.default_rng(seed)
    cs = cs_kms(T) * 1e5
    R = G * mass * M_sun / (2 * cs ** 2) / AU
    rr = np.linspace(R * 1e-3, R, 2000); menc = rr              # M(r) ~ r
    x = _sample_radial(rr, menc, n, rng)
    v = _rotate(x, np.zeros_like(x), beta, mass, R)
    return dict(x=x, v=v, m=np.full(n, mass / n), L=3.0 * R, R=R, T=T,
                info=f"singular isothermal sphere {mass} M_sun, R={R:.0f} AU")


def rotating_m2(n, mass=1.0, T=10.0, alpha=0.26, beta=0.16, amp=0.1, seed=0):
    """Boss & Bodenheimer test: uniform sphere, thermal/grav energy ratio alpha,
    rotation beta, density perturbation 1 + amp cos(2 phi)."""
    rng = np.random.default_rng(seed)
    cs = cs_kms(T) * 1e5
    # alpha = (3/2) M cs^2 / (3/5 G M^2 / R)  ->  R
    R = alpha * 0.6 * G * mass * M_sun / (1.5 * cs ** 2) / AU
    pts = []
    while sum(len(p) for p in pts) < n:
        p = rng.uniform(-1, 1, (2 * n, 3)); p = p[(p ** 2).sum(1) < 1]
        ph = np.arctan2(p[:, 1], p[:, 0])
        keep = rng.random(len(p)) * (1 + amp) < 1 + amp * np.cos(2 * ph)
        pts.append(p[keep])
    x = np.concatenate(pts)[:n] * R
    v = _rotate(x, np.zeros_like(x), beta, mass, R)
    return dict(x=x, v=v, m=np.full(n, mass / n), L=2.6 * R, R=R, T=T,
                info=f"rotating sphere with m=2 perturbation, {mass} M_sun, R={R:.0f} AU, beta={beta}")


def turbulent_core(n, mass=3.0, T=10.0, mach=2.0, beta=0.0, seed=0):
    d = bonnor_ebert(n, mass, T, xi_max=6.9, overdensity=1.2, beta=beta, mach=mach, seed=seed)
    d["info"] = f"turbulent core {mass} M_sun, Mach {mach}, R={d['R']:.0f} AU"
    return d


def massive_core(n, mass=30.0, T=20.0, beta=0.02, seed=0):
    d = bonnor_ebert(n, mass, T, xi_max=6.9, overdensity=1.15, beta=beta, seed=seed)
    d["info"] = f"massive core {mass} M_sun, T={T} K, R={d['R']:.0f} AU"
    return d


def colliding_clouds(n, mass=1.0, T=10.0, speed_kms=1.0, offset=0.3, seed=0):
    rng = np.random.default_rng(seed)
    h = bonnor_ebert(n // 2, mass / 2, T, xi_max=5.0, overdensity=1.0, seed=seed)
    R = h["R"]
    b = bonnor_ebert(n - n // 2, mass / 2, T, xi_max=5.0, overdensity=1.0, seed=seed + 1)
    xa = h["x"] + np.array([-1.2 * R, offset * R, 0]); xb = b["x"] + np.array([1.2 * R, -offset * R, 0])
    va = h["v"] + np.array([speed_kms / 2, 0, 0]); vb = b["v"] - np.array([speed_kms / 2, 0, 0])
    return dict(x=np.concatenate([xa, xb]), v=np.concatenate([va, vb]), m=np.full(n, mass / n),
                L=6.0 * R, R=2.4 * R, T=T, info=f"colliding clouds 2 x {mass/2} M_sun at {speed_kms} km/s")


def filament(n, line_mass_ratio=1.5, length_pc=0.3, T=10.0, seed=0):
    """Cylinder with a Gaussian-ish radial profile; line mass in units of the
    isothermal critical value 2 cs^2 / G."""
    rng = np.random.default_rng(seed)
    cs = cs_kms(T) * 1e5
    mlin = line_mass_ratio * 2 * cs ** 2 / G                 # g/cm
    Lz = length_pc * pc
    mass = mlin * Lz / M_sun
    H = cs / np.sqrt(np.pi * G * 1e-19)                       # rough width
    rr = np.abs(rng.normal(0, 1, n)) * 0.0 + np.sqrt(-2 * np.log(rng.random(n))) * H / 3
    ph = rng.random(n) * 2 * np.pi
    z = (rng.random(n) - 0.5) * Lz
    z += 0.05 * Lz / (2 * np.pi) * np.sin(2 * np.pi * z / Lz * 4)   # seed fragmentation
    x = np.stack([rr * np.cos(ph), rr * np.sin(ph), z], 1) / AU
    return dict(x=x, v=np.zeros_like(x), m=np.full(n, mass / n), L=1.1 * Lz / AU, R=Lz / 2 / AU, T=T,
                info=f"filament {mass:.1f} M_sun, line mass {line_mass_ratio} x critical")


def primordial(n, mass=1000.0, T=200.0, beta=0.02, seed=0):
    d = bonnor_ebert(n, mass, T, xi_max=6.9, overdensity=1.1, beta=beta, seed=seed)
    d["Z"] = 0.0
    d["info"] = (f"primordial cloud {mass} M_sun, T={T} K, Z=0 (no dust; note: H2 line cooling of "
                 f"metal-free gas is not yet modelled)")
    return d


PRESETS = dict(bonnor_ebert=bonnor_ebert, singular_isothermal=singular_isothermal, rotating_m2=rotating_m2,
               turbulent_core=turbulent_core, massive_core=massive_core, colliding_clouds=colliding_clouds,
               filament=filament, primordial=primordial)
