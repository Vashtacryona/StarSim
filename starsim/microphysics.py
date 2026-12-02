"""Microphysics inputs: the quantum-mechanical and atomic data the particle
model is built on, plus reference (textbook) equilibrium curves used only to
CHECK what the particle simulation produces.

Inputs (allowed to be non-emergent, per the design):
  * H2 rotational/vibrational level structure -> partition functions, internal
    energy and heat capacity of one molecule as a function of temperature
  * dissociation / ionisation energies and statistical weights -> equilibrium
    constants (Saha form) used to set reverse reaction rates by detailed balance
  * forward reaction rate coefficients
  * opacities, molecular line cooling, gas-dust coupling, cosmic-ray heating

Everything here is plain numpy; the GPU code samples these through tables.
All quantities cgs unless noted.  Composition: H mass fraction X, helium Y
(kept neutral in this version), metals Z (only enter opacities / cooling).
"""
import numpy as np
from .constants import (k_B, h, m_H, m_e, eV, D_H2, chi_H, theta_rot, theta_vib,
                        a_rad, c, sigma_SB, X_DEF, Y_DEF, Z_DEF)

# ---------------------------------------------------------------------------
# H2 internal structure
# ---------------------------------------------------------------------------
_J = np.arange(0, 40)
_EJ = _J * (_J + 1) * theta_rot          # in K
_gJ_para = np.where(_J % 2 == 0, 2 * _J + 1, 0)       # nuclear singlet, even J
_gJ_ortho = np.where(_J % 2 == 1, 3 * (2 * _J + 1), 0)  # nuclear triplet, odd J


def _rot_stats(T, mode):
    """Return (Z_rot, <E_rot>/k [K]) per molecule.

    mode 'equilibrium': ortho/para in thermal equilibrium (nuclear-spin weights
    included in Z).  mode 'frozen': fixed 3:1 ortho:para mixture, the usual
    choice for collapse calculations because conversion is slow.
    """
    T = np.atleast_1d(np.asarray(T, float))[:, None]
    b = np.exp(-_EJ[None, :] / T)
    if mode == "equilibrium":
        g = _gJ_para + _gJ_ortho
        Z = (g * b).sum(1)
        E = (g * _EJ * b).sum(1) / Z
        return Z, E
    Zp = (_gJ_para * b).sum(1); Zo = (_gJ_ortho * b).sum(1)
    Ep = (_gJ_para * _EJ * b).sum(1) / Zp
    Eo = (_gJ_ortho * (_EJ - 2 * theta_rot) * b).sum(1) / Zo   # ortho energy from J=1
    # frozen 3:1 mixture: energies averaged with fixed weights; Z used only in
    # K_eq where we use the equilibrium form (dissociation is fast where it matters)
    E = 0.25 * Ep + 0.75 * Eo
    return Zp + Zo, E


def _vib_stats(T):
    T = np.atleast_1d(np.asarray(T, float))
    x = theta_vib / T
    Z = 1.0 / (1.0 - np.exp(-x))
    E = theta_vib / np.expm1(np.minimum(x, 700))   # K, measured from v=0
    return Z, E


def h2_internal_energy(T, ortho_para="frozen"):
    """Mean rotational+vibrational energy of one H2 molecule [erg]."""
    _, Er = _rot_stats(T, ortho_para)
    _, Ev = _vib_stats(T)
    return k_B * (Er + Ev)


# ---------------------------------------------------------------------------
# Equilibrium constants (detailed balance)
# ---------------------------------------------------------------------------
def K_diss(T):
    """n_H^2 / n_H2 [cm^-3] for H2 <-> 2H."""
    T = np.asarray(T, float)
    Zr, _ = _rot_stats(T, "equilibrium")
    Zv, _ = _vib_stats(T)
    tr = (np.pi * m_H * k_B * T / h**2) ** 1.5
    return tr * 16.0 / (Zr * Zv) * np.exp(-D_H2 / (k_B * T))


def K_ion(T):
    """n_e n_p / n_HI [cm^-3] for H <-> p + e (Saha)."""
    T = np.asarray(T, float)
    return (2 * np.pi * m_e * k_B * T / h**2) ** 1.5 * np.exp(-chi_H / (k_B * T))


# ---------------------------------------------------------------------------
# Forward rate coefficients (inputs).  Reverse rates follow from K_* above.
# ---------------------------------------------------------------------------
def k_rec3(T):
    """Three-body H2 formation H + H + M -> H2 + M [cm^6 s^-1]
    (Palla, Salpeter & Stahler 1983).  This is the input rate; the dissociation
    rate follows from detailed balance, k_diss = k_rec3 * K_diss."""
    T = np.asarray(T, float)
    return 5.5e-29 / T


def k_diss(T):
    """Collisional dissociation H2 + M -> 2H + M [cm^3 s^-1], by detailed balance."""
    return k_rec3(T) * K_diss(T)


def k_ion(T):
    """Collisional ionisation e + H -> p + 2e [cm^3 s^-1] (Cen 1992 fit)."""
    T = np.asarray(T, float)
    return 5.85e-11 * np.sqrt(T) * np.exp(-157809.1 / T) / (1.0 + np.sqrt(T / 1e5))


# ---------------------------------------------------------------------------
# Composition bookkeeping.  f2 = fraction of H nuclei in H2, fi = fraction ionised.
# ---------------------------------------------------------------------------
def particles_per_gram(f2, fi, X=X_DEF, Y=Y_DEF):
    nH = X / m_H
    return nH * (0.5 * f2 + (1 - f2 - fi) + 2 * fi) + Y / (4 * m_H)


def mu(f2, fi, X=X_DEF, Y=Y_DEF):
    return 1.0 / (m_H * particles_per_gram(f2, fi, X, Y))


def chem_energy(f2, fi, X=X_DEF):
    """Chemical energy per gram relative to fully molecular, neutral gas."""
    nH = X / m_H
    return nH * ((1 - f2 - fi) * 0.5 * D_H2 + fi * (0.5 * D_H2 + chi_H))


def internal_energy(T, f2, X=X_DEF, ortho_para="frozen"):
    """Rotational+vibrational energy per gram."""
    return X / m_H * 0.5 * f2 * h2_internal_energy(T, ortho_para)


def equilibrium_fractions(rho, T, X=X_DEF):
    """Saha / dissociation equilibrium (f2, fi) at density rho, temperature T."""
    rho = np.broadcast_to(np.asarray(rho, float), np.shape(T)).copy()
    T = np.asarray(T, float)
    nH = X * rho / m_H
    Kd, Ki = K_diss(T), K_ion(T)
    lo = np.full_like(T, -300.0); hi = np.log(nH)          # bisection on log n_HI
    for _ in range(200):
        mid = 0.5 * (lo + hi); a = np.exp(mid)
        f = a + 2 * a * a / np.maximum(Kd, 1e-300) + np.sqrt(Ki * a) - nH
        lo = np.where(f < 0, mid, lo); hi = np.where(f >= 0, mid, hi)
    a = np.exp(0.5 * (lo + hi))
    b = a * a / np.maximum(Kd, 1e-300); p = np.sqrt(Ki * a)
    return np.clip(2 * b / nH, 0, 1), np.clip(p / nH, 0, 1)


def eos_state(rho, T, X=X_DEF, Y=Y_DEF, ortho_para="frozen"):
    """Equilibrium P, total specific energy u and composition at (rho, T)."""
    f2, fi = equilibrium_fractions(rho, T, X)
    N = particles_per_gram(f2, fi, X, Y)
    P = N * rho * k_B * T
    u = 1.5 * N * k_B * T + internal_energy(T, f2, X, ortho_para) + chem_energy(f2, fi, X)
    return P, u, f2, fi


def gamma1(rho, T, X=X_DEF, Y=Y_DEF, ortho_para="frozen"):
    """Adiabatic index (dlnP/dln rho)_s of the equilibrium EOS (reference curve)."""
    e = 1e-4
    P0, u0, _, _ = eos_state(rho, T, X, Y, ortho_para)
    Pr, ur, _, _ = eos_state(rho * (1 + e), T, X, Y, ortho_para)
    Pt, ut, _, _ = eos_state(rho, T * (1 + e), X, Y, ortho_para)
    dlnP_dlnr = (np.log(Pr) - np.log(P0)) / np.log1p(e)
    dlnP_dlnT = (np.log(Pt) - np.log(P0)) / np.log1p(e)
    u_r = (ur - u0) / (rho * e); u_T = (ut - u0) / (T * e)
    dT_drho = (P0 / rho**2 - u_r) / u_T
    return dlnP_dlnr + dlnP_dlnT * dT_drho * rho / T


def T_from_u(rho, u, X=X_DEF, Y=Y_DEF, ortho_para="frozen"):
    """Invert u(rho, T) for the equilibrium EOS (bisection in log T)."""
    lo = np.full(np.shape(u), np.log(2.0)); hi = np.full(np.shape(u), np.log(1e8))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        _, um, _, _ = eos_state(rho, np.exp(mid), X, Y, ortho_para)
        lo = np.where(um < u, mid, lo); hi = np.where(um >= u, mid, hi)
    return np.exp(0.5 * (lo + hi))


# ---------------------------------------------------------------------------
# Opacity: one combined function for the whole run (Planck and Rosseland means)
# ---------------------------------------------------------------------------
def opacity(rho, T, Z=Z_DEF, X=X_DEF, kind="rosseland", T_sub=1500.0):
    """Combined grey opacity [cm^2/g].

    kappa = kappa_dust + kappa_mol + 1 / (1/kappa_H- + 1/(kappa_Kramers + kappa_es))
    Electron scattering is included only in the Rosseland (transport) mean:
    scattering does not emit, so it is left out of the Planck (absorption) mean.
    The molecular floor is larger in the Planck mean (line opacity).
    Fits are approximate solar-composition values; scaled linearly with Z.
    """
    rho = np.asarray(rho, float); T = np.asarray(T, float)
    zr = Z / 0.02
    sw = 1.0 / (1.0 + (T / 170.0) ** 10)          # ice-coated grains -> bare grains (Bell & Lin 1994)
    k_d = zr * (2e-4 * T**2 * sw + 0.1 * np.sqrt(T) * (1 - sw)) / (1.0 + (T / T_sub) ** 20)
    k_m = (2e-3 if kind == "rosseland" else 5e-2) * zr
    k_h = 2.5e-31 * zr * np.sqrt(rho) * T**9
    k_k = 4e25 * (1 + X) * (Z + 0.001) * rho * T**-3.5
    k_e = 0.2 * (1 + X) if kind == "rosseland" else 0.0
    return k_d + k_m + 1.0 / (1.0 / np.maximum(k_h, 1e-300) + 1.0 / (k_k + k_e + 1e-300))


# ---------------------------------------------------------------------------
# Heating and cooling (per unit volume, erg cm^-3 s^-1)
# ---------------------------------------------------------------------------
def line_cooling(rho, T, Z=Z_DEF, X=X_DEF, alpha0=4.0e-24, a=0.75, b=2.7, n_trap=1e6):
    """Molecular line cooling (CO, H2O, H2) in a parametric fit
    Lambda = alpha0 (n/1e4)^a (T/10 K)^b / (1 + (n/n_trap)^a).
    Defaults are calibrated so that cosmic-ray heating balances it near 10 K at
    n ~ 1e3-1e5 cm^-3; the last factor mimics line trapping at high density,
    where dust cooling takes over.  Approximate; exposed as parameters."""
    n = X * rho / m_H * 0.5
    return alpha0 * (Z / 0.02) * (n / 1e4) ** a * (T / 10.0) ** b / (1.0 + (n / n_trap) ** a)


def gas_dust_coupling(rho, Tg, Td, X=X_DEF):
    """Gas -> dust energy transfer (Goldsmith 2001 form)."""
    n = X * rho / m_H * 0.5
    return 2e-33 * n * n * (Tg - Td) * np.sqrt(np.maximum(Tg, 1.0) / 10.0)


def cosmic_ray_heating(rho, T, zeta=3e-17, Q_eV=10.0, X=X_DEF, Y=Y_DEF, sigma_att=96.0):
    """Cosmic-ray heating, attenuated by the local (Jeans-length) column density."""
    n = X * rho / m_H * 0.5
    cs2 = k_B * np.maximum(T, 3.0) / (2.33 * m_H)
    lam_J = np.sqrt(np.pi * cs2 / (6.674e-8 * rho))
    Sigma = rho * lam_J
    return zeta * Q_eV * eV * n * np.exp(-Sigma / sigma_att)


def dust_temperature(rho, Tg, E_rad, Z=Z_DEF, X=X_DEF, iters=60):
    """Dust temperature from dust energy balance (grains have negligible heat
    capacity): absorbed radiation + gas coupling = emission."""
    Td = np.maximum(np.asarray(Tg, float) * 0.5, 3.0)
    for _ in range(iters):
        kP = opacity(rho, Td, Z, X, "planck")
        f = rho * kP * c * (a_rad * Td**4 - E_rad) - gas_dust_coupling(rho, Tg, Td, X)
        # derivative (ignore kappa's T dependence for robustness)
        df = rho * kP * c * 4 * a_rad * Td**3 + 2e-33 * (X * rho / m_H * .5) ** 2 * np.sqrt(np.maximum(Tg, 1) / 10)
        Td = np.clip(Td - f / df, 2.7, 1e5)
    return Td


# ---------------------------------------------------------------------------
# Tables for the GPU code
# ---------------------------------------------------------------------------
def build_tables(n=512, T_min=2.0, T_max=1e8, ortho_para="frozen"):
    """Log-spaced tables in T of the per-molecule H2 internal energy (erg),
    ln K_diss, ln K_ion, ln k_rec3, ln k_ion."""
    T = np.geomspace(T_min, T_max, n)
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        return dict(
            logT0=np.log(T_min), dlogT=np.log(T_max / T_min) / (n - 1), n=n,
            E_h2=h2_internal_energy(T, ortho_para),
            lnKd=np.log(np.maximum(K_diss(T), 1e-300)),
            lnKi=np.log(np.maximum(K_ion(T), 1e-300)),
            lnkr=np.log(k_rec3(T)),
            lnki=np.log(np.maximum(k_ion(T), 1e-300)),
        )


if __name__ == "__main__":
    for T in [10, 50, 100, 300, 1000, 2000, 3000, 1e4, 1e5]:
        g = gamma1(1e-10, np.array([T]))[0]
        f2, fi = equilibrium_fractions(1e-10, np.array([T]))
        print(f"T={T:8.0f}  gamma1={g:.3f}  f_H2={f2[0]:.3f}  f_ion={fi[0]:.3e}  "
              f"kR={opacity(1e-10, T):.3e} kP={opacity(1e-10, T, kind='planck'):.3e}")
