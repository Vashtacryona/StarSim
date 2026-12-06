# Emergent centre of a run against theory (test/plot only; starsim/ is not changed).
#   python tools/plot_theory.py runs/fhc_100k [--out runs/fhc_100k/theory.png] [--every 1]
# Emergent: from the snapshots - the header's centre (rho_max, T_c) and, from the particles,
# the mass-weighted mean over the NC densest particles (default 64, about one SPH kernel):
# rho, T, H2 fraction f2, ionised fraction fi.  In the run, pressure, temperature and
# composition come out of particle collisions and the chemistry rates; nothing below is
# imposed on it.
# Theory (starsim/microphysics.py reference EOS: ideal gas of H2 (rotation, vibration), H,
# H+, e, He in chemical equilibrium (Saha / dissociation); not used by the particles):
#   (a) T_c(rho_c): isothermal 10 K; barotropic fit T = 8 [1 + (rho/1e-13)^0.4] K (gamma 7/5,
#       Masunaga & Inutsuka 2000 style); equilibrium adiabats started from the emergent
#       centre at rho = 1e-13 and at the start of the second collapse (T_c = 2000 K)
#   (b) d lnT / d ln rho: emergent (fit in 0.25-dex bins) vs the isentropic slope of the EOS
#       at the emergent (rho_c, T_c)
#   (c) Gamma_1 of the EOS at the emergent centre, with 4/3 (below: no hydrostatic support)
#   (d, e) f2 and fi of the densest particles vs equilibrium at their (rho, T)
#   (f) time to the end of the run vs the free-fall time sqrt(3 pi / (32 G rho_c))
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
import argparse, glob, json, struct
import numpy as np
from starsim import microphysics as mp
from starsim.constants import G, yr

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--out", default=None)
ap.add_argument("--every", type=int, default=1, help="read every n-th snapshot's particles")
ap.add_argument("--nc", type=int, default=64, help="densest particles averaged for the centre")
a = ap.parse_args()


def read(f, names):
    with open(f, "rb") as fh:
        b = fh.read(8); n = struct.unpack("<I", b[4:8])[0]
        hd = json.loads(fh.read(n)); base = 8 + n
        out = {}
        for ar in hd["arrays"]:
            if ar["name"] in names:
                fh.seek(base + ar["offset"])
                cnt = int(np.prod(ar["shape"]))
                out[ar["name"]] = np.frombuffer(fh.read(cnt * np.dtype(ar["dtype"]).itemsize),
                                                ar["dtype"]).reshape(ar["shape"]).astype(np.float64)
    return hd, out


files = sorted(glob.glob(_o.path.join(a.run, "snapshots", "*.ssnp")))
H = []      # header centre
C = []      # particle centre
for i, f in enumerate(files):
    need = ("m", "rho", "T", "f2", "fi") if i % a.every == 0 or i == len(files) - 1 else ()
    hd, ar = read(f, need)
    d = hd["diag"]
    H.append((hd["t_yr"], d["rho_max"], d["T_c"], d.get("fc_M", 0.0)))
    if need and "rho" in ar:
        k = np.argsort(ar["rho"])[-a.nc:]
        w = ar["m"][k]
        C.append((hd["t_yr"],) + tuple(float((w * ar[q][k]).sum() / w.sum()) for q in ("rho", "T", "f2", "fi")))
H = np.array(sorted(H)); C = np.array(sorted(C))
t, rc, Tc = H[:, 0], H[:, 1], H[:, 2]
ok = Tc > 0
t, rc, Tc = t[ok], rc[ok], Tc[ok]
print(f"{len(files)} snapshots; centre from {len(C)} of them; rho_c {rc.min():.2e} .. {rc.max():.2e}")


def slope_s(rho, T):
    """(d lnT / d ln rho) at constant entropy, equilibrium EOS"""
    e = 1e-4
    P0, u0, _, _ = mp.eos_state(rho, T)
    _, ur, _, _ = mp.eos_state(rho * (1 + e), T)
    _, ut, _, _ = mp.eos_state(rho, T * (1 + e))
    u_r = (ur - u0) / (rho * e); u_T = (ut - u0) / (T * e)
    return (P0 / rho ** 2 - u_r) / u_T * rho / T


def adiabat(r0, T0, r1, n=500):
    lr = np.linspace(np.log(r0), np.log(r1), n); lT = np.empty(n); lT[0] = np.log(T0)
    for i in range(n - 1):                                  # RK2 in ln rho
        h = lr[i + 1] - lr[i]
        k1 = float(np.ravel(slope_s(np.array([np.exp(lr[i])]), np.array([np.exp(lT[i])])))[0])
        k2 = float(np.ravel(slope_s(np.array([np.exp(lr[i + 1])]), np.array([np.exp(lT[i] + h * k1)])))[0])
        lT[i + 1] = lT[i] + 0.5 * h * (k1 + k2)
    return np.exp(lr), np.exp(lT)


def at(rho_star):
    i = int(np.searchsorted(rc, rho_star)) if np.all(np.diff(rc) >= 0) else int(np.argmin(np.abs(np.log(rc / rho_star))))
    return rc[min(i, len(rc) - 1)], Tc[min(i, len(rc) - 1)]


# monotone envelope of the centre (rho_c can dip briefly when the peak moves)
order = np.argsort(t)
rmax = np.maximum.accumulate(rc[order])
r_A, T_A = at(1e-13)
i2 = np.argmax(Tc >= 2000.0) if (Tc >= 2000.0).any() else None
rend = rc.max() * 3
ad1 = adiabat(r_A, T_A, rend)
ad2 = adiabat(rc[i2], Tc[i2], rend) if i2 is not None else None

# emergent slope in 0.25-dex bins (opaque phase on)
lb = np.arange(np.floor(np.log10(1e-14) * 4) / 4, np.log10(rc.max()) + 0.25, 0.25)
bs, bx = [], []
for lo, hi in zip(lb[:-1], lb[1:]):
    m = (np.log10(rc) >= lo) & (np.log10(rc) < hi)
    if m.sum() >= 3:
        p = np.polyfit(np.log(rc[m]), np.log(Tc[m]), 1)
        bs.append(p[0]); bx.append(10 ** (0.5 * (lo + hi)))
bs, bx = np.array(bs), np.array(bx)
op = rc > 1e-14
th_slope = slope_s(rc[op], Tc[op])
G1 = mp.gamma1(rc[op], Tc[op])
f2e, fie = mp.equilibrium_fractions(C[:, 1], C[:, 2]) if len(C) else (None, None)
tend = t.max()
tff = np.sqrt(3 * np.pi / (32 * G * rc)) / yr

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 2, figsize=(13, 15))
E = dict(color="k", lw=2.0, label="emergent (run centre)")
# (a)
x = ax[0, 0]
x.loglog(rc, Tc, **E)
rr = np.logspace(np.log10(rc.min()), np.log10(rend), 300)
x.loglog(rr, np.full_like(rr, 10.0), ":", color="0.5", label="isothermal 10 K")
x.loglog(rr, 8 * (1 + (rr / 1e-13) ** 0.4), "--", color="tab:blue", label=r"barotropic fit $8[1+(\rho/10^{-13})^{0.4}]$ K ($\gamma$=7/5)")
x.loglog(*ad1, color="tab:red", label=f"equilibrium adiabat from the centre at {r_A:.1e}")
if ad2 is not None:
    x.loglog(*ad2, color="tab:orange", label=f"equilibrium adiabat from T_c = 2000 K ({rc[i2]:.1e})")
x.axhline(2000, color="0.7", lw=0.8); x.text(rc.min() * 2, 2300, "H2 dissociation", color="0.4", fontsize=8)
x.set_xlabel(r"$\rho_c$ [g/cm$^3$]"); x.set_ylabel(r"$T_c$ [K]"); x.set_title("(a) central temperature vs density")
x.legend(fontsize=8, loc="upper left"); x.grid(alpha=0.3, which="both")
# (b)
x = ax[0, 1]
x.semilogx(bx, bs, "o-", color="k", ms=4, label="emergent slope (0.25-dex bins)")
x.semilogx(rc[op], th_slope, ".", color="tab:red", ms=2, label="isentropic slope of the EOS at the emergent centre")
for v, lab in ((2 / 3, r"$\gamma$=5/3"), (0.4, r"$\gamma$=7/5"), (1 / 3, r"$\gamma$=4/3"), (0.0, "isothermal")):
    x.axhline(v, color="0.6", lw=0.8, ls="--"); x.text(1.2e-14, v + 0.01, lab, fontsize=8, color="0.4")
x.set_xlim(1e-14, rend); x.set_ylim(-0.1, 0.8)
x.set_xlabel(r"$\rho_c$ [g/cm$^3$]"); x.set_ylabel(r"$d\ln T_c / d\ln\rho_c$"); x.set_title("(b) compression heating: slope")
x.legend(fontsize=8); x.grid(alpha=0.3, which="both")
# (c)
x = ax[1, 0]
x.semilogx(rc[op], G1, color="tab:red", lw=1.5, label=r"$\Gamma_1$ of the equilibrium EOS at the emergent centre")
x.axhline(4 / 3, color="k", ls="--", lw=1); x.text(1.2e-14, 4 / 3 + 0.01, r"4/3: below it no hydrostatic support", fontsize=8)
x.set_xlabel(r"$\rho_c$ [g/cm$^3$]"); x.set_ylabel(r"$\Gamma_1$"); x.set_xlim(1e-14, rend)
x.set_title(r"(c) stability: $\Gamma_1$ at the centre"); x.legend(fontsize=8); x.grid(alpha=0.3, which="both")
# (d, e)
if len(C):
    x = ax[1, 1]
    x.semilogx(C[:, 1], C[:, 3], "k.-", ms=3, label=f"emergent: {a.nc} densest particles")
    x.semilogx(C[:, 1], f2e, color="tab:red", label="equilibrium at their (rho, T)")
    x.set_xlabel(r"$\rho$ (densest particles) [g/cm$^3$]"); x.set_ylabel("fraction of H in H2")
    x.set_xlim(1e-12, rend); x.set_title("(d) H2 dissociation"); x.legend(fontsize=8); x.grid(alpha=0.3, which="both")
    x = ax[2, 0]
    m = C[:, 1] > 1e-10
    x.loglog(C[m, 1], np.maximum(C[m, 4], 1e-8), "k.-", ms=3, label=f"emergent: {a.nc} densest particles")
    x.loglog(C[m, 1], np.maximum(fie[m], 1e-8), color="tab:red", label="Saha equilibrium at their (rho, T)")
    x.set_xlabel(r"$\rho$ (densest particles) [g/cm$^3$]"); x.set_ylabel("ionised fraction of H")
    x.set_ylim(1e-8, 1.5); x.set_title("(e) ionisation (stored as float16: below ~6e-8 not resolved)")
    x.legend(fontsize=8); x.grid(alpha=0.3, which="both")
# (f)
x = ax[2, 1]
dt_end = tend - t
mm = dt_end > 0
x.loglog(rc[mm], dt_end[mm], **E)
x.loglog(rc, tff, "--", color="tab:blue", label=r"free-fall time $\sqrt{3\pi/32G\rho_c}$")
x.set_xlabel(r"$\rho_c$ [g/cm$^3$]"); x.set_ylabel("time [yr]")
x.set_title("(f) time left to the end of the run vs free-fall time")
x.legend(fontsize=8); x.grid(alpha=0.3, which="both")
fig.suptitle(f"{_o.path.basename(_o.path.normpath(a.run))}: emergent centre vs theory "
             f"(theory = reference equilibrium EOS, starsim/microphysics.py)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.98))
out = a.out or _o.path.join(a.run, "theory.png")
fig.savefig(out, dpi=110)
print("wrote", out)
# numbers for the notes
for r_ in (1e-12, 1e-10, 1e-9, 1e-8, 3e-8, 1e-7, 1e-5, 1e-3):
    if rc.min() < r_ < rc.max():
        i = int(np.argmin(np.abs(np.log(rc / r_))))
        Ta1 = np.interp(np.log(rc[i]), np.log(ad1[0]), ad1[1])
        print(f"rho_c {rc[i]:.2e}: T_c {Tc[i]:7.0f} K, barotropic {8 * (1 + (rc[i] / 1e-13) ** 0.4):7.0f}, "
              f"adiabat from 1e-13 {Ta1:7.0f}, Gamma1 {float(np.ravel(mp.gamma1(np.array([rc[i]]), np.array([Tc[i]])))[0]):.3f}, "
              f"time to end {tend - t[i]:9.2f} yr, t_ff {tff[i]:8.2f} yr")
if len(C):
    for j in np.linspace(0, len(C) - 1, 12).astype(int):
        print(f"densest: rho {C[j, 1]:.2e} T {C[j, 2]:7.0f}  f2 {C[j, 3]:.3f} (eq {f2e[j]:.3f})  fi {C[j, 4]:.2e} (eq {fie[j]:.2e})")
