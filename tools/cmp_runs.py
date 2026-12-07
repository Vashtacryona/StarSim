# Compare two (or more) runs of the same cloud through the first core and the second collapse
# (test/plot only; starsim/ is not changed).  Written 6 Dec 2026 for the particle-number study
# fhc_100k (100k) vs be_500k_5090 (500k), same settings otherwise.
#   python tools/cmp_runs.py runs/fhc_100k runs/be_500k_5090 [--out runs/cmp_100k_500k.png]
# From log.txt (every big step): t, rho_c, T_c, Etot, first-core M and R90.  Times are given
# from the moment rho_c first passes 1e-13 g/cm^3 (onset of the opaque phase), because the
# Bonnor-Ebert sphere starts collapsing from particle noise, so the absolute start differs.
# From the last snapshot whose rho_c is past 1e-3 (second core): radial profiles around the
# density peak (rho, T, enclosed mass) - compared at about the same time after rho_c first
# passed 1e-3.
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
import argparse, glob, json, re, struct
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+"); ap.add_argument("--out", default=None)
a = ap.parse_args()

NUM = r"([-+0-9.eE]+)"


def read_log(run):
    L = open(_o.path.join(run, "log.txt"), encoding="utf-8", errors="replace").read().splitlines()
    rows = []
    for i, s in enumerate(L):
        if not s.startswith("t="):
            continue
        g = lambda pat: float(re.search(pat, s).group(1))
        r = dict(t=g(r"t=" + NUM), step=g(r"step " + NUM), rho=g(r"rho_c=" + NUM), T=g(r"T_c=" + NUM),
                 E=g(r"Etot=" + NUM), lev=g(r"levels=" + NUM), n=g(r"n=" + NUM), M=np.nan, R=np.nan)
        if i + 1 < len(L) and "first core" in L[i + 1]:
            r["M"] = float(re.search(r"M=" + NUM, L[i + 1]).group(1))
            r["R"] = float(re.search(r"R90=" + NUM, L[i + 1]).group(1))
        rows.append(r)
    rows.sort(key=lambda r: r["step"])
    # a resumed run repeats some steps: keep the last line per step
    d = {}
    for r in rows:
        d[r["step"]] = r
    rows = [d[k] for k in sorted(d)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def first_pass(x, y, y0):
    """x at which y first reaches y0 (linear in log y)"""
    i = int(np.argmax(y >= y0))
    if y[i] < y0:
        return np.nan
    if i == 0:
        return x[0]
    f = (np.log(y0) - np.log(y[i - 1])) / (np.log(y[i]) - np.log(y[i - 1]))
    return x[i - 1] + f * (x[i] - x[i - 1])


def at_rho(D, key, r0):
    """value of D[key] on the first log line with rho_c >= r0"""
    i = int(np.argmax(D["rho"] >= r0))
    return D[key][i] if D["rho"][i] >= r0 else np.nan


def read_snap(f, names):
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


def profile(f, rbins):
    hd, p = read_snap(f, ("x", "m", "rho", "T"))
    k = np.argsort(p["rho"])[-64:]                       # centre: mass-weighted, 64 densest
    c = (p["x"][k] * p["m"][k, None]).sum(0) / p["m"][k].sum()
    r = np.sqrt(((p["x"] - c) ** 2).sum(1))
    o = np.argsort(r); r, m, rho, T = r[o], p["m"][o], p["rho"][o], p["T"][o]
    Menc = np.interp(rbins, r, np.cumsum(m))
    idx = np.digitize(r, rbins)
    rho_b = np.array([np.average(rho[idx == j], weights=m[idx == j]) if (idx == j).sum() >= 8 else np.nan
                      for j in range(1, len(rbins))])
    T_b = np.array([np.average(T[idx == j], weights=m[idx == j]) if (idx == j).sum() >= 8 else np.nan
                    for j in range(1, len(rbins))])
    nin = np.searchsorted(r, rbins)
    return hd, Menc, rho_b, T_b, nin


runs = [_o.path.normpath(r) for r in a.runs]
names = [_o.path.basename(r) for r in runs]
D = {nm: read_log(r) for nm, r in zip(names, runs)}

print("== milestones (times from rho_c = 1e-13; t_ff0 the same cloud) ==")
MS = {}
for nm in names:
    d = D[nm]
    t13 = first_pass(d["t"], d["rho"], 1e-13)
    tA = {r0: first_pass(d["t"], d["rho"], r0) - t13 for r0 in (1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)}
    tT = first_pass(d["t"], d["T"], 2000.0) - t13
    MS[nm] = dict(t13=t13, tA=tA, tT=tT)
    print(f"{nm}: particles {int(d['n'][0])} -> {int(d['n'][-1])}; rho_c = 1e-13 at t = {t13:.0f} yr; "
          f"last line rho_c {d['rho'][-1]:.2e}, levels {int(d['lev'][-1])}")
    print("   t - t(1e-13) [yr] at rho_c = " + "  ".join(f"{r0:.0e}: {v:8.2f}" for r0, v in tA.items()))
    print(f"   T_c reaches 2000 K at {tT:.2f} yr;  second collapse 1e-7 -> 1e-3: {tA[1e-3] - tA[1e-7]:.3f} yr, "
          f"1e-7 -> 1e-2: {tA[1e-2] - tA[1e-7]:.3f} yr")

print("\n== at fixed central density (first log line past it) ==")
print(f"{'rho_c':>8} " + "".join(f"| {nm:^40} " for nm in names))
print(f"{'':>8} " + "".join(f"| {'T_c [K]':>9} {'M_fc [Msun]':>11} {'R90 [AU]':>8} {'lev':>4}   " for nm in names))
for r0 in (1e-12, 1e-11, 1e-10, 3e-10, 1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
    s = f"{r0:8.0e} "
    for nm in names:
        d = D[nm]
        s += f"| {at_rho(d, 'T', r0):9.0f} {at_rho(d, 'M', r0):11.3e} {at_rho(d, 'R', r0):8.3f} {at_rho(d, 'lev', r0):4.0f}   "
    print(s)

print("\n== energy (Etot changes are numerical) ==")
for nm in names:
    d = D[nm]
    i13 = int(np.argmax(d["rho"] >= 1e-13)); i7 = int(np.argmax(d["rho"] >= 1e-7))
    i20 = int(np.argmax(d["lev"] >= 20)) if (d["lev"] >= 20).any() else len(d["t"]) - 1
    dE1 = d["E"][i7] - d["E"][i13]; ns1 = d["step"][i7] - d["step"][i13]
    print(f"{nm}: Etot {d['E'][0]:.4e} at start; {d['E'][i13]:.4e} at 1e-13; {d['E'][i7]:.4e} at 1e-7 "
          f"({dE1:+.2e} erg over {ns1:.0f} substeps = {dE1 / max(ns1, 1):+.1e} per substep); "
          f"{d['E'][i20]:.4e} at the 20-level cap; range after it {d['E'][i20:].min():.3e} .. {d['E'][i20:].max():.3e}")

# second core profiles at about the same delay after rho_c first passed 1e-3
print("\n== second core: profiles around the density peak ==")
rb = np.logspace(np.log10(2e-4), np.log10(0.6), 25)           # AU
P = {}
dly = []
for nm, run in zip(names, runs):
    t3 = MS[nm]["t13"] + MS[nm]["tA"][1e-3]
    files = sorted(glob.glob(_o.path.join(run, "snapshots", "*.ssnp")))
    hs = []
    for f in files[-40:]:
        with open(f, "rb") as fh:
            b = fh.read(8); n = struct.unpack("<I", b[4:8])[0]; hs.append((json.loads(fh.read(n))["t_yr"], f))
    dly.append(max(h[0] for h in hs) - t3)
    P[nm] = (t3, hs)
target = min(dly)                                               # the shorter of the two runs
for nm in names:
    t3, hs = P[nm]
    tt, f = min(hs, key=lambda h: abs((h[0] - t3) - target))
    hd, Menc, rho_b, T_b, nin = profile(f, rb)
    P[nm] = (tt - t3, Menc, rho_b, T_b, nin, hd["diag"]["rho_max"], hd["diag"]["T_c"], _o.path.basename(f))
    print(f"{nm}: {P[nm][7]}, {(tt - t3) * 365.25 * 24:.1f} h after rho_c passed 1e-3; header rho_c {P[nm][5]:.3e} T_c {P[nm][6]:.0f} K")
    for rr in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
        j = int(np.argmin(np.abs(rb - rr)))
        print(f"   M(<{rb[j]:.4f} AU) = {Menc[j]:.3e} M_sun, {nin[j]:6d} particles")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 2, figsize=(13, 14))
col = ["tab:blue", "tab:red", "tab:green", "tab:purple"]
for c, nm in zip(col, names):
    d = D[nm]; t13 = MS[nm]["t13"]; lab = f"{nm} ({int(d['n'][0]) // 1000}k)"
    ax[0, 0].loglog(d["rho"], d["T"], color=c, label=lab)
    m = d["t"] > t13 - 2000
    ax[0, 1].semilogy(d["t"][m] - t13, d["rho"][m], color=c, label=lab)
    ok = np.isfinite(d["M"])
    ax[1, 0].semilogx(d["rho"][ok], d["M"][ok], color=c, label=lab)
    ax[1, 1].loglog(d["rho"][ok], d["R"][ok], color=c, label=lab)
    dt, Menc, rho_b, T_b, nin, _, _, sn = P[nm]
    rm = np.sqrt(rb[1:] * rb[:-1])
    ax[2, 0].loglog(rm, rho_b, "o-", ms=3, color=c, label=f"{lab}, {sn}")
    x2 = ax[2, 1]
    x2.loglog(rb, Menc, color=c, label=f"{lab} M(<r)")
    x2.loglog(rm, T_b * 1e-6, "--", color=c, label=f"{lab} T(r) x 1e-6 K")
ax[0, 0].set(xlabel=r"$\rho_c$ [g/cm$^3$]", ylabel=r"$T_c$ [K]", title="(a) central temperature vs density")
ax[0, 1].set(xlabel="t - t(rho_c = 1e-13) [yr]", ylabel=r"$\rho_c$ [g/cm$^3$]", title="(b) central density vs time")
x = ax[0, 1]; ins = x.inset_axes([0.08, 0.45, 0.4, 0.5])
for c, nm in zip(col, names):
    d = D[nm]; t7 = MS[nm]["t13"] + MS[nm]["tA"][1e-7]; m = d["t"] > t7 - 3
    ins.semilogy(d["t"][m] - t7, d["rho"][m], color=c)
ins.set_title("from rho_c = 1e-7 [yr]", fontsize=8); ins.tick_params(labelsize=7); ins.grid(alpha=0.3)
ax[1, 0].set(xlabel=r"$\rho_c$ [g/cm$^3$]", ylabel=r"M (first core, $\rho$ > 1e-12) [M$_\odot$]", title="(c) first-core mass")
ax[1, 1].set(xlabel=r"$\rho_c$ [g/cm$^3$]", ylabel="R90 [AU]", title="(d) first-core radius (90% of its mass)")
ax[2, 0].set(xlabel="r [AU]", ylabel=r"$\rho$ [g/cm$^3$]", title="(e) second core: density profile")
ax[2, 1].set(xlabel="r [AU]", ylabel=r"M(<r) [M$_\odot$];  T/1e6 [K]", title="(f) second core: enclosed mass, temperature")
for x in ax.flat:
    x.grid(alpha=0.3, which="both"); x.legend(fontsize=8, loc="lower right" if x is ax[0, 1] else "best")
fig.suptitle("particle number: " + " vs ".join(names), fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.98))
out = a.out or _o.path.join(_o.path.dirname(runs[0]), "cmp_" + "_".join(names) + ".png")
fig.savefig(out, dpi=105)
print("wrote", out)
