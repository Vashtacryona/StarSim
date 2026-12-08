# Compare runs resumed from the same checkpoint (e.g. the radiation tolerance A/B): central
# temperature along the density track, time to reach each density, Etot, speed.  Test only (CPU).
#   python tools/cmp_rtol.py REF REF2 TEST [more...]
# REF and REF2: the same settings twice (their difference = the run-to-run noise, from atomic
# ordering in the deposits/collisions); TEST and later folders are compared with the mean of the two.
# Reads each folder's log.txt (lines "t=... yr ... rho_c=... T_c=... Etot=...") or console.txt.
# Verdict per TEST: "inside the noise" if its largest |d ln T_c| along the common density range is
# at most 2x REF vs REF2's, else the size of the difference.
import os, re, sys
import numpy as np

pat = re.compile(r"t=([\d.e+-]+) yr.*?step (\d+)\s+rho_c=([\d.e+-]+)\s+T_c=([\d.e+-]+) K.*?Etot=([\d.e+-]+) erg\s+wall ([\d.]+) min")


def load(d):
    for fn in ("log.txt", "console.txt"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            rows = [tuple(float(x) for x in m.groups()) for m in pat.finditer(open(p, errors="replace").read())]
            if rows:
                a = np.array(rows)
                _, i = np.unique(a[:, 1], return_index=True)          # one row per step
                return a[np.sort(i)]
    sys.exit(f"no log lines in {d}")


runs = sys.argv[1:]
if len(runs) < 3:
    sys.exit(__doc__ if __doc__ else "usage: cmp_rtol.py REF REF2 TEST ...")
D = {r: load(r) for r in runs}
for r, a in D.items():
    t, st, rho, T, E, w = a.T
    dw = np.clip(np.diff(w), 0, None).sum() / 60.0               # wall time restarts at a resume
    print(f"{r}: steps {int(st[0])}..{int(st[-1])}, t {t[0]:.2f}..{t[-1]:.2f} yr ({t[-1] - t[0]:.2f} yr), "
          f"rho_c {rho[0]:.3e}..{rho[-1]:.3e}, T_c {T[0]:.1f}..{T[-1]:.1f} K, Etot {E[0]:.4e} -> {E[-1]:.4e} "
          f"(d {E[-1] - E[0]:+.2e}), {(t[-1] - t[0]) / max(dw, 1e-9):.1f} yr/h over {dw:.2f} h of log")

lo = max(np.log(D[r][:, 2]).min() for r in runs)
hi = min(np.log(D[r][:, 2]).max() for r in runs)
if hi <= lo:
    sys.exit("no common density range")
g = np.linspace(lo, hi, 200)


def track(r):
    a = D[r]
    x = np.log(a[:, 2])
    # running maximum of the density keeps the track single-valued through small oscillations
    xs = np.maximum.accumulate(x)
    keep = np.r_[True, np.diff(xs) > 0]
    return (np.interp(g, xs[keep], np.log(a[keep, 3])),            # ln T_c(rho_c)
            np.interp(g, xs[keep], a[keep, 0]))                     # t(rho_c)


tr = {r: track(r) for r in runs}
print(f"\ncommon range rho_c {np.exp(lo):.3e} .. {np.exp(hi):.3e} g/cm^3 ({len(g)} points)")
nT = np.abs(tr[runs[1]][0] - tr[runs[0]][0]); nt = np.abs(tr[runs[1]][1] - tr[runs[0]][1])
print(f"noise ({runs[1]} vs {runs[0]}): |d ln T_c| max {nT.max():.2e} rms {np.sqrt((nT ** 2).mean()):.2e}; "
      f"|dt| max {nt.max():.3f} yr")
mT = 0.5 * (tr[runs[0]][0] + tr[runs[1]][0]); mt = 0.5 * (tr[runs[0]][1] + tr[runs[1]][1])
for r in runs[2:]:
    dT = tr[r][0] - mT; dt = tr[r][1] - mt
    big = np.abs(dT).max()
    verdict = "inside the noise" if big <= 2 * max(nT.max(), 1e-12) else f"OUTSIDE the noise ({big / max(nT.max(), 1e-12):.1f}x)"
    print(f"{r} vs mean of the two: d ln T_c max {big:.2e} (mean {dT.mean():+.2e}, at the end {dT[-1]:+.2e}); "
          f"dt max {np.abs(dt).max():.3f} yr (at the end {dt[-1]:+.3f}) -> {verdict}")
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        k = min(int(f * (len(g) - 1)), len(g) - 1)
        print(f"    rho_c {np.exp(g[k]):.3e}: T_c {np.exp(tr[runs[0]][0][k]):.1f} / {np.exp(tr[runs[1]][0][k]):.1f} / "
              f"{np.exp(tr[r][0][k]):.1f} K, t {tr[runs[0]][1][k]:.2f} / {tr[runs[1]][1][k]:.2f} / {tr[r][1][k]:.2f} yr")
