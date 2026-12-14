# T_c(rho_c) of runs against the 1-D radiation-hydrodynamics collapses of Vaytet & Haugboelle 2017
# (A&A 598, A116; 13 Dec; CPU, reads only):   python tools/cmp_vaytet.py [RUN ...]   (default fhc_100k be_500k_5090)
# Needs runs/ref_vaytet2017/: tablec1.tsv (VizieR J/A+A/598/A116) and fig2_rhoT.svg (their figure 2, vector; the
# raw output is 1.3-1.6 GB per run).  The central tracks are read from the drawn curves (panel a: x = log rho_c,
# y = log T_c); calibration checked against the table's starting density and temperature of every run.
import re, sys, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = 'runs/ref_vaytet2017/'; REF = 'run067'               # 1 M_sun, 10 K, 7500 AU (ours: 9237 AU)
rows = [l.rstrip('\n').split('\t') for l in open(D + 'tablec1.tsv') if l[:1] not in '#\n']
tab = [dict(zip(rows[0], [x.strip() for x in r])) for r in rows[3:] if len(r) > 20]
s = open(D + 'fig2_rhoT.svg', encoding='utf8', errors='replace').read(); cur = []
for p in re.findall(r'<path[^>]*>', s):
    q = np.array([float(v) for v in re.findall(r'-?[\d.]+', re.search(r' d="([^"]*)"', p)[1])])
    if 'stroke="#' in p and len(q) >= 50 and len(q) % 2 == 0:
        q = q.reshape(-1, 2)
        if q[:, 0].min() >= 46 and q[:, 0].max() <= 681 and q[:, 1].min() > 567:
            cur.append(np.stack([(q[:, 0] - 46.195) / 31.684 - 20, (q[:, 1] - 567.681) / 79.02], 1))
assert len(cur) == len(tab) == 143
bad = max(max(abs(c[0, 0] - np.log10(float(t['rhoc']))), abs(c[0, 1] - np.log10(float(t['T0'])))) for c, t in zip(cur, tab))
print(f"calibration: starting log rho_c and log T of all 143 curves against the table: max difference {bad:.4f} dex")
def at(c, x):
    o = np.maximum.accumulate(c[:, 0]); k = np.r_[True, np.diff(o) > 0]
    return np.where((x >= o[0]) & (x <= o[-1]), np.interp(x, o[k], c[k, 1]), np.nan)
X = np.array([-16, -15, -14, -13, -12, -11, -10, -9, -8.5, -8, -7.5, -7, -6, -5, -4, -3, -2.2])
i = [t['Run'] for t in tab].index(REF); ref = at(cur[i], X)
fam = np.array([at(c, X) for c, t in zip(cur, tab) if float(t['T0']) == 10]); allr = np.array([at(c, X) for c in cur])
runs = sys.argv[1:] or ['runs/fhc_100k', 'runs/be_500k_5090']; mine = {}
for r in runs:
    txt = open(os.path.join(r, 'log.txt'), encoding='utf8', errors='replace').read()
    m = np.array([[float(a), float(b)] for a, b in re.findall(r'rho_c=([\d.e+-]+)\s+T_c=([\d.]+)', txt)])
    mine[r] = np.log10(m)
def smooth(c, x):                                          # median of the log lines within 0.1 dex
    return np.array([np.median(c[np.abs(c[:, 0] - v) < 0.1, 1]) if (np.abs(c[:, 0] - v) < 0.1).any() else np.nan for v in x])
M = {r: smooth(c, X) for r, c in mine.items()}
print(f"T_c [K]; reference {REF}: 1 M_sun, 10 K, 7500 AU; range = their 28-run 10 K family / all 143 runs")
print(f"{'log rho_c':>9s} {REF:>8s} {'10 K family':>15s} {'all runs':>15s} " + ' '.join(f"{os.path.basename(r):>22s}" for r in runs))
for k, v in enumerate(X):
    f = lambda a: f"{10 ** np.nanmin(a[:, k]):.0f}-{10 ** np.nanmax(a[:, k]):.0f}"
    print(f"{v:9.1f} {10 ** ref[k]:8.1f} {f(fam):>15s} {f(allr):>15s} " + ' '.join(
        f"{10 ** M[r][k]:13.1f} ({100 * (10 ** (M[r][k] - ref[k]) - 1):+5.0f}%)" if np.isfinite(M[r][k]) else f"{'-':>22s}" for r in runs))
fig, ax = plt.subplots(2, 1, figsize=(8, 8), sharex=True, height_ratios=[2.2, 1], constrained_layout=True)
g = np.linspace(-18, -1.5, 300); F = np.array([at(c, g) for c, t in zip(cur, tab) if float(t['T0']) == 10])
import warnings; warnings.simplefilter('ignore')
ax[0].fill_between(g, np.nanmin(F, 0), np.nanmax(F, 0), color='0.85', label=f'Vaytet & Haugbølle 2017, all {len(F)} runs at 10 K (1D)')
ax[0].plot(g, at(cur[i], g), 'k', lw=2, label='their closest run (1 M_sun, 10 K, 7500 AU)')
ax[1].axhline(0, color='k', lw=2); ax[1].fill_between(g, 100 * (10 ** (np.nanmin(F, 0) - at(cur[i], g)) - 1), 100 * (10 ** (np.nanmax(F, 0) - at(cur[i], g)) - 1), color='0.85')
for (r, c), col in zip(mine.items(), ['#c2571a', '#2b6cb0', '#2f855a', '#805ad5']):
    y = smooth(c, g); ax[0].plot(g, y, color=col, label=os.path.basename(r) + ' (3D, this project)'); ax[1].plot(g, 100 * (10 ** (y - at(cur[i], g)) - 1), color=col)
ax[0].set_ylabel('log10 central temperature [K]'); ax[0].legend(frameon=False, loc='upper left')
ax[1].set_ylabel('difference from closest run [%]'); ax[1].set_xlabel('log10 central density [g/cm³]'); ax[1].set_ylim(-70, 70)
fig.savefig('runs/cmp_vaytet.png', dpi=130); print('runs/cmp_vaytet.png')
