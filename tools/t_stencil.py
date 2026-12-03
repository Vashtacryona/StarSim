# Energy consistency of a CIC-read difference-stencil force (3 Dec, CPU, no starsim code):
# work of the force along straight paths vs change of the CIC-read potential, for a periodic
# 3-D field of plane waves of wavenumber u = k dx.  Ratio W / (-dphi) = 1 means the force
# conserves the CIC-read energy (what Egrav books).  Stencils: a_i = -sum_s c_s (phi_{i+s} - phi_{i-s}) / dx
#   CD2 (1/2), CD4 (2/3, -1/12), Gemini's "CIC-matched" (3/4, -1/8).
# Paths: MODE=random (default; start anywhere, PATHL cells long (default 3), random direction: what particles do),
#        MODE=axis (waves and paths along x), MODE=node (along x, from one grid node to the next).
# Theory: random/axis -> D(u)/k (CD2 sin u/u = 1 - u^2/6; CD4 1 - O(u^4); (3/4,-1/8) 1 + u^2/12);
#         node        -> D(u)/k * cos(u/2) / sinc(u/2) (CD2 cos^2(u/2), (3/4,-1/8) 1 - sin^4(u/2)).
#   python tools\t_stencil.py        (~1 min)
import os, numpy as np
MODE = os.environ.get('MODE', 'random')
rng = np.random.default_rng(3); N = 32
ST = {'CD2': [(1, 0.5)], 'CD4 (2/3,-1/12)': [(1, 2/3), (2, -1/12)], '(3/4,-1/8)': [(1, 3/4), (2, -1/8)]}
def field(m0):
    i = np.arange(N); X = np.stack(np.meshgrid(i, i, i, indexing='ij'), -1).astype(float)
    f = np.zeros((N,) * 3)
    for _ in range(12):
        if MODE == 'random':
            while True:
                d = rng.normal(size=3); d /= np.linalg.norm(d); m = np.round(d * m0)
                if np.any(m): break
        else:
            m = np.array([m0, 0, 0])
        f += np.cos(2 * np.pi * (X @ m) / N + rng.random() * 6.3)
    return f
def acc(f, st):
    return np.stack([-sum(c * (np.roll(f, -s, k) - np.roll(f, s, k)) for s, c in st) for k in range(3)], -1)
def cic(F, x):
    b = np.floor(x).astype(int); fr = x - b; out = 0
    for o in np.ndindex(2, 2, 2):
        w = np.prod(np.where(np.array(o) == 1, fr, 1 - fr), -1); c = (b + np.array(o)) % N
        out = out + (w[:, None] if F.ndim == 4 else w) * F[c[:, 0], c[:, 1], c[:, 2]]
    return out
print(f"MODE={MODE}\n   u  " + "".join(f"{n:>17s} (theory)  " for n in ST))
for m0 in (1, 3, 5):
    u = 2 * np.pi * m0 / N; f = field(m0); P = 4000
    x0 = rng.random((P, 3)) * N
    if MODE == 'random':
        d = rng.normal(size=(P, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; L = float(os.environ.get("PATHL", "3.0"))
    else:
        d = np.tile([1.0, 0, 0], (P, 1)); L = 3.0
        if MODE == 'node':
            x0 = np.floor(x0); L = 1.0
    ns = 600; dphi = cic(f, (x0 + d * L) % N) - cic(f, x0 % N); line = f" {u:5.3f}"
    for st in ST.values():
        A = acc(f, st); W = 0
        for j in range(ns):
            W = W + np.sum(cic(A, (x0 + d * L * (j + 0.5) / ns) % N) * d, 1) * L / ns
        D = sum(2 * c * np.sin(s * u) for s, c in st) / u
        th = D * (np.cos(u / 2) / (np.sin(u / 2) / (u / 2)) if MODE == 'node' else 1.0)
        line += f"   {np.sum(W * -dphi) / np.sum(dphi ** 2):9.5f} ({th:8.5f})"
    print(line + ("   (random directions: per-axis u is smaller, no single theory value)" if MODE == 'random' else ""))
