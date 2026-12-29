# --coll-angmom on (14 Dec): unit tests of Gas.restore_cell_L, without gravity or grids.
#   python tools/t_collam.py      env STARSIM_ARCH, N (particles), NSTEP, PAIRFIX=0 (C then fails)
# A. one round of collisions in cells of 2..~40 particles with unequal masses and a strong rotation: momentum, angular
#    momentum and energy of every cell before and after, flag off (must lose the spin: the test can fail) and on.
# B. equilibrium: warm gas (rotation active), cells re-drawn at random every step, mean 2.5 / 5 / 10 / 20 particles per
#    cell: translational and internal temperature and the velocities' 4th moment must agree with the flag-off result.
#    Limits 1% / 2% from 8 particles per cell on (the statistics cells' minimum), 4% / 10% below (known bias).
# C. pairing with idle cells (some particles' cell = -1, as on sub-steps where a level does not collide): no particle may
#    be in two pairs, or be paired outside its cell.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, taichi as ti
ti.init(arch=getattr(ti, os.environ.get('STARSIM_ARCH', 'cpu')), random_seed=1, log_level=ti.ERROR, offline_cache=True)
from starsim.dsmc import Gas
from starsim import microphysics as mp
from starsim.dsmc import KMS2
N = int(os.environ.get('N', '40000')); NSTEP = int(os.environ.get('NSTEP', '300'))
g = Gas(N, chemistry=False); g.pair_fix = os.environ.get('PAIRFIX', '1') == '1'; g.alloc_cells(N); g.enable_coll_angmom(); bad = 0
rng = np.random.default_rng(0)
def collide(on, cell, ncell):
    g.cell.from_numpy(cell.astype(np.int32)); g.pair_by_cell(ncell, nn=False)
    if on: g.save_v()
    g.collide_pairs(DT, 0, 0.0)
    if on: g.restore_cell_L()
def per_cell(cell, nc):
    m = g.m.to_numpy().astype(float); x = g.x.to_numpy().astype(float); v = g.v.to_numpy().astype(float); e = g.e.to_numpy().astype(float)
    bc = lambda w: np.bincount(cell, w, nc)
    M = np.maximum(bc(m), 1e-300); xc = np.stack([bc(m * x[:, k]) / M for k in range(3)], 1)[cell]
    vc = np.stack([bc(m * v[:, k]) / M for k in range(3)], 1)
    L = np.cross(x - xc, v - vc[cell]); L = np.stack([bc(m * L[:, k]) for k in range(3)], 1)
    return vc * M[:, None], L, bc(m * (0.5 * (v ** 2).sum(1) + e)), bc(m * 0.5 * ((v - vc[cell]) ** 2).sum(1))
DT = 1e13
print('A. conservation per cell (largest / rms error, relative to the thermal scale of the cell)')
nc = N // 10
for dx in (100.0, 0.01):
    for on in (0, 1):
        g.init_uniform(N, 300.0, 1.0, 0.0, e_frac=1.0, seed=3); g.rho_p.fill(1e-15); g.set_T_uniform(300.0)
        cell = np.minimum((nc * rng.random(N) ** 1.5).astype(int), nc - 1)     # uneven: 2 .. ~100 per cell
        g.m.from_numpy((1e-5 / 2.0 ** rng.integers(0, 5, N)).astype(np.float32))
        y = rng.random((N, 3)) * dx; x = (y + 3 * dx * (cell % 7)[:, None]).astype(np.float32); g.x.from_numpy(x)
        v = g.v.to_numpy(); r = y - dx / 2
        v += (np.cross([0, 0, 1.0], r) * 2.0 / dx + [0.5, -0.3, 0.2]).astype(np.float32); g.v.from_numpy(v)
        P0, L0, E0, K0 = per_cell(cell, nc); v_b = g.v.to_numpy(); collide(on, cell, nc); P1, L1, E1, _ = per_cell(cell, nc)
        M = np.bincount(cell, g.m.to_numpy(), nc); c = np.bincount(cell, minlength=nc) >= 2
        pu = np.sqrt(2 * K0[c] * M[c]); dP = np.linalg.norm(P1 - P0, axis=1)[c] / pu
        dL = np.linalg.norm(L1 - L0, axis=1)[c] / (pu * dx); dE = np.abs(E1 - E0)[c] / E0[c]
        net = (L1 - L0)[c, 2].sum() / L0[c, 2].sum()
        mv = np.mean(np.linalg.norm(g.v.to_numpy() - v_b, axis=1) > 0)
        print(f"  cell {dx:6g} AU flag {'on ' if on else 'off'}: P {dP.max():.1e}/{np.sqrt((dP**2).mean()):.1e}  L {dL.max():.1e}/"
              f"{np.sqrt((dL**2).mean()):.1e}  E {dE.max():.1e}; net Lz {100*net:+.4f}%; velocities changed for {100*mv:.0f}%")
        if on and not (dP.max() < 1e-4 and dL.max() < 1e-3 and dE.max() < 1e-4 and mv > 0.5): bad += 1; print('    FAIL')
        if not on and abs(net) < 0.05: bad += 1; print('    FAIL: the test does not see the loss')
print('B. equilibrium over', NSTEP, 'steps (start: internal energy at half its equilibrium value, 600 K)')
for mean in (2.5, 5, 10, 20):
    res = []
    for on in (0, 1):
        g.init_uniform(N, 600.0, 1.0, 0.0, e_frac=0.5, seed=5); g.rho_p.fill(1e-15); nc = int(N / mean)
        Tt = []; Ti = []; k4 = []; E_0 = None
        for s in range(NSTEP):
            g.x.from_numpy(rng.random((N, 3)).astype(np.float32) * 10)
            v = g.v.to_numpy().astype(float); T = (v ** 2).sum(1).mean() / 3 / (g.kmH * (g.X * 0.5 + g.Y / 4)); e = g.e.to_numpy().astype(float).mean()
            if E_0 is None: E_0 = 0.5 * (v ** 2).sum(1).mean() + e
            if s >= NSTEP // 3: Tt.append(T); Ti.append(e); k4.append((v ** 4).mean() / (v ** 2).mean() ** 2)
            g.set_T_uniform(float(T)); collide(on, rng.integers(0, nc, N), nc)
        eq = mp.internal_energy(np.array([np.mean(Tt)]), 1.0, g.X, g.ortho_para)[0] / KMS2
        res.append((np.mean(Tt), np.mean(Ti) / eq, np.mean(k4), (0.5 * (v ** 2).sum(1).mean() + e) / E_0 - 1))
    (a, b, c, d), (A, B, C, D) = res
    print(f"  {mean:4g} per cell: T_tr off {a:.1f} on {A:.1f} K; e_int/equilibrium off {b:.4f} on {B:.4f}; kurtosis off {c:.3f} on {C:.3f}; dE off {d:+.1e} on {D:+.1e}", flush=True)
    if abs(A / a - 1) > (0.01 if mean >= 8 else 0.04) or abs(B / b - 1) > (0.02 if mean >= 8 else 0.1) or abs(C / c - 1) > 0.05 or abs(D) > 1e-3: bad += 1; print('    FAIL')
print('C. pairing with idle cells')
nc = N // 10; cell = rng.integers(0, nc, N); g.cell.from_numpy(cell.astype(np.int32)); g.pair_by_cell(nc, nn=False)
for t in range(3):
    c2 = np.where(rng.random(N) < 0.7, -1, cell); g.cell.from_numpy(c2.astype(np.int32)); g.pair_by_cell(nc, nn=False)
    k = g.npair[None]; pa = g.pa.to_numpy()[:min(k, N // 2)]; pb = g.pb.to_numpy()[:min(k, N // 2)]
    u = np.bincount(np.concatenate([pa, pb]), minlength=N); cnt = np.bincount(c2[c2 >= 0], minlength=nc)
    print(f"  pairs {k} (right: {(cnt // 2).sum()}); particles in more than one pair: {(u > 1).sum()}; pairs with an idle particle: "
          f"{((c2[pa] < 0) | (c2[pb] < 0)).sum()}; across cells: {(c2[pa] != c2[pb]).sum()}")
    if k != (cnt // 2).sum() or (u > 1).any(): bad += 1; print('    FAIL')
print('PASS' if not bad else f'FAIL ({bad})')
