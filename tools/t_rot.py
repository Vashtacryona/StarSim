# Rotation diagnostics from checkpoints (13 Dec; CPU, reads only):  python tools/t_rot.py CKPT.npz [CKPT.npz ...]
# or a run folder (its newest checkpoint).  About the densest gas (centre of mass of the 200 densest particles):
#   total Lz against the run's own starting cloud (rebuilt from config.json: same preset, seed, number),
#   and for the gas denser than RHO (env, default 1e-12 g/cm^3; by the particles' own SPH/cell density):
#   mass, half-mass radius, flattening c/a (from the inertia tensor), v_phi against the circular speed of the
#   enclosed mass, E_rot/|E_grav| (spherical estimate), specific angular momentum.
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from starsim import presets as P
GM1 = 887.1                                             # G M_sun [AU (km/s)^2]
RHO = float(os.environ.get('RHO', '1e-12'))
def cloud_Lz(run):
    cfg = json.load(open(os.path.join(run, 'config.json')))
    d = P.PRESETS[cfg['preset']](cfg['particles'], seed=cfg.get('seed', 0), **cfg['preset_args'])
    return (d['m'] * (d['x'][:, 0] * d['v'][:, 1] - d['x'][:, 1] * d['v'][:, 0])).sum(), cfg
for a in sys.argv[1:]:
    f = a
    if os.path.isdir(a):
        f = sorted(glob.glob(os.path.join(a, 'checkpoints', '*.npz')) + glob.glob(os.path.join(a, 'ckpt_*.npz')))[-1]
    run = os.path.dirname(os.path.abspath(f)); run = os.path.dirname(run) if os.path.basename(run) == 'checkpoints' else run
    s = np.load(f); m = s['m'].astype(float); k = m > 0; m = m[k]; x = s['x'][k].astype(float); v = s['v'][k].astype(float)
    meta = json.loads(str(s['meta'])) if 'meta' in s.files else {}
    L0, cfg = cloud_Lz(run)
    Lz = (m * (x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0])).sum()
    # density: 32nd neighbour among all particles
    from scipy.spatial import cKDTree
    dd = cKDTree(x).query(x, 33)[0][:, -1]; rho = 32 * m / (4 / 3 * np.pi * dd ** 3) * 1.98847e33 / 1.495978707e13 ** 3
    top = np.argsort(-rho)[:200]; c = np.average(x[top], axis=0, weights=m[top]); vc = np.average(v[top], axis=0, weights=m[top])
    q = x - c; u = v - vc; r = np.linalg.norm(q, axis=1); o = np.argsort(r); Min = np.empty(len(r)); Min[o] = np.cumsum(m[o])
    print(f"\n{f}: t {meta.get('t', 0):.1f} yr, step {meta.get('step', 0)}, rho_c {rho[top].mean():.2e} g/cm^3")
    print(f"  total Lz {Lz:+.5e} M_sun AU km/s; starting cloud {L0:+.5e}" + (f"; change {Lz / L0 - 1:+.2e}" if abs(L0) > 1e-3 else '')
          + f"; mass {m.sum():.5f} M_sun")
    d = (rho > RHO) & (r < 300)
    if d.sum() < 100:
        print(f"  only {d.sum()} particles above {RHO:g} g/cm^3"); continue
    I = (m[d][:, None, None] * q[d][:, :, None] * q[d][:, None, :]).sum(0) / m[d].sum(); ev = np.sqrt(np.linalg.eigvalsh(I))
    R = np.hypot(q[:, 0], q[:, 1]) + 1e-9; vph = (q[:, 0] * u[:, 1] - q[:, 1] * u[:, 0]) / R
    Er = (0.5 * m * vph ** 2)[d].sum(); Eg = (m * GM1 * Min / r.clip(1e-6))[d].sum()
    print(f"  above {RHO:g} g/cm^3: {d.sum()} particles, {m[d].sum():.3e} M_sun, half-mass radius {np.median(r[d]):.2f} AU, "
          f"axes c/a {ev[0] / ev[2]:.2f}, b/a {ev[1] / ev[2]:.2f}, E_rot/|E_grav| {Er / Eg:.3f}, <j_z> {np.average((R * vph)[d], weights=m[d]):.2f} AU km/s")
    for lo, hi in zip(np.percentile(R[d], [0, 20, 40, 60, 80]), np.percentile(R[d], [20, 40, 60, 80, 100])):
        b = d & (R >= lo) & (R <= hi); vk = np.sqrt(GM1 * Min[b] / r[b].clip(1e-6))
        print(f"    R {lo:6.2f}-{hi:6.2f} AU: v_phi {np.average(vph[b], weights=m[b]):+.3f} km/s = {np.average(vph[b] / vk, weights=m[b]):+.2f} of circular")
