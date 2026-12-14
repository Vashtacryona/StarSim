# --h2-spin test (13 Dec): slow adiabatic compression of a well-mixed box through the real collision kernels,
#   python tools/t_h2.py {frozen|equilibrium}      env STARSIM_ARCH (default cpu), NP
# for both kinds of gas: DSMC pairs (collide_pairs) and kinetic-pressure particles in SPH mode (kp_collide).
# T(rho) must follow the isentrope of the same H2 model, integrated here from an independent rotational level
# sum (rigid rotor, theta_rot = 85.3 K + harmonic vibration); the OTHER model's isentrope is printed too, and the
# test fails if the result is not clearly closer to its own.
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
import numpy as np, taichi as ti
MODE = _s.argv[1] if len(_s.argv) > 1 else 'frozen'
ti.init(arch=getattr(ti, _o.environ.get('STARSIM_ARCH', 'cpu')), random_seed=1, log_level=ti.ERROR)
from starsim.dsmc import Gas
from starsim.constants import yr, AU, X_DEF, Y_DEF, G
NP = int(_o.environ.get('NP', '20000')); T0, R0, R1, DL = 25.0, 1e-12, 1e-9, 0.005
J = np.arange(40); E = 85.3 * J * (J + 1); g_ = 2 * J + 1.0; odd = J % 2 == 1
def var(sel, w, T):
    b = w[sel] * np.exp(-(E[sel] - E[sel].min()) / T); Z = b.sum(); m = (b * E[sel]).sum() / Z
    return ((b * E[sel] ** 2).sum() / Z - m * m) / T ** 2
def cv(T, mode):                                     # per particle, in k
    r = var(J >= 0, g_ * np.where(odd, 3, 1), T) if mode == 'equilibrium' else 0.75 * var(odd, g_, T) + 0.25 * var(~odd, g_, T)
    v = (5987 / T) ** 2 * np.exp(-5987 / T)
    return 1.5 + (X_DEF / 2) / (X_DEF / 2 + Y_DEF / 4) * (r + v)
def isentrope(mode, lr):
    T = T0; out = []; x = 0.0
    for l in lr:
        n = max(int((l - x) / 0.002), 1)
        for _ in range(n):
            k = cv(T, mode); Tm = T * np.exp(0.5 * (l - x) / n / k); T *= np.exp((l - x) / n / cv(Tm, mode))
        x = l; out.append(T)
    return np.array(out)
g = Gas(NP, ortho_para=MODE); marks = np.log(np.array([1e-11, 10 ** -10.5, 1e-10, 1e-9]) / R0)
own = isentrope(MODE, marks); oth = isentrope('frozen' if MODE == 'equilibrium' else 'equilibrium', marks)
ok = True; A = lambda f: f.to_numpy()[:NP].astype(float)
for kind in _o.environ.get('KINDS', 'DSMC pairs,SPH mode').split(','):
    g.init_uniform(NP, T0, 1.0, 0.0, e_frac=1.0); imu = X_DEF * 0.5 + Y_DEF / 4
    if kind == 'SPH mode':
        u = g.v.to_numpy(); u /= np.linalg.norm(u, axis=1)[:, None] + 1e-30
        g.w.from_numpy((u * np.sqrt(3 * g.kmH * T0 * imu)).astype(np.float32)); g.v.fill(0); g.ubar.fill(0)
        g.kp.fill(1); g.kp_req[None] = 2; g.lev_stat.fill(0); g.T_p.fill(T0); g.kp_par.from_numpy(np.array([0, 0, 0], np.float32))
        g.dx_lev.fill(1.0)
    rho = R0; k = 0; got = []; fac = np.exp(DL / 3)
    @ti.kernel
    def squeeze(f: ti.f32, dt: ti.f32, rho: ti.f32):
        for p in range(g.n[None]):
            g.w[p] *= f; g.rho_p[p] = rho; g.rho_k[p] = rho
        for l in range(g.dt_lev.shape[0]): g.dt_lev[l] = dt
    while k < len(marks):
        dt = DL * np.sqrt(3 * np.pi / (32 * G * rho)); rho *= np.exp(DL)
        if kind == 'SPH mode':
            squeeze(fac, dt, rho); g.kp_collide()
        else:
            g.scale_velocities(fac); g.pair_mixed(); g.collide_pairs(dt, 1, rho)
        if np.log(rho / R0) >= marks[k] - 1e-6:
            w = (g.w if kind == 'SPH mode' else g.v).to_numpy()[:NP].astype(float)
            got.append((w ** 2).sum(1).mean() / (3 * g.kmH * imu)); k += 1
    got = np.array(got); d = got / own - 1; far = np.abs(got / oth - 1)
    good = np.abs(d).max() < 0.03 and far[:3].max() > 5 * np.abs(d).max(); ok &= good
    print(f"{MODE:11s} {kind:10s}: T at rho 1e-11, 3e-11, 1e-10, 1e-9: " + ', '.join(f"{t:.1f}" for t in got)
          + " | own isentrope " + ', '.join(f"{t:.1f}" for t in own) + " | other model " + ', '.join(f"{t:.1f}" for t in oth)
          + f" | max error {100 * np.abs(d).max():.1f}%  {'PASS' if good else 'FAIL'}", flush=True)
print('ALL PASS' if ok else 'SOME FAILED')
