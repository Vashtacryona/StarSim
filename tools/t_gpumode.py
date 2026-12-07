# Launch/wait reductions (5 Dec, opt-in): --lev-loops, --gpu-gravity, --few-reads (and
# --rad-fused) against the original code paths, from one checkpoint.  Test only.
#   python tools/t_gpumode.py [NBIG]     env CKPT_RUN (default runs/fhc_100k_keep), CKPT_FILE
#   (default ckpt_00028838.npz there), STARSIM_ARCH (default cuda), PARTS (default ABC)
# A  deposit: Hierarchy.deposit() original twice, then --lev-loops; every deposit field and the
#    level labels compared; mass and momentum also against exact float64 sums (numpy).  PASS:
#    labels and counts identical, and the float64 error of --lev-loops no more than 2x the
#    original's (float32 sums in a different order differ by more than the original differs
#    from itself, which adds in nearly the same order every time).  Also with a subset of
#    statistics levels (the run's sub-steps deposit statistics only where due).
# B  gravity: potential and field of every level, original vs --gpu-gravity (all levels
#    recomputed, then once more with only the finest due, i.e. reusing the cached outside
#    potential).  PASS: max |d phi| / max |phi| < 1e-5 and the field within 1e-4 of its
#    level's maximum (float32 FFT/interpolation round-off).
# C  whole big steps (NBIG, default 1) from the checkpoint, original vs all options on
#    (--rad-fused, --lev-loops, --gpu-gravity, --few-reads): wall time, rho_c, T_c, Etot change
#    per big step.  The two runs separate by round-off growth (chaotic particle dynamics), so
#    PASS is judged on the energy: |dEtot(options) - dEtot(original)| < 3e-4 |Egrav|.
#    Run C on its own (PARTS=C; A/B would hold GPU memory in the parent).  env OPTS (comma list
#    of the options turned on, default all four; name=value for a value other than True, e.g.
#    OPTS=rad_sums=tree), TIMEOUT s per child (default 1800: FAIL).
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
import json, time, subprocess
import numpy as np
ARCH = _o.environ.get('STARSIM_ARCH', 'cuda')
PARTS = _o.environ.get('PARTS', 'ABC')
NBIG = int(_s.argv[1]) if len(_s.argv) > 1 else 1
run = _o.environ.get('CKPT_RUN', 'runs/fhc_100k_keep')
ck = _o.environ.get('CKPT_FILE') or _o.path.join(run, 'ckpt_00028838.npz')
OPTS = _o.environ.get('OPTS', 'rad_fused,lev_loops,gpu_gravity,few_reads').split(',')
TIMEOUT = float(_o.environ.get('TIMEOUT', '1800'))      # s per child (a hang is a FAIL)


def setup(opts, profile=False):
    import taichi as ti
    from starsim.run import Simulation
    from starsim import grid as _grid
    cfg = json.load(open(_o.path.join(run, 'config.json')))
    cfg.update(arch=ARCH, profile=profile)
    if 'rad_fp64' in opts:                               # a config key (radiation precision is fixed at set-up)
        opts = dict(opts); cfg['rad_fp64'] = opts.pop('rad_fp64') not in (False, '0', 'off')
    sim = Simulation(cfg, state=dict(np.load(ck)))
    H, g = sim.H, sim.gas
    _grid.Mesh.rtol = float(cfg.get('rad_rtol', 1e-3) or 1e-3)
    H.fast_radiation = bool(cfg.get('fast_radiation', False))
    for k, v in opts.items():
        setattr(H, k, v)
    kr = float(cfg.get('kp_rho', 0) or 0)
    if kr > 0:                                           # as run.py main()
        H.kp_on = True; H.kp_rho_on = kr; H.kp_rho_off = kr / 3.0; H.kp_relax = float(cfg.get('kp_relax', 3.0))
        g.kp_lev[None] = 0
        ks = float(cfg.get('kp_split', 0.0) or 0.0); g.kp_msplit[None] = ks * float(sim.m0) if ks > 0 else 0.0
        meth = cfg.get('kp_method', 'mesh') or 'mesh'
        H.kp_scheme = {'mesh': 0, 'mesh-checked': 1, 'sph': 2}[meth]; H.kp_ngb = int(cfg.get('kp_ngb', 64) or 64)
        H.sph_nlist = bool(cfg.get('sph_nlist', False)) and meth == 'sph'
        H.sph_relax = int(cfg.get('sph_relax', 3))
        sim._locals_ok = False
    return ti, sim


DEP = ['m', 'mv', 'mv2', 'mimu', 'me', 'rhoc', 'mT', 'sm', 'smv', 'smv2', 'smimu', 'sme',
       'vbar', 'T', 'rho', 'svbar', 'sT', 'srho']


def snap_dep(sim):
    H, g = sim.H, sim.gas
    n = g.n[None]
    d = {(k, f): getattr(l, f).to_numpy().astype(np.float64) for k, l in enumerate(H.levels) for f in DEP}
    d.update({(k, 'cnt'): l.cnt.to_numpy() for k, l in enumerate(H.levels)})
    d['leaf'] = g.lev_leaf.to_numpy()[:n]; d['stat'] = g.lev_stat.to_numpy()[:n]
    return d


def exact_err(sim):
    """max relative error of m and mv (all levels) against float64 sums of the particles"""
    H, g = sim.H, sim.gas
    n = g.n[None]
    x = g.x.to_numpy()[:n]; m = g.m.to_numpy()[:n]; v = g.v.to_numpy()[:n].astype(np.float64)
    em = ev = 0.0
    for l in H.levels:
        lo = l.lo_f.to_numpy().astype(np.float32); N = l.N
        c = np.floor((x - lo) / np.float32(l.dx)).astype(int)
        ok = (m > 0) & np.all((c >= 0) & (c < N), axis=1)
        M = np.zeros((N, N, N)); MV = np.zeros((N, N, N, 3))
        np.add.at(M, tuple(c[ok].T), m[ok].astype(np.float64))
        np.add.at(MV, tuple(c[ok].T), m[ok, None] * v[ok])
        em = max(em, float(np.abs(l.m.to_numpy() - M).max() / M.max()))
        ev = max(ev, float(np.abs(l.mv.to_numpy() - MV).max() / np.abs(MV).max()))
    return em, ev


def dep_diff(a, b):
    worst = {}
    for key in a:
        if key in ('leaf', 'stat') or key[1] == 'cnt':
            continue
        x, y = a[key], b[key]
        sc = max(np.abs(x).max(), 1e-300)
        e = float(np.abs(x - y).max() / sc)
        f = key[1]
        worst[f] = max(worst.get(f, 0.0), e)
    exact = all(np.array_equal(a[k], b[k]) for k in a if k in ('leaf', 'stat') or k[1] == 'cnt')
    return worst, exact


summary = []
if 'A' in PARTS or 'B' in PARTS:
    ti, sim = setup({})
    H = sim.H
    print(f"checkpoint {ck}: levels {len(H.levels)}, particles {sim.gas.n[None]}", flush=True)
if 'A' in PARTS:
    print("\n== A: deposit", flush=True)
    for label, sl in (("all statistics levels", None), ("statistics of the finest 3 levels only", None)):
        if label.startswith("statistics of"):
            nl = len(H.levels); sl = set(range(nl - 3, nl))
            H.safe_mode = False           # the subset only matters with safe_mode off
        H.lev_loops = False
        H.deposit(); ti.sync(); a1 = snap_dep(sim)
        H.deposit(stat_levels=sl); ti.sync(); a1 = snap_dep(sim)
        H.deposit(); H.deposit(stat_levels=sl); ti.sync(); a2 = snap_dep(sim)
        def errs(n=4):
            out = []
            for _ in range(n):
                H.deposit(); H.deposit(stat_levels=sl); ti.sync(); out.append(exact_err(sim))
            return max(x[0] for x in out), max(x[1] for x in out)
        e0 = errs()                      # worst of 4 deposits (float32 order scatter)
        H.lev_loops = True
        e1 = errs()
        H.deposit(); H.deposit(stat_levels=sl); ti.sync(); b = snap_dep(sim)
        ref, ex_ref = dep_diff(a1, a2)
        d, ex = dep_diff(a1, b)
        ok = ex and e1[0] <= 2 * e0[0] + 1e-7 and e1[1] <= 2 * e0[1] + 1e-7
        print(f"  {label}: labels and counts identical: {ex}; error vs float64: original (worst of 4) m {e0[0]:.1e} "
              f"mv {e0[1]:.1e}, lev-loops m {e1[0]:.1e} mv {e1[1]:.1e}; field differences lev-loops vs "
              f"original {max(d.values()):.1e} (original vs itself {max(ref.values()):.1e})")
        msg = f"A deposit ({label}): {'PASS' if ok else 'FAIL'}"
        print(msg, flush=True); summary.append(msg)
        # timing
        for lv in (False, True):
            H.lev_loops = lv; H.deposit(); ti.sync(); t0 = time.perf_counter()
            for _ in range(20):
                H.deposit(stat_levels=sl)
            ti.sync(); print(f"    lev_loops {lv}: {1e3 * (time.perf_counter() - t0) / 20:.1f} ms per deposit", flush=True)
    H.safe_mode = True; H.lev_loops = False; H.deposit()
if 'B' in PARTS:
    print("\n== B: gravity", flush=True)
    from starsim.grid import _cp
    if _cp is None:
        print("  CuPy not available: skipped"); summary.append("B gravity: SKIPPED (no CuPy)")
    else:
        nl = len(H.levels)
        res = {}
        for gg in (False, True):
            H.gpu_gravity = gg
            H._phi_np, H._ext = {}, {}
            H.gravity(); ti.sync()
            full = [(l.phi.to_numpy().astype(np.float64), l.acc.to_numpy().astype(np.float64)) for l in H.levels]
            H.gravity(due_levels={nl - 1}); ti.sync()
            part = [(l.phi.to_numpy().astype(np.float64), l.acc.to_numpy().astype(np.float64)) for l in H.levels]
            t0 = time.perf_counter()
            for _ in range(5):
                H._phi_np, H._ext = {}, {}
                H.gravity()
            ti.sync(); tg = (time.perf_counter() - t0) / 5
            res[gg] = (full, part, tg)
        worst = 0.0; worsta = 0.0
        for which in (0, 1):
            for k in range(nl):
                (p0, a0), (p1, a1) = res[False][which][k], res[True][which][k]
                worst = max(worst, float(np.abs(p1 - p0).max() / np.abs(p0).max()))
                worsta = max(worsta, float(np.abs(a1 - a0).max() / max(np.abs(a0).max(), 1e-300)))
        ok = worst < 1e-5 and worsta < 1e-4
        print(f"  phi max relative difference {worst:.1e}, field {worsta:.1e}; all levels recomputed: "
              f"host path {1e3 * res[False][2]:.0f} ms, GPU path {1e3 * res[True][2]:.0f} ms", flush=True)
        msg = f"B gravity: {'PASS' if ok else 'FAIL'} (phi {worst:.1e}, field {worsta:.1e})"
        print(msg, flush=True); summary.append(msg)
        H.gpu_gravity = False
if 'C' in PARTS:
    print(f"\n== C: {NBIG} big step(s), original vs all options (separate processes)", flush=True)
    if _o.environ.get('T_GPUMODE_CHILD') is None:
        out = {}
        if 'A' in PARTS or 'B' in PARTS:
            raise SystemExit("run part C on its own (PARTS=C): A/B keep their GPU memory in this process")
        for tag in ('orig', 'opts'):
            env = dict(_o.environ, T_GPUMODE_CHILD=tag, PARTS='C')
            try:
                r = subprocess.run([_s.executable, _o.path.abspath(__file__), str(NBIG)], env=env,
                                   capture_output=True, text=True, timeout=TIMEOUT)
            except subprocess.TimeoutExpired as e:
                so = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or '')
                print(chr(10).join(x for x in so.splitlines() if x.startswith('  step')))
                raise SystemExit(f"C: FAIL - child {tag} (options {OPTS if tag == 'opts' else 'none'}) "
                                 f"did not finish in {TIMEOUT:.0f} s")
            for x in r.stdout.splitlines():
                if x.startswith('  step'):
                    print(f"  {tag}{x}", flush=True)
            lines = [x for x in r.stdout.splitlines() if x.startswith('RESULT')]
            if not lines:
                print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit(f"child {tag} failed")
            out[tag] = json.loads(lines[-1][7:])
            print(f"  {tag}: " + ", ".join(f"{k} {v:.6g}" if isinstance(v, float) else f"{k} {v}" for k, v in out[tag].items()), flush=True)
        o, p = out['orig'], out['opts']
        dE = abs(p['dEtot'] - o['dEtot']) / abs(o['Egrav'])
        ok = dE < 3e-4
        msg = (f"C big steps: {'PASS' if ok else 'FAIL'} (dEtot differs by {dE:.1e} |Egrav|; wall {o['wall']:.0f} s -> "
               f"{p['wall']:.0f} s = {o['wall'] / p['wall']:.2f}x; rho_c {o['rho_c']:.4g} vs {p['rho_c']:.4g}, "
               f"T_c {o['T_c']:.1f} vs {p['T_c']:.1f})")
        print(msg, flush=True); summary.append(msg)
    else:
        tag = _o.environ['T_GPUMODE_CHILD']
        opts = {} if tag == 'orig' else dict((k.split('=', 1)[0], k.split('=', 1)[1]) if '=' in k else (k, True)
                                             for k in OPTS)
        ti, sim = setup(opts, profile=True)
        sim.prof.report = lambda reset=True: ""
        tw = time.perf_counter()
        sim.advance(); ti.sync()                        # warm-up (compiling)
        d0 = sim.diagnostics()
        print(f"  step 0 (warm-up): {time.perf_counter() - tw:.0f} s, rho_c {d0['rho_max']:.4g}, T_c {d0['T_c']:.1f}", flush=True)
        s0 = sim.step; t0 = time.perf_counter()
        for ib in range(NBIG):
            sim.advance(); ti.sync(); d = sim.diagnostics()
            print(f"  step {ib + 1}: {time.perf_counter() - t0:.0f} s, substeps {sim.step - s0}, "
                  f"rho_c {d['rho_max']:.4g}, T_c {d['T_c']:.1f}, dEtot {d['Etot'] - d0['Etot']:.4g}", flush=True)
        ti.sync(); wall = time.perf_counter() - t0
        d1 = sim.diagnostics()
        print("RESULT " + json.dumps(dict(wall=wall, substeps=sim.step - s0, dEtot=float(d1['Etot'] - d0['Etot']),
                                          Egrav=float(d1['Egrav']), rho_c=float(d1['rho_max']), T_c=float(d1['T_c']))))
        raise SystemExit(0)
print("\nSUMMARY")
for m in summary:
    print(m)
