"""Where does the radiation time go?  A benchmark on your own GPU.

    python -m starsim.radbench runs\\be_500k_v2            (takes 1-3 minutes)

Loads the newest usable checkpoint of a run (nothing in the run folder is
changed), then
  1. times a few full radiation solves (wall clock) and the GPU time actually
     spent in kernels during them (Taichi's kernel profiler),
  2. measures the fixed costs: launching a GPU kernel from Python, and waiting
     for a kernel that returns a number,
  3. times the pieces of one solver iteration over all optically thick levels.
It ends with a verdict: GPU-bound (a faster GPU or fewer iterations helps) or
overhead-bound (fewer, larger kernels help; a faster GPU does not).

    python -m starsim.radbench runs\be_500k_v2 --compare

instead solves the same radiation step with the default solver and with the
packed one (--fast-radiation), from identical states, and reports the time of
each (at the run's tolerance) and the largest difference between their results
(both converged to tolerance 1e-5: at the run's tolerance either solver's result
depends on float round-off at the ~0.4% level, see CHANGELOG 2 Dec).

Run it while the main run is paused or stopped: two programs sharing the GPU
distort each other's timings.
"""
import argparse, json, os, sys, time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--solves", type=int, default=3)
    ap.add_argument("--arch", default=None, help="override the run's arch (cuda/cpu)")
    ap.add_argument("--compare", action="store_true",
                    help="default vs packed (--fast-radiation) solver on the same state: time and agreement")
    ap.add_argument("--no-kernel-profiler", action="store_true",
                    help="skip the per-kernel GPU timing (it adds a little cost to every launch); "
                         "compare the wall times of both runs")
    a = ap.parse_args()
    from .run import Simulation, checkpoints
    from .constants import yr
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    if a.arch:
        cfg["arch"] = a.arch
    kprof = not a.no_kernel_profiler and not a.compare
    cfg["kernel_profiler"] = kprof
    state = None
    for path in reversed(checkpoints(a.run)):
        try:
            st = dict(np.load(path, allow_pickle=False))
            if all(np.all(np.isfinite(st[k])) for k in ("x", "v", "e", "m") if k in st):
                state = st; break
        except Exception:
            pass
    if state is None:
        sys.exit("no usable checkpoint in " + a.run)
    print("checkpoint:", os.path.basename(path), " arch:", cfg["arch"])
    sim = Simulation(cfg, state=state)
    import taichi as ti
    H = sim.H
    H.deposit()
    R, off = H.random_lattice()
    for l in H.levels:
        l.particle_locals(R, off, H.M)
    H.deposit()
    dts = H.level_timesteps(cfg["cfl"], cfg["ff_frac"])
    dt_rad = cfg.get("rad_every", 4) * float(np.nanmin(dts)) * yr
    print(f"levels {len(H.levels)}, particles {sim.gas.n[None]}, radiation step {dt_rad / yr:.3g} yr")

    if a.compare:
        return compare(sim, H, dt_rad, a.solves)

    # --- 1. full solves
    print("warming up (compiling GPU code) ...", flush=True)
    H.radiation(dt_rad); ti.sync()
    levs = H.levels[H.k_thick:]
    for l in levs:
        l.ensure_cg()                     # the default solver's work arrays (made on first use)
    nl = len(levs)
    if kprof:
        ti.profiler.clear_kernel_profiler_info()
    walls, its = [], []
    for _ in range(a.solves):
        ti.sync(); t0 = time.perf_counter()
        it = H.radiation(dt_rad); ti.sync()
        walls.append(time.perf_counter() - t0); its.append(it)
    gpu = ti.profiler.get_kernel_profiler_total_time() if kprof else None   # seconds, all kernels
    wall = sum(walls)
    tot_it = max(sum(its), 1)
    print(f"\n1. full radiation solves on {nl} thick levels ({nl * H.N ** 3:,} cells):")
    print(f"   {1000 * wall / a.solves:.0f} ms per solve, {tot_it / a.solves:.0f} CG iterations per solve "
          f"(all Newton passes), {1000 * wall / tot_it:.2f} ms per iteration")
    if kprof:
        print(f"   GPU busy in kernels: {1000 * gpu / a.solves:.0f} ms per solve = {100 * gpu / wall:.0f}% of the wall time")
    else:
        print("   (kernel profiler off: no GPU-busy figure; compare this wall time with the default run)")

    # --- 2. fixed costs
    @ti.kernel
    def noop():
        pass
    l0 = levs[-1]
    n = 2000
    ti.sync(); t0 = time.perf_counter()
    for _ in range(n):
        noop()
    ti.sync(); t_launch = (time.perf_counter() - t0) / n
    n2 = 500
    ti.sync(); t0 = time.perf_counter()
    for _ in range(n2):
        l0.copy(l0.cg_z, l0.cg_p)
    ti.sync(); t_copy = (time.perf_counter() - t0) / n2
    ti.sync(); t0 = time.perf_counter()
    for _ in range(n2):
        l0.dot(l0.cg_z, l0.cg_p)
    t_dot = (time.perf_counter() - t0) / n2
    print(f"\n2. fixed costs:")
    print(f"   launching an empty kernel:                 {1e6 * t_launch:7.1f} us")
    print(f"   one-level kernel (copy of 32^3 cells):    {1e6 * t_copy:7.1f} us")
    print(f"   one-level kernel returning a number (dot): {1e6 * t_dot:7.1f} us (includes waiting for it)")

    # --- 3. pieces of one iteration (host-driven CG, the default)
    ref = levs[0].dx_cm
    sc = [l.dx_cm / ref for l in levs]
    kD = dt_rad / ref ** 2
    from .constants import c
    kvac = dt_rad * 0.5 * c / ref
    lops = [ti.Vector(p.lo_np.astype(np.float32).tolist()) for p in levs]

    def matvec():
        for j, l in enumerate(levs):
            l.c_matvec(l.cg_p, l.cg_Ap, dt_rad, sc[j], 1 if j == 0 else 0, kD, kvac, 0)
        for j in range(1, nl):
            l = levs[j]; p = levs[j - 1]
            l.c_interface(l.cg_p, l.cg_Ap, p.cg_p, p.cg_Ap, p.Dc, p.N, p.dx, lops[j - 1], sc[j], sc[j - 1], kD, 0)

    def timeit(fn, reps=30):
        fn(); ti.sync()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        ti.sync()
        return (time.perf_counter() - t0) / reps

    t_mv = timeit(matvec)
    t_dots = timeit(lambda: sum(l.dot(l.cg_p, l.cg_Ap) for l in levs))
    t_upd = timeit(lambda: sum(l.c_update(0.0) for l in levs))
    t_nd = timeit(lambda: [l.c_newdir(0.0) for l in levs])
    t_iter = t_mv + t_dots + t_upd + t_nd
    launches = 5 * nl - 1; waits = 2 * nl
    print(f"\n3. one solver iteration over {nl} levels ({launches} kernel launches, {waits} waits for a number):")
    print(f"   matrix-vector product: {1000 * t_mv:6.2f} ms   dot products: {1000 * t_dots:6.2f} ms   "
          f"update: {1000 * t_upd:6.2f} ms   new direction: {1000 * t_nd:6.2f} ms")
    print(f"   sum {1000 * t_iter:.2f} ms per iteration (the full solve measured {1000 * wall / tot_it:.2f})")
    est_overhead = launches * t_launch + waits * max(t_dot - t_copy, 0)
    print(f"   of which launch + waiting overhead (estimate): {1000 * est_overhead:.2f} ms "
          f"({100 * min(est_overhead / t_iter, 1):.0f}%)")

    busy = gpu / wall if kprof else 1.0 - min(est_overhead / t_iter, 1.0)
    print("\nverdict" + ("" if kprof else " (from the overhead estimate of part 3)") + ":")
    if busy < 0.35:
        print(f"   OVERHEAD-BOUND: the GPU computes only {100 * busy:.0f}% of the time.  Most of the time goes to")
        print("   launching many small kernels and waiting for results.  Fewer, larger kernels (all levels")
        print("   in one) would help; a faster GPU would help little.")
    elif busy > 0.7:
        print(f"   GPU-BOUND: the GPU is computing {100 * busy:.0f}% of the time.  A faster GPU, or fewer")
        print("   iterations (a better preconditioner, e.g. multigrid), would help.")
    else:
        print(f"   MIXED: the GPU computes {100 * busy:.0f}% of the time; both kernel fusion and a")
        print("   better preconditioner would help somewhat.")
    print("\nPlease paste everything from 'checkpoint:' down.")
    ti.profiler.print_kernel_profiler_info("count") if os.environ.get("STARSIM_KERNELS") else None


def compare(sim, H, dt_rad, solves):
    import taichi as ti
    g = sim.gas
    from . import grid as _g
    saved = ([l.E.to_numpy() for l in H.levels], [l.Td.to_numpy() for l in H.levels],
             [l.tally.to_numpy() for l in H.levels], g.v.to_numpy(), g.e.to_numpy())
    saved_H = (float(H.L_out), int(H.k_thick))

    def restore():
        for l, E, Td, t in zip(H.levels, *saved[:3]):
            l.E.from_numpy(E); l.Td.from_numpy(Td); l.tally.from_numpy(t)
        g.v.from_numpy(saved[3]); g.e.from_numpy(saved[4])
        H.L_out, H.k_thick = saved_H

    # Agreement is judged on converged solves (tolerance 1e-5): at the run's tolerance (1e-3)
    # an unconverged solve's result depends on float round-off at the ~0.4% level for EITHER
    # solver (two solves of the default solver from the same state can differ by that much),
    # which is not a difference between the solvers (checked 2 Dec, tools/t_radcmp.py).
    rt_run = _g.Mesh.rtol
    tt = {}
    for name, fast in (("default", False), ("packed", True)):
        H.fast_radiation = fast
        restore(); H.radiation(dt_rad); ti.sync()                # warm-up / compile
        restore(); ti.sync(); t0 = time.perf_counter()
        it = H.radiation(dt_rad); ti.sync()
        tt[name] = (time.perf_counter() - t0, it)
        print(f"   {name:8s} at the run's tolerance {rt_run:g}: {1000 * tt[name][0]:7.0f} ms per solve, {it} CG iterations",
              flush=True)
    _g.Mesh.rtol = 1e-5
    print("agreement, both solved to tolerance 1e-5:", flush=True)
    res = {}
    for name, fast in (("default", False), ("packed", True)):
        H.fast_radiation = fast
        times = []
        for _ in range(solves):
            restore(); ti.sync(); t0 = time.perf_counter()
            it = H.radiation(dt_rad); ti.sync()
            times.append(time.perf_counter() - t0)
        tal = sum(l.tally.to_numpy() for l in H.levels) - sum(saved[2])
        res[name] = dict(t=np.median(times), it=it, E=[l.E.to_numpy() for l in H.levels],
                         v=g.v.to_numpy()[:g.n[None]].copy(), q=tal[3], esc=tal[2])
        print(f"   {name:8s}: {1000 * res[name]['t']:7.0f} ms per solve, {it} CG iterations, "
              f"gas->radiation {res[name]['q']:.5e}, escaped {res[name]['esc']:.5e} (1e40 erg)")
    A, B = res["default"], res["packed"]
    worst = 0.0
    for j in range(H.k_thick, len(H.levels)):
        unc = H.levels[j].covered.to_numpy() == 0
        a_, b_ = A["E"][j][unc], B["E"][j][unc]
        worst = max(worst, float(np.max(np.abs(a_ - b_) / np.maximum(np.abs(a_), 1e-30))))
    dv = float(np.abs(A["v"] - B["v"]).max())
    _g.Mesh.rtol = rt_run
    print(f"\n   largest relative difference in the radiation field: {worst:.1e}")
    print(f"   largest difference in a particle velocity: {dv:.1e} km/s")
    print(f"   speed-up at the run's tolerance: {tt['default'][0] / tt['packed'][0]:.1f}x")
    ok = worst < 1e-3 and np.isfinite(worst) and dv < 1e-3
    print("\nverdict: " + ("the packed solver agrees; use --fast-radiation" if ok else
                           "the solvers DISAGREE: do not use --fast-radiation, please report this"))
    print("\nPlease paste everything from 'checkpoint:' down.")


if __name__ == "__main__":
    main()
