"""Headless runner: collapse of an isolated cloud with self-gravity, DSMC gas
microphysics, heating/cooling and implicit FLD radiation.

    python -m starsim.run --preset bonnor_ebert --out runs/be1
    python -m starsim.run --resume runs/be1            # continue from latest checkpoint
    python -m starsim.run --list-presets

While running:  p = pause (writes a checkpoint, then r = resume, q = quit),
                s = snapshot now, q = save checkpoint and quit, Ctrl+C = same as q.
The same commands can be written into  <run>/control.txt  (pause / resume / stop / snapshot).

Snapshots are written every 0.05 dex of central density and every
--snap-dt free-fall times, whichever comes first; checkpoints every
--ckpt-min minutes of wall-clock time.
"""
import argparse, json, os, sys, time, glob, signal
import numpy as np

from .constants import AU, yr, M_sun, G, k_B, m_H, a_rad, CodeUnits
from . import presets as P

SNAP_MAGIC = b"SSNP"


# ----------------------------------------------------------------- utilities
class Keys:
    """Non-blocking key reader (Windows msvcrt; POSIX termios when a tty)."""
    def __init__(self):
        self.win = os.name == "nt"
        self.ok = sys.stdin.isatty()
        if self.ok and not self.win:
            import termios, tty
            self.fd = sys.stdin.fileno(); self.old = termios.tcgetattr(self.fd); tty.setcbreak(self.fd)

    def get(self):
        if not self.ok:
            return None
        if self.win:
            import msvcrt
            return msvcrt.getwch().lower() if msvcrt.kbhit() else None
        import select
        r, _, _ = select.select([sys.stdin], [], [], 0)
        return sys.stdin.read(1).lower() if r else None

    def close(self):
        if self.ok and not self.win:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


def checkpoints(out):
    """complete checkpoints of a run, oldest first (half-written temporary files excluded)"""
    return sorted(p for p in glob.glob(os.path.join(out, "checkpoints", "ckpt_*.npz")) if ".tmp" not in p)


def keep_awake(on=True):
    """Stop Windows from sleeping while a run is going."""
    if os.name == "nt":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def write_snapshot(path, header, arrays):
    """Binary snapshot: magic, u32 header length, JSON header, raw arrays.
    The header lists each array's name, dtype, shape and byte offset."""
    meta = []; off = 0; blobs = []
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        meta.append(dict(name=name, dtype=a.dtype.str, shape=list(a.shape), offset=off))
        blobs.append(a.tobytes()); off += len(blobs[-1])
        pad = (-off) % 8; blobs.append(b"\0" * pad); off += pad
    header = dict(header, arrays=meta)
    hb = json.dumps(header).encode()
    hb += b" " * ((-len(hb) - 8) % 8)
    with open(path + ".tmp", "wb") as f:
        f.write(SNAP_MAGIC); f.write(np.uint32(len(hb)).tobytes()); f.write(hb)
        for b in blobs:
            f.write(b)
    os.replace(path + ".tmp", path)


def _start_density(d):
    """density [g/cm^3] at each particle of a preset's starting cloud, from its 32nd neighbour (--kp-spin)"""
    from scipy.spatial import cKDTree
    x = np.asarray(d["x"], float); r = cKDTree(x).query(x, 33)[0][:, -1]
    return 32 * np.asarray(d["m"], float) * M_sun / (4 / 3 * np.pi * (r * AU) ** 3)


# --------------------------------------------------------------------- sim
class Simulation:
    def __init__(self, cfg, state=None):
        import taichi as ti
        self.cfg = cfg
        kw = dict(device_memory_fraction=0.7) if cfg["arch"] == "cuda" else {}
        if cfg.get("kernel_profiler"):
            kw["kernel_profiler"] = True
        ti.init(arch=getattr(ti, cfg["arch"]), random_seed=cfg.get("seed", 0), offline_cache=True,
                log_level=ti.ERROR, **kw)
        from .dsmc import Gas
        from . import grid as _grid
        _grid.RAD_FP = ti.f64 if cfg.get("rad_fp64", False) else ti.f32
        _grid.RAD_SOLVER = cfg.get("rad_solver", "jacobi")
        from .hierarchy import Hierarchy
        n = cfg["particles"]
        self.n_cap = int(n * cfg.get("split_factor", 3.0)) + 16 if cfg.get("split", False) else int(n * 1.05) + 16
        if state is not None and "m" in state:
            self.n_cap = max(self.n_cap, len(state["m"]) + 16)
        self.gas = Gas(self.n_cap, sigma=cfg["sigma"], z_rot=cfg["z_rot"],
                       ortho_para=cfg.get("h2_spin", "frozen") or "frozen")     # --h2-spin
        self.gas.exact_rounding = bool(cfg.get("exact_rounding", False))     # before any kernel that uses iso() compiles
        self.gas.pair_fix = bool(cfg.get("pair_fix", False))                    # --pair-fix on
        if cfg.get("coll_angmom", False):
            self.gas.enable_coll_angmom()                                    # --coll-angmom on
        if cfg.get("kp_spin", False):
            self.gas.enable_kp_spin()                                        # --kp-spin on
        self.gas.grav_sum = cfg.get("grav_levels", "nested") in ("sum", "sum-gradient")   # before the Hierarchy
        self.gas.grav_gread = cfg.get("grav_levels", "nested") == "sum-gradient"
        self.gas.grav_stencil = int(cfg.get("grav_stencil", 2) or 2)          # before grad() compiles
        if self.gas.grav_stencil == 4 and self.gas.grav_sum:
            raise SystemExit("--grav-stencil 4 is implemented for --grav-levels nested only")
        self.H = Hierarchy(self.gas, N=cfg["grid"], L=cfg["box_AU"], max_levels=cfg.get("max_levels", 12),
                           refine_jeans=cfg.get("refine_jeans", 8.0), n_min=cfg.get("n_min", 8),
                           Z=cfg["Z"], zeta_cr=cfg["zeta_cr"], radiation=cfg["radiation"], gravity=True,
                           T_bg=cfg.get("T_bg", 2.725))
        self.mesh = self.H.root
        from .prof import Prof
        self.prof = Prof(cfg.get("profile", False))
        self.t = 0.0; self.step = 0
        self.last_snap_logrho = -99; self.last_snap_t = -1e99; self.snap_count = 0
        self.history = []
        if state is None:
            self._init_from_preset()
        else:
            self._load(state)

    # ------------------------------------------------------------- set-up
    def _init_from_preset(self):
        c = self.cfg
        d = P.PRESETS[c["preset"]](c["particles"], **c["preset_args"])
        T = d["T"]
        n = len(d["m"])
        g = self.gas
        g.init_uniform(n, T, 1.0, 0.0, e_frac=1.0, mass=1.0, seed=c.get("seed", 0))
        st = g.get_state()
        st["x"] = d["x"].astype(np.float32)
        if c.get("kp_spin", False) and float(c.get("kp_rho", 0) or 0) > 0 and float(c.get("kp_rho", 0)) < d.get("rho_c", 0):
            # --kp-spin on: gas that starts denser than the threshold starts in the kinetic-pressure mode, with the
            # cloud's own flow as bulk velocity (exact: no split of a noisy cell mean) and its thermal velocity as w
            rs = _start_density(d); k = rs > float(c["kp_rho"])
            st["w"] = np.where(k[:, None], st["v"], 0).astype(np.float32); st["kp"] = k.astype(np.float32)
            st["v"] = np.where(k[:, None], d["v"], st["v"] + d["v"]).astype(np.float32)
            print(f"--kp-spin: {int(k.sum())} of {n} particles start in the kinetic-pressure mode with the cloud's own flow")
        else:
            st["v"] = (st["v"] + d["v"]).astype(np.float32)        # thermal + bulk
        st["m"] = d["m"].astype(np.float32)
        g.set_state(st)
        self.mesh.Td.fill(T)
        self.info = d["info"]
        self.m0 = float(d["m"].mean())
        rho_mean = d["m"].sum() * M_sun / (4 / 3 * np.pi * (d["R"] * AU) ** 3)
        self.t_ff0 = np.sqrt(3 * np.pi / (32 * G * rho_mean)) / yr
        print(self.info); print(f"mean-density free-fall time {self.t_ff0:.3e} yr")

    def _load(self, st):
        self.gas.set_state({k: st[k] for k in self.gas.FIELDS if k in st})
        self.H.load(st)
        meta = json.loads(str(st["meta"]))
        for k in ("t", "step", "last_snap_logrho", "last_snap_t", "snap_count", "t_ff0", "info", "m0"):
            setattr(self, k, meta.get(k, getattr(self, k, None)))
        self.eg_remesh = meta.get("eg_remesh", 0.0)
        if getattr(self, "m0", None) is None:
            self.m0 = float(st["m"][st["m"] > 0].max())
        self.history = meta.get("history", [])
        print(f"resumed at t = {self.t:.4e} yr, step {self.step}")

    # ----------------------------------------------------------- checkpoint
    def checkpoint(self, out):
        os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
        st = self.gas.get_state()
        meta = dict(t=self.t, step=self.step, m0=self.m0, last_snap_logrho=self.last_snap_logrho,
                    last_snap_t=self.last_snap_t, snap_count=self.snap_count, t_ff0=self.t_ff0,
                    info=self.info, history=self.history[-5000:], eg_remesh=getattr(self, "eg_remesh", 0.0))
        bad = int(self.gas.count_nonfinite())
        if bad:
            print(f"  checkpoint NOT written: {bad} particles have non-finite values", flush=True)
            return None
        path = os.path.join(out, "checkpoints", f"ckpt_{self.step:08d}.npz")
        tmp = path + ".tmp.npz"
        try:
            # written to a temporary file and renamed only when complete: a crash or power
            # cut during the write leaves the previous checkpoints intact
            np.savez(tmp, meta=json.dumps(meta), **self.H.state(), **st)
            os.replace(tmp, path)
        except OSError as e:                 # e.g. disk full: keep running, keep the old ones
            print(f"  warning: checkpoint not written ({e}); the previous ones are kept", flush=True)
            try:
                os.remove(tmp)
            except OSError:
                pass
            return None
        for o in checkpoints(out)[:-3]:
            os.remove(o)
        return path

    # -------------------------------------------------------------- physics
    def diagnostics(self):
        H = self.H; g = self.gas
        rho_c, T_c, Td_c, lev = H.peak()
        st = g.get_state(); w = st["m"] > 0
        Mg = st["m"][w].astype(np.float64) * M_sun
        v = st["v"][w].astype(np.float64) * 1e5
        vw = st["w"][w].astype(np.float64) * 1e5 if "w" in st else 0 * v
        Ekin = 0.5 * (Mg * ((v ** 2).sum(1) + (vw ** 2).sum(1))).sum()   # bulk + thermal translation
        Eint = (Mg * st["e"][w] * 1e10).sum()
        f2 = st["f2"][w]; fi = st["fi"][w]
        Echem = (Mg * (g.eD * (1 - f2 - fi) + (g.eD + g.eI) * fi) * 1e10).sum()
        Egrav = H.potential_energy()
        Erad = H.radiation_energy()
        tal = H.tally()
        d = dict(t=self.t, step=self.step, rho_max=rho_c, T_c=T_c, Td_c=Td_c, levels=len(H.levels),
                 dx_min_AU=H.finest.dx, Ekin=Ekin, Eint=Eint, Echem=Echem, Egrav=Egrav, Erad=Erad,
                 CR_in=tal[0], line_out=tal[1], rad_out=tal[2], mass_out_E=tal[5], clamp=tal[6], n=int(w.sum()))
        # eg_remesh: change of the measured gravitational energy when levels were added or
        # moved (a finer mesh resolves a deeper potential; that is not energy the gas gained)
        d["Etot"] = Ekin + Eint + Echem + Egrav + Erad + tal[1] + tal[2] + tal[5] - tal[0] - tal[6] \
            - getattr(self, "eg_remesh", 0.0)
        d.update(self.first_core(st, w))
        return d

    FC_RHO = 1e-12           # [g/cm^3] gas denser than this counts as first core

    def first_core(self, st, w):
        """The first core: gas whose (statistics-cell) density exceeds FC_RHO.
        Mass [M_sun], radius holding 90% of it [AU], its mass-weighted infall speed
        over the free-fall speed at that radius (well below 1: held up by pressure),
        and the mass growth rate since the previous call [M_sun/yr]."""
        g = self.gas; n = g.n[None]
        rho = g.rho_p.to_numpy()[:n][w]
        core = rho >= self.FC_RHO
        out = dict(fc_M=0.0, fc_R=0.0, fc_vr=0.0, fc_Mdot=0.0)
        if core.sum() >= 16:
            m = st["m"][w][core].astype(np.float64); x = st["x"][w][core].astype(np.float64)
            v = st["v"][w][core].astype(np.float64)
            c = (m[:, None] * x).sum(0) / m.sum(); vc = (m[:, None] * v).sum(0) / m.sum()
            r = np.linalg.norm(x - c, axis=1)
            o = np.argsort(r); cm = np.cumsum(m[o]) / m.sum()
            R = float(r[o][np.searchsorted(cm, 0.9)])
            vr = ((v - vc) * (x - c)).sum(1) / np.maximum(r, 1e-12)            # km/s, + outward
            M = float(m.sum())
            vff = np.sqrt(2 * G * M * M_sun / max(R * AU, 1e-30)) / 1e5          # km/s
            out.update(fc_M=M, fc_R=R, fc_vr=float(-(m * vr).sum() / M / max(vff, 1e-30)))
        prev = getattr(self, "_fc_prev", None)
        if prev is not None and self.t > prev[0]:
            out["fc_Mdot"] = (out["fc_M"] - prev[1]) / (self.t - prev[0])
        self._fc_prev = (self.t, out["fc_M"])
        return out

    def advance(self):
        """One synchronised step.  With hierarchical time steps (default) this is a
        "big step" of 2^S fine sub-steps: every particle drifts each sub-step, but
        is kicked, collided and heated/cooled only with the step of its own level
        (dt_fine * 2^rung), so coarse levels cost little.  Gravity of a level is
        recomputed when its step ends.  Returns the time advanced [yr]."""
        if not self.cfg.get("hts", True):
            return self._advance_global()
        H = self.H; g = self.gas; pr = self.prof
        pr.start()
        if self.step == 0:
            H.deposit(); H.gravity()
        if not getattr(self, "_locals_ok", False):     # particles' local density/temperature
            H.deposit()                                  # (not in checkpoints) before the first step
            R, off = H.random_lattice()
            for l in H.levels:
                l.particle_locals(R, off, H.M)
            self._locals_ok = True
            if H.kp_on:
                H.kp_setup(); H.kp_forces()
        cfl, ff = self.cfg["cfl"], self.cfg["ff_frac"]
        dts_lev = H.level_timesteps(cfl, ff)
        dtf, s = H.rungs(dts_lev, int(self.cfg.get("max_rung", 6)))
        # Integer time: the big step is 2^U units.  Level k steps 2^rl[k] units.  Each level
        # re-evaluates its step whenever it is synchronised and may shrink it (by powers of
        # two, down to 2^-X of the initial finest step) at any point in the big step, so a
        # core that contracts during a big step is followed.
        X = int(self.cfg.get("rung_depth", 10))
        S = int(s.max()); U = S + X; T = 1 << U
        unit = dtf / (1 << X)                           # [yr]
        rl = (s + X).astype(int)
        self.rungs = s
        sl = np.zeros(64, np.int32)
        sl[:len(rl)] = rl; g.s_lev.from_numpy(sl)
        g.set_rungs()
        pr.lap("timestep")
        t0 = self.t; tau = 0; lost = 0; nsub = 0
        nl = len(H.levels)
        while tau < T:
            rmin = min(int(g.min_rung()), int(rl.min()))
            h = (1 << rmin) - tau % (1 << rmin)
            H.grav_gather()                             # --grav-levels sum: summed acceleration
            H.kick_rungs(tau, unit)                     # opening half kicks
            lost += (H.root.drift_c if H.compensated_drift else H.root.drift)(h * unit)
            tau += h; nsub += 1
            self.t = t0 + tau * unit
            pr.lap("kick+drift")
            sync = [k for k in range(nl) if tau % (1 << int(rl[k])) == 0]
            rad_now = self.cfg["radiation"] and ((self.step + 1) % self.cfg.get("rad_every", 4) == 0 or tau == T)
            # statistics sums only where they are used this sub-step: levels whose step
            # ends (collisions, heating/cooling) or all of them before a radiation solve
            stat_lv = None if (rad_now or H.safe_mode) else set(sync)
            H.deposit(stat_levels=stat_lv)
            pr.lap("deposit")
            H.gravity(due_levels=set(sync))
            pr.lap("gravity")
            if H.kp_on:
                H.kp_forces(set(sync))
                pr.lap("kinetic pressure")
            H.grav_gather()
            H.kick_rungs(tau, unit)                     # closing half kicks
            dts_due = [(1 << int(rl[k])) * unit * yr if k in sync else 0.0 for k in range(nl)]
            if tau < T and sync:
                # synchronised levels re-evaluate their step (coarse to fine): no finer
                # level steps longer than its parent; a step can only grow where aligned
                tz = (tau & -tau).bit_length() - 1
                new = H.level_timesteps(cfl, ff, set(sync))
                for k in sync:
                    r = int(np.floor(np.log2(max(new[k], unit) / unit))) if np.isfinite(new[k]) else U
                    r = min(r, tz, int(rl[k - 1]) if k > 0 else U)
                    rl[k] = max(r, 0)
                for k in sorted(sync, reverse=True):
                    if k - 1 in sync:
                        rl[k - 1] = min(rl[k - 1], rl[k] + 1)
                sl[:nl] = rl; g.s_lev.from_numpy(sl)
                g.reassign_rungs(tau, tz)
            pr.lap("timestep")
            H.collide_levels(dts_due)
            pr.lap("collisions")
            self.step += 1
            if self.step % 5 == 0:
                self._split()                            # uses this sub-step's collision pairs
                pr.lap("splitting")
            H.deposit(stat_levels=stat_lv)
            H.thermal_levels(dts_due)
            pr.lap("heating/cooling")
            # radiation: implicit, solved every rad_every sub-steps and at the end of the big step
            # (no new deposit: heating/cooling changes neither masses nor the particles'
            # statistics-cell temperatures that the radiation reads)
            self.rad_dt = getattr(self, "rad_dt", 0.0) + h * unit * yr
            if rad_now:
                if H.safe_mode:
                    H.deposit()
                self.cg_it = H.radiation(self.rad_dt)
                self.rad_dt = 0.0
                pr.lap("radiation")
            pr.step_done()
            if pr.on and self.step % 50 == 0:
                print(pr.report() + f"  [levels {nl}, level steps "
                      f"{[float(f'{(1 << int(r)) * unit:.3g}') for r in rl]} yr, "
                      f"radiation CG iterations {getattr(self, 'cg_it', [])}]", flush=True)
                if self.step % 250 == 0:
                    rep = H.speed_report()
                    if rep:
                        print("  " + rep, flush=True)
            pr.start()
        self.t = t0 + T * unit
        if H.kp_on:
            self._kp_energy_fix()
        self._after_step(lost, nsub)
        return T * unit

    def _kp_energy_fix(self):
        """Kinetic-pressure particles: the mesh's P dV heating and its pressure work on
        the bulk motion (and the relaxation towards the interpolated mean flow) agree
        only up to discretisation noise.  The big step's net mismatch, booked in kp_R,
        goes back into the random motion of all kinetic-pressure particles alike, so
        energy is conserved."""
        g = self.gas
        R = float(g.kp_R[None]); g.kp_R[None] = 0.0
        Ew, nkp = g.kp_energy()
        self.n_kp = int(nkp)
        if Ew > 0 and R != 0:
            s2 = max(1.0 + R / Ew, 0.25)
            g.kp_scale(float(np.sqrt(s2)))
            self.kp_fix = R / Ew
        else:
            self.kp_fix = 0.0

    def _after_step(self, lost, nsub):
        """at a synchronisation point: compaction, splitting, refinement, recentring"""
        H = self.H; g = self.gas; pr = self.prof
        bad = int(g.count_nonfinite())
        if bad:
            raise FloatingPointError(f"{bad} particles have non-finite positions/velocities/energies "
                                     f"after step {self.step}")
        self.n_lost = getattr(self, "n_lost", 0) + lost
        compacted = False
        if self.n_lost > 0.01 * g.n[None]:
            g.compact()
            H.deposit()                  # compaction re-orders particles: re-label their levels
            self.n_lost = 0
            compacted = True
        if nsub == 1 and self.step % 5 == 0 and not compacted:
            self._split()                # global stepping: the step's collision pairs
        pr.lap("splitting")
        eg0 = H.potential_energy()
        refined, cells = H.maybe_refine()
        # kinetic-pressure mode needs the pressure profile resolved, and a collapsing
        # core can outrun one new level per big step: allow a few at once
        extra = 0
        while refined and H.kp_on and extra < 3:
            H.deposit()
            again, cells = H.maybe_refine()
            if not again:
                break
            extra += 1
        last = getattr(self, "_last_recenter", 0)
        moved = []
        if self.step - last >= 10 and len(H.levels) > 1:
            self._last_recenter = self.step
            moved = H.recenter()
        if moved:
            print(f"  moved refinement levels {moved[0]}-{moved[-1]} to follow the core "
                  f"(finest box now centred at {np.round(H.finest.center, 3).tolist()} AU)")
        if refined:
            print(f"  added refinement level{'s' if extra else ''} {len(H.levels)-1-extra}"
                  f"{'-' + str(len(H.levels)-1) if extra else ''}: finest box {H.finest.L:.4g} AU, cells {H.finest.dx:.4g} AU")
        if refined or moved:
            H.deposit(); H.gravity()
            self.eg_remesh = getattr(self, "eg_remesh", 0.0) + (H.potential_energy() - eg0)
        if H.kp_on and (refined or moved or compacted):
            # per-particle pressure force and velocity gradient: particles were re-ordered
            # (compaction) or the levels changed
            if not (refined or moved):
                H.deposit()
            H.kp_setup(); H.kp_forces()
        pr.lap("refine")

    def _split(self):
        """split particles where the local Jeans mass holds fewer than jeans_particles
        of them, down to m0 / max_split (on the current collision pairs)"""
        if not self.cfg.get("split", False):
            return
        g = self.gas
        made = g.split(float(self.cfg.get("jeans_particles", 1000.0)),
                       float(self.m0) / float(self.cfg.get("max_split", 256)), self.n_cap)
        if g.n[None] > self.n_cap:
            g.n[None] = self.n_cap
        if made:
            self.H.deposit()
            if g.n[None] >= self.n_cap and not getattr(self, "_cap_warned", False):
                print("  note: particle capacity reached; no further splitting (raise --split-factor)")
                self._cap_warned = True

    def _advance_global(self):
        """the original scheme: every particle steps with the smallest level step"""
        H = self.H; g = self.gas; pr = self.prof
        pr.start()
        if self.step == 0:
            H.deposit(); H.gravity()
        dt = H.timestep(self.cfg["cfl"], self.cfg["ff_frac"]); dts = dt * yr
        pr.lap("timestep")
        H.kick(0.5 * dt)
        lost = (H.root.drift_c if H.compensated_drift else H.root.drift)(dt)
        pr.lap("kick+drift")
        H.deposit()
        pr.lap("deposit")
        H.gravity(self.step)
        pr.lap("gravity")
        H.kick(0.5 * dt)
        H.collide(dts)
        pr.lap("collisions")
        H.deposit()
        H.thermal(dts)
        pr.lap("heating/cooling")
        self.rad_dt = getattr(self, "rad_dt", 0.0) + dts
        if self.cfg["radiation"] and (self.step % self.cfg.get("rad_every", 4) == 0):
            H.deposit()
            self.cg_it = H.radiation(self.rad_dt)
            self.rad_dt = 0.0
            pr.lap("radiation")
        self.t += dt; self.step += 1
        self._after_step(lost, 1)
        pr.step_done()
        if pr.on and self.step % 50 == 0:
            print(pr.report() + f"  [levels {len(H.levels)}, radiation CG iterations {getattr(self, 'cg_it', [])}]",
                  flush=True)
        return dt

    def central_particle_mass(self):
        """median mass of the particles in the finest box [M_sun]"""
        g = self.gas; n = g.n[None]
        lev = g.lev_leaf.to_numpy()[:n]; m = g.m.to_numpy()[:n]
        w = (lev == len(self.H.levels) - 1) & (m > 0)
        return float(np.median(m[w])) if w.any() else float(self.m0)

    def snapshot(self, out, reason=""):
        m = self.mesh; g = self.gas; H = self.H
        os.makedirs(os.path.join(out, "snapshots"), exist_ok=True)
        st = g.get_state(); w = st["m"] > 0
        R, off = H.random_lattice()
        for l in H.levels:
            l.particle_locals(R, off, H.M)
        rho_p = g.rho_p.to_numpy()[:g.n[None]][w]; T_p = g.T_p.to_numpy()[:g.n[None]][w]
        lev = g.lev_leaf.to_numpy()[:g.n[None]][w].astype(np.int8)
        d = self.diagnostics()
        N = m.N; k = N // 2; fz = H.finest
        hdr = dict(version=1, t_yr=float(self.t), step=int(self.step), reason=reason, info=self.info, t_ff0_yr=self.t_ff0,
                   box_AU=m.L, grid=N, levels=[dict(center=list(map(float, l.center)), L=l.L) for l in H.levels],
                   units=dict(x="AU", v="km/s", rho="g/cm^3", T="K", E_rad="erg/cm^3", m="M_sun"),
                   Z=float(self.cfg.get("Z", 0.02)),
                   diag={k2: (float(v2) if isinstance(v2, (int, float, np.floating, np.integer)) else v2)
                         for k2, v2 in d.items()})
        arrays = dict(x=st["x"][w].astype(np.float32), v=st["v"][w].astype(np.float16),
                      m=st["m"][w].astype(np.float32),
                      rho=rho_p.astype(np.float32), T=T_p.astype(np.float32),
                      f2=st["f2"][w].astype(np.float16), fi=st["fi"][w].astype(np.float16),
                      slice_rho=m.rho.to_numpy()[:, :, k].astype(np.float32),
                      slice_T=m.T.to_numpy()[:, :, k].astype(np.float32),
                      slice_Erad=m.E.to_numpy()[:, :, k].astype(np.float32), lev=lev,
                      fslice_rho=fz.rho.to_numpy()[:, :, k].astype(np.float32),
                      fslice_T=fz.T.to_numpy()[:, :, k].astype(np.float32),
                      fslice_Erad=fz.E.to_numpy()[:, :, k].astype(np.float32))
        path = os.path.join(out, "snapshots", f"snap_{self.snap_count:05d}.ssnp")
        write_snapshot(path, hdr, arrays)
        self.snap_count += 1
        return path, d


def default_config(a):
    return dict(preset=a.preset, preset_args=json.loads(a.preset_args), particles=a.particles, grid=a.grid,
                box_AU=None, arch=a.arch, sigma=2e-15, z_rot=5.0, Z=0.02, zeta_cr=a.zeta_cr,
                radiation=not a.no_radiation, cfl=a.cfl or 0.25, ff_frac=a.ff_frac or 0.0167, snap_dlogrho=0.05, snap_dt_ff=0.02, snap_wall_min=10,
                ckpt_min=a.ckpt_min if a.ckpt_min is not None else 20.0, max_hours=a.max_hours if a.max_hours is not None else 12.0, seed=a.seed, jeans_cells=4.0, T_bg=a.t_bg,
                max_levels=a.max_levels if a.max_levels is not None else 20,
                refine_jeans=a.refine_jeans if a.refine_jeans is not None else 16.0, n_min=8, profile=a.profile,
                rad_fp64=a.rad_fp64 == "on", rad_every=a.rad_every, rad_solver=a.rad_solver,
                hts=not a.no_hts, max_rung=a.max_rung,
                split=not a.no_split, split_factor=a.split_factor,
                jeans_particles=a.jeans_particles if a.jeans_particles is not None else 1000.0,
                max_split=a.max_split if a.max_split is not None else 256.0,
                coll_f=a.low_conduction or 0.0,
                kp_rho=a.kinetic_pressure if a.kinetic_pressure is not None else 1e-13,
                kp_split=a.kp_split if a.kp_split is not None else 0.0625,
                kp_method=a.kp_method or "sph", kp_ngb=a.kp_ngb or 64,
                sph_nlist=a.sph_nlist != "off", sph_relax=a.sph_relax if a.sph_relax is not None else 3,
                sph_balsara=a.sph_balsara == "on", h2_spin=a.h2_spin or "frozen",
                rad_rtol=a.rad_rtol if a.rad_rtol is not None else 1e-4,
                fast_radiation=a.fast_radiation != "off",
                rad_fused=a.rad_fused == "on",
                rad_precond=a.rad_precond or "jacobi", rad_sums=a.rad_sums or "atomic",
                kick_sums=a.kick_sums or "atomic", rad_cg64=a.rad_cg64 == "on", compensated_drift=a.compensated_drift == "on",
                cell_scan=a.cell_scan or "blocks", coll_angmom=a.coll_angmom == "on", pair_fix=a.pair_fix == "on", kp_spin=a.kp_spin == "on", kp_split_rho=a.kp_split_rho or 0.0, sph_reach=a.sph_reach or 1, rad_lean=a.rad_lean == "on", rad_extrap=a.rad_extrap == "on", rad_atol=a.rad_atol,
                lev_loops=a.lev_loops == "on", gpu_gravity=a.gpu_gravity == "on",
                few_reads=a.few_reads == "on",
                grav_split=a.grav_split or "cell", exact_rounding=a.exact_rounding == "on",
                grav_levels=a.grav_levels or "nested",
                grav_stencil=a.grav_stencil or (4 if (a.grav_levels or "nested") == "nested" else 2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="bonnor_ebert", choices=sorted(P.PRESETS))
    ap.add_argument("--preset-args", default="{}", help='JSON, e.g. {"mass": 2, "beta": 0.02}')
    ap.add_argument("--particles", type=int, default=500000)
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--arch", default="cuda", help="cuda (NVIDIA), vulkan or cpu")
    ap.add_argument("--zeta-cr", type=float, default=3e-17, help="cosmic-ray ionisation rate [1/s]")
    ap.add_argument("--no-radiation", action="store_true")
    ap.add_argument("--coll-angmom", choices=["on", "off"], default=None,
                    help="on: give each collision cell back the angular momentum its random-direction "
                         "collisions erase (energy and momentum kept; needed for rotating clouds; experimental)")
    ap.add_argument("--kp-spin", choices=["on", "off"], default=None,
                    help="on: gas that switches to the kinetic-pressure mode keeps its collision cell's rotation (without "
                         "it the bulk velocity is the cell's mean flow and that rotation is lost), and gas of a new run that starts "
                         "above the threshold starts in that mode with the cloud's own flow.  Kept by the run once set")
    ap.add_argument("--kp-split-rho", type=float, default=None, metavar="RHO",
                    help="--kp-split acts only above RHO g/cm^3 (default 0: wherever the kinetic-pressure mode is on); for a low "
                         "--kinetic-pressure threshold, e.g. 1e-13.  Kept by the run once set")
    ap.add_argument("--sph-reach", type=int, choices=[1, 2, 3, 4], default=None,
                    help="SPH neighbours up to K coarsest cells away instead of 1, so that thin outer gas finds enough of them "
                         "(for a low --kinetic-pressure threshold).  Kept by the run once set")
    ap.add_argument("--pair-fix", choices=["on", "off"], default=None,
                    help="on: fixes the collision pairing on sub-steps where some levels sit out (leftover "
                         "list entries made extra pairs, so a particle could be in two collisions at once; experimental)")
    ap.add_argument("--h2-spin", choices=["frozen", "equilibrium"], default=None,
                    help="heat capacity of H2's rotation.  frozen (default): ortho:para fixed at 3:1, rotation stores "
                         "no heat below ~80 K (gamma 5/3).  equilibrium: ortho/para follow the temperature (gamma dips "
                         "to ~1.3 near 50 K), as in the equation of state of Vaytet & Haugboelle 2017.  Real gas lies "
                         "between (conversion is slow).  New runs only: it changes the meaning of the stored energies")
    ap.add_argument("--t-bg", type=float, default=2.725,
                    help="temperature of the radiation bathing the box [K]; 2.725 = CMB only (isolated). "
                         "~8-10 mimics the dust heating of the interstellar radiation field")
    ap.add_argument("--max-levels", type=int, default=None,
                    help="maximum number of nested refinement levels; default 20 (12 before 4 Dec)")
    ap.add_argument("--refine-jeans", type=float, default=None, metavar="CELLS",
                    help="add a refinement level when the Jeans length at the finest density peak spans "
                         "fewer than CELLS finest cells.  Default 16 for new runs (8 before 4 Dec: the "
                         "first core's central gravity was then 4-12%% too weak and it contracted far too "
                         "slowly, NEXT_STEPS 'Refinement convergence').  Refinement also stops where the "
                         "peak no longer holds 64 particles per 2x2x2 cells.  Can be changed when resuming")
    ap.add_argument("--ckpt-min", type=float, default=None,
                    help="minutes of wall-clock time between checkpoints (default 20; can be changed on --resume)")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop (with a checkpoint) after this many hours of wall-clock time; default 12")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/run1")
    ap.add_argument("--resume", default=None, help="run folder to resume from its latest checkpoint")
    ap.add_argument("--list-presets", action="store_true")
    ap.add_argument("--profile", action="store_true", help="every 50 steps, print milliseconds spent in each part")
    ap.add_argument("--no-split", action="store_true",
                    help="do not split particles (by default particles split in two wherever the local "
                         "Jeans mass holds fewer than --jeans-particles of them)")
    ap.add_argument("--split", action="store_true",
                    help="turn splitting on when resuming a run that was started without it")
    ap.add_argument("--jeans-particles", type=float, default=None,
                    help="target number of particles per local Jeans mass (splitting); default 1000; "
                         "can be raised when resuming")
    ap.add_argument("--max-split", type=float, default=None,
                    help="lightest particle allowed: starting mass / this; default 256; can be changed "
                         "when resuming")
    ap.add_argument("--kinetic-pressure", type=float, nargs="?", const=1e-13, default=None, metavar="RHO",
                    help="kinetic-pressure mode for gas denser than RHO g/cm^3 (new runs: on at 1e-13; "
                         "--kinetic-pressure 0 for pure DSMC everywhere): particles move "
                         "with their bulk velocity; their random velocities give the pressure through the mesh "
                         "(no equation of state) and no longer carry heat between particles.  Kept by the "
                         "run once set; --kinetic-pressure 0 switches it off")
    ap.add_argument("--cfl", type=float, default=None,
                    help="Courant factor of the time steps (default 0.25; 0.3 before 4 Dec); smaller = more accurate energy "
                         "in a deep collapse, proportionally slower; can be changed when resuming")
    ap.add_argument("--ff-frac", type=float, default=None,
                    help="time step limit as a fraction of the local free-fall time (default 0.0167; 0.02 "
                         "before 4 Dec); "
                         "can be changed when resuming")
    ap.add_argument("--kp-split", type=float, default=None, metavar="F",
                    help="with --kinetic-pressure: split particles in the kinetic-pressure gas down to F x the "
                         "starting particle mass (default 0.0625 for new runs; 0 = off), so the core's pressure profile is resolved; "
                         "kept by the run once set; 0 switches it off")
    ap.add_argument("--kp-method", choices=["mesh", "mesh-checked", "sph"], default=None,
                    help="with --kinetic-pressure: how the pressure of the particles' random motion is measured. "
                         "sph (default for new runs since 4 Dec): among ~--kp-ngb nearest neighbours, pair forces, "
                         "no grid.  mesh (the original): on the refinement grids - imprints the grid (jets along "
                         "the axes, energy drift); mesh-checked: grids, but only cells with enough particles, "
                         "smoothed stencil (test only).  Kept by the run once set")
    ap.add_argument("--kp-ngb", type=int, default=None,
                    help="with --kp-method sph: neighbours inside a particle's kernel (default 64)")
    ap.add_argument("--sph-nlist", choices=["on", "off"], default=None,
                    help="with --kp-method sph: find the neighbours once per evaluation and keep them in a "
                         "list for the density and force passes (same pairs, same results up to round-off, "
                         "tools/t_nlist.py; default on for new runs since 4 Dec).  Kept by the run once set; can be changed "
                         "when resuming")
    ap.add_argument("--sph-balsara", choices=["on", "off"], default=None,
                    help="with --kp-method sph: shear switch on the pair viscosity (Balsara 1995), for rotating "
                         "clouds and disks: without it the viscosity also acts in differential rotation, heating "
                         "the gas and moving angular momentum outwards (default off).  Kept by the run once set; "
                         "can be changed when resuming")
    ap.add_argument("--sph-relax", type=int, default=None, metavar="N",
                    help="with --kp-method sph: passes that adjust each smoothing length towards --kp-ngb "
                         "neighbours before the final density (default 3).  Fewer is faster; h then follows "
                         "the density with a lag of a few substeps.  Kept by the run once set")
    ap.add_argument("--low-conduction", type=float, nargs="?", const=2.0, default=None, metavar="F",
                    help="collisions that limit the particle method's artificial heat conduction: a "
                         "pair a distance d apart collides at most at the rate F <g>/d (default F=2), "
                         "and partners are near neighbours inside the collision cell.  Kept by the "
                         "run once set; --low-conduction 0 switches it off")
    ap.add_argument("--split-factor", type=float, default=3.0,
                    help="particle capacity for splitting, as a multiple of --particles; default 3")
    ap.add_argument("--safe", action="store_true",
                    help="(now the default; kept so older commands still work)")
    ap.add_argument("--fast-radiation", nargs="?", const="on", choices=["on", "off"], default=None,
                    help="radiation solver with all thick levels in one set of arrays (radpack.py): "
                         "same results, far fewer GPU launches and waits (validated 2 Dec; "
                         "python -m starsim.radbench <run> --compare).  On by default for new runs since "
                         "4 Dec and kept by the run; older runs need it given once on resume (then kept); "
                         "--fast-radiation off for the default solver")
    ap.add_argument("--rad-fused", choices=["on", "off"], default=None,
                    help="(opt-in, experimental, 5 Dec) with --fast-radiation: conjugate-gradient "
                         "iteration in two GPU kernels (6 GPU tasks) instead of four (12 tasks); the same "
                         "arithmetic up to round-off.  Fewer launches: for fast GPUs where launches dominate.  "
                         "Kept by the run once set")
    ap.add_argument("--rad-precond", choices=["jacobi", "mg", "poly"], default=None,
                    help="(opt-in, experimental, 5 Dec) with --fast-radiation: preconditioner of the "
                         "radiation solve.  jacobi (default): diagonal.  mg: a multigrid V-cycle on each "
                         "level - fewer iterations, more work per iteration.  poly (8 Dec; needs --rad-sums "
                         "tree): a first-degree polynomial in the Jacobi-scaled operator.  Same equations and the same "
                         "convergence test (--rad-rtol).  Kept by the run once set")
    ap.add_argument("--rad-sums", choices=["atomic", "tree"], default=None,
                    help="(opt-in, experimental, 6 Dec) with --fast-radiation: how the solver's "
                         "float64 sums are formed.  atomic (default, the original): atomic adds, fast on "
                         "the GTX 1050 but slow on RTX 3090 and emulated on GPUs newer than Taichi knows "
                         "(RTX 40xx/50xx, H100).  tree: three passes without atomics, fixed order (the "
                         "same scalars every run).  Same equations, same accuracy.  Kept by the run once set")
    ap.add_argument("--rad-cg64", choices=["on", "off"], default=None,
                    help="(opt-in, experimental, 8 Dec) packed radiation solver (--fast-radiation): the CG "
                         "vectors in float64, the operator and the radiation fields float32.  The float32 CG "
                         "loses its convergence to round-off (~4x more iterations); this keeps CG's "
                         "convergence for ~5 extra arrays per thick level (--rad-fp64 doubles all radiation "
                         "memory).  Use with --rad-sums tree (no float64 atomics).  Kept by the run once set")
    ap.add_argument("--kick-sums", choices=["atomic", "tree"], default=None,
                    help="(opt-in, experimental, 6 Dec) how the kicks' float64 energy ledger (kinetic-"
                         "pressure booking and the gravity-work diagnostic) is summed.  atomic (default, the "
                         "original): one atomic add per particle, fast on the GTX 1050, slow on RTX 3090/50xx. "
                         "tree: private sums per thread, then one block adds them, no atomics.  Same kicks, "
                         "same ledger up to round-off.  Kept by the run once set")
    ap.add_argument("--compensated-drift", choices=["on", "off"], default=None,
                    help="(opt-in, experimental, 7 Dec) positions are float32 in AU; near the core a short "
                         "substep's move v dt is often below their rounding step, so it was lost (be_500k_5090: "
                         "30-65%% of position components per substep in the first-core phase).  on: each drift "
                         "keeps the part rounding dropped and adds it at the next one (one extra float32 vector "
                         "per particle).  off (default): the original drift.  Kept by the run once set")
    ap.add_argument("--rad-lean", choices=["on", "off"], default=None,
                    help="(opt-in, experimental, 8 Dec) packed radiation CG with fewer memory passes per "
                         "iteration: p.Ap summed inside the matvec, z not stored.  Only with float64 CG "
                         "vectors and tree sums (--rad-cg64 on or --rad-fp64 on, --rad-sums tree), Jacobi, "
                         "not --rad-fused; otherwise ignored.  Same solve up to round-off.  Kept by the run once set")
    ap.add_argument("--rad-atol", type=float, default=None,
                    help="(opt-in, experimental, 8 Dec) packed radiation solver: a cell counts as converged when "
                         "its residual is below rtol |E| or ATOL times the energy floor (a 10 K field).  Default: "
                         "the original test (ATOL = rtol: 1e-4 of a 10 K field near the floor, which the coldest "
                         "cells take most of the iterations to reach).  Kept by the run once set; 0 restores the original")
    ap.add_argument("--rad-extrap", choices=["on", "off"], default=None,
                    help="(opt-in, experimental, 8 Dec) packed radiation solver (--fast-radiation): start "
                         "each solve from E + (dt/dt_prev)(E - E_prev), the last two solutions, instead of "
                         "E, on levels whose box has not moved (limited to [E/2, 2E]).  Changes only where "
                         "the CG starts; it still stops at --rad-rtol.  Kept by the run once set")
    ap.add_argument("--cell-scan", choices=["blocks", "tiled"], default=None,
                    help="(opt-in, experimental, 8 Dec) prefix sum over the DSMC collision cells (every "
                         "substep, all levels).  blocks (default, the original): one thread per 512 cells, "
                         "60-88 ms per substep on the GTX 1050.  tiled: 4 cells per thread in a tree of "
                         "levels, memory access the GPU can combine.  Integer sums: the same result bit for "
                         "bit.  Kept by the run once set")
    ap.add_argument("--lev-loops", choices=["on", "off"], default=None,
                    help="(opt-in, experimental, 5 Dec) the per-level GPU loops of the deposit (mass, level "
                         "labels, statistics), the kicks and the collision locals in one kernel call for "
                         "all levels instead of one or four calls per level; the same loops, same results up to "
                         "round-off.  Fewer kernel calls (for fast GPUs).  Kept by the run once set")
    ap.add_argument("--gpu-gravity", choices=["on", "off"], default=None,
                    help="(opt-in, experimental, 5 Dec) gravity FFTs and the parent-to-child "
                         "interpolation in GPU memory (CuPy) instead of copies through the host and "
                         "scipy on the CPU; same potential up to round-off.  Default nested gravity only "
                         "(--grav-split cell, --grav-levels nested).  Kept by the run once set")
    ap.add_argument("--few-reads", choices=["on", "off"], default=None,
                    help="(opt-in, experimental, 5 Dec) packed radiation solver: the restart test "
                         "at each convergence check on the GPU, one number read by the host per "
                         "check instead of three; same algorithm.  Kept by the run once set")
    ap.add_argument("--fast-gpu", action="store_true",
                    help="(opt-in, experimental) shorthand for --rad-fused on --lev-loops on --gpu-gravity on "
                         "--few-reads on (each can still be switched off on its own; kept by the run)")
    ap.add_argument("--robust-dt", action="store_true",
                    help="Courant time step from the gas (largest cell bulk speed + sound speed) instead "
                         "of the fastest single particle; can be switched on when resuming")
    ap.add_argument("--experimental-fast", action="store_true",
                    help="experimental speed-ups (device-side solver scalars, partial statistics); "
                         "they produced NaNs on a GTX 1050 - for testing only")
    ap.add_argument("--no-hts", action="store_true",
                    help="no hierarchical time steps: every particle steps with the finest level's step")
    ap.add_argument("--max-rung", type=int, default=6,
                    help="hierarchical time steps: coarsest step at most 2^this x the finest; default 6")
    ap.add_argument("--rad-rtol", type=float, default=None,
                    help="convergence tolerance of the implicit radiation solve (largest relative residual; "
                         "default 1e-4 for new runs since 4 Dec, 1e-3 before).  At 1e-3 the gas-radiation exchange of a solve is off by ~0.5-0.9%% "
                         "and not reproducible to better than ~0.4%%; 1e-4: ~0.1%% (twice the iterations).  "
                         "With --fast-radiation, 1e-4 is still faster than the default solver at 1e-3.  "
                         "Kept by the run once set; can be changed when resuming")
    ap.add_argument("--grav-split", choices=["cell", "particle"], default=None,
                    help="how a refinement box's own mass is separated from its parent's potential.  "
                         "cell (default, the original): by grid cell - a particle within one cell of a box "
                         "face is counted with weight 0.75-1.25 by the finer level, and the force is then "
                         "not the gradient of the booked Egrav (Etot drift, tools/t_gravb.py).  particle "
                         "(experimental): by particle, clouds kept whole - each particle counted once on "
                         "every level.  Kept by the run once set; can be changed when resuming (the change "
                         "of the measured Egrav is booked like a re-mesh)")
    ap.add_argument("--grav-stencil", type=int, choices=[2, 4], default=None,
                    help="difference stencil of the gravity field on each level.  4 is the default for new "
                         "runs since 4 Dec (with --grav-levels nested).  2 (the original): centred 2nd order; its CIC-read force does 1 - (k dx)^2/6 of the work "
                         "the booked Egrav needs, the main cause of the Etot drift (~1%% of the gravity "
                         "work, tools/t_stencil.py).  4: 4th order (2/3, -1/12) away from "
                         "box faces (2nd order within 2 cells of a face); --grav-levels nested only.  Egrav "
                         "is unchanged, so it can be switched freely when resuming")
    ap.add_argument("--grav-levels", choices=["nested", "sum", "sum-gradient"], default=None,
                    help="how the refinement levels' potentials are combined.  nested (default, the "
                         "original): a child takes its parent's potential of the outside mass, "
                         "interpolated to its cells; the force between particles on different levels is "
                         "then not reciprocal (1-20%% near a box face, tools/t_gpair.py) and Etot drifts "
                         "by ~1%% of the gravity work.  sum (experimental): a particle feels each coarser "
                         "level's potential of that level's own particles, read on that level's grid, plus "
                         "its own level's potential of its box: reciprocal forces, one pair energy.  "
                         "sum-gradient (experimental): the same potentials, force = exact gradient of the "
                         "CIC-read potential (energy-consistent; not exactly momentum-conserving).  Kept "
                         "by the run once set; can be changed when resuming (the change of the measured "
                         "Egrav is booked like a re-mesh)")
    ap.add_argument("--exact-rounding", choices=["on", "off"], default=None,
                    help="random directions (collisions, kinetic-pressure isotropy, splitting) and the "
                         "energy rescales of the kinetic-pressure kicks built in double precision.  off "
                         "(default, the original): with the GPU's fast sin/cos a direction's squared length "
                         "averages 1 - 9.8e-8, and an f32 rescale w sqrt(E1/E0) loses 2e-8 of E1 on "
                         "average: every collision and kick loses energy (~3e37 erg/yr in the first core "
                         "of be_500k_sph2, tools/t_estage.py).  on (experimental): unbiased to <~3e-9.  "
                         "Kept by the run once set; can be changed when resuming")
    ap.add_argument("--rad-every", type=int, default=4,
                    help="solve the (implicit) radiation every N steps with the accumulated time step")
    ap.add_argument("--rad-solver", default="jacobi", choices=["jacobi", "mg"],
                    help="radiation preconditioner: jacobi (cheap iterations) or mg (multigrid, fewer iterations)")
    ap.add_argument("--rad-fp64", nargs="?", const="on", default=None, choices=["on", "off"],
                    help="float64 radiation fields and solver (opt-in).  Measured 8 Dec on the GTX 1050: the "
                         "float32 CG loses its convergence to round-off (4x more iterations), so float64 is "
                         "faster overall (1.6x whole-run speed in the first-core phase) and more accurate.  "
                         "Use with --rad-sums tree on fast GPUs (no float64 atomics in the CG then).  "
                         "Stored in config.json; can be changed on resume")
    a = ap.parse_args(argv)
    if a.fast_gpu:
        for _k in ("rad_fused", "lev_loops", "gpu_gravity", "few_reads"):
            if getattr(a, _k) is None:
                setattr(a, _k, "on")
    if a.list_presets:
        for k, f in P.PRESETS.items():
            print(f"{k:22s} {f.__doc__.strip().splitlines()[0] if f.__doc__ else ''}")
        return
    if a.resume:
        out = a.resume
        cfg = json.load(open(os.path.join(out, "config.json")))
        if a.arch: cfg["arch"] = a.arch
        cfg["profile"] = a.profile
        cfg["rad_solver"] = a.rad_solver
        # limits that may be changed when resuming
        if a.max_levels is not None: cfg["max_levels"] = a.max_levels
        if a.max_hours is not None: cfg["max_hours"] = a.max_hours
        if a.split: cfg["split"] = True
        if a.no_hts: cfg["hts"] = False
        cfg.setdefault("max_rung", a.max_rung)
        if a.no_split: cfg["split"] = False
        cfg.setdefault("jeans_particles", 1000.0); cfg.setdefault("max_split", 256.0)
        if a.jeans_particles is not None: cfg["jeans_particles"] = a.jeans_particles
        if a.max_split is not None: cfg["max_split"] = a.max_split
        if a.low_conduction is not None: cfg["coll_f"] = a.low_conduction
        if a.kinetic_pressure is not None: cfg["kp_rho"] = a.kinetic_pressure
        if a.kp_split is not None: cfg["kp_split"] = a.kp_split
        if a.kp_method is not None: cfg["kp_method"] = a.kp_method
        if a.kp_ngb is not None: cfg["kp_ngb"] = a.kp_ngb
        if a.sph_nlist is not None: cfg["sph_nlist"] = a.sph_nlist == "on"
        if a.h2_spin is not None and a.h2_spin != (cfg.get("h2_spin", "frozen") or "frozen"):
            sys.exit("--h2-spin cannot be changed when resuming (start a new run)")
        if a.sph_balsara is not None: cfg["sph_balsara"] = a.sph_balsara == "on"
        if a.sph_relax is not None: cfg["sph_relax"] = a.sph_relax
        if a.rad_rtol is not None: cfg["rad_rtol"] = a.rad_rtol
        gs_old = cfg.get("grav_split", "cell") or "cell"
        if a.grav_split is not None: cfg["grav_split"] = a.grav_split
        if a.exact_rounding is not None: cfg["exact_rounding"] = a.exact_rounding == "on"
        gl_old = cfg.get("grav_levels", "nested") or "nested"
        if a.grav_levels is not None: cfg["grav_levels"] = a.grav_levels
        if a.grav_stencil is not None: cfg["grav_stencil"] = a.grav_stencil
        if a.refine_jeans is not None: cfg["refine_jeans"] = a.refine_jeans
        if a.fast_radiation is not None: cfg["fast_radiation"] = a.fast_radiation == "on"
        if a.rad_fused is not None: cfg["rad_fused"] = a.rad_fused == "on"
        if a.rad_precond is not None: cfg["rad_precond"] = a.rad_precond
        if a.rad_sums is not None: cfg["rad_sums"] = a.rad_sums
        if a.rad_fp64 is not None: cfg["rad_fp64"] = a.rad_fp64 == "on"
        if a.kick_sums is not None: cfg["kick_sums"] = a.kick_sums
        if a.rad_cg64 is not None: cfg["rad_cg64"] = a.rad_cg64 == "on"
        if a.compensated_drift is not None: cfg["compensated_drift"] = a.compensated_drift == "on"
        if a.cell_scan is not None: cfg["cell_scan"] = a.cell_scan
        if a.pair_fix is not None: cfg["pair_fix"] = a.pair_fix == "on"
        if a.kp_spin is not None: cfg["kp_spin"] = a.kp_spin == "on"
        if a.kp_split_rho is not None: cfg["kp_split_rho"] = a.kp_split_rho
        if a.sph_reach is not None: cfg["sph_reach"] = a.sph_reach
        if a.coll_angmom is not None: cfg["coll_angmom"] = a.coll_angmom == "on"
        if a.rad_lean is not None: cfg["rad_lean"] = a.rad_lean == "on"
        if a.rad_extrap is not None: cfg["rad_extrap"] = a.rad_extrap == "on"
        if a.rad_atol is not None: cfg["rad_atol"] = a.rad_atol if a.rad_atol > 0 else None
        for _k in ("lev_loops", "gpu_gravity", "few_reads"):
            if getattr(a, _k) is not None: cfg[_k] = getattr(a, _k) == "on"
        if a.cfl is not None: cfg["cfl"] = a.cfl
        if a.ff_frac is not None: cfg["ff_frac"] = a.ff_frac
        if a.split: cfg["split_factor"] = a.split_factor
        if a.ckpt_min is not None: cfg["ckpt_min"] = a.ckpt_min
        ck = checkpoints(out)
        if not ck:
            sys.exit("no checkpoint found in " + out)
        sim = None
        for path in reversed(ck):            # newest first; fall back if one is damaged
            try:
                state = dict(np.load(path, allow_pickle=False))
                json.loads(str(state["meta"]))
                for k in ("x", "v", "e", "m"):
                    if k in state and not np.all(np.isfinite(state[k])):
                        raise ValueError(f"non-finite values in '{k}' (a run that went wrong)")
            except Exception as e:
                print(f"  warning: checkpoint {os.path.basename(path)} is unusable ({e}); "
                      f"renamed to .bad, trying an older one")
                try:
                    os.replace(path, path + ".bad")
                except OSError:
                    pass
                continue
            print("resuming from", os.path.basename(path))
            sim = Simulation(cfg, state=state)
            break
        if sim is None:
            sys.exit("no readable checkpoint in " + out)
    else:
        out = a.out
        os.makedirs(out, exist_ok=True)
        cfg = default_config(a)
        d = P.PRESETS[cfg["preset"]](16, **cfg["preset_args"])   # box size from preset
        cfg["box_AU"] = float(d["L"]); cfg["Z"] = float(d.get("Z", 0.02))
        json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
        sim = Simulation(cfg)
    sim.H.safe_mode = not a.experimental_fast
    rr = float(cfg.get("rad_rtol", 1e-3) or 1e-3)
    from . import grid as _grid
    _grid.Mesh.rtol = rr                       # used by both radiation solvers (levs[0].rtol)
    if rr != 1e-3:
        print(f"radiation solve tolerance {rr:g} (default 1e-3)")
    sim.H.fast_radiation = bool(cfg.get("fast_radiation", False))   # runs before 4 Dec: off unless given
    sim.H.rad_fused = bool(cfg.get("rad_fused", False))
    sim.H.rad_precond = cfg.get("rad_precond", "jacobi") or "jacobi"
    sim.H.rad_sums = cfg.get("rad_sums", "atomic") or "atomic"
    sim.H.kick_sums = cfg.get("kick_sums", "atomic") or "atomic"
    sim.H.rad_cg64 = bool(cfg.get("rad_cg64", False))
    if sim.H.rad_cg64:
        print("radiation CG vectors in float64 (--rad-cg64 on, experimental)" +
              ("" if sim.H.rad_sums == "tree" else "; with --rad-sums atomic the CG uses float64 atomic adds "
               "(slow on RTX 30xx and newer: add --rad-sums tree there)") +
              ("; not used with --rad-precond mg" if sim.H.rad_precond == "mg" else ""))
    if sim.H.kick_sums != "atomic":
        print(f"kick energy ledger summed without float64 atomics (--kick-sums {sim.H.kick_sums}, experimental)")
    sim.H.compensated_drift = bool(cfg.get("compensated_drift", False))
    sim.gas.cell_scan = cfg.get("cell_scan", "blocks") or "blocks"
    sim.H.rad_lean = bool(cfg.get("rad_lean", False))
    if sim.H.rad_lean:
        _lean_ok = (sim.H.rad_sums == "tree" and (sim.H.rad_cg64 or cfg.get("rad_fp64", False))
                    and sim.H.rad_precond == "jacobi" and not sim.H.rad_fused)
        print("radiation CG with fewer memory passes (--rad-lean on, experimental)" +
              ("" if _lean_ok else ": NOT USED - needs --rad-cg64 on (or --rad-fp64 on), --rad-sums tree, "
               "--rad-precond jacobi, --rad-fused off"))
    sim.H.rad_atol = cfg.get("rad_atol", None)
    if sim.H.rad_atol:
        print(f"radiation solve absolute tolerance {sim.H.rad_atol:g} x the energy floor (--rad-atol, experimental)" +
              ("" if sim.H.fast_radiation else ": NOT USED - needs --fast-radiation"))
    sim.H.rad_extrap = 1.0 if cfg.get("rad_extrap", False) else 0.0
    if sim.H.rad_extrap:
        print("radiation solve starts from the last two solutions extrapolated (--rad-extrap on, experimental)" +
              ("" if sim.H.fast_radiation else ": NOT USED - needs --fast-radiation"))
    if cfg.get("pair_fix", False):
        print("collision pairing without leftover entries (--pair-fix on, experimental)")
    if cfg.get("coll_angmom", False):
        print("collisions keep each cell's angular momentum (--coll-angmom on, experimental)")
    if sim.gas.cell_scan != "blocks":
        print(f"collision-cell prefix sum: {sim.gas.cell_scan} (--cell-scan, experimental)")
    if sim.H.compensated_drift:
        print("drift keeps what float32 rounding of positions drops (--compensated-drift on, experimental)")
    if cfg.get("rad_fp64", False):
        print("radiation in float64 (--rad-fp64 on)" + ("" if cfg.get("rad_sums") == "tree" else
              "; with --rad-sums atomic its CG uses float64 atomic adds (slow on RTX 30xx and newer: "
              "add --rad-sums tree there)"))
    for _k in ("lev_loops", "gpu_gravity", "few_reads"):
        setattr(sim.H, _k, bool(cfg.get(_k, False)))
    _on = [k.replace("_", "-") for k in ("lev_loops", "gpu_gravity", "few_reads") if getattr(sim.H, k)]
    if _on:
        print("launch/wait reductions (experimental): " + ", ".join("--" + k for k in _on))
    if sim.H.gpu_gravity:
        from .grid import _cp as _cpm
        if _cpm is None:
            print("  --gpu-gravity: CuPy not available, gravity stays on the host path")
        elif (cfg.get("grav_split", "cell") or "cell") == "particle" or (cfg.get("grav_levels", "nested") or "nested") != "nested":
            print("  --gpu-gravity applies to --grav-split cell with --grav-levels nested only; not used")
    if sim.gas.ortho_para != "frozen":
        print("H2 heat capacity: ortho/para in thermal equilibrium (--h2-spin equilibrium, experimental)")
    gs = cfg.get("grav_split", "cell") or "cell"
    sim.H.grav_split = gs == "particle"
    if a.resume and gs != gs_old:
        # the measured Egrav differs between the two splits: book the difference like a
        # re-mesh so Etot stays continuous across the switch
        sim.H.grav_split = gs_old == "particle"; sim.H.deposit(); sim.H.gravity(); e_old = sim.H.potential_energy()
        sim.H.grav_split = gs == "particle"; sim.H.gravity(); e_new = sim.H.potential_energy()
        sim.eg_remesh = getattr(sim, "eg_remesh", 0.0) + (e_new - e_old)
        print(f"gravity split changed {gs_old} -> {gs}: measured Egrav {e_old:.6e} -> {e_new:.6e} erg (booked)")
    if a.resume and (cfg.get("grav_levels", "nested") or "nested") != gl_old:
        # Egrav as measured by the old scheme (phi only: no forces needed) vs the new one
        H_ = sim.H; H_.deposit()
        H_.grav_sum = gl_old in ("sum", "sum-gradient"); H_._phi_np, H_._ext = {}, {}
        if H_.grav_sum and getattr(H_.levels[0], "phb", None) is None:
            raise SystemExit("switching from --grav-levels sum back to nested on resume is not supported")
        H_.gravity(); e_old = H_.potential_energy()
        H_.grav_sum = sim.gas.grav_sum; H_._phi_np, H_._ext = {}, {}
        H_.gravity(); e_new = H_.potential_energy()
        sim.eg_remesh = getattr(sim, "eg_remesh", 0.0) + (e_new - e_old)
        print(f"gravity levels changed {gl_old} -> {cfg['grav_levels']}: measured Egrav {e_old:.6e} -> {e_new:.6e} erg (booked)")
    if sim.H.grav_sum:
        print(f"gravity: levels summed, reciprocal between levels (--grav-levels {cfg['grav_levels']}, experimental)")
    if sim.gas.grav_stencil == 4:
        print("gravity: 4th-order difference stencil (--grav-stencil 4)")
    if float(cfg.get("refine_jeans", 8.0)) != 8.0:
        print(f"refinement: a new level below {float(cfg['refine_jeans']):g} finest cells per Jeans length")
    if sim.H.grav_split:
        print("gravity: box mass split by particle (--grav-split particle, experimental)")
    if sim.gas.exact_rounding:
        print("random directions and energy rescales in double precision (--exact-rounding on, experimental)")
    sim.H.robust_dt = bool(a.robust_dt)
    cf = float(cfg.get("coll_f", 0.0) or 0.0)
    sim.gas.coll_f[None] = cf
    sim.gas.nn_pair = cf > 0
    if cf > 0:
        print(f"low-conduction collisions (rate cap F={cf:g}, near-neighbour partners)")
    kr = float(cfg.get("kp_rho", 0.0) or 0.0)
    if kr > 0:
        if not cfg.get("hts", True):
            sys.exit("--kinetic-pressure needs hierarchical time steps (remove --no-hts)")
        sim.H.kp_on = True; sim.H.kp_rho_on = kr; sim.H.kp_rho_off = kr / 3.0
        sim.H.kp_relax = float(cfg.get("kp_relax", 3.0))
        sim.gas.kp_lev[None] = 0               # pressure from the statistics level (>= 8 particles per cell)
        ks = float(cfg.get("kp_split", 0.0) or 0.0)
        sim.gas.kp_msplit[None] = ks * float(sim.m0) if ks > 0 else 0.0
        if ks > 0 and not cfg.get("split", False):
            print("  note: --kp-split needs particle splitting, which is off for this run")
        meth = cfg.get("kp_method", "mesh") or "mesh"
        sim.H.kp_scheme = {"mesh": 0, "mesh-checked": 1, "sph": 2}[meth]
        sim.H.kp_ngb = int(cfg.get("kp_ngb", 64) or 64)
        sim.gas.kp_rsplit[None] = float(cfg.get("kp_split_rho", 0.0) or 0.0)
        if ks > 0 and cfg.get("kp_split_rho"):
            print(f"kinetic-pressure splitting only above {float(cfg['kp_split_rho']):g} g/cm^3 (--kp-split-rho)")
        sim.H.sph_reach = int(cfg.get("sph_reach", 1) or 1) if meth == "sph" else 1
        if sim.H.sph_reach > 1:
            print(f"SPH neighbour search up to {sim.H.sph_reach} coarsest cells away (--sph-reach, experimental)")
        if cfg.get("kp_spin", False):
            print("kinetic-pressure switch-on keeps each cell's rotation (--kp-spin on, experimental)")
        sim.H.sph_nlist = bool(cfg.get("sph_nlist", False)) and meth == "sph"
        if sim.H.sph_nlist:
            print("SPH neighbour lists (--sph-nlist on, experimental speed-up)")
        sim.H.sph_balsara = bool(cfg.get("sph_balsara", False)) and meth == "sph"
        if sim.H.sph_balsara:
            print("SPH viscosity with the Balsara shear switch (--sph-balsara on, experimental)")
        sim.H.sph_relax = int(cfg.get("sph_relax", 3))
        if sim.H.sph_relax != 3 and meth == "sph":
            print(f"SPH smoothing-length passes per evaluation: {sim.H.sph_relax} (default 3)")
        sim._locals_ok = False             # set up the kinetic-pressure fields before the first step
        print(f"kinetic-pressure mode above {kr:.3g} g/cm^3 (back to free streaming below {kr/3:.3g}), "
              f"pressure measured {'among ' + str(sim.H.kp_ngb) + ' nearest neighbours (SPH)' if meth == 'sph' else 'on the grids (' + meth + ')'}")
    if a.robust_dt:
        print("time steps from the gas's bulk + sound speed (robust against single fast particles)")
    if sim.H.fast_radiation:
        print("fast radiation solver (all thick levels in one set of arrays)")
        if sim.H.rad_fused or sim.H.rad_precond != "jacobi" or sim.H.rad_sums != "atomic":
            print(f"  experimental options: fused CG {'on' if sim.H.rad_fused else 'off'}, "
                  f"preconditioner {sim.H.rad_precond}, sums {sim.H.rad_sums}")
    if a.experimental_fast:
        print("experimental speed-ups on (device-side solver scalars, partial statistics)")
    keys = Keys(); keep_awake(True)
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    # Ctrl+Break, and a polite termination request (e.g. a shutdown that asks programs to
    # close), also save a checkpoint before quitting
    for name in ("SIGBREAK", "SIGTERM"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), lambda *_: stop.update(flag=True))
            except (ValueError, OSError):
                pass
    ctl = os.path.join(out, "control.txt")
    t_wall0 = time.time(); t_ck = time.time(); t_print = 0; t_snapwall = time.time()
    log = open(os.path.join(out, "log.txt"), "a")
    print("keys: p pause, s snapshot, q save and quit")
    try:
        if sim.step == 0:
            sim.H.deposit(); sim.H.gravity()
            p, d = sim.snapshot(out, "start"); sim.last_snap_logrho = np.log10(d["rho_max"]); sim.last_snap_t = sim.t
        while True:
            try:
                dt = sim.advance()
            except FloatingPointError as e:
                msg = (f"ERROR: {e}.  Stopping WITHOUT writing a checkpoint, so the last good one "
                       f"is kept.  Resume with --resume {out}, and please report this.")
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
                return
            # ---------------------------------------------- snapshots by density and time
            m = sim.H.finest
            if sim.step - getattr(sim, "_last_check", -10) >= 5:      # (a step can be many sub-steps)
                sim._last_check = sim.step
                rho_max = sim.H.peak()[0]
                lr = np.log10(max(rho_max, 1e-30))
                # snapshot triggers: every 0.05 dex of central density, every snap_dt_ff
                # free-fall times *of the current centre* (so a quasi-static core still gets
                # frames), and at least every snap_wall_min minutes of wall-clock time
                t_ff_c = np.sqrt(3 * np.pi / (32 * G * max(rho_max, 1e-30))) / yr
                why = None
                if lr - sim.last_snap_logrho >= cfg["snap_dlogrho"]:
                    why = "density"
                elif sim.t - sim.last_snap_t >= cfg["snap_dt_ff"] * min(sim.t_ff0, 50 * t_ff_c):
                    why = "time"
                elif time.time() - t_snapwall > 60 * cfg.get("snap_wall_min", 10):
                    why = "wall-clock"
                if why:
                    t_snapwall = time.time()
                    p, d = sim.snapshot(out, why)
                    sim.last_snap_logrho = lr; sim.last_snap_t = sim.t
                    sim.history.append({k: d[k] for k in ("t", "rho_max", "T_c", "Etot", "Erad", "Egrav",
                                                          "fc_M", "fc_R", "fc_vr", "fc_Mdot")})
                    lt = getattr(sim, "_logt", None); now = time.time()
                    rate = ""
                    if lt is not None and now > lt[1]:
                        rate = f", {(sim.t - lt[0]) / ((now - lt[1]) / 3600):.3g} yr per hour"
                    sim._logt = (sim.t, now)
                    line = (f"t={sim.t:.2f} yr ({sim.t/sim.t_ff0:.4f} t_ff{rate})  step {sim.step}  rho_c={d['rho_max']:.3e}  "
                            f"T_c={d['T_c']:.1f} K  T_dust={d['Td_c']:.1f}  levels={d['levels']} (radiation on {d['levels']-sim.H.k_thick})  n={d['n']}  Etot={d['Etot']:.4e} erg  "
                            f"wall {(time.time()-t_wall0)/60:.1f} min")
                    if d["fc_M"] > 0:
                        line += (f"\n    first core (rho > {sim.FC_RHO:.0e}): M={d['fc_M']:.3e} M_sun  "
                                 f"R90={d['fc_R']:.3g} AU  infall/free-fall={d['fc_vr']:.2f}  "
                                 f"dM/dt={d['fc_Mdot']:.2e} M_sun/yr  T_c/reference="
                                 f"{d['T_c'] / (8 * (1 + (d['rho_max'] / 1e-13) ** 0.4)):.2f}")
                    if sim.H.kp_on:
                        line += (f"\n    kinetic pressure: {getattr(sim, 'n_kp', 0)} particles, energy correction "
                                 f"last big step {getattr(sim, 'kp_fix', 0.0):+.1e} of their random-motion energy")
                    print(line, flush=True); log.write(line + "\n"); log.flush()
                    # resolution check: Jeans length must span >= jeans_cells cells
                    cs = np.sqrt(k_B * d["T_c"] / (2.33 * m_H))
                    lamJ = np.sqrt(np.pi * cs ** 2 / (G * d["rho_max"])) / AU
                    # mass resolution: the Jeans mass should hold >~100 particles
                    MJ = np.pi ** 2.5 / 6 * cs ** 3 / (G ** 1.5 * np.sqrt(d["rho_max"])) / M_sun
                    nJ = MJ / sim.central_particle_mass()
                    if nJ < 100 and not getattr(sim, "_mres_warned", False):
                        msg = (f"  note: the Jeans mass at the centre ({MJ:.2e} M_sun) now holds only {nJ:.0f} "
                               f"particles; below ~100 the collapse is no longer resolved in mass "
                               f"(results beyond here are qualitative; use more --particles"
                               f"{'' if cfg.get('split') else ' or particle splitting'})")
                        print(msg); log.write(msg + "\n"); sim._mres_warned = True
                    if lamJ < cfg["jeans_cells"] * m.dx and len(sim.H.levels) >= cfg.get("max_levels", 12):
                        msg = (f"Jeans length {lamJ:.3g} AU < {cfg['jeans_cells']} cells ({m.dx:.3g} AU each): "
                               f"all {len(sim.H.levels)} refinement levels are used. Stopping (raise --max-levels).")
                        print(msg); log.write(msg + "\n"); sim.snapshot(out, "resolution limit")
                        print("checkpoint:", sim.checkpoint(out))
                        break
            # ---------------------------------------------- controls
            k = keys.get()
            cmd = None
            if os.path.exists(ctl):
                cmd = open(ctl).read().strip().lower(); os.remove(ctl)
            if k == "s" or cmd == "snapshot":
                sim.snapshot(out, "manual")
            if k == "p" or cmd == "pause":
                path = sim.checkpoint(out); print(f"paused; checkpoint {path}.  r = resume, q = quit")
                keep_awake(False)
                while True:
                    k2 = keys.get()
                    c2 = open(ctl).read().strip().lower() if os.path.exists(ctl) else None
                    if c2: os.remove(ctl)
                    if k2 == "r" or c2 == "resume":
                        keep_awake(True); print("resumed"); break
                    if k2 == "q" or c2 == "stop" or stop["flag"]:
                        print("stopped"); return
                    time.sleep(0.2)
            if k == "q" or cmd == "stop" or stop["flag"]:
                print("saving checkpoint and quitting:", sim.checkpoint(out)); return
            if time.time() - t_ck > cfg["ckpt_min"] * 60:
                sim.checkpoint(out); t_ck = time.time()
            if time.time() - t_wall0 > cfg["max_hours"] * 3600 or (a.max_steps and sim.step >= a.max_steps):
                print("time limit reached; checkpoint:", sim.checkpoint(out)); sim.snapshot(out, "end"); return
    finally:
        keys.close(); keep_awake(False); log.close()
        json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
