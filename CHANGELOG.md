# Changelog

What changed, why, and how it was checked.  Newest first.  Status: **default** (on for
every run), **opt-in** (needs a flag), **test only**.  Details and numbers are in
NEXT_STEPS.md under the same dates; the owner's requirements are in PRINCIPLES.md.

## 2 Dec 2026 - GPU validation of the SPH kinetic pressure (be_500k_sph2)

No change to starsim/.  Details and numbers: NEXT_STEPS.md, "Second GPU run with
--kp-method sph".
* **The 1 Dec SPH fixes work on the GPU** (status of `--kp-method sph`: still opt-in,
  now validated through the first core to 2.9e-10 g/cm^3).  Check: 12 h, 500k-particle
  run.  Etot did not rise after switch-on (be_500k_sph: +3.5e39 erg in 330 yr); the
  global correction fell from -11% (98 particles) to ~-1e-4 per big step; its floor part
  never fired; no axis jets (axis mass x0.93-1.04 of isotropic, same measure gives
  x2.5-3 on the mesh run be_500k_kp2); viscous heating <1% of P dV inside 2 AU; core
  temperature at or below the adiabat of the code's own gamma(T) (0.87-1.06).
* **Etot falls slowly, ~1.7e-3 |Egrav| over the run: numerical, not radiative.**  Etot
  already adds back all radiative losses (an earlier note and CLAUDE.md said otherwise;
  corrected).  Halving cfl and ff_frac left the drift per year unchanged (-5.2e37 erg/yr
  both), so it is not time-integration error; suspected: gravity at level boundaries.
  Open.
* **T_c/reference in the log is misleading below ~300 K** (reference assumes gamma 7/5,
  the code's H2 has ~5/3 while rotation is frozen); a correct core shows ~2.  Not
  changed yet; replacement proposed in NEXT_STEPS.md.
* **New test tools/t_core.py** (test only): from a first-core checkpoint, viscous vs
  P dV heating by radius, axis jets, and per-big-step energy with the parts of the
  global correction; CFLX scales the time step.
* CLAUDE.md: Etot expectation, T_c/reference note, t_core.py, current status.

## 1 Dec 2026 (late evening)

* **CLAUDE.md**: handover for Claude Code sessions on the owner's PC (rules, machine,
  commands, tests, code map, current status).
* **Test scripts run from the project root and on the GPU**: every tools/*.py adds the
  project root to the import path and takes `STARSIM_ARCH=cuda`; checkpoint-based tests
  take `CKPT_RUN` / `CKPT_FILE`; t_eq.py no longer needs a config file from the sandbox.

## 1 Dec 2026 (evening) - review by Gemini, checked and applied in part

All within `--kp-method sph` (opt-in).
* **Switch-on energy stays with the newcomers** (from the review, restructured).
  Why: the energy dropped when a particle switches on (its velocity split into the
  cell's mean flow and the cell's thermal speed) went to the global correction, which
  scales every kinetic-pressure particle's w and so heated mostly the hot core
  (+3 to +6% per big step in be_500k_sph).  Now it is returned to the particles that
  switched on in that call.  The review's kernel looped over all particles inside an
  `if` (Taichi runs that serially, on one GPU thread); the scale is now computed in
  Python and applied by a parallel kernel.
* **Edge of the region: a free-streaming particle's P dV term changes its own thermal
  speed** about the cell's mean flow (from the review); only a floor goes to the
  global correction.
* **Grad-h factor Omega** in the pressure force and P dV heating (from the review,
  modified).  With h following the local particle density, the heating must carry
  1/Omega to match the change of the summed density.  Not applied (Omega = 1) where h
  is held by its floor or cap, where it does not follow the density; the review's
  version applied it everywhere.  Note: the review said omitting Omega breaks energy
  conservation; here it does not (force and heating use the same factor, so the pair
  sums still cancel) - it affects how accurately heating follows compression.
* **Sound speed uses the particle's own adiabatic index**, gamma = 1 + 2/(3 + 3e/(|w|^2/2)),
  instead of 5/3.  Affects only the pair viscosity and the time step (5/3 was ~9%
  too high, i.e. conservative).  The review's formula had 2e instead of 3e.
* Not done: running the internal-energy exchange at every leaf step instead of the
  statistics level's step (review item 3).  The lag is one statistics step, short
  compared with the compression time; to be measured before changing.
Checks: static gas energy 1e-7 and glass-like (unchanged); dense ball in pressure
balance isotropic, surface quiet (|v_r| < 0.005 km/s), energy 7.5e-5 over 54 steps
with gas leaving the free outer edge; tools/t_eq.py interface case: Etot flat at
3.7e-5 |Egrav|, global correction per big step 8e-4 -> 2e-4.  CPU only.

## 1 Dec 2026

* **SPH kinetic pressure: pair forces act on both particles at the edge of the
  region** (opt-in, part of `--kp-method sph`).
  Why: in the first GPU run (be_500k_sph) Etot rose by +3.5e39 erg within 330 yr of
  the mode switching on.  The forces between a kinetic-pressure particle and a
  free-streaming neighbour acted on the first only, so the envelope pushed the
  infalling edge of the region without paying for the work.  Now both get the
  force; the free-streaming particle's own P dV term and the work on its thermal
  velocity go to the energy correction.
  Check: tools/t_eq.py (no cooling, ~1000 of 20000 particles in the mode).  Etot
  drift: one-sided 8e-5 |Egrav| and growing, two-sided flat at 3e-5.  CPU only.
* **SPH kick bookkeeping includes the gravity kick** (opt-in, sph).
  Why: the heating correction used the mean velocity of the pressure kick alone, so
  a core in equilibrium (gravity and pressure kicks cancelling) was heated by
  |g|^2 h^2 every kick.  Check: unchanged result for the gravity-free tests;
  t_eq.py drift flattens.
* **Particles can switch into the SPH mode below 1e-14 g/cm^3** (bug fix).  The
  neighbour lists only took free-streaming particles above 1e-14, so a lower
  `--kinetic-pressure` threshold never switched anything on.
* Open problem (addressed the same evening, above): the global energy correction was
  +3 to +6% per big step while particles switched on, given mostly to the hot core.

## 29 Nov 2026

* **`--kp-method sph`: grid-free kinetic pressure** (opt-in, experimental; new file
  starsim/sph.py).
  Why: the owner saw particles streaming in at box faces and grid-like structure.
  The snapshot showed jets along the six grid axes (5-13x denser, +1 to +1.5 km/s
  outward).  Cause: kinetic-pressure particles do not move with their random
  velocity, and a pressure force computed on a grid imprints the grid on such
  "cold" particles (finite-grid instability); a lone particle even pushes itself
  towards cell faces.  The SPH method measures pressure among ~64 neighbours with
  equal-and-opposite pair forces, so no grid enters.  Pressure stays the momentum
  flux of the random motions, P = rho |w|^2 / 3, with no equation of state.
  Checks (tools/t_grid.py, t_self.py): no gravity, energy kept to 1e-7, no grid
  pattern (cell counts sub-Poisson), dense ball in pressure balance and blast
  isotropic.  From the owner's checkpoint the axis outflow dropped within 0.5 yr,
  but energy during the core's re-adjustment was not better than the grid method.
  Parts of it, each with its reason:
  * leapfrog energy correction (heating uses force-time velocity; the kick's extra
    bulk energy comes out of the random motion) - without it energy drifted at first
    order in the step;
  * at switch-on a particle's random speed is its cell's thermal speed, not its own
    Maxwellian draw (which would scatter its pressure by +-80%);
  * internal-energy exchange uses the mean partition (no sampling noise); chemistry
    uses the particle's own temperature and density;
  * random energies inherited from the grid method are averaged over the kernel
    once, conserving the total;
  * particles with fewer than a quarter of the target neighbours stream freely;
  * each level's time step is also limited by cfl x h / signal speed;
  * h is at least 0.25 leaf cells (clumps left by the grid method had shrunk h and
    the time step without limit).
* **`--kp-method mesh-checked`** (test only): grid pressure using only cells with
  enough particles, smoothed stencil.  Removed the self-force but not the pattern;
  kept for comparison.
* `--kp-ngb N` (neighbour count, default 64).
* Energy diagnostics split into five parts (kick booking, relaxation, switching,
  pressure-flux energy, gravity work).

## 28 Nov 2026

* **Log: time with more digits and simulated years per hour** (default).
  Why: progress was hard to judge in the slow late phase.
* **Speed diagnostic** (default): reports the fastest gas and why a step is short;
  says "n/a" when no cell has 4+ particles.
* **`--robust-dt`** (opt-in): time step from bulk + sound speed rather than the
  single fastest particle; falls back to the fastest particle when no cell
  qualifies (that case had given an unbounded step).
* **Energy accounting when refinement levels are added or moved** (default): the
  change in measured Egrav from re-meshing (eg_remesh) is no longer counted as a
  physical energy change.  Why: Etot jumped at every refinement.
* **Cause of the cool first core found**: free-streaming (DSMC) collisions conduct
  heat across a whole collision cell per step, so the compressing core stays
  nearly isothermal and the second collapse starts too early.  Options compared
  (NEXT_STEPS.md, "Checks of the options"): more particles is infeasible (heat-loss
  time grows only as N^0.2).
* **`--low-conduction F`** (opt-in): caps the collision rate and pairs near
  neighbours.
* **`--kinetic-pressure [RHO]`** (opt-in, experimental; default method now named
  `mesh`): above RHO (1e-13 g/cm^3) particles carry a bulk velocity that moves them
  and a random velocity that does not; pressure from the grid-measured momentum
  flux.  Heating changed from velocity-gradient stretching to the conservative
  energy flux after the first version gained energy.  A global correction restores
  the booked energy each big step.  Superseded in practice by `--kp-method sph`
  (see 29 Nov).
* **`--kp-split F`** (opt-in): splits dense gas down to F x the starting mass so the
  pressure is resolved.
* `--cfl`, `--ff-frac`, `--jeans-particles`, `--max-split` can be changed when
  resuming.
* Old checkpoints load after the new particle fields were added.

## Before 28 Nov

See NEXT_STEPS.md: the roadmap table and "Done in the second build session"
(radiation on thick levels only, per-level gravity, hierarchical time steps,
splitting, presets, viewer, checkpoints).
