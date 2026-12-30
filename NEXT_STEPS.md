# Next steps (roadmap from the design doc)

Status after the first build night:

| Roadmap step | Status |
| --- | --- |
| 1. Microphysics box and EOS lab | Done: γ, temperature path and composition match theory; energy to 0.1% |
| 2. Combined opacity and FLD radiation | Done (grey, Planck/Rosseland means, implicit, conservative across levels) |
| 3. Real units, runner, snapshots, checkpoints, viewer | Done (pause/resume, Windows keep-awake, density-spaced snapshots) |
| 4. Nested boxes and hierarchical time steps | Done (boxes follow the core; per-level time steps, re-evaluated as levels synchronise) |
| 5. Block-structured AMR, MHD, binary/turbulent presets | Presets written; AMR and MHD not yet |
| 6. Second collapse and second core | Physics in place (H₂ splitting, ionisation); needs the resolution of steps 4–5 |
| 7. Accelerated thermal clock and fusion | Not yet |
| 8. Photon packets, degeneracy pressure | Not yet |

## Done in the second build session

* Radiation solved only on the optically thick inner levels; transparent outer
  levels get the free-streaming field (removes most of the radiation cost).
* Gravity of each level recomputed at its own pace (every 2^(finest-k) steps, max 64).
* Particle splitting (experimental, off by default): makes the centre clump and
  over-refine; needs a refinement rule based on particles per Jeans mass first.
* Collision cells on a randomly rotated lattice (removed a diagonal imprint).
* Dust no longer heats gas in the explicit coupling (it could drive the
  radiation field negative); hot radiation still heats gas implicitly.

* Dust opacity follows Bell & Lin (ice grains 2e-4 T^2 to ~170 K, then bare
  grains 0.1 T^0.5); the earlier harmonic blend was 2-5x too low at 60-170 K.
* Nested boxes follow the core when it drifts.
* Packed radiation solver (--fast-radiation, radpack.py): all thick levels in one
  set of arrays, ~5 kernels and no waits per CG iteration; f64 scalars on the
  device with kernel-local reductions (the earlier device-side attempt added into
  one global address from every thread, and in single precision).  Agrees with
  the default to ~1e-6 on the CPU; radbench --compare checks it on the GPU.
  radbench on the GTX 1050 (be_500k_v2, 9 thick levels): 3.6 s per solve, 136
  iterations, 26 ms/iteration, of which launches ~6 ms and waits ~20 ms.
* 27 Nov evening: the speed-ups below (device-side CG scalars, partial statistics,
  Newton early exit) produced NaNs on the GTX 1050 after resuming be_500k_v2 and
  did not make the radiation faster there (750-890 ms/step vs 600-1200 before).
  They are now off by default (--experimental-fast); one bug found: the device-side
  step sizes were single precision and can overflow.  Kept: restart-on-drift in CG,
  NaN guards (stop without checkpoint; skip non-finite checkpoints on resume).
  Radiation speed needs measuring on the GPU itself (e.g. per-kernel timing).
* Less work per sub-step outside radiation: collision statistics and local
  density/temperature only for levels whose step ends (all before a radiation
  solve), and no extra deposit before the radiation solve.
* First-core diagnostics (mass, 90% radius, infall/free-fall, dM/dt,
  T_c/reference) in the log, snapshot headers and plot_run.
* Composite radiation CG keeps its scalars on the GPU (dot products accumulate in a
  device field, step sizes are computed there): no host synchronisation inside the
  iteration loop, convergence read every 8 iterations; residual replacement keeps
  the search directions; the third Newton pass is skipped when the second moves
  T* by <1%.  The be_500k_v2 profile showed radiation at ~85% of the step time,
  dominated by ~18 host waits per CG iteration.
* Radiation rewritten as one composite solve over all thick levels (energy
  exact across box edges, no rescaling), with Newton re-linearisation of the gas
  coupling, a per-cell convergence test with residual replacement, an
  overflow-safe harmonic mean, and dust emission spread over each statistics
  cell's volume.  Before: single-precision CG stopped on a global residual and
  left errors of ~1000x in nearly empty cells, the one-step linearisation let
  cold gas "absorb" hundreds of times its heat content, and both made
  2,800 K hot spots that, through the per-level rescaling, drained the
  radiation of the whole core.
* Hierarchical time steps (on by default; `--no-hts` for the old global step).
  Each level steps with its own Courant/free-fall step, a power of two times the
  finest; particles are kicked, collided and heated/cooled with their level's
  step and all drift every sub-step.  Levels re-evaluate (and may shrink) their
  step whenever they synchronise, in integer time units, so a core contracting
  during a big step is followed.  (A first version froze the steps for a whole
  big step, longer than the core's free-fall time, and collapsed too fast.)
  CPU test from 4×10⁻¹² g/cm³: ~4.5x more simulated time per wall-clock time;
  same temperature–density track as global steps; halving all steps changes
  the result less than a different random seed does.
* Centre diagnostics and the refinement trigger use a block-smoothed peak
  (2×2×2 cells with ≥64 particles) instead of the single densest 8-particle
  cell, whose noise made T_c jump (20 ↔ 120 K) and added refinement levels early.
* Particle splitting by particles per Jeans mass (on by default): pairs split into
  four with an elastic-collision velocity for one half, spread over the parent's
  volume; unequal-mass collisions act on the overlapping mass only.  (Earlier
  version: identical copies made clumps that drove refinement away, and the
  unequal-mass averaging loss went into frozen H2 rotation and cooled the core.)
* Radiation levels held to their parent's exchange: covered cells act as
  stand-ins in the parent's solve, and the finer level only distributes that
  total exchange (its parent boundary is otherwise an unlimited supply over a
  long implicit step, which created ~1e45 erg in a test).
* Implicit gas+dust coupling to radiation in dense gas.  The radiation sees
  each cell's statistics-cell temperature and heat capacity (not the spread of
  the few particles in a fine cell), and the energy it gives or takes is applied
  to the particles in their statistics cells.  The escape from the top thick
  level is booked from the level's energy balance, so it is exact even when CG
  is not fully converged.  Test from a 10⁻¹² g/cm³ checkpoint: energy error
  ~1e-3 of |E_grav| over 400 steps, T_rad ≈ T_gas in the core (before: T_rad
  5–10x T_gas and T_dust stuck at the 2000 K cap).

## Concrete next tasks

0. **Rerun the 500k collapse with the new radiation (highest priority).**
   The be_500k_split run (old radiation) reached 3×10⁻⁵ g/cm³ at only
   110–500 K and never formed a stalled first core (T ∝ ρ^0.2–0.3).  At
   40k particles on the CPU the new code heats almost adiabatically and an
   adiabatic test forms a first core at ~6×10⁻¹¹ g/cm³.  If the 500k run is
   still cold, compare its central heating with an adiabatic run at the same
   resolution (`radiation off`, cooling off) to measure how much heat leaves.
1. **Faster radiation solver (in progress).** The conjugate-gradient loop now
   runs entirely on the GPU (no CPU round trip per iteration), and a multigrid
   preconditioner is available (`--rad-solver mg`, 3–8x fewer iterations).
   Measure both on the GTX 1050.  Older note:  After the speed-ups (cell counting sort for
   collision pairs, chemistry skipped in cold gas and read from a table, GPU
   reductions, fused conjugate-gradient kernels, radiation every 4 steps), the
   radiation solve is the largest cost: Jacobi-preconditioned CG needs
   100–400 iterations per level.  A multigrid preconditioner should cut that to ~10–20.
2. **Measure speed on the GTX 1050.** Run the test command in the README with
   and without `cupy` installed and note seconds per step and levels.  That
   decides whether gravity FFTs or particle kernels need work first.
2. **Radiation on its own cadence per level.**  With hierarchical steps the
   radiation solve (every `--rad-every` fine sub-steps, on all thick levels)
   is the largest cost per sub-step.  Coarse thick levels could be solved less
   often if the energy crossing a level boundary is booked between solves.
4. **Block-structured AMR.** Replace "one box per level" by 8³ or 16³ blocks
   placed wherever the Jeans criterion asks, so binaries and turbulent cores
   are resolved at every centre.
5. **Ideal MHD** (constrained transport on the blocks), mass-to-flux preset parameter.
6. **Sink particle + accelerated thermal clock** (one factor f per star).
7. **Molecular H₂ cooling for metal-free gas** (primordial preset).
8. **Radiation upgrades**: photoionisation from the radiation field instead of
   local equilibrium; photon packets in transparent regions.

## Known approximations to revisit

* Line cooling is a parametric fit calibrated to balance cosmic-ray heating
  near 10 K; a proper escape-probability treatment would replace it.
* Helium is kept neutral (matters above ~20 000 K).
* Ortho:para H₂ fixed at 3:1 for the heat capacity.
* Chemistry relaxes each colliding pair toward detailed-balance equilibrium at
  the local cell temperature (pair temperatures are too noisy for the steeply
  temperature-dependent equilibrium); the rates themselves are inputs.

## Robust time step (opt-in, `--robust-dt`)
Courant step from cell bulk speed + sound speed instead of the fastest particle.
CPU test from the be3 checkpoint at 4005 (early first core, 120 yr): energy drift
identical (-6.5e-4 |Eg|), same first-core mass and infall; there the fastest
particle was only 1.5x the gas speed, so the steps barely changed.  To be checked
on the user's later run (fastest particles ~20 km/s suspected) with the speed
report in the profile line before it becomes the default.

## Cold first-core centre: cause found (28 Nov)
Not radiation.  With radiation, line cooling and dust coupling all switched off
(t_cc.py / t_lag.py adiab), the inner 3e-5 M_sun of the first core still lost ~30%
of its entropy (T/rho^(2/3)) in 90 yr while compressing at nearly constant T.
Cause: artificial heat conduction of the particle method.
* Collision partners are anywhere in a collision cell, and in the core that cell
  (>= 8 particles) is ~0.45 AU, as large as the core's inner region (40k-particle
  test; the 500k run is ~2x finer).  With the tiny time steps of deep refinement,
  every step lets heat hop a cell: diffusivity ~ cell^2/dt.
* Controlled test (t_cond.py: hot sphere at equal pressure, no gravity): the hot
  excess decays from 50 K to 1.7 / 8.9 / 17.9 K in 24 yr for dt = 0.05 / 0.2 / 0.8 yr
  (should stay ~50 K).  Conduction grows as dt shrinks.
* --low-conduction (rate cap F <g>/d + near-neighbour partners) removes the dt
  dependence (17-20 K left at any dt) but leaves conduction ~ <g> x cell size.  In
  the first-core benchmark (t_track.py) it made the core collapse faster and cooler:
  the old collisions' large artificial viscosity had partly held the core up.  NOT
  recommended for runs; kept for the fluid-mode work.
* 2.5x more particles in the core (--jeans-particles 10000) did not change the track.
Real fix: treat dense, collisional gas as a fluid (thermal energy carried as an
internal variable, pressure forces and compression heating from the mesh), so heat
moves only with the flow.  Needs the user's go-ahead (large change).

## Energy accounting
Adding or moving a refinement level changes the measured gravitational energy (a
finer mesh resolves a deeper potential; t_eg3.py: 1 -> 14 levels changes Egrav by
10%).  Those jumps are now recorded (eg_remesh, saved in checkpoints) and taken out
of Etot, so the energy-drift plot shows only real errors from now on.

## Checks of the options (28 Nov)
Option 2 (more particles, emergent streaming pressure), 3-D hot ball (t_cond.py,
cells shrunk with the particle spacing, dt 0.2 yr): fraction of the 50 K excess kept
after 24 yr: current rule 0.18 / 0.31 / 0.51, best rule 0.33 / 0.47 / 0.55 for 1x /
4x / 16x particles.  Heat-loss time grows only ~N^0.2; holding a first core's heat
for its lifetime would need ~1e5-1e8 x more particles.  Not feasible.
Option 3 (kinetic pressure), 1-D prototype tools/proto_kp.py (3-D velocities,
monatomic, no gravity): hot slab keeps ~100% of its excess over ~50 sound crossings
(current method: 12%).  Sod shock tube L1 errors rho/u/P 0.06/0.09-0.11/0.10 at 64
particles per cell (current method 0.09/0.21/0.13); pressure-ratio-1e4 shock
0.07/0.21-0.28/0.11-0.12 (current 0.10/0.51/0.18).  gamma = 5/3 comes out of the
particles.  Issues: energy gain 0.4-1% (64 per cell) and 2-5% (8-16 per cell), and
noisier with few particles per cell (Sod L1 0.15/0.20/0.29 at 8 per cell, still
better than the current method's 0.21/0.59/0.32).  Needs an energy-conserving
discretisation before going to 3-D.

## Kinetic-pressure mode (option 3), implemented 28 Nov — EXPERIMENTAL, not recommended yet
`--kinetic-pressure [RHO]` (default 1e-13 g/cm^3), `--kp-split F`.  Particles above RHO
move with a bulk velocity v; their random velocity w (3-D) does not move them.  Each
due level sums the momentum flux of all particles by CIC, Pi = sum m[(v-u)(v-u)+ww]/V,
and pushes kinetic-pressure particles with -div(Pi)/rho (from the statistics level);
the mesh velocity gradient stretches w at the kicks.  Collisions per particle only:
bulk deviation from the statistics cell's mean flow relaxes on the cell-crossing time
(x3) into w, Larsen-Borgnakke with e, chemistry, random direction for w.  Switching:
on at RHO (w = v - u_cell, v = u_cell), off at RHO/3 (v += w).  Energy: the mismatch of
P dV heating and pressure work is booked in kp_R and returned to all kp particles each
big step (reported in the log).  Checkpoints carry w and kp.
Tests (CPU):
* uniform gas stays static: T constant, energy 2e-7, residual flow noise 0.07 km/s
  (12% of c_s) at ~4 particles per cell.
* pressure force on a sine profile (16 cells / wavelength): 0.92-0.97 of exact.
* 3-D hot ball, 240k particles, 24 yr: 74% of the excess kept (current method 31%,
  best collision rule 47%); hot particles keep 94 K, 9% wander out (noise-driven flow).
* 3-D Sod at ~4 particles per cell: L1 rho 0.28 (current method 0.24).
* first-core formation from be3 (40k particles): FAILS.  The core collapses much
  faster than with the current method (4.6e-10 g/cm^3 at 44 yr vs 1.2e-11) and runs
  at 0.1-0.4 of the reference T.  Cause: the mesh pressure gradient does not resolve
  the core's pressure profile (core centre spans 1-2 statistics cells; the mesh force
  is 0.1-0.3 of the shell-measured -dP/dr/rho inside 2 AU, right beyond 3 AU).  Using
  the gravity (leaf) level instead puts <1 particle per cell: noisy, and the energy
  mismatch becomes 4-13% per big step.  Splitting the dense gas to m0/128 helped a
  little (core settles near 3e-10 at 0.3-0.38 of reference) but not enough.
Needs much better pressure resolution: either far more particles in the core
(estimate: ~15 particle spacings per pressure scale height, i.e. 1e5+ in a first
core) or a particle-based (SPH-like, pairwise and exactly energy-conserving) pressure
gradient instead of the mesh.  Not decided.

## Energy rise in the GPU kinetic-pressure run (be_500k_kp, 28 Nov)
Etot rose -3.5e41 -> -1.9e41 during the kinetic-pressure phase.  Reproduced on CPU from
the user's checkpoint ckpt_00018448 (t_eleak.py, t_eops.py): +6e38 erg per big step
(0.64 yr), as on the GPU.
* Every non-dynamical operation balances (collisions, heating/cooling + dust emission,
  radiation, splitting, switching).
* The old global correction over-counted: pressure work and P dV heating were computed
  separately on the mesh (CIC force vs velocity-gradient stretching) and did not cancel.
  Replaced: the heating now comes from the mesh energy flux, -div(Pi.u)/rho, minus the
  work on the local mean flow (conservative; only each particle's own deviation work and
  floors are booked, ~1e37 per big step).  Pressure fields are now refreshed for all
  levels every substep.
* The remaining +6e38 per big step is time-integration error of gravity + pressure in
  the very deep core: halving cfl and ff_frac cut it ~6x (1.0e39 -> 1.8e38 erg/yr).
  be_500k_v2 (no kinetic pressure) drifted by a similar amount (-3e39 erg/yr) in its
  densest phase, opposite sign.  --cfl and --ff-frac can now be set (and changed on resume).


## Grid artefacts of the mesh kinetic pressure, and the SPH replacement (29 Nov)
User's snapshot (be_500k_kp2, t=160107 yr, 15 levels): within 2-16 AU of the first core
the gas along all six grid axes is 5-13x denser than along the diagonals and streams
outward at +1 to +1.5 km/s (diagonals fall in at -0.1 to -0.2).  The checkpoint of the
first kp run (step 18448) already shows it starting (axis mass x1.7-2.2).

Cause, from tests without gravity (tools/t_grid.py, tools/t_self.py):
* kinetic-pressure particles do not move with w, so they are cold in position; a force
  computed on a grid imprints the grid on cold particles (finite-grid instability).
* a lone particle feels its own deposit: pushed from cell centres to faces, ~w^2/dx.
* gas at rest, ~30 particles/cell: in-cell position pattern 15 sigma, cell counts 4x
  Poisson, energy drift ~9% in 200 steps (+30% in 200 steps at 4 particles/cell).
* "mesh-checked" (scheme 1: only cells with >= 8 particles in them and their 6
  neighbours; transverse 1-2-1 smoothing of the differences; particles without a trusted
  level stream freely): self-force gone, pattern and drift not.  Kept as an option for
  comparison only.

New: --kp-method sph (starsim/sph.py).  Neighbours from cell lists on the nested grids
(finest grid whose cells are >= 2h, 27 cells); h adapted to ~64 neighbours (Wendland C2);
rho_i = sum m_j W(h_i); P_i = rho_i |w_i|^2/3; pair forces with both kernels (momentum
exact); heating = P_i/rho_i^2 sum m_j v_ij.grad W (energy exact in the pair sums); Monaghan
pair viscosity (alpha 1, beta 2) between kp particles, its heat split between the pair.
Details that mattered:
* leapfrog: the heating uses the velocity at force time; each kick's extra bulk energy
  (relative to that velocity) is taken from w.  Without this the energy drifted at first
  order in the step (+1.4% in 8 yr in the static test); with it 1e-7.
* particles are fluid elements: at switch-on |w|^2 = 3 kT/(mu m_H) of the cell (not the
  particle's own Maxwellian draw, +-80% scatter = pressure noise); Larsen-Borgnakke uses
  the mean partition; chemistry uses the particle's own T and SPH density.  Particles
  inherited from the mesh mode get |w|^2 averaged over their kernel once (energy kept).
* particles with < n_ngb/4 neighbours return to free streaming (kp_ok).
* time step: each level's step is also limited to cfl * h / v_sig of its kp particles.
Tests without gravity: static gas energy 1e-7 over 30 steps, cell counts sub-Poisson
(0.5-0.9, an SPH glass) instead of 4x Poisson; the dense ball in pressure balance keeps
energy to 3e-7 (mesh: -7e-3), isotropic; the blast expands isotropically.
* h floor 0.25 leaf cells: clumps left by the mesh mode (158 particles within 0.004 AU)
  otherwise shrank h, and the time step, without limit.

From the user's checkpoint ckpt_00018448 (mesh-evolved core, CPU, cfl 0.15, ff 0.01;
tools/t_jets.py), 3 big steps (0.48 yr):
* the outward flow along the axes drops (1-8 AU: +0.13 -> +0.05 km/s); the axis density
  excess built up earlier (x1.7-2.2) is unchanged in that short time.
* the core re-adjusts: the mesh force had under-supported it, the SPH pressure does not:
  Egrav rises, T_c 955 -> 614 K, rho_max 8.9e-9 -> 6.5e-9.
* energy during this transient: +2e38 and +1e39 erg per 0.1 yr - NOT better than the mesh
  (+1e39 per 0.5 yr at cfl 0.3).  kp_fix is tiny (1e-5), so the bookkeeping is exact; the
  error is in the dynamics (gravity + pressure with individual time steps) during a fast
  re-expansion.  Unresolved.  A run in which the gas enters the kinetic-pressure regime
  with SPH from the start (no transient) is the real test: do it on the GPU from a
  checkpoint before the first particle switched on.
Cost on CPU: ~10 s per substep at 90k kp particles (~90-220 neighbours).


## First GPU run with --kp-method sph (be_500k_sph, 1 Dec)
Free-streaming phase identical to earlier runs (Etot -3.483e41 -> -3.518e41 by radiative
losses - WRONG, see be_500k_sph2 below: Etot adds the losses back, the fall is numerical).  From the switch-on of kinetic pressure (t~160,590 yr, rho 7e-14) Etot ROSE to
-3.483e41 within 330 yr (first core at 1.7e-12, T_c/ref 1.17), whereas the mesh run
stayed flat until 7e-10.  Cause: at the edge of the kinetic-pressure region the SPH pair
forces acted on the kinetic-pressure particle only; the free-streaming partner got no
reaction.  The envelope's pressure then pushed the infalling surface of the region and
nothing paid for that work (~P x area x infall speed).  Fix: every pair with a
kinetic-pressure particle in it acts on both particles; the free-streaming particle's
own P dV term, and the work on its thermal velocity, go to kp_R.
Test (tools/t_eq.py: Bonnor-Ebert sphere, no line cooling / cosmic rays / dust coupling,
kinetic pressure above 1.03e-18 so ~1000 of 20000 particles are inside, 60 big steps):
one-sided: Etot drifts by 8e-5 |Egrav| and keeps going; two-sided: flat at 3e-5.
Also fixed: the kick bookkeeping took vbar - vf = ah/2 only; vbar must include that
kick's gravity, or a core in equilibrium is heated by |g|^2 h^2 per kick (small here).
Open: kp_fix is +3 to +6% of the random energy per big step during the switch-on
phase.  It conserves energy but hands the energy dropped at switch-on (sub-cell bulk
motion of the newcomers) to all kinetic-pressure particles in proportion to |w|^2, i.e.
mostly to the hot core.  Better: keep it local.


## Second GPU run with --kp-method sph (be_500k_sph2, 1-2 Dec)
Command as in CLAUDE.md (500k, sph, kp-split 0.0625, cfl 0.15, ff 0.01, 20 levels), all
fixes of 1 Dec in.  Ran 12 h (time limit): to t = 158,293 yr, rho_c 2.9e-10, T_c 403 K,
12 levels, 536k particles (splitting).  Speed fell from 5.5e6 to 9 yr per wall hour.
An earlier attempt the same evening stopped after 8 min, before its first checkpoint;
kept as runs/be_500k_sph2_abort1 (same seed, but 3x less dense at the same time:
GPU runs are not bit-reproducible).  Kept for restarts: runs/be_500k_sph2_keep
(ckpt 3271 just after switch-on, 4547 early core, 5357 at 1e-11, 16787 final).

Switch-on at t = 157,454 yr (rho_c 5e-14 in the log: switching uses the particle's own
statistics-cell density, rho_c is a smoothed peak).  First core (rho > 1e-12) from
t = 157,871 yr; at the end M = 1.34e-2 M_sun, R90 = 3.2 AU, infall/free-fall 0.03.

Results (log parse + jets() on snapshots + tools/t_core.py; outputs in
runs/be_500k_sph2_keep/t_core_16787*.txt):
* **Energy - no rise.**  be_500k_sph rose +3.5e39 erg within 330 yr of switch-on; this
  run's Etot falls: -5.4e39 erg over the 839 yr after switch-on (1.7e-3 |Egrav|,
  |Egrav| = 3.1e42 at the end), -2.4e39 before switch-on (154,000 yr).  Level changes
  account for only -2.8e38 of it.  Per substep the drift is nearly constant all run:
  -1.0e36 erg/substep in the free-streaming phase, -4e35 after switch-on.  Per simulated
  year it grows (8e35 -> 3e37 erg/yr).  It predates kinetic pressure, so it is not
  something the SPH mode adds; the cfl test below shows it is NOT a per-step error.
* **Correction to earlier notes: Etot already adds back line cooling, light escaping
  the box (incl. dust emission from optically thin levels via spread_dust_emission ->
  tally[2]), mass loss and cosmic-ray input** (run.py diagnostics).  So a falling Etot
  is numerical, not radiative loss.  This also holds for the free-streaming phase:
  the earlier note "Etot -3.483e41 -> -3.518e41 by radiative losses" (be_500k_sph above,
  and CLAUDE.md until 2 Dec) was wrong; it is numerical drift.
* **The drift is not time-integration error.**  From the final checkpoint (t_core.py),
  4 big steps at cfl 0.15 / ff 0.01: dEtot -2.92e38 over 5.57 yr = -5.2e37 erg/yr;
  3 big steps at cfl 0.075 / ff 0.005 (CFLX=0.5): -1.11e38 over 2.15 yr = -5.2e37 erg/yr.
  Identical per simulated year (a time-step error would have fallen several-fold), so
  the "constant per substep" above is a coincidence of how the core deepened while the
  steps shrank.  Remaining candidate: gravity at level boundaries (README: gas falling
  into a finer level gains ~10% less kinetic energy than the potential it loses), which
  depends on the mass falling across boxes per year, not on the step.  Not yet tested
  directly (e.g. --grid 64 -> 128, or a box moved by a few cells).  Not DSMC collisions
  (exact per pair).  Not splitting: kinetic energy exact, but halve_into places the halves
  +-0.35 spacings apart, which makes Egrav less negative, i.e. pushes Etot UP; log
  intervals with more splits have a less negative dEtot (correlation +0.35).
  The edge + relaxation part of kp_fix did halve (-5.5e-5 -> -3e-5 per big step): that
  small term is a time-step effect.
* Size of what remains, for long runs: kp_fix ~ -1e-4 per big step rescales every w, so
  it moves energy towards/away from the hot core in proportion to |w|^2: ~10% of the
  core's random energy per 1000 big steps if it stays one-signed.  Harmless for this run
  (a few hundred big steps after switch-on); track its cumulative sum in long runs.
* **Global correction kp_fix** (fraction of the kinetic-pressure particles' random
  energy per big step): -5.5% and -11% with only 38/98 particles in (tiny pool), then
  -2 to -3% up to ~20k particles, falling steadily to -0.4% at 1e-11 and ~0 later
  (last 20 log lines: mean -1.1e-4, range -3.5e-4 .. +9e-5).  Sign is opposite to
  be_500k_sph (+3 to +6%).  Parts from the final checkpoint (t_core.py, 4 big steps):
  floors kp_Rp[0] exactly 0 every step; edge + relaxation -5e-5; switching +-5e-5.
  The interior floor (suspected by the Gemini review) never fires.
* **Axis jets - none.**  jets() measure on snapshots at 2.7e-12, 5.3e-11, 1.3e-10,
  1.6e-10, 2.9e-10: axis mass x0.93-1.04 of isotropic within 1-8 AU (x0.81-1.11 at
  8-16 AU, single shells, no trend), v_r along axes = along diagonals within 0.1 km/s,
  all infalling.  Control, same measure on be_500k_kp2 (mesh): x2.5-3.0, axes +1.0 km/s
  outward vs diagonals -0.2.  Also no change over 5.6 yr in t_core.py.
* **Viscous heating** (t_core.py: forces with alpha=1, beta=2 minus alpha=beta=0, same
  state), as a fraction of |P dV| heating of kinetic-pressure particles: 0.4% at
  0-0.5 AU, 0.5% at 0.5-1, 0.8% at 1-2, 5% at 2-3, 27% at 3-4, 64% at 4-6, 90% at
  6-10 AU.  Negligible in the subsonic core, large where the infall is stopped: no
  Balsara/Cullen-Dehnen switch needed at present.  (277 of 56k particles show a tiny
  negative difference: float32 round-off of e1 - e0, not negative viscous heating.)
* **Core temperature.**  T_c/reference (T_ref = 8 (1 + (rho/1e-13)^0.4) K) rose
  0.94 -> 1.99.  Not over-heating: the reference assumes gamma = 7/5, but in the code's
  H2 model (quantised rotation, frozen 3:1 ortho:para) rotation is frozen below ~100 K,
  gamma (H2 only) 1.667 at 15-50 K, 1.643 at 70 K, 1.604 at 90 K, 1.505 at 150 K,
  1.432 at 300 K (with He, 17% by number, slightly higher).  Also the reference's own
  local slope is 0.4 x/(1+x), x = (rho/1e-13)^0.4: only 0.29 at 1e-12, 0.34 at 1e-11.
  Measured slope d ln T_c / d ln rho_c vs gamma(T) - 1 at the mean T:
  3e-12..1e-11 0.60 (0.65); 1e-11..3e-11 0.38 (0.57); 3e-11..1e-10 0.48 (0.47);
  1e-10..3e-10 0.40 (0.43).  Before 3e-12 the slope was 0.42: the core could still cool.
  Adiabat test: integrate d ln T = (gamma(T) - 1) d ln rho from rho_c = 3.5e-12 (core
  opaque), T 48 K: T_c / T_adiabat = 0.87-1.06 over the rest of the run, 0.88 at the
  end.  T_c stays at or below the adiabat: no numerical heating.  (Starting the
  adiabat at switch-on instead gives a weak test: the core then still cooled and sits
  at 0.34-0.41 of it.)  Caveats: viscous heating in real weak shocks would raise T
  above the adiabat legitimately; rho_c, T_c follow whichever particles are at the
  centre, not one parcel.  T_c/reference stopped rising at ~1.85-1.99 once rotation
  is excited, as expected.
* The 3:1 ortho:para choice matters at 100-300 K (para J=2 is 6 theta_rot ~ 510 K up);
  real clouds are thought to be para-rich.  Note it in any comparison with published
  first-core temperature tracks.

Suggested changes (not made):
* log line: replace T_c/reference by T_c over the adiabat of the code's own EOS
  (microphysics.eos_state / T_from_u, integrated as in eoslab.py), restarted when the
  core becomes opaque (~3e-12); keep the gamma = 7/5 fit as a dashed curve in plot_run.py.
* log the cumulative kp_fix, not only the last big step's.
* test the level-boundary explanation of the Etot drift (--grid 128, or moving boxes).
Practical limit: 9 simulated yr per wall hour at the end (12 levels, 56k kinetic-pressure
particles, ~10 min per big step of ~1.4 yr).  Following the first core to the second
collapse at this speed would take days to weeks of GPU time.

## Speed profile of the first-core phase (2 Dec, tools/t_speed.py)
From ckpt 16787 (be_500k_sph2 final, rho_c 2.9e-10), GPU, 2 big steps (output in
runs/be_500k_sph2_keep/t_speed_16787.txt).  4.6-5.0 s per substep, 127 substeps per big
step of 1.4-1.5 yr: 8.5 yr per wall hour.
* Time step is NOT the problem.  Finest level (55k particles, nearly all kinetic
  pressure): SPH cfl h/v_sig 0.023 yr, free-fall 0.036, cell Courant 0.040 - all within
  2x.  Coarser levels are Courant-limited at 0.09 yr and up.  --robust-dt would not help
  (the finest level is not set by a fast outlier).
* Cost per substep (ms): kinetic pressure (SPH) 3990 = 86%; radiation 360-470 (8-10%,
  264 CG iterations at most); collisions 100-120; heating/cooling 57-140; deposit 56;
  gravity 40; kick+drift 9-55; splitting 10-15; refine 0-145.
  Inside the SPH: _density 715 ms per call x 4 calls (3 relaxation passes + 1) = 2860;
  _forces 1110; everything else (_mark, _count, _scan, _scatter, _state) < 15.
* Why the SPH is slow: each relevant particle scans the 27 cells of the finest grid
  whose cells are >= 2h.  Cells come in powers of two, so most of the volume scanned is
  outside the kernel.  Candidates per particle: median 1406, mean 3693, 90% 3558, for a
  median of 64 neighbours found (2.3e8 pair checks per pass, ~98% wasted).  By search
  level: L10 (0.45 AU cells) 38,640 particles, 2h/cell 0.68, 1307 candidates; L9
  10,121 / 2175; L7 1232 / 16,956 and L8 1152 / 7352 (edge particles with large h whose
  coarse cells contain the whole core).  27k particles miss the next finer grid by < 30%.
* Options, estimated (none implemented):
  1. Neighbour list built once per substep (radius 2h x skin, skin covering the h change
     of the relaxation passes, capped at x1.25 per pass), then the density passes and the
     force pass loop over the list only.  Same pairs as now -> forces identical up to
     float summation order, so it can be checked exactly against the current code.
     Estimate: SPH 3990 -> ~1000-1200 ms, overall ~2.5-3x.
  2. relax_passes 3 -> 1 (h from the previous substep is already close): saves 2 of 5
     scans (~1.4 s, ~1.45x) on its own; changes h slightly, needs the energy tests.
  3. --cfl 0.25 --ff-frac 0.02 (from the Gemini review): all limits scale together,
     ~1.67x; needs t_core.py CFLX=1.67 for energy/kp_fix and a check of the dynamics.
  4. --fast-radiation (exists, opt-in): at most ~1.1x here (radiation 8-10%); check with
     starsim/radbench.py first.
  Deposit / collision-cell scans / particle locals together ~3%: not worth it now.
* Option 1 done the same day: --sph-nlist (CHANGELOG 2 Dec afternoon).  Exact (same
  pairs), whole run 2.1x faster (8.5 -> 18.5 yr per hour at rho_c 3e-10); after tuning
  the list (5x5x5..9x9x9 build blocks, cell-ordered positions, spatially ordered build,
  radius 2.2h, 320 slots) the SPH evaluation is 384 ms vs 3960 (10.3x).  With cfl 0.25 /
  ff 0.0167: ~66 yr per hour, ~7.8x the starting speed.  Measured, all from ckpt 16787:
    SPH evaluation [ms]   cell search 3960 | list v1 1573 | +5^3 build 1207 | +320 slots
                          1042 | +ordered positions 734 | +ordered build 636 | +skin 1.1,
                          k<=4: 384
    whole run [yr/h]      8.5 | 18.5 | 34 (list 636 ms) | 58 (+cfl 0.25) | ~66 (final)
  Not worth it / not working: 1 smoothing-length pass instead of 3 (slower: more
  overflows); spatially ordered density/force passes (slower); --rad-every 8 (+7% only,
  optional); Verlet list across substeps (the relevant-particle set changes at the
  region's edge nearly every substep, so it could not stay exact).
  --fast-radiation: first judged buggy, then found correct (2 Dec evening, CHANGELOG):
  the default solver is not reproducible to better than ~0.4% at its tolerance 1e-3.
  With it: ~93 yr/h (tolerance 1e-3) or ~77 yr/h (1e-4, 8x more accurate per solve).
  Open: does the 1e-3 radiation tolerance (0.5-0.9% error per solve, ~5% in the gas
  heating of a solve) bias the core's thermal track over hundreds of years?  Compare a
  long stretch at 1e-3 and 1e-4 (now cheap with the packed solver).
  What is left per substep (~1000 ms at cfl 0.25): radiation ~35-45%, SPH ~25-35%,
  collisions + deposit + heating + gravity + kicks ~30%.  Next candidates: fix the packed
  radiation solver (up to ~1.4x); the remaining SPH fall-backs and passes; the collision
  cell scan over all levels (pair_by_cell 75 ms).
  Ideas checked against this profile (Gemini, 2 Dec):
  * "SPH only for particles on due rungs, 4-8x": does not apply here - 54,863 of the
    56,150 kinetic-pressure particles are on the finest level (rung 0, due every
    substep); and hierarchy.kp_forces deliberately refreshes all levels (stale pressure
    against fresh gravity pumped energy into the core's oscillations).
  * Verlet list (keep the list for several substeps, rebuild when a particle has moved
    half the skin): exact if done right, but the neighbour set includes free-streaming
    edge particles moving at their thermal speed, and splitting (every 5 substeps),
    switching and compaction change the particle set - each must force a rebuild.
    Worth it only if the build dominates (see the profile with --sph-nlist below).
  * Morton sort of the relevant particles (memory locality), 5x5x5 search on the next
    finer level when its cells are >= h (fewer candidates in the build, and a level for
    the 1078 particles that now fall back), --fast-radiation, --rad-every, cfl 0.25:
    each separate, opt-in, tested.  Floor without the SPH: radiation ~400 + rest ~300
    ms per substep, so ~6.5x is the limit from the SPH alone.

## Gravity at level boundaries (2 Dec night, tools/t_gravb.py, ckpt 31371)

State: rho_c 1.89e-9, T_c 899 K, 12 levels (finest dx 0.226 AU), 548,549 particles,
Egrav -4.474e42 erg.  Output: runs\be_500k_sph2_keep\t_gravb_31371.txt and _D.txt.

* **The Etot drift reproduces with gravity alone.**  Particles moved along x0 + v t for
  0.4 yr (everything else frozen; deposit + full gravity after each of K steps; work
  W = sum 1/2 m (a_old + a_new).dx in f64):

  | moving | K=10 | K=20 | K=40 | per yr |
  |---|---|---|---|---|
  | all | -4.02e36 | -4.21e36 | -4.10e36 | -1.0e37 erg/yr |
  | stay on one level | +2.17e37 | +2.16e37 | +2.18e37 | +5.4e37 |
  | 36 that cross a box face | -2.58e37 | -2.59e37 | -2.59e37 | -6.5e37 |
  | control, root level only | +-1.6e35 (noise, f32 potential) | | | |

  Independent of K, so not a step-size error: the mesh force is not the gradient of
  the booked Egrav.  (I first wrote that -1.0e37 erg/yr equals the run's drift; wrong,
  see "Correction" below: the drift is ~6e37 erg/yr.)
* Breakdown (K=10, non-crossers): leaf levels 0-3 -2.8e35/yr (nothing); 4-10
  +3.2e37/yr (4.9% of their dEgrav); 11 (core) +2.2e37/yr (1.3%).  Within 2 cells of
  any box face +3.5e37/yr (17% of their dEgrav); further in +1.8e37/yr (0.9%).
  Crossers: the jump of their own term 1/2 m (phi - m phi_self) when the leaf changes
  sums to -2.8e36 erg, 11% of their mismatch; the rest is in the other particles' terms.
  The total is a residual of parts of both signs, each several times larger.
* Forces: net force |sum m a| / sum m|a| = 5.8e-6 (reciprocal overall).  Vs direct sum
  (Plummer eps = own leaf cell, targets on levels >= 4): median 0.3-0.6% inside boxes,
  1.1% (90%: 3.3%) in the outermost cell; outside a finer box 0.4-0.7%.  Deep in the
  finest level (the core) median 6%, radial -5%: the mesh pulls ~5% less than the
  Plummer sum (the core is ~8 cells across; resolution, not boundaries).  Force jump on
  entering a finer box (child vs parent at the same point): ~1% at levels 4-6, 2-4%
  (90%: 5-9%) at levels 8-10 in the first child cell, 0.2-1% further in.
* **Leading candidate (not proven): the mass inside a child box is split by cell, not
  by particle.**  The child's own (isolated) potential uses its CIC deposit (cloud one
  child cell wide) cut at the box face; the parent's subtracted "inside" mass is the
  parent's CIC deposit (cloud two child cells wide) in the parent cells under the box.
  In 1-D, a particle at s child cells from the face is counted by the child level with
  weight 1 + clamp(s + 1/2, 0, 1) - clamp(s/2 + 1/2, 0, 1): from 0.75 (s = -1/2,
  outside) to 1.25 (s = +1/2, inside), 1 beyond one cell.  This weight changes the
  potential every particle on the child level feels, i.e. Egrav, while the force on the
  particle itself (from its own leaf) does not contain it.  Static check: the child
  grids hold +0.5e-4 to +5e-4 more mass than the parent subtracts (10 of 11 levels
  positive; density rises inward, so the overweighted inner half outweighs the outer).
  Fix to try (opt-in): split by particle - each child's isolated solve takes the
  particles whose leaf is that level or finer (clouds allowed past the face into the
  padding), and the parent subtracts the same particles' deposit on its own grid; then
  every particle is counted exactly once on every level.  Test: t_gravb.py parts C and
  D should drop to the interior 0.9% (or less), then t_core.py energy per big step.
* The interior +0.9% (cells away from faces) is the usual PM inconsistency (force from
  a 2-point difference of phi interpolated with CIC is not the exact gradient of the
  CIC-interpolated energy); the root-only control is too noisy (float32 phi) to show it.

* **Correction: gravity explains only ~1/6 of the drift.**  The run's drift since the
  resume is 1.07e40 erg in 174 yr (-3.5664e41 -> -3.6730e41) = ~6e37 erg/yr; I had
  read it as 1e39 (factor 10).  The be_500k_sph2 rate at ckpt 16787 (-5.2e37 erg/yr,
  t_core) was right.  t_core.py from ckpt 31371 with the run's settings: 4 big steps
  -3.6e36, -9.3e37, -5.2e37, -9.9e37 erg (sum -2.47e38 over 3.87 yr = -6.4e37/yr).
* **--grav-split particle (opt-in, 2 Dec night)** implements the fix above, as shell
  (leaf = k) + inner (leaf > k) deposits with whole clouds, no subtraction.  t_gravb
  (output _split2.txt):

  | moving (K = 10/20/40) | cell split | particle split |
  |---|---|---|
  | all | -1.0e37/yr | +2.0e37/yr |
  | stay on one level | +5.4e37 | +2.7e37 |
  | 36 crossers | -6.5e37 | -6.2e36 (= sum of own-term jumps, -2.56e36 erg) |
  | stay, < 2 cells from a face | +3.5e37 (17%) | +7.5e36 (3.1%) |
  | stay, >= 2 cells from faces | +1.84e37 (0.87%) | +1.85e37 (0.87%) |
  | stay, leaf 11 (core) | +2.2e37 | +2.1e37 |

  Net force 5.8e-6 -> 1.0e-6.  The boundary terms are gone as predicted; what is left
  is the interior +0.9% (core +1.3%): the force (2-point difference of phi, CIC
  interpolated) does ~1% more work than the booked Egrav falls.  The old total -1.0e37
  was this +2e37 cancelled by the negative boundary terms.  Booked Egrav differs by
  2.2e38 erg between the splits (cell overcounts inner-face mass).  Round-off: Egrav of
  one state evaluated 6 times scatters 1.6e35 erg (cell 1.5e35); a first version
  (subtracting a separate second deposit of the inner particles) scattered 5.4e36.
  Full physics, t_core 4 big steps: cell -2.47e38, particle -2.91e38 erg over 3.87 yr;
  per-step scatter ~+-4e37, so no measurable difference.  T_c 903 K, rho_c 1.923e-9 and
  jets identical.  Wall 762 vs 734 s (+4%).
* **What else can make ~-5e37 erg/yr?**  The frozen test cannot see effects of motion
  and time stepping that do not shrink with the step: (1) a particle that changes level
  changes rung in the middle of the hierarchical kick-drift-kick (the opening half kick
  on one level's force, the closing on another's; README: ~10% kinetic-energy deficit
  on entering a finer level) - error per crossing, independent of cfl, i.e. constant per
  year, matching the cfl test; (2) stale coarse potentials (levels recomputed only when
  due) - should scale with the step, so less likely; (3) the kinetic-pressure energy
  bookkeeping: |kp_fix| 1e-5..6e-5 of E_w per big step; E_w of the core gas is ~1e42
  erg, so 1e37-6e37 erg per big step - the same order as the drift (check what the
  correction does with it before blaming it).  Next test: per-substep bookkeeping of
  Etot in t_core split into the particles that changed leaf level / rung during the step
  and those that did not, plus the kp_R sum in erg.
* The interior PM inconsistency could be removed by the energy-conserving PM force
  (a_p = minus the gradient of the CIC interpolation of phi: exact for the booked
  energy, but piecewise constant in a cell and not exactly momentum conserving -
  Hockney & Eastwood's trade-off).  Not worth it while it is a minority of the drift.

## Speed at ckpt 31371 (2 Dec night, tools/t_speed.py, rho_c 1.9e-9, T_c 911 K)

Run settings (cfl 0.25, --sph-nlist on) but the default radiation solver (t_speed has no
packed option), output runse_500k_sph2_keep	_speed_31371.txt.
* Finest level (70,155 particles, 69,838 kinetic pressure): SPH limit 0.0154 yr,
  free-fall 0.025, cell Courant 0.048; levels 0-8 Courant-limited.  At ckpt 16787 the
  SPH limit was 0.023 yr at cfl 0.15, i.e. 0.038 at cfl 0.25: the step is 2.5x shorter
  (predicted from h ~ rho^-1/3, v_sig ~ T^1/2 on the adiabat: 5.9^0.53 = 2.6).
* 2151 ms per substep, 126 substeps per big step of 0.985 yr: 13.1 yr/h with the
  default radiation solver.  Radiation 774 (64-88 CG iterations; the run's packed solver
  is ~4x faster), kinetic pressure 770 (_density 332 in 4 calls, _nl_build 242, _forces
  177), refine 160, heating/cooling 142, collisions 122, kick+drift 57, deposit 57,
  gravity 43.
* SPH per substep ~1.9x the 16787 value with the list: 25% more kinetic-pressure
  particles, and the search level is chosen poorly for some: 11,654 particles have 2h
  just above the next finer cell (median 2h/cell 0.6-0.9); those on search levels 6-8
  scan ~27-30k candidates each (median overall 1598, mean 4111).  A finer search grid
  for them (k up to 4 already allowed) or a search radius check one level finer would
  cut _nl_build.
* So ~4x fewer simulated years per hour than at the resume: 2.5x shorter steps x ~1.6x
  more work per substep.

## Where the Etot drift goes (3 Dec early, ckpt 31371, t_core ledger + t_estage)

All from ckpt 31371 with the run's settings (cfl 0.25, list on, packed radiation 1e-4).
* t_core ledger, 4 big steps (3.87 yr): dEtot -2.305e38 = gravity error -1.259e38 +
  rest -1.046e38 erg (-5.96e37 = -3.25e37 + -2.70e37 erg/yr).  Per step gravity error
  +2.2e37, -3.8e37, -5.1e37, -5.9e37 (|dEgrav| 3.3 -> 8.0e39 per step as the infall
  speeds up; error ~0.7% of the gravity work); rest -3.0, -3.1, -2.7, -1.7e37.
* rtol 1e-6, 3 steps: gravity -2.59e37, rest -2.88e37 erg/yr (radiation tolerance not
  it).  All levels' gravity every substep, 3 steps: gravity -2.83e37, rest -2.89e37
  (stale potentials not it; one step -2e36, the next -1.0e38: per-step scatter).
* t_estage, 2 big steps (1.948 yr), default rounding.  Unbooked = stage's change of
  E_nongrav - W_grav + its change of kp_R:

  | stage | default | --exact-rounding on |
  |---|---|---|
  | kinetic-pressure collisions | -2.52e37 | -1.30e36 |
  | kicks (gravity + pressure) | -2.36e37 | -8e35 |
  | DSMC collisions | -6.9e36 | -8.0e36 |
  | drift (+ escapes) | -2.2e36 | -2.2e36 |
  | radiation | -2.1e36 | -2.1e36 |
  | switch + switch fix, correction | 0 | 0 |
  | rest (sum) | -6.01e37 | -1.43e37 |
  | gravity error | -9.9e36 | -2.16e37 |
  | dEtot | -7.00e37 | -3.59e37 |

* The bias, measured on this GPU (2^24 samples, default fast math): |iso()|^2 - 1 =
  -9.85e-8 (fast_math off: -5.6e-9; f64-built, rounded: +-1e-11); an f32 rescale
  w sqrt(E1/E0): -2.1e-8 (f64 ratio and root: -2.9e-9, the f32 rounding of E1 itself).
  Kinetic-pressure collisions: 9.8e-8 x E_w (1.0e42 erg) x 253 calls = 2.5e37 erg, the
  measured loss to 1%.
* Remaining after --exact-rounding: ~-1.8e37 erg/yr (2 steps; gravity scatter large).
  (1) gravity dynamics, ~-1e37 to -3e37 erg/yr, ~0.5% of the gravity work: not stale
  potentials, not step size (cfl test), frozen-path inconsistency -1e37 of it.  Next:
  the leaf-level / rung change inside the kick-drift-kick (a particle's closing half
  kick on another level's force, and a rung change mid-step).  (2) DSMC collisions
  -4e36/yr: collide_pairs has more f32 work (sqrt(2 Erel / (wi wj)), Larsen-Borgnakke
  partitions) - same kind of fix.  (3) drift -1e36/yr (escapes tally?), radiation
  -1e36/yr: small.
* Before recommending --exact-rounding for the run: a longer t_core comparison (wall
  cost; f64 sin/cos is slow on GeForce but called once per collision), and the owner's
  decision to make it the default.

## Overnight 3 Dec: A/B, DSMC guard, radiation, rung test (ckpt 31371)

Outputs in runse_500k_sph2_keep: t_core_31371_ab_{off,on}.txt, t_estage_31371_guard.txt,
t_estage_31371_rad1e-6.txt, t_core_31371_onerung.txt (PowerShell wrote them as UTF-16).

* A/B, 10 big steps each (erg/yr):

  | | dEtot | gravity error | rest |
  |---|---|---|---|
  | exact rounding off | -1.23e38 | -9.39e37 | -2.95e37 |
  | exact rounding on (incl. DSMC guard) | -9.74e37 | -9.46e37 | -2.80e36 |
  | on + ONERUNG=1 (6 steps) | -6.09e37 | -5.77e37 | -3.18e36 |

  Per-step gravity error grows with the gravity work (dEgrav -3.3e39 per step at the start,
  -1.5e40 after 10 steps) at ~-1% of it; the rest stays flat.  So the drift rate in the
  log will keep growing as the core phase speeds up, and with the flag on it is almost
  all gravity.
* Stage ledger with exact rounding + guard (2 big steps, erg/yr), run 1 / run 2 (rtol 1e-6):
  DSMC -1.03e36 / -4.17e36 (without guard, 3 Dec early: -4.1e36); kp collisions -6.7e35
  both; drift -1.11e36 both; radiation -1.06e36 both; rest sum -4.3e36 / -7.4e36.
* DSMC guard, open question: coll_fix net +1.6e39 erg (|d| 2.1e39) in run 1, +6.8e38
  (8.5e38) in run 2, ~2e-6 of the energy that passes through pair collisions.  Two
  candidates to test next (CPU, one collide_pairs call on a saved state):
  (1) f32 chemistry: above 700 K chemistry runs in every colliding pair, and
  eD (1 - f2 - fi) with f2 ~ 0.99999 in f32 has an ulp of eD x 6e-8 ~ 1e-4 (km/s)^2,
  ~2e-4 of the pair's thermal energy - the guard would see that as a deficit.  But then
  the stage without the guard should lose the net 1.6e39, and it lost 8e36.  (2) a particle
  in two pairs of the same pass (E0 then stale).  Test: per-pair d histogram with chemistry
  off / on, and a check that pa/pb hold each particle once.  Until then: do not
  recommend --exact-rounding; the iso() and rescale parts alone (3 Dec early, without the
  guard) were fine and could be split into their own flag.
* Radiation: -1.06e36 erg/yr at both tolerances - from distributing the exchange to the
  particles (apply step), not the solver.  Small (1e-3 of the drift budget); not chased.
* Gravity: not stale potentials, not the radiation, not the hierarchical rungs (ONERUNG),
  not the level split (--grav-split).  Left: (a) the leapfrog's own energy error in a
  speeding-up infall - repeat the CFLX=0.5 test with the ledger (error should fall 4x if
  it is this); (b) force not the gradient of the booked potential inside boxes (frozen
  paths: +0.9% interior, sign opposite) - repeat t_gravb part C from a later checkpoint.

## Rotation: to come back to (noted 3 Dec)

* Real first cores rotate.  Observed cores have beta = E_rot/|E_grav| ~ 1e-4 - 0.07
  (typically ~0.02, Goodman et al. 1993); beta ~ 1/R in a contraction, so the first core
  (few AU, built from gas at 1e3-1e4 AU) is flattened for beta0 >~ 1e-3 and becomes a
  long-lived disk-like object for beta0 ~ 0.01 (spiral arms or a bar - unstable at
  T/|W| >~ 0.27, slowly above 0.14 - and possibly fragmentation; Saigo & Tomisaka
  2006, Bate 1998/2011, Machida et al.).  Magnetic braking removes much of it (MHD plan).
* be_500k_sph2 has NO rotation (bonnor_ebert preset, beta = 0, mach = 0): a clean test
  case, not a realistic core.  The code can set it up: bonnor_ebert(beta=...) and the
  rotating_m2 preset (beta 0.16 + m=2, the Boss-Bodenheimer test).
* Kinetic-pressure SPH and rotation - fine: pressure is isotropic, which is right
  (mean free path ~ cm at 2e-9 g/cm^3); pair pressure forces are central, so pressure
  conserves angular momentum exactly; rotation is carried by the bulk velocity v.
* Problems to expect with rotation:
  1. SPH pair viscosity (Monaghan alpha 1, beta 2, approaching pairs) has no shear
     switch: in a shearing flow it acts all the time, transports angular momentum out
     and heats (~ alpha_SS ~ 0.1 alpha h/H).  Fix: Balsara switch
     f = |div v| / (|div v| + |curl v| + eps c_s/h) on alpha and beta.  (Done 13 Dec, --sph-balsara; it
    needs its own neighbour pass: gkp is zeroed in SPH mode.)  Opt-in flag, test first.
  2. DSMC envelope: collision partners up to a cell apart exchange momentum, a
     numerical viscosity ~ d^2/dt (same origin as the artificial conduction): it
     would transport angular momentum in the infalling envelope.
  3. Switch-on splits velocity into the cell's mean flow + thermal: shear across a cell
     goes into heat, ~ (Omega dx)^2 / 2 per unit mass.
  4. Nested-mesh gravity is not exactly angular-momentum conserving (force jumps 1-9%
     at box faces, NEXT_STEPS "Gravity at level boundaries").
* Tests before a rotating run (each can fail): Gresho vortex / Keplerian ring with
  SPH only, angular-momentum spreading with and without the Balsara switch; then a
  rotating collapse (rotating_m2, or bonnor_ebert beta 0.01-0.02): total L_z drift,
  specific angular momentum inside the first core, and comparison with the
  Boss-Bodenheimer / Bate-Burkert results (binary / bar).

## Queued for the next pause of the run (owner, 3 Dec) - items 1-2 DONE 3 Dec morning (CHANGELOG)

1. Gravity error, integrator or force?  t_core ledger with CFLX=0.5 from a recent
   checkpoint (~1 h GPU): if the error falls ~4x it is the leapfrog's own error.
2. If not: t_gravb part C (frozen paths) from a recent checkpoint - force vs gradient of
   the booked potential inside boxes.
3. DSMC guard: preferred - drop the guard, keep iso()/rescales in f64 under
   --exact-rounding, short A/B; or debug it (per-pair d histogram, chemistry on/off,
   each particle once in pa/pb).
Not worth chasing: radiation (-1.1e36 erg/yr), escapes (bookkeeping), DSMC remainder.

## GPU memory and the gravity force mismatch (3 Dec morning)

* Memory at ckpt 33146 (12 levels, 1.5M particle slots): 1640 MB after loading,
  2390 MB after the SPH set-up (neighbour lists), +290 MB packed radiation (old) or
  +64 MB (new, 4 thick + 2), ~74-106 MB per new level.  Above ~2.7 GB allocations fail
  intermittently after the run has stepped (Windows driver); keep the run below that.
* Further savings, none done yet (each needs a test):
  1. Mesh kinetic-pressure fields (pmc, ppc, pqc, akc, ekc, pcn, kok: ~16 MB per level)
     are unused with --kp-method sph: allocate them only for the mesh schemes.  ~200 MB
     at 13 levels, ~320 MB at 20.
  2. Collision-cell arrays are sized for max_levels x M^3 (M = 113): 347 MB for 20
     levels; size them to the current levels and grow (like the packed solver).
  3. Radiation fields (14 per level, ~15 MB) on levels that never take part (thin).
  4. A failed add_level should write a checkpoint and stop with a message (or skip the
     refinement) instead of a traceback.
  The second collapse needs ~9-10 more levels (~0.7 GB): this card needs 1-2 at least.
  The NVIDIA control panel setting "CUDA - Sysmem Fallback Policy" (driver default /
  prefer sysmem fallback) may also matter; not checked.
* Gravity force vs booked potential (t_gravb C, ckpt 33146): -0.9% of dEgrav, -0.6% from
  particles on one level.  Next: (a) direct-sum Egrav of a subsample vs the mesh Egrav,
  and the mesh force vs the direct-sum force along the frozen paths: which one is off;
  (b) candidate fixes: force as the exact gradient of the CIC-interpolated potential
  (energy-conserving PM, Hockney & Eastwood: no momentum conservation exactly), or a
  4-point gradient + TSC (smaller error, same structure), or book Egrav as the work
  integral.  Worth doing before the second collapse (1% of ~1e45 erg is ~1-2% of the
  H2 dissociation budget there), not urgent in the first core.


## Gravity: exact-gradient force tried and rejected (3 Dec morning)

* Hypothesis: the ~1% mismatch is the single-level stencil (force = centred difference of
  phi, CIC-interpolated; booked term = 1/2 m (phi_CIC - m phi_self), whose exact gradient
  is a different stencil).  Support: leaf-11 core particles >= 2 cells from any face show
  ~1% too (t_gravb_31371_D).
* Test: tools/t_gravb.py FORCE=grad (numpy prototype of -grad(phi_CIC) + m grad(phi_self)/2),
  CPU, ckpt 33146 -> runs\be_500k_sph2_keep\t_gravb_33146_grad_cpu.txt:

  | subset, K = 10/20/40  | centred (default) | exact gradient |
  |-----------------------|-------------------|----------------|
  | all                   | -8.9e-3           | +3.3e-3 .. +3.5e-3 |
  | stay on one level     | -6.0e-3           | +6.5e-3        |
  | cross a boundary      | -0.90 (of their small dEgrav) | -0.93 |
  | force vs direct sum, 2-8 cells from edge | 0.4% median | 1.0-1.1% |
  | ditto, outer cell of the box | 1.3% | 64% (stencil clamped at the face) |
  | net force, all        | 2.8e-6            | 1.9e-4         |

  Result: the one-level mismatch changes sign but keeps its size, and the force is less
  accurate and no longer momentum-conserving.  The hypothesis is wrong: the booked Egrav
  is not the potential of the per-particle own-term gradient because the interactions
  between levels are not symmetric.  A leaf-k particle sees a leaf-(k+1) particle through
  level k's G directly; the leaf-(k+1) particle sees it through level k's G, trilinearly
  interpolated to the child cells (_interp_child), then CIC.  Only for a symmetric
  interaction is dE/dx_i = m_i grad phi(x_i).  The prototype (kernel Mesh.grav_acc,
  --grav-force gradient) was written but not merged; the branch was deleted.
* The t_gravb "control root only" is not a valid control: H.levels is cut to the root
  but lev_leaf is not reset, so the moving particles (mostly leaf > 0) contribute no
  work and no Egrav term; the control only sees the leaf-0 particles' response.
* What would fix it (owner to choose):
  1. Symmetric coupling between levels: a particle's interaction with every other
     particle goes through the same kernel both ways, e.g. the coarse-to-fine boundary
     potential evaluated with the same CIC operator as the deposit (no extra trilinear
     step), or the fine level's mass deposited onto the parent at full resolution of the
     shared cells.  Needs a test first: pairwise G_ij vs G_ji for particles on
     neighbouring levels (cheap, two particles), to confirm the asymmetry is the size
     needed (~1%).
  2. Higher-order mesh (TSC + 4-point gradient): smaller error of every kind, same structure;
     does not make it exact.
  3. Book Egrav as the accumulated gravity work (already computed: kp_Rp[4]).  Etot would
     then not show this error, but the force field is still ~1% non-conservative: hides
     the error, does not fix it.  Not recommended on its own.

## Gravity pair-symmetry test: cause confirmed (3 Dec, GPU, run stopped)

tools/t_gpair.py at ckpt 33146: one source particle, everything else massless, full nested
solve, field read at a probe on its own leaf level exactly as the kick / potential_energy
read it; then swapped.  30 pairs per bin, levels 6-10 and their children.
Files: runs\be_500k_sph2_keep\t_gpair_33146.txt, t_gpair_33146_split.txt.

| pairs (medians over levels 6-10) | r [cells] | force asym. |a_AB+a_BA|/|a| | potential asym. |
|---|---|---|---|
| same level                        | 1-8       | 1-3e-6 (f32 round-off)       | 2-9e-7 |
| across k / k+1, default split     | 1-2       | 0.13-0.21                    | 0.03-0.10 |
|                                   | 2-4       | 0.06-0.08                    | ~1e-2 |
|                                   | 4-8       | 0.013-0.022                  | ~1e-3 |
| across, --grav-split particle     | 1-2       | 0.12-0.18                    | 0.01-0.025 |
|                                   | 2-4       | 0.06-0.07                    | 5e-3 |
|                                   | 4-8       | 0.012-0.018                  | ~1e-3 |

Same-level pairs have 90% tails up to ~0.2 too: pairs near a finer box, where part of a
cloud overhangs the face.  The particle split halves the potential asymmetry (and its
tails) but not the force asymmetry, which comes from the different interpolation paths:
a fine particle reads the coarse potential through trilinear-to-child-cells + fine CIC;
the coarse particle reads the fine one through its coarse deposit + coarse CIC.
Conclusion: the Etot drift is the non-reciprocal coupling between levels.

Proposed fix (not implemented): "sum over levels".  A particle of leaf level L reads
  phi = sum_{k<L} CIC_k[phi_shell_k](x) + CIC_L[phi_box_L](x),
  phi_shell_k = potential on level k of the particles of leaf exactly k,
  phi_box_L   = potential on level L of all particles inside box L,
and the force is the same sum of each level's centred-difference field, CIC-read at the
particle's position.  Every pair then interacts through one grid and the same stencil both
ways (CIC read = transpose of CIC deposit; centred difference antisymmetric): forces
reciprocal, momentum exact, the pair energy single-valued.  Remaining: the same-level
stencil error (centred difference vs gradient of CIC phi) and the jump when a particle
changes leaf level.  Cost: one more potential + acceleration per level (~4 MB per level at
N = 64, ~50 MB at 13 levels), L CIC reads per particle per kick (13 x 8 instead of 8), no
extra FFTs (the split path already solves shell and box separately).  Builds on
--grav-split particle (the shell/box split by particle) and needs ghost layers so clouds
overhanging a box face are read the same way they are deposited.

## Sum-over-levels gravity implemented and tested: drift NOT fixed (3 Dec afternoon, GPU)

Implemented as `--grav-levels sum|sum-gradient` (opt-in, default `nested`; can be switched
on at resume, the Egrav difference is booked; sum -> nested on resume is refused).  Each
level k keeps phs_k (potential of the particles whose leaf is exactly k) and phb_k (all
particles in box k) on (N+4)^3 grids with two ghost layers (isolated FFT, period 2N+8);
a particle on leaf L reads sum_{k<L} phs_k + phb_L, each CIC on its own grid.
  sum           force = centred difference of each field, CIC-read (reciprocal, momentum exact)
  sum-gradient  force = exact gradient of the CIC-read potential + own-level self term
                (energy-consistent, not exactly momentum-conserving)

Pair test (t_gpair GRAV_LEVELS=sum, ckpt 33146): force asymmetry 1.4-6e-7, potential
asymmetry ~5e-7 for ALL pair types (nested: 13-21% across a boundary at 1-2 cells).
Kernel vs numpy check: median 7.7e-7.  So the reciprocity fix works as designed.

t_gravb C (ckpt 33146), work of the mesh force vs change of booked Egrav:
  nested        all -8.9e-3   one-level -6.0e-3   net force 2.8e-6   force vs direct 0.4%
  sum           all -1.30e-2  one-level -1.30e-2  net force 5.9e-8   force vs direct 0.4-0.7%
  sum-gradient  all -3e-5     one-level -3e-5     net force 1.9e-4   force vs direct ~1%

t_core 10 big steps from ckpt 31371 (SPH_NLIST=1 FASTRAD=1 RADRTOL=1e-4 EXACTROUND=0;
files t_core_31371_{nested10,sum,sumgrad}.txt in runs\be_500k_sph2_keep), over ~5.7 yr:
                 gravity error   rest          gravity work/step  T_c          rho_c
  nested        -6.34e37 erg/yr  -4.89e37     3.6 -> 5.7e39      899 -> 909   1.907 -> 1.941e-9
  sum           -6.55e37 erg/yr  -4.27e37     3.6 -> 5.5e39      899 -> 909   1.907 -> 1.942e-9
  sum-gradient  +5.4e35  erg/yr  -3.85e37     1.0 -> 1.5e40      917 -> 953   1.997 -> 2.180e-9
Momentum |sum m v|/sum m|v| ~1.2-1.3e-3 in all three; core centre of mass drifts
~0.003 AU/yr in all three (so neither is set by the level coupling).

Conclusions
* Correction of the 3 Dec "cause confirmed" note: the pair asymmetry across level
  boundaries is real, but it is NOT what drives the Etot drift.  Making every pair exactly
  reciprocal (sum) leaves the drift unchanged (-6.5e37 vs -6.3e37 erg/yr) and the dynamics
  identical to nested.  The drift is the single-level mismatch between a centred-difference
  force and the gradient of the CIC-read potential (t_gravb: sum is -1.3e-2 on one level).
* sum-gradient removes the gravity error (~1e-4 of the gravity work) but is dynamically
  wrong: gravity work per step is 2.8x nested's from the first step, kinetic energy grows
  4-7x faster, and the core compresses ~6x faster (T_c +36 K vs +10 K).  The exact gradient
  of a trilinear CIC read jumps at every cell face; the likely explanation is that this
  force noise pumps energy into particle motions (energy-conserving numerical heating /
  relaxation), with ~1% stronger mean inward pull in the core.  Not verified further.
* Neither mode is recommended.  Both stay as opt-in test options (code complete and tested).
  The nested default stays; the ~1% gravity error per step is now understood to be the
  stencil, not the level coupling.

Options left for the drift (none tried):
  (a) a smoother assignment (TSC deposit/read): the gradient of a TSC-read potential is
      continuous, so a gradient force would not have the face jumps; costs 27 instead of 8
      cells per particle;
  (b) keep the centred force and book Egrav consistently with it, i.e. measure the energy
      error as accepted numerics and stop chasing it (it is ~2e-3 |Egrav| over the run);
  (c) a 4th-order difference stencil (smaller mismatch, not zero).

## Gemini review of the gravity drift (3 Dec evening): checked

Review request: docs/review_gemini_2026-12-03.md.  Gemini did not see grid.py/hierarchy.py
(truncated in its repomix input).  Claim by claim:

* C1 (level coupling not the cause): agrees.  Its explanation of why `sum` has the larger
  one-level mismatch (-1.3e-2 vs -6.0e-3: cutting the child-box mass out of phs_k adds
  short-wavelength power) is plausible, not tested.
* C2 (single-level stencil; O((k dx)^2), independent of dt): RIGHT in sign, order and
  dt-independence (matches CFLX=0.5 and K = 10/20/40 in t_gravb).  Its coefficient is not:
  it derived W/(-dphi) = cos^2(u/2) = 1 - u^2/4 (u = k dx) for paths from one grid node to
  the next.  tools/t_stencil.py (CPU, plane waves) reproduces that exactly for node-to-node
  paths (0.99039 / 0.91573 / 0.77779 at u = 0.196 / 0.589 / 0.982), but for paths starting
  anywhere - what particles do - the CIC factors of force read and potential read cancel and
  the ratio is the stencil's own symbol D(u)/k: CD2 sin(u)/u = 1 - u^2/6 (measured 0.99363 /
  0.94301 / 0.84663 vs 0.99359 / 0.94317 / 0.84693).  u^2/6 = 0.6% means u ~ 0.19 (~33 cells
  per wavelength), consistent with the measured one-level -6.0e-3.
* Its proposed "CIC-matched" stencil c1 = 3/4, c2 = -1/8 is WRONG for this purpose: it is
  exact only node-to-node; for random paths it over-corrects to 1 + u^2/12 (+0.32% at
  u = 0.2, +2.2% at 0.59) - a gravity error of the opposite sign, half the size of CD2's.
  The standard 4th-order stencil c1 = 2/3, c2 = -1/12 gives 1 - O(u^4): 1.00000 / 0.99599 /
  0.97206 (axis), 1.00000 / 0.99825 / 0.98442 (random directions).  That is the one to try.
  Antisymmetric, so on one grid it keeps reciprocity (momentum) and zero self-force.
* C3: my "force-noise heating" explanation is withdrawn.  Gemini's check is right: T_c in
  sum-gradient follows the adiabat (gamma ~1.43: 899 x (2.180/1.907)^0.429 = 952 K,
  observed 953 K), so there is no excess heating; the contraction is coherent.  Its first
  proposed test is answered by existing t_gravb output (ckpt 33146, frozen straight paths,
  0.4 yr): work of all particles nested +7.456e39, sum +7.456e39, sum-gradient +7.554e39
  erg, i.e. the sum-gradient force does 1.3% more work on the same paths - no gross bug.
  A ~1% stronger pull is enough to drive the observed response: the core's binding energy
  is ~GM^2/R ~ 3e42 erg, so the extra work (~1e39-1e40 per step) is <1% of it, and a big
  step is ~0.4 central free-fall times.  Gemini's figure of 10-30% softer nested force at
  the peak is not supported: t_gravb B (core-interior group, 200 targets) gives mean radial
  error -0.052 (nested) vs -0.063 (sum-gradient) against a Plummer-softened direct sum, a
  ~1% difference (but no radial bins near the centre; their suggestion to add them is fair).
  Lesson: the first core's compression rate responds strongly to ~1% changes in the force.
  Not yet done: the single-particle self-term test of g_dread.
* Q3 (no energy conserved by a centred-difference + CIC force): conclusion right (the force
  is not the gradient of any function of the particle positions); its stated reason (the
  grid field not being parallel to k) is imprecise - the grid field is a discrete gradient;
  the non-conservation comes from mismatched interpolation and differencing.
* Q4 (no PM scheme conserves both energy and momentum exactly): agrees, standard
  (Hockney & Eastwood).
* Ledger caveat (gravity work measured before the pressure kick): does not apply; kick_rung
  books the gravity work at the mean velocity over the whole kick (gravity + pressure).

Next (proposed): `--grav-stencil 4` (opt-in): CD4 field on each level, CD2 within 2 cells of a
box face (nested) or 3 ghost layers (sum).  Test: t_stencil-style check in t_gravb C (one-
level mismatch should fall from -6e-3 to ~-1e-4 if the u^2 term dominates), force vs direct
sum, then t_core 10 big steps vs nested10.

## Gemini review, second round (3 Dec evening): checked

Sent: docs/review_gemini_2026-12-03_followup.md (with the gravity code it had not seen).
* It agrees that D(u)/k, not cos^2(u/2), governs particles at random phases, and that CD4
  (2/3, -1/12) is the stencil; (3/4, -1/8) withdrawn.  Its Poisson-summation argument (the
  CIC factor multiplies the m = 0 harmonic of force and potential alike) is right.
* Its nuance about short paths is right: t_stencil.py PATHL=0.1 (random directions) gives a
  per-path regression CD2 0.99111 / CD4 0.99745 at u = 0.196 (PATHL=3: 0.99364 / 1.00000).
  It does not matter for the drift: the work over consecutive steps adds up to the work
  over the whole path and the Egrav changes telescope, so the long-path ratio is what
  accumulates (consistent with t_gravb's K = 10/20/40 giving the same mismatch).
* g_dread's self term: it checked the algebra (product rule + symmetric G) and the index
  alignment of pad/F/green_at; agrees.  Not yet tested numerically (single-particle test).
* t_gravb B sign: right - rh points outward, so rerr < 0 means the mesh pulls inward MORE
  than the Plummer (eps = 1 leaf cell) reference: nested 5.2%, sum-gradient 6.3% stronger
  (the reference itself is softened more than green()'s 0.5 dx self cell).
* Its "open puzzle" (+4.7% rho_c in ONE big step) was a misreading caused by my first
  review summary, whose sum-gradient row started at big step 3 and said "from the first
  step".  Actual rho_c ratio sum-gradient/nested by big step: +0.5, +1.9, +2.8, +4.7, +6.1,
  +7.4, +8.2, +10.5, +11.2, +12.3%.  Its own estimate for a uniform 1.3% extra inward force,
  d(rho)/rho ~ 1.85 eps (t/t_ff)^2 with t_ff = 1.53 yr, gives +0.3, +1.4, +3.1, +5.4% for the
  first four steps (observed 0.5, 1.9, 2.8, 4.7), then overshoots as the pressure response
  sets in.  So the 1.3% stronger force measured on frozen paths explains the faster
  compression quantitatively; no bug is needed.  (Also corrected: the gravity work ratio
  in big step 0 is 1.76x, 3.16e39 vs 1.79e39 erg, not 2.8x.)
* Advice taken for --grav-stencil 4:
  - nested: CD4 at cells 2..N-3, CD2 at 1 and N-2, the existing one-sided rule at 0, N-1;
    no one-sided 4th-order stencils (not antisymmetric, self-force).  Judge the border
    with t_gravb section D (< 2 cells from a face vs the rest);
  - sum: 3 ghost layers ((N+6)^3, cells -3..N+2); separations reach N+3 < (2N+8)/2, so
    the FFT period can stay 2N+8 (2N+16 = 144 may be faster than 136 in cuFFT).
* Criteria it proposes for choosing a scheme (agreed): (1) shell-averaged radial force bias
  in radial bins around the core centre on the finest level, against a direct sum with
  small softening (eps ~0.1 dx); (2) energy consistency; (3) net momentum and per-particle
  scatter.  t_gravb needs (1) added.
* Its decisive test: t_core 10 big steps with CD4 from ckpt 31371.  If rho_c follows
  sum-gradient, nested's CD2 was too soft at the peak; if it stays with nested, the
  sum-gradient response belongs to that scheme.

## --grav-stencil 4 tested on the GPU (3 Dec night): energy better, and the core was too soft

Implemented: Mesh.grad() with grav_stencil 4 uses (2/3, -1/12) at cells 2..N-3, CD2 at 1 and
N-2, one-sided at 0 and N-1 (as before); nested only.  Kernel vs numpy on ckpt 31371
levels 0/6/11: max difference 1.5e-7 of max|a| (PASS).  Same speed (t_core wall 1873 s vs
1936 s for 10 big steps).

t_gravb, ckpt 33146 (files t_gravb_33146_cd2b2.txt, t_gravb_33146_cd4.txt):
  energy mismatch (dEgrav + W)/|dEgrav| over 0.4 yr frozen paths     CD2        CD4
    all particles                                                   -8.9e-3    +3.6e-3
    stay on one level                                               -6.0e-3    +6.6e-3
    D: >= 2 cells from any face (430,517 particles)                 -1.32e-2   -4.6e-4   (28x smaller)
    D: < 2 cells from a box face (117,193)  dEgrav -3.9e37, W +9.2e37  +1.35      +1.35    (unchanged)
    cross a level boundary (43 particles)                           -0.90      -0.90
  So CD4 does what t_stencil predicted in the interior.  What is left is the 2-cell band at
  box faces (one-sided/CD2 differences on top of the interpolated outside potential): its
  error is the same with both stencils and of the opposite sign; with CD2 the interior error
  had partly cancelled it.  That band is now the main gravity energy error.
  Net force 2.7e-6 (unchanged).

B2 (new): shell-averaged inward force, mesh vs direct sum softened 0.1 leaf cell, by
distance from the core centre (finest cell 0.2255 AU):
    r [finest cells]   r [AU]       CD2       CD4
    0-2                0-0.45       -11.6%    -8.6%
    2-4                0.45-0.90    -8.0%     -5.7%
    4-8                0.90-1.80    -4.6%     -3.3%
    8-16               1.8-3.6      -1.1%     -0.7%
    16-64              3.6-14       +0.0-0.1% +0.0-0.1%
  The mesh gravity is too weak inside the first core (R90 ~1.7-3 AU), by ~12% within 2
  finest cells.  Gemini was right that nested is "soft at the peak" (my earlier rejection
  used section B, whose reference was softened by a whole cell and so looked weaker than
  the mesh).  CD4 removes about a quarter to a third of the deficit; the rest is the CIC
  deposit/read and the 0.5 dx self-cell Green function, i.e. resolution.

t_core, 10 big steps from ckpt 31371 (t_core_31371_cd4.txt), rho_c relative to nested:
    big step         0     1     2     3     4     5     6     7      8      9
    CD4             +0.5  +1.6  +2.8  +4.6  +5.3  +7.0  +8.8  +10.7  +11.7  (+22.7)
    sum-gradient    +0.5  +1.9  +2.8  +4.7  +6.1  +7.4  +8.2  +10.5  +11.2  +12.3
  T_c: CD4 898 -> 950 K, sum-gradient 899 -> 953 K, nested 896 -> 909 K.  CD4 follows
  sum-gradient step by step.  (Big step 9: rho_c 2.382e-9 with T_c 950 K, a jump T_c does
  not follow; probably the peak estimate, not checked.)  By Gemini's decisive test: the
  nested CD2 core was held up by a too-weak central gravity, and both stronger forces let it
  contract toward a tighter equilibrium.  The compression is still going at the end of the
  test (~1-2% per big step); whether it settles is not known.
  Energy: gravity error +7.5e36 erg/yr (nested -6.3e37), per step -2e37..+4e37 (the face
  band); rest -5.3e37 erg/yr (nested -4.9e37); dEtot -4.5e37 erg/yr (nested -1.12e38).
  Momentum ratio 1.25-1.27e-3, core centre-of-mass drift as nested.

Conclusions
* --grav-stencil 4: interior energy error 28x smaller, total drift 2.5x smaller, force closer
  to the direct sum everywhere in the core, same cost.  It changes the core evolution, and
  the change goes toward the more accurate force.  Proposed for the continued run (still
  opt-in until the owner agrees).
* Bigger issue: the first core's centre is under-resolved in gravity (4-12% too weak inside
  ~2 AU even with CD4), and its density responds strongly (~10% in 5 yr to a ~3% change in
  the central force).  Results for rho_c, T_c of the first core are not converged in the
  gravity resolution.  Test proposed: refine the centre further (one or two extra levels
  around the core, e.g. a criterion on core radius in cells, or a lower refine-jeans
  threshold) and repeat B2 / t_core to see whether the core converges.
* Remaining energy error: the 2-cell face band (+1.35 of its own dEgrav) and level
  crossings.

## Refinement convergence of the first core (3-4 Dec, GPU, ckpt 33146 / 31371, CD4)

Test tools (not in starsim/): t_gravb env NADD (extra levels added on the core before the
tests), t_core env REFINE_JEANS (cfg refine_jeans, default 8; there is no CLI flag yet) and
a `levels=` field on each big-step line.  All with --grav-stencil 4, nested.

B2, inward force mesh vs direct sum (0.1-cell softening), ckpt 33146
(t_gravb_33146_cd4{,_add1,_add2}.txt), at the same physical radii:
    r [AU]        12 levels (0.226 AU)   13 levels (0.113)   14 levels (0.056)
    0-0.11        (-8.6% over 0-0.45)    (-2.7% over 0-0.23)  -1.0%
    0.23-0.45     -8.6%                   -2.1%                -0.5%
    0.45-0.9      -5.7%                   -1.4%                -0.3%
    0.9-1.8       -3.3%                   -0.75%               -0.1%
    1.8-3.6       -0.7%                   -0.09%               +0.1%
  ~4x smaller per halving of the cell: a resolution error that converges as expected.  At
  14 levels the core gravity is right to ~1%.

t_core, 10 big steps from ckpt 31371 (t_core_31371_{nested10,cd4,cd4_rj12,cd4_rj16,
cd4_rj32,cd4_rj48}.txt), values ~4.0 yr after the start:
    run                     levels  rho_c start -> at 4 yr   T_c at 4 yr   wall per sim. yr
    CD2, refine 8           12      1.899 -> 1.921e-9 (+1%)    906 K          5.6 min
    CD4, refine 8           12      1.908 -> 2.127e-9 (+11%)   943 K          5.5 min
    CD4, refine 12          13      2.085 -> 2.80e-9  (+34%)   1027 K         5.6 min
    CD4, refine 16/32/48    14      2.085 -> 2.89e-9  (+39%)   1047 K         7.4 min
  (The rho_c estimate itself depends on the finest cells: 2.085 vs 1.908 at the same instant.)
  * The contraction converges: the step 12 -> 13 levels changes the 4-yr compression by
    ~23 points, 13 -> 14 by ~5 (again ~4x).  T_c follows the adiabat of the compression
    (gamma 7/5: 1008 K for 13 levels, 1025 K for 14; observed 2% above).
  * Refine 16, 32 and 48 all end at 14 levels and are the same run (rho_c identical to 4
    digits for 16 and 32).  Refinement stops at 14 because of particle number, not the
    threshold: maybe_refine reads the peak from 2x2x2-cell blocks with >= 64 particles
    (smooth_peak), falling back to cells with >= n_min = 8.  At ckpt 31371 there are 79
    particles within 0.113 AU of the peak (core particles 2.5e-7 M_sun), i.e. ~20 per
    block and ~2-3 per cell at 0.056 AU, so neither test finds a peak and no level is
    added.  The SPH kernel (64 neighbours) reaches ~0.1 AU there, ~2 cells of level 13: the
    gravity grid is already finer than the gas.  A 15-level test is not meaningful with
    this particle number.
  * The contraction is not a settling: dEkin grows every step (+2.6e40 erg in step 9 at 14
    levels vs +2.3e39 for CD2), the gravity work per step rises 3e39 -> 4.3e40 erg.  The core
    is still adjusting at the end of the test (~3 t_ff); whether it finds a new equilibrium,
    and how much of this is the sudden change of gravity at the restart, is not known.
  * Energy: dEtot -3.5e37 (13 levels), -8.3e37 / -4.0e37 / -3.0e37 erg/yr (14 levels, refine
    16/32/48), vs -1.12e38 for CD2 at 12 levels, while the gravity work per step is ~5-7x
    larger.  The gravity error alternates in sign, ~0.2-0.4% of the gravity work per step.
    The rest is unchanged (~-2e37 per step).
  * Memory: 14 levels with SPH list and packed radiation ran in t_core without failures.
    Speed: ~8 sim. yr per wall hour at 14 levels in t_core (shorter time steps), ~11 at 12.

Conclusions
* The first-core evolution in be_500k_sph2 since rho_c ~1e-9 (12 levels, CD2) is not
  converged: the core was held up by central gravity 4-12% too weak, and contracts ~30x
  faster once gravity is resolved.  rho_c(t), T_c(t) of that stretch should not be quoted.
* CD4 + refinement to the particle limit (14 levels here) converges the force to ~1% and the
  contraction to ~5 points of 39% in 4 yr.  Proposed for the continued run: --grav-stencil 4
  plus a refinement threshold of 16 (needs a --refine-jeans flag; a threshold above ~16
  changes nothing at this particle number).
* Next limit is particle resolution in the centre (~80 particles within 0.11 AU); further
  convergence needs more particles there (splitting), not more levels.

## New-run defaults (4 Dec) and continue-vs-restart
* Defaults for new runs are now the recommended setup (CHANGELOG 4 Dec).  First test of a
  new run with them (9 min, scratch): at 0.6 t_ff 5 levels vs 2 in be_500k_sph2, ~3x slower
  per simulated year (be_500k_sph2 reached switch-on, step 3271, after 20 min of wall time;
  expect ~1 h now, not measured).  rho_c at the same time 9.5e-18 vs 3.6e-18 (finer peak
  estimate; GPU runs are not reproducible anyway).  Etot flat.
* Advice: start a new run (runs\be_500k_v2) instead of continuing be_500k_sph2.  The whole
  first-core phase of be_500k_sph2 ran at refine 8 with the CD2 stencil, i.e. the core always
  had its central gravity 4-12% too weak; its state at 2e-9 g/cm^3 is a too-loose core, and
  a resume would start with the transient seen in t_core.  The cost of redoing the collapse
  to switch-on is small; the core phase is the long part either way.
* Watch in the new run: Etot (should fall slowly, ~-4e35..-1e36 per substep as before),
  number of levels in the core (particle-limited; 15+ levels approach the ~2.7 GB limit on
  the GTX 1050, t_mem), T_c vs the code's adiabat.

## Second collapse in fhc_100k (4-5 Dec, GPU, all new-run defaults, 100k particles)
Log runs/fhc_100k/log.txt, snapshots 300-397, kept checkpoints runs/fhc_100k_keep
(28838: T_c 1579 K, before the second collapse; 40862: the last, second core formed).
* First core: rho > 1e-12 from t = 138,492 yr; T_c = 2000 K at t = 139,123.5 yr
  (rho_c 6.5e-8): lifetime ~630 yr.  Mass at the onset 0.0158 M_sun, R90 1.6 AU.
* T(rho) of the centre: exponent 0.40 up to ~1000 K, 0.30-0.35 at 1000-2000 K (H2
  vibration), 0.12 from 2000 K (6.5e-8) to 5200 K (1.7e-4): gamma_eff ~1.12 < 4/3 while H2
  dissociates (Echem 1.6e41 -> 1.5e43 erg) - the second collapse.  Fast phase 1.2e-7 ->
  1e-2 g/cm^3 in ~1.2 yr.
* Second core (snap 397, 0.02 yr after it formed): rho_c ~1e-2 g/cm^3, T_c 2.3e4 K, H2
  fraction 0.04, ionisation ~5% at the centre; M(<0.003 AU = 0.65 R_sun) 1.0e-3 M_sun,
  M(<0.01 AU) 3.4e-3 M_sun; infall onto it 4-6 km/s at 0.01-0.1 AU (~0.35 v_ff).  These
  are in line with published non-rotating models (second core ~1e-3 M_sun, ~1 R_sun,
  rho ~1e-2, T ~2e4 K) - not compared in detail.
* Resolution: refinement reached the cap of 20 levels at step 38328 (rho_c 9e-4, finest
  cell 8.8e-4 AU = 0.19 R_sun); the second core spans ~5-10 finest cells, ~1600 particles
  within 0.003 AU.  t_gravb on ckpt 40862 (runs/fhc_100k_keep/t_gravb_40862*.txt): B2 mesh
  force too weak by 11% / 8% / 3% at 0-2 / 2-4 / 4-8 cells from the centre (the first core at
  12 levels looked the same).  Section C with 0.4 yr paths is meaningless here (core
  dynamical time ~6 h); with T=5e-4 yr: particles staying on one level +4.9% of their
  dEgrav (energy created), level crossers -85% of theirs, all -1.5%.
* Energy: Etot flat through the collapse (-3.57e41 .. -3.64e41) until the level cap, then
  rises +3.7e41 erg (to +4e39) while Egrav falls by 1.8e43: +2% of the gravitational energy
  released.  The size matches the gravity mismatch of the under-resolved second core (C:
  a few %), but the sign and split are not proven (no ledger run at this stage).
  The kinetic-pressure correction stays ~1e-10; the clamp term is negligible.
* Speed: 31-35 substeps per wall minute at 14 levels both before and after the resume
  (so no sign that a background Roblox client slowed the GPU); 19/min at 20 levels.  The
  simulated speed fell from 13 yr/h to 4 yr/h (15 levels) to ~0.01 yr/h in the second core
  (substeps ~100 s, core dynamical time ~6 h): following the second core's accretion for
  even a year would take ~100 h.
* Next, if the second core is to be followed: more levels (--max-levels 24, memory to be
  measured) only help together with more particles there (deeper --kp-split / --max-split),
  since ~1600 particles already put the SPH kernel at ~1 finest cell; and a faster time
  integration for the second core (the time step is the limit).  Copy checkpoints aside
  first: the run keeps only its newest three.

## PROPOSAL (5 Dec, not implemented): sink particle and protostar model
Why: after the second core forms, the time step (~100 s) is set by the second core
(dynamical time ~6 h): fhc_100k ran at ~0.01 simulated yr per wall hour, so the swallowing
of the first core (years) and the main accretion phase (~1e5 yr) are out of reach.  A sink
replaces the second core by one point mass; the time step is then set by the gas around
it.  Everything below is opt-in (--sink), off by default, nothing changes for runs without it.

### Departure from the owner's rules (to be stated in README/CHANGELOG when built)
Gas inside the sink radius stops being particles: its mass, momentum and energy go into
one object (the star) whose interior is not simulated.  Pressure stays emergent everywhere
outside the sink.  The star's internal state (D7) is a model, not emergent.

### Decisions for the owner
D1  Creation: one sink, made when the finest-level peak has rho > 1e-3 g/cm^3 and T > 1e4 K
    (second core formed; fhc_100k crossed both at step ~38330), at the centre of mass of
    the particles inside r_acc, with their mass and momentum.  (Alternative: create at
    rho > 1e-5, before the core is fully formed - earlier speed-up, but it cuts the second
    collapse short.)
D2  Accretion radius r_acc: 4 finest cells at creation, ~3.5e-3 AU (0.75 R_sun) at level
    20 - about the second core's size.  Refinement stops at the level where r_acc spans
    4 cells (no finer levels inside a sink).  r_acc can be enlarged on resume (e.g. to
    0.1-1 AU once the first core is gone) to follow the accretion phase further; each
    enlargement is a documented step, not automatic.
D3  Accretion rule: a particle inside r_acc is accreted if it is bound to the sink
    (0.5 |v - V|^2 + e_th < G M / r, with e_th its random/thermal energy) and moving inward;
    unbound particles inside r_acc stay gas (they can still be accreted later).
D4  Accretion luminosity L_acc = G M Mdot / R_* goes into the radiation field in the cells
    around the sink (FLD source term).  Without it the gas near the star is far too cold
    (known error of sink simulations).  R_* from D7.
D5  Gravity of the sink: not deposited on the mesh (a point mass in one cell is badly
    resolved); instead a direct softened term -G M m / sqrt(r^2 + eps^2), eps = r_acc / 2,
    added to every particle's force and potential (N x 1, cheap), and the sink feels the
    mesh force of the gas (CIC read like a particle) plus the exact reaction of the direct
    term (momentum conserved to round-off for the direct part).
D6  Position precision: the sink and all particles are f32 positions in AU; at ~18 AU from
    the origin one step is 2e-6 AU = 0.2% of a level-20 cell.  Fine for D2 as proposed;
    any later deepening needs positions relative to the sink (or f64).
D7  Star model: a one-zone protostar (as Offner et al. 2009 / Nakano 1995 type models):
    ODEs for R_*, deuterium content and luminosity given M(t) and Mdot(t) from the sink;
    after accretion ends it gives the Kelvin-Helmholtz contraction to the onset of
    hydrogen fusion (~3e7 yr for 1 M_sun, run as a separate 1-D/one-zone calculation, not
    in the 3-D code).  A full stellar-evolution code (e.g. MESA, driven by the sink's
    accretion history) is the more faithful alternative for the final stage.

### Energy and conservation (must hold to round-off in tests)
* Mass: M + sum m_i constant (mass leaving the box booked as now).
* Momentum: on accretion V' = (M V + m v)/(M + m); total momentum conserved.
* Energy: the star carries E_star.  On accretion E_star gains the particle's internal,
  chemical and random-motion energy, the kinetic energy lost in the merger
  0.5 m M/(M + m) |v - V|^2, and the sink-particle pair energy -G M m / r_soft.  The change
  of the measured mesh Egrav when the particle's mass moves from x to the sink is booked
  like a re-mesh (eg_remesh).  Etot = gas terms + 0.5 M V^2 + E_star + booked losses;
  L_acc is taken out of E_star and appears in Erad/rad_out, so Etot stays continuous.
* Time step: the sink adds a limit dt < 0.1 sqrt(r_acc^3 / (G M)) for particles near it,
  and the sink is kicked/drifted with the finest rung.

### Code map (estimate)
New starsim/sink.py (state, creation, accretion marking/merging, direct force/potential
kernels, L_acc deposit); hooks in hierarchy.gravity / grid.kick_rung (add the direct sink
acceleration), Hierarchy.maybe_refine (no levels inside the sink), run.py (flags --sink,
--sink-rho, --sink-T, --sink-radius; sink state in checkpoints and snapshots; log line
"sink: M, Mdot, R_*, L_acc, E_star"), radpack/mg (point source term), plot_run.

### Tests (each must be able to fail)
S1 Kepler: sink + one test particle, no gas forces: orbit closes, energy and angular
   momentum to <1e-5 over 100 orbits (CPU).
S2 Bondi: fixed sink in uniform isothermal gas (DSMC, then kinetic pressure): steady Mdot
   within ~20% of the Bondi rate lambda 4 pi G^2 M^2 rho / c_s^3 (pressure is emergent here,
   so this also checks that the gas responds correctly).
S3 Conservation through accretion events (t_eq-like ball collapsing onto a sink): mass and
   momentum to round-off, Etot flat including E_star.
S4 From ckpt 40862 (fhc_100k_keep): create the sink, run 0.05 yr; compare the inflow at
   0.02-0.1 AU and Etot with the no-sink run (which has the 0.01 yr/h data to 0.02 yr);
   measure the speed-up.  From ckpt 28838: no sink may form before the second core.
S5 L_acc: luminosity in the radiation field equals G M Mdot / R_* to the solver tolerance.
S6 GPU memory and time per substep on the 1050.
Order: S1-S3 on CPU/1050 without radiation coupling, then D4 + S5, then S4 on the GPU,
then a rented-GPU run.  Estimated: sink + S1-S4 ~1-2 sessions; L_acc and the one-zone star
~1 more.

### What it would buy (estimate, to be measured in S4)
With r_acc ~ 4 level-18 cells the time step near the sink becomes ~hours instead of
~100 s (~100x).  On the 1050 ~0.5 yr/h, on a 5090 perhaps 3-6 yr/h: the swallowing of the
first core (0.3-3 yr) in a few hours.  The main accretion phase (1e5 yr) needs r_acc enlarged
to ~1 AU later (D2) and even then ~1e6 substeps: weeks on one GPU.  Rotation (first-core
disk) would lengthen everything and is still parked.

## Where a substep's time goes: GPU vs CPU overhead (5 Dec, GTX 1050, tools/bench_gpu.py)
From fhc_100k_keep ckpt 28838 (first core, rho_c 2e-8, 14 levels, 112k particles), all run
defaults (packed radiation 1e-4, SPH list, CD4).  Files runs/fhc_100k_keep/bench_1050_*.txt.
* Without the profiler: 1152 ms per substep, 12.4 yr/h (the run's log: 10-13 yr/h).
  Radiation 835 ms (72%), kinetic pressure (SPH) 129, collisions 98, gravity 38, rest ~50.
* With the kernel profiler: GPU busy 141 s of kernels in a big step that takes 138 s
  without the profiler, i.e. the 1050 is GPU-bound (~90-100% busy); the profiler itself
  adds ~0.7 s per substep of overhead (1880 vs 1152 ms), so its 63% "busy" is a floor.
* 5148 GPU task launches per substep; 3660 (71%) are the packed radiation CG: ~305
  iterations per substep x 12 tasks (matvec, dot_pAp, update, newdir: each Taichi kernel
  is split into 3-4 tasks, half of them single-thread "serial" scalar tasks).
* Fixed costs on this Windows laptop CPU: a Python call of an empty kernel 110 us, a
  kernel returning a number (launch + wait) 370-420 us.  (Windows' WDDM driver model makes
  launches slow; Linux is typically several times faster - to be measured on the rental.)
* Consequence for a much faster GPU (5090): kernel time may drop ~10-15x (radiation is
  memory-bandwidth bound: 1.8 TB/s vs 112 GB/s), to ~80-120 ms per substep, while ~1700
  Python kernel calls and ~5000 task launches per substep stay - CPU overhead would then
  be a large share.  Options, best first (none implemented):
  (1 and 2 implemented 5 Dec as opt-in flags, see "Packed radiation: fused CG and multigrid
  tested" below.)
  1. Packed radiation CG: fuse the four kernels and fold the scalar "serial" tasks into
     the parallel loops (12 -> ~4 tasks per iteration); same arithmetic, testable to
     round-off against the current solver (t_radcmp.py).  Helps the 5090 most.
  2. Fewer CG iterations (~300 per substep now): a multigrid preconditioner for the packed
     solver.  Helps every GPU (radiation is 72% of the 1050's time); larger work; results
     must agree with the current solver to the tolerance.
  3. Per-level loops in deposit / kicks / statistics into one kernel over all levels.
  4. Gravity FFTs: hand the density to CuPy in GPU memory instead of via host numpy.
  5. Host reads (`to_numpy`, field[None]) inside the substep: keep on the GPU.

## Packed radiation: fused CG and multigrid tested (5 Dec, GTX 1050, fhc_100k ckpt 28838)
Flags --rad-fused on, --rad-precond mg (opt-in; starsim/radpack.py).  Files
runs/fhc_100k_keep/t_radfuse_28838_v3.txt, bench_1050_28838_{J,F,M,FM}_kprof*.txt,
bench_1050_40862_*.txt.
* One radiation step from one state (tools/t_radfuse.py, 6 thick levels):
  | tol  | variant      | iterations | ms    | ms/it | E error vs ref | q error  |
  |------|--------------|-----------:|------:|------:|---------------:|---------:|
  | 1e-4 | original (2x)| 2080, 2488 | 6018, 6046 | 2.4-2.9 | 1.4e-6, 1.1e-6 | 1.1e-3, 3.2e-4 |
  | 1e-4 | fused        | 2200       | 7268  | 3.3   | 1.6e-6         | 6.3e-4   |
  | 1e-4 | mg           | 464        | 4833  | 10.4  | 1.9e-7         | 4.3e-4   |
  | 1e-3 | original (2x)| 1720, 1816 | 4916, 4571 | 2.5-2.9 | 4.3e-6, 4.5e-6 | 3.0e-3 |
  | 1e-3 | mg           | 144        | 1517  | 10.5  | 1.3e-6         | 1.1e-3   |
  Reference: mg at 1e-6 (3176 iterations).  The original solver does not reach 1e-6 in
  2000 iterations per Newton pass.  Its iteration count from the same state scatters a lot
  (1152-2488 at 1e-4 in three tests: f32 round-off changes the residual-replacement
  restarts), so "same to round-off" was tested at 1e-6, where every variant runs the same
  path: fused vs original E 7.8e-9, q 4.1e-7, within the original's own scatter (6.1e-9,
  2.8e-6).  (The fused run's stage-2 time above is from before alpha was moved out of the
  per-cell loop; whole-run numbers below are after.)
* Whole run, one big step of 120 substeps (tools/bench_gpu.py, profiler off):
  original 1180 ms per substep, fused 1167, mg 2003, fused+mg 1905.  Second-core ckpt 40862:
  original 2983, fused 2895.
  Profiler on: GPU task launches per substep 5148 (original) -> 2974 (fused; 6 tasks per
  iteration: each loop over a runtime range gets a one-thread task for its bounds) ->
  14149 (mg: ~75 tasks per V-cycle, of them 8 coarse sweeps).
* Why mg loses in the run: the run's solves start from the previous field (warm), and there
  it saves only ~1.7x iterations (172 vs ~300 per substep), while an iteration costs ~4x
  (fine-grid sweep 2x, restriction with residual, prolongation, finish ~ 6 fine passes).
  It would pay where iterations are many (cold starts, larger time steps, tighter
  tolerance) or with a cheaper cycle (no fine-grid smoothing, fewer coarse sweeps, the
  prolongation folded into the sweep).  At the same tolerance mg is ~3-7x more accurate,
  so mg at 1e-3 is about as accurate as the original at 1e-4 (and 4x faster in the
  one-step test) - a tolerance change would be the owner's decision and needs a run test.
* Taichi lessons (measured, 2M-cell f64 sum): `S[i] += v` into an array element 4.1 ms
  (no per-block reduction), into a 0-D field 0.2-0.5 ms; a plain store to any scalar in the
  same loop switches the reduction off again (4.5 ms); f64 arithmetic per cell is costly on
  GeForce (1/32 rate) - the fused kernel's direction formula runs in f32 (round-off).
* For the rental: bench_vast.sh now also runs the first-core case with RADFUSED=1.  If
  launches dominate there (GPU busy well below 100%), --rad-fused on is the candidate.

## Launch/wait options tested (5 Dec, GTX 1050, fhc_100k ckpt 28838, tools/t_gpumode.py)

--lev-loops, --gpu-gravity, --few-reads (and --rad-fused; all four = --fast-gpu).

| test | result |
|---|---|
| A deposit, all statistics levels | PASS; float64 error m 9.4e-5 (orig 9.4e-5), mv 2.2e-6 (1.9e-6); 18.0 -> 17.2 ms |
| A deposit, finest 3 statistics levels | PASS; 15.0 -> 15.2 ms |
| B gravity, all levels recomputed | PASS; phi 8.5e-8, field 1.7e-6; host 393 ms -> GPU 90 ms |

Part C, big steps from the checkpoint (2 big steps = 184 substeps; dEtot from the end of the
warm-up step; Egrav -5.18e42):

| options | wall (2 big steps) | dEtot (erg) | rho_c | T_c |
|---|---|---|---|---|
| none (run 1, A/B process alongside) | 300 s | -1.70e38 | 2.1138e-8 | 1578.8 |
| none (run 2) | 276 s | -8.46e37 | 2.1138e-8 | 1578.8 |
| fused + few-reads | 303 s | -9.47e37 | 2.1138e-8 | 1578.8 |
| all four | 303 s | -9.92e37 | 2.1138e-8 | 1578.8 |

One big step, each option alone: few-reads 153 s, fused 150 s, lev-loops 134 s, gpu-gravity
130 s; original 141 s (step 1 of run 2).  dEtot after one step -5.8e37 .. -1.04e38 (the
original's two runs differ by 8.5e37 after two steps, so the energy scatter between
identical runs is that large; the options lie inside it).  Verdict: correct; no speed gain
on the 1050 (the options cut launches and host waits, which are a small part here; the
radiation iteration count scatters 312..2792 between runs from the same state and sets
the timing).  To be measured on the rented GPU (bench_vast.sh ALLFAST).

The hang: the first all-options child (started 15:40) ran 2 h 40 min instead of ~8 min,
GPU at 100%, and was stopped.  Windows log: session locked / screen off 15:49:08,
power source change 15:49:10 and 16:05:00, unlocked 16:06:42; no display-driver reset
logged.  Not reproduced in five runs since (two with all four options).  Cause not
established; the power/standby transition is the only difference found.  If it happens on
the rented GPU, the TIMEOUT in t_gpumode will report it.

CLI check: `python -m starsim.run --resume runs/_cli_check --fast-gpu --max-steps 29000`
(copy of ckpt 28838): flags stored in config.json; step 29024 identical to the original
log in rho_c, T_c, n; Etot -3.5408e41 vs -3.5406e41; 12.1 vs 12.2 yr/h.

## fhc_100k against theory (5 Dec, tools/plot_theory.py -> runs/fhc_100k/theory.png)

Centre (64 densest particles) from the snapshots against the reference equilibrium EOS of
microphysics.py (used only for the comparison, not by the particles):
* H2 dissociation and ionisation follow equilibrium: second core f2 0.039 (eq. 0.044),
  ionised fraction 4.5% (eq. 4.2%).
* The second collapse follows the equilibrium adiabat from 2000 K; Gamma1 < 4/3 near
  rho 3e-8, where the fast collapse starts.
* The first core lies below the adiabat started at 1e-13 (237 vs 631 K at 1e-10): energy
  radiated near 1e-13.
* The barotropic fit (T_ref in the log) is 1.5-1.8x too cold in the first core (gamma 5/3
  below ~150 K vs its 7/5) and far off at the second core (76,000 vs 7,700 K).
* Open: isothermal-phase T_c 4-6 K (below the 10 K expected; not explained).  The
  emergent-slope panel has a gap at 1e-7..1e-2 (snapshot spacing).

## Rented GPUs: why the RTX 5090 was no faster, and the RTX 3090 (5-6 Dec)

Details: GPU_5090_SUMMARY.md.  Same checkpoint (fhc_100k ckpt 28838, first core, 100k),
ms per substep (bench_vast.sh, one timed big step):

| card | original | fused | --fast-gpu | note |
|---|---|---|---|---|
| GTX 1050 (sm_61) | 1152 | 1167 | - | laptop |
| RTX 5090 (sm_120) | 1119 | 1408 | - | f64 sums emulated (unknown target) |
| RTX 3090 (sm_86) | 606 (23.6 yr/h) | 887 | 739 | f64 atomics native but slow |

3090: second core (ckpt 40862) 1008 ms per substep, 0.023 yr/h.  Empty kernel launch
28 us (5090 host 12 us, 1050 under Windows ~105 us).  --fast-gpu and --rad-fused are
slower on the 3090: not to be used there.

tools/t_reduce.py, 2M-cell sum, ms per call:

| pattern | 1050 | 3090 | 5090 |
|---|---|---|---|
| copy (no sum) | 0.26-0.52 | 0.069 | 0.021 |
| f64 local accumulator (solver) | 0.25-0.47 | 0.64 | 1.27 |
| f64 0-D atomic (fused) | 0.25-0.45 | 0.64 | 1.27 |
| f32 sums | 0.24-0.35 | 0.06 | 0.045 |
| tree f64, no atomics (new) | 0.25-0.39 | - | - |

3090 profile (first core, profiler on): update 0.66, dot_pAp 0.56, resid_precond 0.57, rel
0.48 ms per call vs matvec 0.07: the four f64-sum kernels ~370 ms of 606 per substep.
t_ptx: 1050 .target sm_61 + atom.add.f64; 3090 .target sm_86 + atom.add.f64 (native).
Taichi 1.7.4's LLVM 15 lists targets only to sm_86.

## --rad-sums tree (6 Dec, GTX 1050, fhc_100k ckpt 28838)

The packed CG's four sum kernels (resid_precond, dot_pAp, update, rel) with their float64
sum/max done without atomics (radpack.py, "tree sums").  Pass 1: 65536 threads, each a
private f64 total over cells t, t+65536, ...; passes 2+3 in one thread block: 256 threads,
then a shared-memory halving tree.  One pitfall found by the PTX scan: `sh[u] += ...` on a
shared array compiles to atom.shared.add.f64 (Taichi makes += on non-local memory atomic);
written as `sh[u] = sh[u] + ...` it is a plain add.

* t_reduce (1050): tree sum as fast as a copy (0.25-0.39 vs 0.26-0.38 ms), error 1.7e-16
  (atomic sum 2.8e-15); tree max exact.
* t_radsums (final kernels): stage 1 (tol 1e-6) T vs A E mean 1.0e-8, q 2.0e-7 (A vs A2:
  7.1e-9, 1.3e-6) PASS; stage 2 (tol 1e-4) vs a converged multigrid reference: T worst E
  1.4e-6, q 1.1e-3 (A worst 1.7e-6, 1.0e-3) PASS; 2.90 vs 2.91 ms per iteration.
  Not bit-reproducible (T vs T2 q 1.4e-6, like A vs A2): the sums add in a fixed order now,
  but matvec and make_diag still use float32 atomic adds at the level interfaces.  (An
  earlier expectation of identical runs was wrong.)
* First version (separate one-thread pass 3): same GPU time per sum, but 21% more GPU tasks
  (5666 vs 4674 per substep) and, at ~0.1 ms per launch under Windows, 1850 vs 1712 ms per
  substep on the 1050.  Folding passes 2+3 into one block removed the difference.
* t_ptxscan (one big step, all 659 kernels compiled): the CG kernels (resid_precond_t,
  dot_pAp_t, update_t, rel_t, matvec, newdir) contain no float64 atomics: PASS.
  Still with atom.add.f64 elsewhere (13 kernels, inventory for PRINCIPLES rule 8):
  _rad_energy, add_spread, apply_dEq, drift, fld_exchange, kick_rung, kp_collide,
  kp_energy, kp_switch, potential_energy, shell_stats, sum_E_unc, thermal.
* t_gpumode part C (OPTS=rad_sums=tree, 2 big steps, separate processes): PASS, dEtot
  -1.26e38 vs -1.43e38 (difference 3.4e-6 |Egrav|; the original alone ranged -8.5e37 to
  -1.70e38 in earlier runs), rho_c 2.1138e-8 both, T_c 1578.83 vs 1578.75; 1.58 s per
  substep both (1050).
* Expected on the RTX 3090 (not measured): the four sum kernels from ~370 ms to ~50 ms per
  substep, i.e. ~606 -> ~270-300 ms (~2x); on RTX 40xx/50xx the main slowdown removed.
  To measure: bench_vast.sh (first_core_100k_tree, second_core_100k_tree, first_core_500k_tree).

## Quadrants: a Taichi fork with LLVM 22 (6 Dec, GTX 1050; QUADRANTS_SUMMARY.md)

Research: upstream Taichi's latest release is still 1.7.4 (LLVM 15); the LLVM 20 / Blackwell
PR taichi-dev/taichi#8735 (June 2025) is unmerged.  Quadrants (Genesis-Embodied-AI/quadrants,
forked June 2025, v1.5.0 2 Dec 2026, `pip install quadrants`, Windows wheels, Python
3.12-3.14) moved to LLVM 18 (Nov 2025) and LLVM 22.1.0 (v1.4.0).  No backward-compatibility
promise; removed GUI/AOT/C-API/OpenGL/DX (starsim uses none).

Tests (.venv-qd, Quadrants 1.5.0, driver 581.83):
* All 50 `ti.*` names starsim uses exist (incl. simt.block.SharedArray/sync, loop_config,
  FieldsBuilder, ndarray, profiler).  The binary's NVPTX targets include sm_89, sm_90, sm_100,
  sm_120, PTX ISA up to 9.0.
* 1050 GPU, problem (a): qd.init fails, CUDA_ERROR_NOT_SUPPORTED in cuModuleLoadDataEx.  The
  runtime PTX (.version 5.0, .target sm_61) has one atom.sys.cas.b64 in
  runtime_eval_adstack_max_reduce; loaded directly through the driver it fails, with
  atom.sys -> atom it loads (ctypes test).  Same in 1.3.3 and 1.4.0.  Work-around: env
  QUADRANTS_LOAD_PTX=1 loads `runtime_bitcode.ptx` from debug_dump_path (needs offline_cache
  and src_ll_cache off) - tools/qd_shim.py dumps, patches and points at it.  Whether this is
  Pascal-only or WDDM-wide is not established.
* 1050 GPU, problem (b): every kernel with an atomic add fails: "LLVM Fatal Error: Cannot
  select: intrinsic %llvm.nvvm.activemask" (warp-aggregated atomics; activemask needs PTX
  >= 6.2, Quadrants emits 5.0 for sm_61).  No option changes the PTX version.  Not a problem
  from sm_70.  So Quadrants cannot run starsim on the 1050's GPU.
* t_quadrants.py, GPU with the work-around: same results as Taichi for tree sum/max (shared
  memory, bit-reproducible), FieldsBuilder build/destroy x2, vector/matrix fields, ndarray
  arguments, cupy hand-over, random statistics, f32/f64 maths, profiler; atomics FAIL (b).
  CPU: identical under both, 12 PASS (tree sum fails in both: shared memory is GPU-only).
  Side finding: Taichi's CUDA ti.pow in f64 has relative error ~5e-8 (others ~1e-16); same in
  Quadrants and on the CPU.
* t_qdstep.py, CPU, 1 big step from fhc_100k ckpt 28838 (66 substeps):
  | | Taichi 1.7.4 | Quadrants 1.5.0 |
  |---|---|---|
  | wall (incl. compiling) | 701 s | 501 s |
  | rho_c | 2.045788e-08 | 2.045788e-08 |
  | T_c | 1569.5646 K | 1569.5608 K |
  | Etot | -3.53968151e41 | -3.53967865e41 (diff 5.5e-8 of abs. Egrav) |
  | particles | 112056 | 112056 |
  So starsim compiles and runs under Quadrants unchanged, with the same physics to round-off.

Conclusions: Quadrants is the only maintained Taichi with new-chip support found.  One
codebase can serve both (Taichi locally, Quadrants on rentals via qd_shim.py), using only the
common feature subset.  Removing f64 atomics (rule 8) still matters there.  Next, on a
rental: t_quadrants.py with and without PTX=1 and QD_NOPATCH=1 (target, native atomics,
does the original runtime load), then t_qdstep.py with STARSIM_ARCH=cuda under both
libraries (energy, rho_c, T_c, ms per substep), with and without OPTS=rad_sums=tree.
Warp port discussed with the owner (not started): weeks of porting plus re-validation;
decide before the magnetic-field work (NEXT_STEPS plan), port then only if Quadrants fails
on the rental, stalls, or the 1050 is replaced.

## Vulkan: could starsim run on AMD and NVIDIA GPUs? (6 Dec, Taichi 1.7.4 arch=vulkan)

Hardware: GTX 1050 (Vulkan 1.4.312; shaderFloat64, float32/64 atomic add in buffers and
shared memory) and the laptop's AMD Radeon integrated GPU (driver Vulkan 1.2.164; float64
and int64 atomics, no float atomics at all; 256 MB device-local heap, 2 GB maximum single
allocation).
* AMD's switchable-graphics Vulkan layer (VK_LAYER_AMD_switchable_graphics, API 1.2) makes
  vkEnumeratePhysicalDevices return no devices, and Taichi then silently runs on the CPU
  ("Arch=vulkan is not supported, falling back to CPU").  Fix: env
  DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1=1.  Device choice: TI_VISIBLE_DEVICE (0 = 1050,
  1 = AMD here).
* tools/t_vkops.py, one kernel type per process:
  | case | GTX 1050 | AMD Radeon iGPU |
  |---|---|---|
  | f32 copy, f64 arithmetic | OK | OK |
  | f64 / f32 / i32 atomic add | OK | OK (float atomics emulated) |
  | f64 atomic max | vkCreateComputePipelines failed | **wrong result** (0 instead of 1.5) |
  | f64 log (also exp, pow) | does not compile: "Instruction Log(28) does not 64bits operation" | same |
* t_quadrants.py on the AMD GPU: 13 PASS, 2 FAIL (atomic max/min, f64 maths); tree sum
  (shared memory, bit-reproducible), FieldsBuilder, ndarray, random statistics, profiler work.
  Speed: copy 0.58 ms per 2M cells, f64 atomic sum 169 ms, f32 atomic sum 194 ms (emulated
  with compare-and-swap loops on this old driver).
* t_qdstep.py (starsim, one big step): GTX 1050 stops at the first kernel with an f64 atomic
  max; AMD GPU: "Failed to allocate root buffer" (Taichi's Vulkan backend puts all fields in
  one buffer; ~2 GB needed, 256 MB device memory).  Further blockers are hidden behind these.

Blockers for a Vulkan (AMD) path, in order of the work they need:
1. f64 atomic max/min (16 places, grid.py, sph.py, dsmc.py, radpack.py): replace by tree
   maxima (as --rad-sums tree) or integer atomic max on the bit pattern (valid for
   non-negative floats).  Both also fit rule 8.
2. f64 log/exp/pow (~33 calls in dsmc.py, grid.py, sph.py; not yet sorted into f32 and f64):
   compute in f32 where accuracy allows, else own f64 functions.
3. Gravity FFTs use CuPy/cuFFT (NVIDIA only): CuPy's ROCm build (Linux) or VkFFT, else the
   slow CPU path.
4. Unknown further problems behind 1-3; float atomics are slow on drivers without the
   atomic-float extension.
5. Testing: the AMD GPU gave a silently wrong atomic max, so a Vulkan path needs result
   checks, not just "it compiles".
Recommendation: not now.  Items 1 (and rule 8 generally) are worth doing anyway; a Vulkan
smoke test (t_vkops.py, t_quadrants.py) can be rerun after them.  A real AMD test needs a
discrete AMD card (the integrated GPU has too little memory).

## RTX 5090: --rad-sums tree measured, Quadrants on the GPU (6 Dec, vast.ai, Linux, fhc_100k ckpt 28838)

Feature probe (t_quadrants.py, Quadrants 1.5.0, PTX=1 QD_NOPATCH=1): 16 PASS, 0 FAIL - the
GTX 1050 work-around is not needed on Linux/sm_120.  PTX target sm_120; native atom.add.f64
(6 files), no compare-and-swap loops.  Sums over 2M cells, ms per call:
| | Taichi 1.7.4 (5 Dec) | Quadrants 1.5.0 |
|---|---|---|
| copy | 0.021 | 0.018 |
| f64 atomic sum | 1.27 (emulated) | 1.31 (native) |
| f32 atomic sum | 0.045 | 0.054 |
| tree sum (no atomics) | - | 0.043 |
**Correction**: GPU_5090_SUMMARY.md and "Rented GPUs" put the slow f64 sums down to Taichi's
LLVM 15 emulating f64 atomics on an unknown chip.  With native atom.add.f64 the sum is just
as slow, so the cost is the hardware (same-address f64 atomic adds serialise on this card;
the 3090 shows it at ~0.6 ms).  A newer compiler does not fix it; avoiding the atomics does.

starsim, 2 big steps (t_qdstep.py, STARSIM_ARCH=cuda; step 2 = 120 substeps, no compiling):
| | step 1 (incl. compiling) | step 2 | ms per substep (step 2) | Etot after step 2 |
|---|---|---|---|---|
| Taichi, atomic sums | 214 s | 139 s | 1158 | -3.5409115e41 |
| Taichi, --rad-sums tree | 44 s | 27 s | 225 | -3.5407559e41 |
| Quadrants, --rad-sums tree | 66 s | 27 s | 225 | -3.5406629e41 |
All three: rho_c 2.094342e-08, T_c 1575.87-1575.89 K, 186 substeps.  Etot differences
3.0e-6 (Taichi tree) and 4.8e-6 (Quadrants tree) of |Egrav| against the atomic run, like the
1050 A/B (3.4e-6; PASS threshold 3e-4).
* --rad-sums tree: 5.1x faster on the 5090 (1158 -> 225 ms per substep).  For comparison at
  this checkpoint: GTX 1050 1152 ms, RTX 3090 606 ms (atomic).  Estimated ~60 simulated yr
  per wall hour at this phase (3090: 23.6 yr/h at 606 ms).
* Quadrants: same speed as Taichi once compiled, slower first compile, same physics.  No
  reason to use it on the 5090 now; it stays the fallback if a future card or Taichi problem
  needs a newer compiler.
* What limits the 225 ms is not yet profiled (bench_gpu.py KPROF=1 RADSUMS=tree on the next
  rental; the 13 kernels with f64 atomics are the first suspects).

### 5090 profile with --rad-sums tree (bench_gpu.py KPROF=1 RADSUMS=tree, ckpt 28838)
Timed big step: 120 substeps, 290 ms per substep with the profiler on (225 without), 49.3
yr/h, GPU busy 73% (212 ms per substep), 5021 GPU task launches per substep (11.5 us each,
~20% of the wall time).  Stage profile (ms per substep): radiation 107, timestep 56,
kick+drift 55, kinetic pressure 41, collisions 11.5, gravity 11.
GPU time by task (ms per substep):
* kick_rung kernel_1, every level: 7.8 ms each (2 launches of ~3.9 ms), ~100 ms in all -
  about half of the GPU time.  It loops over all ~112k particles once per level and adds the
  kinetic-pressure energy ledger (kp_R, kp_Rp[0..3]) with float64 atomic adds into a few
  global entries (grid.py _k_kick).  Same pattern as the radiation sums: next to convert
  (rule 8), expected to save most of that 100 ms.
* _nl_build kernel_3 (SPH neighbour list): 29.5 ms, one launch per substep - not yet looked at.
* radiation CG update_t 8.9 ms (297 launches) - already atomic-free.
Estimate if kick_rung's sums go: ~225 -> ~130-150 ms per substep (not measured).

## --kick-sums tree (6 Dec, GTX 1050, fhc_100k ckpt 28838)
Why: the 5090 profile above (kick_rung float64 ledger atomics ~100 ms of ~212 ms GPU time
per substep).  Design as --rad-sums tree: 65536 threads, private float64 totals of the five
ledger entries, one 256-thread shared-memory block, one plain write per entry.
* t_ptxscan.py KICKSUMS=tree: kick kernels have no float64 atomics.  Still with them (12):
  _rad_energy, add_spread, apply_dEq, drift, fld_exchange, kp_collide, kp_energy, kp_switch,
  potential_energy, shell_stats, sum_E_unc, thermal.
* Refactor check (the default path is the same physics): CPU, 1 big step (t_qdstep.py),
  before / after: rho_c 2.045788e-08 both, T_c 1569.5646 / 1569.5653 K, Etot -3.53968151e41 /
  -3.53968659e41 (9.8e-8 of |Egrav|; for scale, Taichi vs Quadrants on the CPU: 5.5e-8).
  Not bit-identical: multithreaded atomic sums on the CPU are not ordered either.
* GPU A/B (t_gpumode.py C, OPTS=kick_sums=tree, 2 big steps): atomic dEtot -1.408e38, tree
  -1.015e38; difference 7.6e-6 of |Egrav| (PASS < 3e-4; --rad-sums tree gave 3.4e-6); same
  rho_c 2.114e-08, T_c 1578.8 K, 184 substeps; wall 310 vs 307 s.  The two-step drift itself
  differs by ~28% (rad-sums A/B: ~12%; original run to run: -1.431e38 vs -1.408e38) - the
  trajectories separate after round-off, watch it in longer runs.
* CLI resume with --kick-sums tree: stored, step 28904 the same line as the original log.
* 5090 speed: to measure (bench_gpu.py KICKSUMS=tree RADSUMS=tree).  Expected from the
  profile ~225 -> ~130-150 ms per substep at 100k.

## A100 SXM4 40GB measured (6 Dec night, vast.ai, driver 570, sm_80 - a target Taichi 1.7.4 knows)
t_reduce.py, ms per sum over 2M cells (5090 / 3090 for comparison where measured):
| pattern | A100 | 5090 | 3090 |
|---|---|---|---|
| copy | 0.061 | 0.021 | - |
| local f64 + store | 2.57 | 1.27 | ~0.6 |
| f64 atomic 0-D | 1.98 | 1.27 | ~0.6 |
| f32 atomic 0-D | 0.072 | 0.045 | - |
| tree f64, no atomics | 0.041 | 0.043 | - |
| f64 atomic max | 2.15 | - | - |
Same-address float64 atomic sums are slower still on the data-centre A100 (native
atomics, fast f64 arithmetic) than on the 5090: the cost is the serialisation of one
address, not f64 arithmetic speed or the compiler.  Tree sums: 0.041 ms on every card.
Launch overhead 27 us (5090 rental: 11.5 us; depends on the host CPU).
bench_gpu.py, 100k, ckpt 28838, --rad-sums tree (kick sums atomic), profiler off: 389 ms per
substep, 36.7 yr/h (5090: 225 ms; GTX 1050: 1152; 3090 without tree: 606).  Stage profile
(ms): radiation 112, timestep 84, kick+drift 83, kinetic pressure 63, gravity 20.
Conclusion: as predicted, the A100 is slower than the 5090 for starsim (mostly f32 work and
memory traffic once the atomics are gone; 5x less f32 throughput); not worth renting for
speed.  With --kick-sums tree as well (same benchmark): 389 -> 211 ms per substep (1.84x),
67.7 yr/h; stage profile radiation 97, kinetic pressure 63, gravity 22, collisions 18 ms.  The
5090 with both flags: 119 ms - the A100 stays ~1.8x slower.

### --kick-sums tree measured on the RTX 5090 (6 Dec night)
bench_gpu.py, 100k, ckpt 28838, RADSUMS=tree KICKSUMS=tree, profiler off: timed big step 120
substeps, 14.2 s = **119 ms per substep, 121 simulated yr per hour** (rad tree only, same 120
substeps, t_qdstep.py step 2: 27 s = 225 ms).  1.9x from the kick sums, better than the
~130-150 ms estimated from the profile; with both flags 9.7x the original 5090 (1158 ms) and
9.7x the GTX 1050 (1152 ms).  Stage profile (ms): radiation 49, kinetic pressure 40, gravity
11, collisions 11, kick+drift 1.4, timestep 1.6.  The stage times are taken at host syncs, so
queued GPU work is booked to whichever stage waits first: the slow kicks had also inflated
"timestep" (56 ms) and "radiation" (107 ms) before; only the total is a fair comparison.
Next candidates (from the earlier profile): SPH neighbour-list build (_nl_build, ~30 ms per
substep), ~5000 launches per substep (~11 us each), the 12 remaining f64-atomic kernels.


## be_500k_5090: first core to second core at 500k (6-7 Dec, RTX 5090, owner's log)
Resumed from ckpt 19148 (rho_c 6.6e-9, 15 levels) with --kick-sums tree added (--rad-sums tree
already on, all 4 Dec defaults); ran 143 wall min to step 50419, where the 20-level guard stopped
it ("Jeans length 0.00345 AU < 4 cells ... raise --max-levels"; checkpoint written).
* Speed: ~250 substeps per wall minute at 15 levels (~240 ms per substep), ~180 per minute at 20
  levels (~330 ms).  (fhc_100k on the 1050: 31-35 per minute at 14 levels, 19 at 20.)  Simulated
  speed fell 70 -> 20 yr/h through the first core (time step shrinks with the core) and to
  ~0.06 yr/h in the second core.  No pre-resume number for this run is in this folder, so the
  --kick-sums tree gain at 500k is not separately measured here.
* First core: 1.14e-2 -> 1.246e-2 M_sun, R90 1.4 -> 0.55 AU; T_c 1024 K at 6.6e-9 -> ~2000 K at
  6e-8 g/cm^3; gas and dust temperatures equal to <1 K.
* Second collapse: from T_c ~2100-2300 K, rho_c ~1e-7 (H2 dissociation); 1e-7 -> 1e-2 g/cm^3 in
  ~1.3 yr (fhc_100k: ~1.2 yr).  Second core: rho_c ~1e-2, T_c 2.2-2.4e4 K - the same as fhc_100k.
* Energy: Etot -3.5155e41 -> -3.5716e41 over 27,200 substeps up to rho_c 2e-7 (-2.1e35 erg per
  substep, below the usual -4e35..-1e36: no sign of trouble from --kick-sums tree).  Kinetic-pressure
  correction 1e-5..1e-6, falling to 1e-9 in the second core.  After the 20-level cap (step 47710,
  rho_c 5.6e-4) Etot swings: up +1.3e41 (to -2.33e41, step 48576), then down -4.2e41 (to -6.55e41,
  step 50419).  fhc_100k showed only the rise (+3.7e41).  Cause presumably the under-resolved
  second core as there (gravity 11% too weak at its centre), not shown here; the falling part is
  new and unexplained.  Energy after the cap is not trustworthy.
* Next: the guard is right to stop.  More levels (--max-levels can be raised on resume) would
  need more particles in the core too (see "Second collapse in fhc_100k"), and at ~0.06 yr/h the
  sink proposal is the way to follow accretion.  Only the newest three checkpoints are kept, all
  in the second core now.

## Particle number: fhc_100k vs be_500k_5090 (7 Dec, tools/cmp_runs.py, CPU)
Same cloud (1 M_sun Bonnor-Ebert, 10 K) and the same settings (4 Dec defaults); only the
particle number (100k vs 500k; particle mass 1.0e-5 vs 2.0e-6 M_sun) and the round-off-level GPU
sum options differ.  Output: runs/cmp_fhc_100k_be_500k_5090.png/.txt; be_500k_5090/theory.png.
Times are counted from rho_c = 1e-13 (the collapse starts from particle noise: 1e-13 is reached
at 138,267 yr in 100k, 125,850 yr in 500k).
* Agree (converged at 100k within a few %):
  * T_c(rho_c) all the way: 1e-10: 234 vs 226 K; 1e-9: 578 vs 569; 1e-8: 1268 vs 1178 (7%, the
    largest); 1e-7: 2166 vs 2159; 1e-2: 2.38e4 vs 2.30e4 K.  H2 and ionised fractions of the
    densest particles follow equilibrium in both (500k: f2 0.071 vs 0.074, fi 0.030 vs 0.028).
  * Time 1e-13 -> 1e-7 (first-core phase): 860 vs 822 yr; T_c = 2000 K at 856 vs 820 yr.
  * Second collapse 1e-7 -> 1e-3: 1.8 vs 1.4 yr (fhc_100k's rho_c dips near 1e-7, so its start
    is less sharp).
  * Inner first core at rho_c ~4e-8 (snap 330 vs 250): M(<0.3 AU) 4.14e-3 vs 4.18e-3 M_sun,
    M(<0.6 AU) 9.8e-3 vs 10.0e-3.
  * Second core ~120 h after rho_c passed 1e-3 (snap 391 vs 297): density profiles overlap from
    0.002 to 0.6 AU; M(<0.011 AU) 3.27e-3 vs 3.42e-3 M_sun, M(<0.3 AU) 9.4e-3 vs 9.6e-3; T(r)
    the same inside 0.1 AU.  Peak density 8.7e-3 vs 1.4e-2 and M(<0.003 AU) 0.92e-3 vs 1.15e-3
    differ: the centre spans a few finest cells (8.8e-4 AU) and ~1500 vs ~4600 particles.
* Do NOT agree: the outer first core (1-5 AU).
  * First-core mass (rho > 1e-12) at the second collapse: 1.58e-2 vs 1.25e-2 M_sun (-21%);
    R90 1.5 vs 0.55 AU.  Already at rho_c 1e-9: 1.22e-2 vs 1.02e-2, R90 3.6 vs 2.3 AU.
  * At rho_c ~4e-8: density at 1.5 AU 2.6e-11 vs 6.9e-12, at 2 AU 1.5e-11 vs 2.6e-12; T at 1 AU
    743 vs 498 K, at 1.5 AU 487 vs 349 K; M(<10 AU) 1.67e-2 vs 1.29e-2.  So the 100k run holds
    ~3.5e-3 M_sun more gas, hotter and denser, in its outer first core.
  * The 500k run reaches each rho_c with one more refinement level (e.g. 1e-9: 13 vs 14 levels;
    the level is added from the block-smoothed peak density, which depends on particle number).
  * R90 is a threshold measure (gas above 1e-12) and exaggerates the difference; the mass
    difference is real (M(<r) at 1-10 AU, not a threshold).
* Cause not established.  Candidates (each testable): (1) SPH smoothing length 1.7x larger at
  100k: the accretion shock at the first core's surface is smeared, more of the infall energy
  stays as heat (hotter, puffier outer core); (2) radiative cooling of the outer layers less
  resolved (fewer levels at the same rho_c, coarser radiation grid at 1-5 AU); (3) the DSMC /
  kinetic-pressure switch-on at 1e-13 lies in this region and its cell-scale conduction and
  velocity splitting depend on particles per cell.  A third particle number (250k or 1M) would
  show whether 500k is converged; a 100k run with 500k's refinement history would separate (2).
* Energy before the second collapse (1e-13 -> 1e-7): -2.8e35 (100k) and -1.6e35 erg per substep
  (500k), both in the expected range.  After the 20-level cap both are untrustworthy (100k:
  rises to +4e39; 500k: -2.3e41 .. -6.6e41).
* Meaning for the science: central thermodynamics, the first-core lifetime, the second collapse
  and the second core are robust at 100k; the first core's size and mass (and so everything
  that depends on them later: the mass reservoir around the second core, the outer envelope's
  temperature) are not yet converged.

## Published collapse simulations: physics StarSim lacks, and their hardware (7 Dec, literature)
Read (ar5iv full text, partly via summaries): Bate 2010, 2011; Wurster, Bate & Price 2018; Tomida
et al. 2013, 2015; Vaytet et al. 2013, 2018; Bhandare et al. 2018; Ahmad et al. 2023, 2024;
Hosokawa & Omukai 2009.  Not read: Larson 1969, Masunaga & Inutsuka 2000, Whitehouse & Bate 2006,
Bhandare et al. 2020 (A&A 638, A86, "Birth of convective low-mass to high-mass second Larson cores").
* In them, not in StarSim and not in any plan here:
  * Hall effect (Wurster, Bate & Price 2018: all three non-ideal terms).  Our MHD plan has Ohmic +
    ambipolar only.
  * Multigroup (frequency-dependent) radiation: Vaytet 2013 (20 groups vs grey), Ahmad 2023 test
    (4 groups).  StarSim is grey FLD.
  * Helium ionisation (Bate 2010+, Tomida, Vaytet, Bhandare, Ahmad via their EOS).  StarSim keeps He
    neutral.  Saha at rho 1e-2: He+ 0.7% at 3e4 K, 17% at 5e4 K, 80% at 1e5 K (H+ 2.4% at 2e4 K -
    the run's 3% agrees).  Negligible in the second core now (2.2e4 K); needed once gas above ~4e4 K
    is simulated (a resolved growing protostar, not with a sink).
  * Non-ideal (Saumon-Chabrier-van Horn) EOS physics at protostellar densities: pressure
    ionisation, Coulomb terms (Vaytet, Ahmad).  Emergent pressure here; would only matter for a
    resolved protostar interior.
  * Time-dependent dust evaporation (Bhandare 2018: dust-to-gas ratio with sublimation /
    evaporation time-scales).  StarSim: opacity switch at ~1500 K.
  * A resolved protostar followed for years without a sink: Ahmad 2023/2024, Bhandare 2020 found
    the second core turbulent/convective from birth (driven at the accretion shock), and an inner
    disc at break-up.  Our sink plan replaces that interior by a one-zone model.
* Planned here already: rotation (and discs), ideal + Ohmic + ambipolar MHD (with a small
  ionisation network: grains, K/Na thermal ionisation as in Tomida 2015 / Wurster 2018 / Marchand
  2016), outflows (from MHD), sink + one-zone protostar with deuterium burning (Hosokawa & Omukai
  type), accretion luminosity.  Implemented but not yet run: turbulent and massive-core presets
  (Ahmad 2024 Mach 0.2-1; Bhandare 0.5-100 M_sun; Vaytet 2013 0.1-10 M_sun).
* StarSim has what they do not: pressure/temperature/chemistry from particle collisions (no EOS
  table), kinetic H2 dissociation/ionisation rates, separate dust temperature, line cooling and
  cosmic-ray heating in the same run.
* Hardware: all CPU clusters, no GPUs.  Bate 2010/2011: University of Exeter Supercomputer (SGI
  Altix ICE 8200), 1e5-3e6 SPH particles.  Wurster+2018: Exeter Supercomputer, DiRAC [summary].
  Tomida 2013: partly NEC SX-9 [summary]; Tomida 2015: Japan's HPCI [summary].  Vaytet 2018: CINES
  Occigen [summary], <= 48 CPUs, 40,000 (ideal) and 180,000 (non-ideal) CPU-hours.  Bhandare 2018:
  Isaac cluster (RZG Garching) and BinAC [summary].  Ahmad 2023: Alfven cluster (CEA) [summary],
  2 x 32 cores, 2,054 h wall = 131,440 CPU-hours; Ahmad 2024: >= 100,000 CPU-hours per run
  [summary].  Vaytet 2013, Hosokawa & Omukai 2009: not stated in the text read.  [summary] = from a
  model summary of the page, not verbatim; confirm before quoting.

## FOUND 7 Dec: float32 positions lose most of each substep's drift (not yet tested in a run)
Particle positions are float32 in AU (dsmc.py Gas.x) and every particle drifts every finest
substep (run.py advance: H.root.drift(h * unit); grid.py drift: x += v dt).  When the substep is
short, v dt is below half the float32 spacing of x (2e-6 AU at 16-32 AU from the origin; the core
sits at ~21 AU), so the move rounds to zero or to a whole spacing.  Measured offline on
be_500k_5090 snapshots (x from the snapshot, v float16 from the snapshot, dt = mean substep
between snapshots; scratch script, one substep x + v dt in float32):
| snap | rho_c | substep | components that do not move | median rounding error / move |
|---|---|---|---|---|
| 60 | 6e-15 | 5.3 yr | 0.0% | 3e-4 |
| 150 | 8.4e-9 | 1.3e5 s | 39% (0.5% where rho > 1e-9) | 32% (0.5%) |
| 200 | 2.2e-8 | 8.2e4 s | 50% (1.0%) | 49% (0.9%) |
| 250 | 4.2e-8 | 6.7e4 s | 54% (0.8%) | 56% (0.7%) |
| 280 | 2.3e-5 | 3.2e3 s | 86% (1.0%) | 100% (0.9%) |
| 290 | 8.0e-3 | 191 s | 92% (15%) | 100% (13%) |
So through the whole first-core phase about half of the gas (the slow envelope) does not move,
or moves by rounding, each substep, while it is still kicked; in the second-core phase almost
all of it, including 15% of the dense gas.  Expected consequences (none measured yet): envelope
infall held up (first-core accretion, mass, size - possibly part of the 100k/500k difference,
since the substep history differs); kicks without the matching moves = gravity work not matching
the change of Egrav (candidate for part of the slow Etot fall, ~1% of the gravity work, which the
stencil/level tests did not fully explain).
Fix options (opt-in, A/B from ckpt 46051 or fhc_100k 28838 with t_core/t_estage):
(a) compensated drift: one extra float32 per component keeps the part of v dt that rounding
    dropped and adds it next time (Kahan); exact to ~1e-7 of a move, 12 bytes per particle,
    keeps drifting every substep; (b) drift each level with its own step (the "local work" idea;
    moves 2^k times larger); (c) float64 positions or positions relative to the finest box.
(a) is the smallest change.  Check first: the same table from a checkpoint (exact v, exact
substep) instead of snapshots.

## --compensated-drift tested (7 Dec night, GTX 1050)
Implementation: Mesh.drift_c (grid.py) forms x + (v dt + xr) in float64, rounds to float32, keeps
the dropped part in Gas.xr (new float32 vector per particle, saved in checkpoints; zero when off);
escaping particles' energy goes to Gas.eesc (float64, made on first use) and is summed on the host
only in substeps where a particle left - no float64 atomic (t_ptxscan COMPDRIFT=1: PASS; the
original drift kernel had one and no longer appears in the list: 11 kernels left).
* Rounding confirmed from checkpoints (exact v; substep from the log): position components that
  do not move in one substep: fhc_100k ckpt 28838 26% (53% on a 4x finer rung), be_500k_5090 ckpt
  19148 34% (63%), ckpt 46051 65% (81%).
* tools/t_drift.py (1050, ckpt 28838, 64 substeps, no forces, vs a float64 reference): original:
  median error 16 ulp, max 121 ulp, 26% (53%) of components never moved; compensated: max 0.50 ulp
  (the float32 optimum), 0.4% (1.7%) never moved (those with |v dt| sub-ulp over all 64).  PASS.
  So fast-math did not undo the float64 compensation.
* t_gpumode C (OPTS=compensated_drift, 4 big steps, ckpt 28838): PASS, same rho_c 2.185e-8 and
  T_c 1597.7 vs 1597.8; dEtot -2.05e38 (orig, 376 substeps) vs -6.1e37 (335 substeps); wall
  630 vs 596 s.  This single pair over-states the effect (next item).
* t_estage, 3 big steps each (ckpt 28838): dEtot -1.40e38 -> -1.29e38 erg (-8%); gravity error
  (dEgrav + gravity work) -8.1e37 -> -7.2e37 (-12%), big step 2 alone -1.7e37 -> -5.5e36; the
  other stages within their noise.  So in the first-core phase the rounding is a small part of
  the slow Etot fall (the gravity error stays ~-5e37 erg/yr: the mesh force vs Egrav mismatch
  found on 3-4 Dec remains the main term).
* **Second-core phase (fhc_100k ckpt 40862, 20 levels, substeps ~100 s), t_estage 2 big steps
  each: the energy error after the level cap is mostly this rounding.**
  | | original | --compensated-drift on |
  |---|---|---|
  | dEtot, 2 big steps (0.0013 yr) | +5.67e40 erg | +3.82e38 erg (150x smaller) |
  | gravity error (dEgrav + gravity work) | +5.71e40 | +6.71e38 (85x smaller) |
  | other stages (sum) | -3.35e38 | -2.89e38 (unchanged) |
  | rho_c after 2 big steps | 1.001e-2 | 1.049e-2 |
  | wall | 1113 s, 205 substeps | 980 s, 176 substeps |
  fhc_100k's +3.7e41 rise after the cap and be_500k_5090's swings (+1.3e41, -4.2e41) were put
  down to the under-resolved second core (gravity 11% weak at its centre); this shows the main
  cause was particles being kicked but not moved (92% of position components frozen per substep
  there).  The weak central gravity is still real but was not the energy error.  The core
  contracts somewhat faster with the fix (gas now moves): second-core results of fhc_100k and
  be_500k_5090 (and the first-core outer structure, still to be checked) should be re-run with it.
* Recommended for new runs and resumes (opt-in until the owner decides): --compensated-drift on.

## Speed: the radiation CG loses its convergence to float32 round-off (8 Dec night, GTX 1050)

Profile, fhc_100k ckpt 28838 (first core, 14 levels, 6 thick), one big step, --rad-sums tree
--kick-sums tree, kernel profiler on (runs/bench_28838_kprof.txt): 1679 ms per substep, of it
radiation 1315 (78%), kinetic pressure 133, collisions 101, gravity 38, deposit 33, kick+drift 9.
~290 CG iterations per substep (~1150 per solve, one solve every 4 substeps).  So on this card
per-level kernel skipping / active lists (kick+drift 9 ms) would gain nothing; the CG is it.

Residual history of one solve from that state (scratch script, max relative residual every
8 iterations): in float32 it falls fast to ~0.2, then only ~10% per 8 iterations, linearly in
log, 2104-2344 iterations to 1e-4 (and a different count every repeat).  The same solve with
the radiation in float64 (the old --rad-fp64 flag): 544 iterations, the same every repeat.
That is the signature of CG losing its conjugacy to round-off, not of a hard operator.

| one solve, tol 1e-4 (after compiling) | iterations | time | E mean err | E max err | q err |
|---|---|---|---|---|---|
| float32 (default) | 2080-2168 | 6.1-6.3 s | 1.8e-6 | 5.8e-4 | 1.5e-3 |
| float64 | 544 | 2.9 s | 3.0e-7 | 4.1e-5 | 1.4e-5 |
| float64, interface terms gathered (below) | 544 | 3.0 s | 3.1e-7 | 4.1e-5 | 1.3e-5 |
Errors against float64 at 1e-6 (984 iterations).  A float64 iteration costs 1.8x a float32 one
on the 1050 (5.3 vs 2.9 ms), 4x fewer of them: 2.1x faster and 6-100x more accurate.

Rule 8: with float64 fields the level-interface terms of the packed CG (matvec, make_diag,
scattered with atomic adds) and update_t's `x[J] += ...` (Taichi compiles += on a field as an
atomic) became float64 atomics (t_ptxscan RADFP64=1: FAIL matvec, update_t; make_diag too).
Fixed: update_t stores instead of adding (one writer per cell), and with --rad-sums tree and
float64 the interface list is grouped per fine cell and per coarse cell (host sort once per
Newton pass, a fixed order) and each cell's terms are added by one thread (matvec_t,
make_diag_t).  t_ptxscan RADFP64=1 RADSUMS=tree: PASS, the 11 remaining float64-atomic
kernels are the same as in float32.  Float32 keeps the original scatter: with the gather the
float32 tree solve became bit-reproducible (t_radsums T2 = T) but 5% slower per iteration, and
its stage-1 round-off check against the atomic version was just outside its limit (q 1.7e-6,
limit 1e-6; stage 2 accuracy PASS), so it was not adopted for float32.

Whole run, bench_gpu 2 big steps from 28838 (profiler off): float32 1562 ms per substep, 11.7
yr/h; float64 933 ms, 18.7 yr/h (1.6x).  Same first big step (120 substeps both): radiation
844 -> 544 ms per substep.
t_gpumode C, 4 big steps, OPTS=rad_fp64,rad_sums=tree vs the original: PASS, dEtot differs by
5.8e-6 |Egrav| (-1.16e38 vs -1.46e38 erg over 4 big steps), wall 630 -> 379 s (1.66x), rho_c
2.185e-8 both, T_c 1597.8 vs 1597.9.
Resume test (copy of 28838 in runs/_t_fp64): --rad-fp64 on stored in config.json, run 16-23 yr/h.

Memory: each level has 14 radiation fields of 64^3 cells (1 MB each in float32, 2 MB in float64):
+14.7 MB per level
(+~290 MB at 20 levels) plus the packed solver's 14 arrays per thick level (+~15 MB each):
estimated +300-450 MB.  Fine for 100k on the 1050 and on rented cards; a 500k run on the 1050
(crashed at ~2.7 GB adding level 13 on 3 Dec) would likely not fit.  Not measured.  Possible
saving: the default solver's per-level CG arrays (cg_r, cg_p, cg_Ap, cg_z, diag, rhs) are unused
with --fast-radiation.

On faster GPUs (not measured): GeForce float64 throughput is 1/32 (1050) to 1/64 (RTX 30xx-50xx)
of float32, but these kernels are memory-bound; float64 doubles the bytes per iteration and
cuts iterations 4x, so ~2x is expected there too.  Measure on the next rental (bench_gpu
RADFP64=1 RADSUMS=tree KICKSUMS=tree).

Second-core phase (fhc_100k ckpt 40862, 20 levels, 12 thick): one solve in isolation, float32
2248 iterations 12.8 s, float64 264 iterations 3.0 s (4.3x).  But in the whole run --rad-fp64 was
6x SLOWER (bench_gpu: 2772 -> 16565 ms per substep): GPU memory reached 2959 of 3072 MB
(nvidia-smi every 10 s, runs/gpumem_40862_fp1.txt) and every kernel slowed (one matvec 105 ms;
gravity and heating/cooling 3-7x too) - Windows pages GPU memory to host RAM when it is
over-full.  All radiation fields in float64 cost ~+480 MB at 20 levels; it does not fit there.

So a second option, --rad-cg64 (opt-in): only the CG vectors (x, r, z, p, Ap) in float64; the
operator coefficients (a, k, diag, rhs) and all mesh radiation fields stay float32.  A symmetric
operator stored in float32 is still an exact symmetric operator, so CG in float64 keeps its
convergence on it.  ~+70 MB at 14 packed levels.
| one solve, tol 1e-4 | iterations | time | E mean err | E max err | q err |
|---|---|---|---|---|---|
| 28838 float32 | 2080-2168 | 6.1-6.3 s | 1.8e-6 | 5.8e-4 | 1.5e-3 |
| 28838 --rad-cg64 | 544 | 2.5 s | 3.5e-7 | 4.1e-5 | 3.5e-4 |
| 40862 float32 | 2248 | 12.8 s | | | |
| 40862 --rad-cg64 | 264 | 2.7 s | | | |
t_ptxscan RADCG64=1 RADSUMS=tree: PASS (no float64 atomics in the CG; same 11 elsewhere).
BUT bench_gpu from 40862 with --rad-cg64 ran out of GPU memory: CUDA_ERROR_OUT_OF_MEMORY in
cuMemAllocAsync when the packed solver was rebuilt for more thick levels (peak 2509 MB logged
before it).  The float32 run survives the same rebuild.  On the 1050, 100k particles at 20
levels leave no room for even ~70 MB more.  Memory that could be freed for it: the default
solver's per-level arrays cg_r, cg_p, cg_Ap, cg_z, diag (5 x 1 MB x 20 levels = 100 MB) are
allocated but unused with --fast-radiation (they are global fields referenced by many grid.py
kernels, so allocating them only when the default solver runs is a careful change, not done).
t_gpumode C, 4 big steps from 28838, OPTS=rad_cg64,rad_sums=tree vs the original: PASS, dEtot
differs by 8.1e-6 |Egrav| (-1.70e38 vs -1.28e38 erg), wall 644 -> 335 s (1.92x), rho_c 2.185e-8
vs 2.191e-8, T_c 1597.8 vs 1597.7.  (--rad-fp64 in the same test: 1.66x.)
t_radsums after the changes (float32, tree vs atomic): stage 1 and 2 PASS; update_t's store
instead of += also made the float32 tree iteration 14% cheaper (2.90 -> 2.49 ms).

Recommendation: --rad-cg64 on with --rad-sums tree wherever the memory allows: on the 1050 in
the first-core phase (fhc_100k: 12 -> ~22 yr/h expected from the 1.92x), and on rented GPUs
(not yet measured there; expected similar or better since the iterations fall 4-8x).  NOT on the
1050 at 20 levels (out of memory, above).  --rad-fp64: only where memory is plentiful; cg64 is
faster and nearly as accurate.  Next: free the unused default-solver arrays (above) so cg64 fits
the 1050 second core; measure on a rental.

Memory freed (8 Dec, later): the default solver's work arrays diag, cg_r, cg_p, cg_Ap, cg_z are
now made on first use (Mesh.ensure_cg; called by the default composite solve, fld_solve,
radbench, t_radop), so with --fast-radiation they are never allocated (~100 MB at 20 levels).
t_radcmp (default solver twice vs packed, be_500k_sph2 ckpt 33146): runs, same agreement as
before (q |A2-A| 3.9e-7, |B-A| 8.7e-7).  Then from fhc_100k 40862 (second core, 20 levels) on the
1050 with --rad-cg64 --rad-sums tree:
* bench_gpu, 1 big step: 1047 ms per substep (float32: 2772), radiation 628 ms (2354); GPU
  memory peak 2703 MB (fits; no out-of-memory).  0.022 simulated yr/h instead of 0.0084.
* t_gpumode C, 2 big steps vs the original: PASS, dEtot differs by 3.0e-5 |Egrav|, wall 586 ->
  218 s (2.69x), rho_c 0.01028 both, T_c 23611 vs 23607 K.  (dEtot +6.3e40 in both: the test runs
  without --compensated-drift, see above.)
So --rad-cg64 now fits the 1050 through the second core at 100k.  For 500k on the 1050 (more
particle memory) not tested.  Recommended command for a new run on the 1050:
  python -m starsim.run --out runs\NAME --rad-cg64 on --rad-sums tree --compensated-drift on
and for resuming a run: add --rad-cg64 on --rad-sums tree --compensated-drift on (all kept).

## Profile with the recommended flags (8 Dec, GTX 1050, tools/bench_gpu.py)
--rad-cg64 on --rad-sums tree --kick-sums tree --compensated-drift on (bench env RADCG64=1
RADSUMS=tree KICKSUMS=tree COMPDRIFT=1), fhc_100k_keep checkpoints, 100k particles.  Files
runs/fhc_100k_keep/bench_1050_{28838,40862}_rec_kprof{0,1}.txt.

| | 28838 first core (14 levels) | 40862 second core (20 levels) |
|---|---|---|
| ms per substep (profiler off) | 893 (2 big steps; was 1152-1180 on 5 Dec) | 1113 (was 2772 float32, 1047 cg64 alone) |
| simulated yr per hour | 20.5 | 0.029 |
| radiation | 501-695 ms (61-68%), 104-148 CG iterations per substep | 684 ms (62%), 70 iterations |
| kinetic pressure (SPH) | 130 (15%) | 173 (16%) |
| collisions | 100 (11%) | 142 (13%) |
| gravity / heating / deposit / rest | 41 / 19 / 18 / ~15 | 44 / 24 / 22 / ~20 |
| GPU busy (profiler on) | 65%; 2400-3100 launches per substep | 71%; 2050 launches |

Biggest single GPU tasks (ms per substep, profiler on, 28838 step 1 / 40862):
update_t 137 / 184, matvec_t 127+38 / 172+55, newdir 54 / 72, dot_pAp 37 / 48 (all once per CG
iteration); _nl_build 80 / 119 (SPH list, once); **_scan_blocks pass 3 60 / 88 (DSMC collision
cells, once)**.
* Radiation CG: ~3.8 ms of GPU work per iteration at 28838 against ~4.8 ms of wall time, so
  ~1 ms per iteration (~20%) is launch/wait (12 tasks per iteration, half of them one-thread
  "serial" tasks).  The GPU part is memory-bandwidth bound: bytes per cell per iteration
  ~60 (update: reads x, r, p, Ap in f64 + diag, writes x, r, z) + ~48 (matvec) + 24 (newdir)
  + 16 (dot_pAp) ~ 150 B; the 1050 has 112 GB/s.  The float64 vectors make an iteration ~1.6x
  dearer than float32 (2.9 ms) but there are 4-8x fewer.  Ways to fewer bytes (not done):
  fold the p.Ap sum into matvec (saves re-reading p, Ap: ~10%, one kernel less), do not store
  z (compute r/diag in newdir), fuse newdir into the next matvec (--rad-fused did that for
  float32: ~1% on the 1050).  Estimate together 10-20% of radiation, 7-13% overall.
  Fewer iterations: radiation tolerance 1e-3 (open question since 2 Dec, needs a long A/B).
* **DSMC prefix scan (dsmc.py _scan_blocks)**: one kernel of 60-88 ms per substep, 7-8% of the
  whole substep and ~60% of "collisions".  It scans len(levels) x M^3 cells (M = 113: 20M cells
  at 14 levels, 29M at 20) with one thread per block of SCAN_B = 512 consecutive cells, so
  neighbouring threads read addresses 2 KB apart (uncoalesced).  A coalesced scan (e.g. Taichi's
  PrefixSumExecutor, int32, no atomics on floats, or a block layout where a warp reads
  consecutive cells) should take ~2-5 ms: ~6-9% faster overall, same pairs (exact; checkable
  bit for bit against the current pairing).  Not done.
* SPH: _nl_build 80-119 ms (62-69% of kinetic pressure); known cause: poorly chosen search
  level for ~12k particles (NEXT_STEPS "Speed at ckpt 31371").  Possible ~5% overall.
* So on the 1050 at 100k nothing left is larger than ~10% except the radiation iteration count.
  The second-core phase stays at ~0.03 yr/h because of its ~1e-5 yr substeps: only a sink
  (proposal of 5 Dec) changes that by orders of magnitude.

## --cell-scan tiled: the collision-cell prefix sum rewritten (8 Dec, GTX 1050)
dsmc.py: the inclusive prefix sum of the collision-cell counts (all levels x M^3 = 20-29M cells,
every substep) in a tree of tile levels, SCAN_T cells per thread, neighbouring threads on
neighbouring tiles (the original _scan_blocks: 512 consecutive cells per thread, reads 2 KB
apart).  Opt-in (--cell-scan tiled).  tools/t_cellscan.py, runs/fhc_100k_keep/t_cellscan_1050.txt.
* Exactness (A): starts equal to the original and to numpy's cumsum bit for bit at 12 sizes
  (1 cell .. 28.9M, every edge of the tree), nothing written at or beyond ncells: PASS on cuda and cpu.
* Speed of one prefix sum (B), cuda, ms at 14 / 20 levels: blocks 72.5 / 105.8; tiled with 2 cells
  per thread 15.0 / 20.9, **4: 7.8 / 10.9**, 8: 10.8 / 15.7, 16: 22.2 / 31.8, 32: 30.4 / 43.6.
  SCAN_T = 4 chosen.  On the CPU the tiled version is slower (22 vs 12 ms): GPU only.
* PTX (C): the tiled kernels contain no atomic instruction at all: PASS.
* Whole run (bench_gpu CELLSCAN=tiled, with --rad-cg64 on --rad-sums tree --kick-sums tree
  --compensated-drift on; files bench_1050_{28838,40862}_rec_scan.txt), against the profile above:
  | | before | tiled |
  |---|---|---|
  | 28838, collisions ms | 99-100 | 32-33 |
  | 28838, ms per substep (step 1 / step 2) | 823 / 1023 (893 overall) | 750 / 914 (808 overall) |
  | 40862, collisions ms | 142 | 45 |
  | 40862, ms per substep | 1113 | 1020 |
  i.e. 8-10% faster overall, as estimated.  Same warm-up state as earlier tests (rho_c 2.046e-8,
  T_c 1569.6 K at step 28904).
* CLI: copy of ckpt 28838 resumed with --cell-scan tiled (+ the recommended flags) to step 28904:
  prints the setting, stores "cell_scan": "tiled" in config.json, same rho_c/T_c as above.
* What is left in "collisions" (~32 ms): _count, _scatter, pairing and the collisions themselves.

## --rad-lean: fewer memory passes per CG iteration (8 Dec, GTX 1050, fhc_100k ckpt 28838)
radpack.py, opt-in, used only with float64 CG vectors + gathered interfaces (--rad-cg64 on or
--rad-fp64 on, --rad-sums tree), Jacobi, not fused: matvec_dot_t computes Ap and p.Ap in one kernel
(dot_pAp_t and its re-read of p and Ap dropped; the interface part of p.Ap summed per group, no
atomics), update_t does not store z, newdir_lean forms r/diag itself, and the interface loops run
over a fixed range (no one-thread task for a runtime bound).  Ap, p, x, r are computed exactly as
before; only the p.Ap sum is added in another order.  tools/t_radlean.py,
runs/fhc_100k_keep/t_radlean_28838.txt.
* Stage 1 (tolerance 1e-6, 984 iterations): lean vs original E mean 3.5e-18, q identical: PASS.
  Found on the way: with --rad-cg64 --rad-sums tree the packed solve is now **bit-reproducible**
  (A2 = A, T2 = T bit for bit; the gathered interfaces removed the last atomic ordering).
* Stage 2 (tolerance 1e-4, 544 iterations both): same error vs the multigrid 1e-6 reference
  (E 1.4e-7, q 1.8e-5): PASS.  Per iteration 4.67 -> 4.33 ms (**-7%**), solve 2540 -> 2356 ms.
  Less than the 10-20% estimated from bytes: the saved passes were the cheap ones (dot_pAp 0.35 ms,
  z store); matvec and update stay.
* t_ptxscan RADCG64=1 RADSUMS=tree KICKSUMS=tree COMPDRIFT=1 RADLEAN=1: PASS (matvec_dot_t,
  newdir_lean no float64 atomics; the same 11 other kernels as before).
* Whole run: not measured separately (the A/B below uses --rad-lean in all three runs, so it has
  no lean-off arm); expected ~4% of a substep (7% of the ~64% radiation share).

## Radiation tolerance A/B: 1e-3 vs 1e-4 in a run (8 Dec night, GTX 1050, fhc_100k ckpt 28838)
Three resumes of fhc_100k ckpt 28838 to step ~32850 (~20 yr, rho_c 2.05e-8 -> ~4.2e-8, T_c 1570 ->
~1865 K), all with --rad-cg64 on --rad-sums tree --kick-sums tree --compensated-drift on
--cell-scan tiled --rad-lean on: runs/ab_rtol_a (1e-4), ab_rtol_c (1e-3), ab_rtol_b (1e-4, gives the
run-to-run noise: runs are not bit-reproducible as a whole - DSMC/SPH ordering).  Compared along
the density track with tools/cmp_rtol.py (T_c(rho_c), t(rho_c), common range 2.05e-8..4.14e-8).
* Noise (b vs a): |d ln T_c| max 5.3e-3, rms 1.7e-3; time to reach a density max 1.0 yr.
* 1e-3 vs mean of the two 1e-4 runs: d ln T_c max 6.2e-3, mean +1.0e-3, at the end +2.3e-4;
  dt max 1.8 yr, at the end -0.04 yr.  Verdict (criterion max <= 2x noise): **inside the noise**.
  At rho_c 4.14e-8: T_c 1855.5 / 1856.0 (1e-4) vs 1856.2 K (1e-3).
* Etot change over the ~20 yr: -1.56e39 / -1.46e39 (1e-4) vs -1.41e39 erg (1e-3): no extra drift.
* Speed (wall time of the log, includes output): 16.2 / 16.2 yr/h (1e-4) vs 20.4 yr/h (1e-3):
  **1.26x**.  Console: 77.3 / 74.8 vs 59.3 min for ~3950 substeps.
* Limits: ~20 yr of the first core only (no second collapse, no 20-level phase), one start state,
  two noise runs.  The second collapse (higher T, radiation more important at the surface of the
  second core) should get its own check before 1e-3 is trusted there.

### Same A/B in the second core (8 Dec afternoon, fhc_100k ckpt 40862, 20 levels)
runs/ab2_rtol_a (1e-4), ab2_rtol_c (1e-3), ab2_rtol_b (1e-4), same flags incl. --rad-lean on,
~2900 substeps each (~50 min, 0.02 yr; rho_c 9.9e-3 -> 1.33e-2, T_c 23140 -> ~25950 K).
* All three identical (to 1e-4 in ln T_c) up to rho_c 1.11e-2, then they separate.
* tools/cmp_rtol.py (200 points): noise (b vs a) |d ln T_c| max 9.1e-3, rms 4.7e-3; 1e-3 vs their
  mean max 1.97e-2 (mean +2.2e-3, at the end -2.1e-3): **outside the noise, 2.2x**.  On a coarser
  60-point grid the 1e-3 deviation is max 8.4e-3 vs noise 1.06e-2 (inside).  The log has only
  ~25 lines per run and T_c moves in steps between them, so the max is set by sampling; honest
  reading: **borderline** - differences ~1% either way, no systematic sign, end values
  25898 / 25959 (1e-4) vs 25873 K (1e-3).
* Etot change: -1.77e40 / -2.10e40 (1e-4) vs -1.78e40 erg (1e-3): inside the noise.  (The large
  fall in 0.02 yr is the known second-core energy error, the same in all three.)
* Speed: 63.5 / 63.0 vs 69.7 substeps per minute: **1.10x** (radiation is a smaller share at 20
  levels than the gain in the first core suggests).
* Conclusion: in the second core 1e-3 gains only 10% and is borderline on T_c -> keep 1e-4 there.
  1e-3 remains acceptable in the first-core phase (1.26x, inside the noise).  A better test would log
  T_c more often (the log interval, not the physics, limits this comparison).

## --rad-extrap: extrapolated start for the radiation CG - tried, no gain (8 Dec evening, GTX 1050)
radpack.py, opt-in (--rad-extrap on, packed solver): the CG starts from E + (dt/dt_prev)(E - E_prev)
(the last two solutions; per level, only if its box has not moved; limited to [E/2, 2E]; float32
history array, ~4 B per packed cell, made on first use) instead of E.  tools/t_radextrap.py: from
fhc_100k ckpt 28838 with all recommended flags, one big step (66 substeps, 17 radiation solves);
at every solve, from the same saved state, start from E (off) and extrapolated (on), every 4th
also a 1e-6 reference.  Restore check: off twice bit-identical.  runs/fhc_100k_keep/t_radextrap_28838.txt.
* Iterations (16 solves with history): off 9568, on 9768 (**+2%**); per solve -5% .. +13%, no trend
  (off 552-640, on 552-648).  Solve time +4%.  RESULT: FAIL (no fewer iterations).
* Accuracy unchanged (4 references at 1e-6, 848-952 iterations): worst E error off 9.3e-8, on 7.6e-8;
  q 9.8e-5 vs 5.9e-5.
* Why: the CG stops on the largest relative residual of any single cell, |r| / (diag max(|E|, Ef))
  (radpack rel / rel_t).  A better start lowers the error in the bulk, but the count is set by the
  slowest cells / smooth modes: converging from 1e-4 to 1e-6 takes only ~300 more iterations, i.e.
  most of the work is the first decades, which the start guess hardly shortens.
* Status: kept opt-in (off by default, nothing changes without it), **not recommended**.  The second
  core was not tested (one big step there is far longer).  What could still cut iterations: a
  stopping test that is not the single worst cell (e.g. energy-weighted, with a looser cap per cell)
  - but that changes what "converged" means and needs its own accuracy A/B; or a preconditioner
  stronger than Jacobi at lower cost than the multigrid tried on 5 Dec.

## What stops the radiation CG; --rad-atol and --rad-precond poly (8 Dec night, GTX 1050)
### Diagnosis (tools/t_radstop.py, fhc_100k ckpt 28838, runs/fhc_100k_keep/t_radstop_28838.txt)
One radiation step = 3 CG solves (newton = 2 re-linearisations): 416 + 120 + 8 = 544 iterations at
rtol 1e-4.  The stop test is the largest relative residual of any cell, |r| / (diag max(|E|, E_floor)),
E_floor = a (10 K)^4 = 7.6e-11 erg/cm^3 ("errors below a 10 K field do not matter", grid.py Efloor).
* The cell that sets it is almost always on the outermost thick level with E ~ E_floor (x/E_floor
  0.2-1.3, 1e-9 of the peak): the floor demands 1e-4 of a 10 K field there.
* Pass 0: from ~300 iterations on, the energy-weighted error vs a 1e-9 reference stays 1-2e-5 while
  the max measure waits for cold cells (cells above tolerance: 7000 -> 0 over the last ~110 iterations).
  Pass 1: below 1e-4 on every weighted measure from the start, 120 iterations spent on ~1000 cold cells.
* A weighted stop test instead (sum|r| / sum diag max(|E|,Ef)) is not equivalent: at weighted 1e-4
  (160 iterations) the field is still 5e-3 off.  The useful change is the floor, not the norm.
### --rad-atol X (opt-in): converged where |r|/diag <= max(rtol |E|, X E_floor)
The original is X = rtol.  tools/t_radatol.py: one radiation step from one state, against an rtol
1e-7 reference; R = the original at rtol 1e-3 for scale.  runs/fhc_100k_keep/t_radatol_{28838,40862}.txt.
| 28838 (first core) | iterations | E mean / max err | q err | gas max de/e | cold T_rad err |
|---|---|---|---|---|---|
| original 1e-4 | 544 | 8.1e-8 / 9.8e-6 | 1.5e-5 | 2.2e-7 | 5.4e-5 |
| rtol 1e-3 | 320 | 3.2e-7 / 2.9e-4 | 2.0e-3 | 2.3e-5 | 4.6e-4 |
| atol 1e-3 | 424 | 1.0e-7 / 5.5e-5 | 8.1e-5 | 1.2e-6 | 9.4e-4 |
| **atol 1e-2** | **328** | 3.1e-7 / 1.0e-4 | 1.4e-5 | 9.0e-7 | 4.4e-3 |
| atol 3e-2 | 280 | 1.4e-6 / 6.0e-4 | 6.7e-5 | 3.0e-6 | 2.7e-3 |
| atol 1e-1 | 248 | 4.6e-6 / 1.4e-3 | 3.1e-4 | 5.9e-6 | 1.3e-2 |
* atol 1e-2: the iterations of rtol 1e-3 (0.60x, solve 2.37 -> 1.51 s) with the exchange q as accurate
  as the original and 25x better than rtol 1e-3; particle energies within 9e-7 of the reference;
  radiation temperature of the coldest cells within 0.44% (0.04 K at 10 K).  Strict test (2x the
  original) fails only on E max (1.0e-4 = the tolerance itself); every measure better than rtol 1e-3.
* 40862 (second core, 20 levels): 264 -> 232 iterations (0.88x), strict PASS (all measures as the
  original).  (q and gas-sum differ 9% from the reference for every variant including the original -
  the net exchange there is a small difference of large terms; the variants agree with each other.)
### --rad-precond poly (opt-in, needs --rad-sums tree): z = 2 D^-1 r - D^-1 B D^-1 r / c
B = operator within each level.  Symmetric positive definite (D^-1 B has eigenvalues in (0, 2)); maps
the Jacobi-scaled spectrum l -> l (2 - l), up to ~4x smaller condition number, ~2x fewer iterations
in theory.  Same file t_radpoly_28838.txt (POLY=1):
* Iterations 544 -> 336 (0.62x; c = 1.2: 328), more accurate than the original (E max 7.7e-6, q 7.3e-6);
  P2 bit-identical to P.  But each iteration costs ~7 ms instead of 4.3 (the lean Jacobi path; poly
  needs two extra passes, y = r/D and the neighbour pass): solve 2.33-2.94 s vs 2.37 s - no gain.
* With atol 1e-2: 328 -> 264 iterations (0.80x), 1.49 -> 1.92 s: slower.  Once the cold-cell tail is
  gone the remaining iterations are cheap ones for Jacobi.  Fusing y into the update would save ~1 ms
  per iteration - still about break-even.  Kept opt-in, not recommended on bandwidth-limited GPUs.

* PTX (tools/t_ptxscan.py RADCG64=1 RADPREC=poly KICKSUMS=tree, 1 big step from 28838): poly_y and
  poly_t compiled, no float64 atomics (rule 8): PASS.
### --rad-atol 0.01 in a run (A/B, 8 Dec night, same flags and start states as "Radiation tolerance A/B")
runs/ab_atol (first core, from 28838 to step 32860, ~20 yr) and runs/ab2_atol (second core, from
40862 to step 43919, 0.02 yr), all recommended flags + --rad-lean on --rad-rtol 1e-4 --rad-atol 0.01,
compared by tools/cmp_rtol.py with the 1e-4 noise pairs ab_rtol_a/b and ab2_rtol_a/b.
* First core: d ln T_c max 9.3e-3 vs noise 5.3e-3 (1.8x; criterion 2x: inside), mean +8.6e-4, at
  the end +1.4e-3; dt max 2.2 yr (noise 1.0), at the end +0.26 yr.  At rho_c 4.14e-8: T_c 1855.5 /
  1856.0 (1e-4) vs 1858.4 K.  Etot -1.20e39 vs -1.56e39 / -1.46e39 erg: no extra drift.
  Speed: 3956 substeps in 63.1 min vs 77.3 / 74.8 min: **1.21x** (19.4 vs 16.2 yr/h).
  For comparison rtol 1e-3 (ab_rtol_c): 6.2e-3 max (1.2x noise), 1.27x.
* Second core: d ln T_c max 1.79e-2 vs noise 9.2e-3 (1.95x: just inside), mean +4.2e-3, at the end
  -1.1e-3; end T_c 25904 / 25964 (1e-4) vs 25905 K.  Etot -2.18e40 vs -1.77e40 / -2.10e40 (noise
  range ~3e39; just outside it, same sign as all three - the known second-core energy error).
  Speed: 3057 substeps in 52.0 min vs 3039 / 2978 in 52.3 / 50.0 min: **1.00x** - no gain (the
  0.88x iterations of one solve do not show at 20 levels; rtol 1e-3 measured 1.13x the same way).
* Conclusion: in the run --rad-atol 0.01 is not better than --rad-rtol 1e-3: slightly slower in the
  first core (1.21x vs 1.27x) and no closer to the 1e-4 runs on T_c(rho_c) (both inside the noise;
  the run comparison cannot see the 100x better gas-radiation exchange of the single-step test).
  No gain in the second core.  Kept opt-in; acceptable in the first core for whoever prefers the
  tighter exchange accuracy over the last 5% of speed; not recommended in the second core.
  Both ways of cutting radiation iterations are now tried: the stop test (atol) gives what rtol
  1e-3 gives, the preconditioner (poly) gives fewer but dearer iterations.  The CG on this GPU is
  memory-bound; what is left is the cost per iteration, not the number of iterations.

## Before the 500k 5090 run: tools/bench_flags.py (8 Dec night)
Every flag since 6 Dec (--rad-cg64, --compensated-drift, --cell-scan tiled, --rad-lean, --rad-atol,
--rad-rtol 1e-3, --rad-precond poly) was measured only on the 1050.  The 5090 at 100k spent ~5000
launches x 11 us per substep (~half of its 119 ms), so cutting iterations may help more there than here.
tools/bench_flags.py runs each set from be_500k_5090_keep 19148 (first core) and 46051 (second collapse).
1050 check (fhc_100k 28838): dec6 1185 ms, dec8_atol 686 ms (1.73x), dec8_poly 748 ms.
To read on the 5090: dec8 vs dec6 (do the 1050 flags pay there?), atol and rtol3 vs dec8, poly vs atol,
and from dec8_prof what dominates at 500k (launches, SPH list build, radiation).

## PROPOSAL (13 Dec, not implemented): radiation pressure (force, work, advection)
**Now:** radiation carries energy but no momentum.  Particles are kicked only by gravity and gas
pressure (grid.py `_kick_one`); the FLD solve diffuses E and exchanges heat with the gas (`fld_setup`,
`fld_exchange`).  Three terms are missing:
* Force on the gas:  a_rad = kappa_R F / c = -lambda grad(E) / rho.  Opaque gas: lambda -> 1/3, so
  -grad(E/3)/rho, the gradient of the radiation pressure.  E and lambda already exist in the solver.
* Work:  light that pushes or is compressed must exchange that energy with the gas
  (opaque: dE/dt = -(E/3) div v, with advection E ~ rho^(4/3)).  Force without work breaks Etot.
* Advection:  trapped light moves with the gas, div(E v).  Now E stays on the grid and the gas
  refills it by emitting.

**Size (hand estimates from the runs' central values, not tests):**
| | rho (g/cm^3) | T (K) | P_rad / P_gas |
|---|---|---|---|
| first core | 4e-8 | 1870 | ~1e-5 |
| second core | 1.3e-2 | 25900 | ~5e-8 |
Dusty envelope: compare L with L_Edd = 4 pi G M c / kappa, ~2600 L_sun per M_sun for kappa = 5 cm^2/g
(26 L_sun for a 0.01 M_sun core); first cores are usually well below 1 L_sun.  So negligible in the
current runs, not needed for the 500k run.  It can matter with a sink (accretion bursts of tens to
hundreds of L_sun) and is essential for massive stars (above ~10-20 M_sun).

**Relation to the emergent-pressure rule: derived, not emergent.**  E/3 assumes light moving equally in
all directions (as the SPH mode's rho |w|^2 / 3 does for the gas), and E comes from a diffusion
equation, not from photons.  In thin gas and at the core's surface lambda is an imposed interpolation
(no shadows, no crossing beams).  **Owner's decision needed: is this acceptable as an opt-in flag?**

**Options**
* A. FLD force + work + advection together, one opt-in flag (proposed name --rad-pressure).  Guessed
  cost 2-5% per substep (one gradient, one read per particle, a few grid passes); no smaller time step
  expected (gas speeds, not c, set these terms).  Memory to check on the 1050 at 20 levels.  No
  float64 atomic adds in the new kernels (rule 8).
* B. Hybrid: photon packets (energy eps, momentum eps/c) in thin gas, diffusion in opaque gas.  Emergent
  in the thin part only; guessed 2-10x slower, with noise in the heating.  Packets everywhere are not
  feasible: ~tau^2 ~ 1e11 interactions to leave 1 AU of the first core (kappa ~ 1 cm^2/g).

**Tests for A (each must be able to fail)**
* R1 Static opaque slab with a fixed E gradient: acceleration = -grad(E/3)/rho; thin limit: kappa F / c.
* R2 Uniform E: no net force, including across level boundaries.
* R3 Uniform compression of opaque gas with heat exchange off: E ~ rho^(4/3).
* R4 Trapped light in uniformly moving opaque gas: the E pattern moves with the gas.
* R5 Radiation-dominated shock tube against the analytic jump conditions.
* R6 Closed box: Etot (gas + radiation) flat; momentum given to the gas = momentum lost by the light.
* R7 From fhc_100k 28838, on vs off: T_c(rho_c) inside the run-to-run noise (expected: no effect).

**When:** with the sink's accretion luminosity (sink proposal D4).  B only if light escaping the envelope
becomes a question of its own.

## Comparison with published 1-D collapses: Vaytet & Haugboelle 2017 (13 Dec, CPU; tools/cmp_vaytet.py)
A&A 598, A116: 143 spherical radiation-hydrodynamics collapses of Bonnor-Ebert-like clouds.  Closest to ours
(1 M_sun, 10 K, 9237 AU): run067 (1 M_sun, 10 K, 7500 AU).  Their raw output (1.3-1.6 GB per run, CDS) was not
reachable on 13 Dec, so the tracks were read from the vector drawing of their figure 2; the starting density
and temperature of all 143 curves agree with their table C.1 to 0.003 dex.  Plot: runs/cmp_vaytet.png.
| rho_c | run067 T_c | fhc_100k | be_500k_5090 |
|---|---|---|---|
| 1e-16 | 10.1 K | -63% | -65% |
| 1e-13 | 13.1 | +10% | -12% |
| 1e-11 | 55.4 | +40% | +28% |
| 1e-10 | 142 | +67% | +53% |
| 1e-9 | 399 | +44% | +43% |
| 1e-8 | 1026 | +24% | +20% |
| 1e-7 | 2101 | +2% | +3% |
| 1e-6 | 2764 | +3% | +2% |
| 1e-4 | 4764 | - | +1% |
| 6e-3 | 16493 | +17% | +23% |
* Second collapse (1e-7 to 1e-3): within 3%.  Second core: 17-23% hotter; T_c rises steeply there, few log lines,
  and these are the runs without --compensated-drift.
* First core 28-67% hotter at equal density.  Very likely the H2 spin states: the code uses a fixed 3:1 ortho:para
  mixture (gamma 5/3 below ~80 K).  Adiabats from their own points with EQUILIBRIUM ortho/para reproduce run067:
  1e-12 -> 1e-11 58 K (theirs 55; 3:1 gives 112), 1e-10: 140 (142; 205), 1e-9: 402 (399; 407).  Not yet proved by
  running our code with it.  Neither choice is exact: conversion in cold gas is slow, and cloud H2 may be mostly para.
  microphysics.py / Gas already have ortho_para="equilibrium"; no run flag.  Our 100k run lies at or slightly above
  the top of their 10 K family near 1e-10.
* Cloud phase: ours cools to 3.5-5 K, theirs stays at ~10 K.  Cause: every run so far used the default --t-bg 2.725
  (CMB only), for which the README already says dense gas cools to 3-5 K.  --t-bg 10 is the matching setting.
* Core properties (mass at the end; first-core radius theirs, 8.66 AU):
| | run067 | fhc_100k | be_500k_5090 |
|---|---|---|---|
| mass inside 8.66 AU (M_sun) | 0.0357 | 0.0166 | 0.0129 |
| first-core lifetime (yr) | 626 | ~530-640 | ~360-490 |
| mass inside 0.00488 AU (second core, M_sun) | 0.00264 | 0.00211 | 0.00213 |
  Our lifetimes run from rho_c 1e-11 / 1e-12 to the second core; theirs from the first accretion shock.  Our first
  core has less than half their mass.  Expected direction for a colder cloud (infall ~ c_s^3 / G) and a larger,
  less dense one; not separated.
* To test: first-core run with ortho_para="equilibrium"; one with the cloud held near 10 K.

## Order of work agreed with the owner (13 Dec)
1. Finish the queued 100k runs at 10 K (--t-bg 10): runs/t10_100k_frozen, runs/t10_100k_equilibrium.
2. Regular and rotating 500k runs on two 5090s (rotating: beta 0.005, --sph-balsara on).  14 Dec: the rotating one waits for
   the inner-gas friction (section "Rotating collapses with --coll-angmom").
3. Sink particle, then other physics such as radiation pressure (see its section).
4. Ion and ortho/para chemistry (next section).
5. Magnetic fields, which need the ion densities from step 4.
After the sink particle, place in the order still open (14 Dec): star model inside the sink, 1D shells + quadrupole, 2D
only if it spins very fast (section "Star model inside the sink").
Also after the sink particle (owner, 14 Dec): clouds with other starting compositions (section of that name).
Also after the sink particle (owner, 29 Dec): several sinks, and an outside tidal field (section "Tides").
Set aside for now (owner, 13 Dec): anything further on the ortho:para ratio, including a fixed adjustable para share
(one number, a third version of the H2 heat table).  Runs keep the fixed 3:1 mix by default, so first-core
temperatures, sizes and lifetimes stay provisional.

## Branching nested boxes (binary stars): option, decide after the sink particle (13 Dec, nothing implemented)
* Now: one chain of boxes, each inside the last, following the densest peak.  A second core gets only the coarser levels.
* Obstacle: a box is half its parent's width and stays >= 1 cell from the parent's edge, so two side by side do not fit
  in one parent (offsets 1 .. N/2-1, width N/2).  Needs smaller boxes or an ownership rule for overlaps.
* Work (estimate): peak finding with merge/remove, box tree, gravity and radiation between neighbours (the largest part;
  shell_tau also assumes one centre), branch lookup for particles and SPH, per-box steps, ledgers and checkpoints.
  With two cores up to ~2x time and grid memory.  Test: one core must reproduce the chain to round-off.
* Cheaper first: sink particles (orbits and accretion without resolving both cores).
* If resolved binaries are a goal, add the boxes BEFORE radiation pressure and magnetic fields (less rework and retesting).
* Agreed with the owner: new features that cross box faces loop over a box's children and neighbours (lists), not
  levels[k + 1] / levels[k - 1], so that a later tree does not break them.

## Ion, CO and ortho/para chemistry: plan for later (13 Dec, nothing implemented)
Idea (owner): let the ortho:para ratio emerge from reaction rates.  The rates are inputs; the composition is the
result, as for H2 dissociation now.  A particle stands for ~1e51 molecules, so a probability acts as a fraction.
* Stored per particle: ortho share of H2; share of CO in the gas.  Ions (H3+, H+, HCO+, electrons, charged dust)
  react fast: solved as a balance each step.  Expected cost a few % and a few MB (estimate, not measured).
* Conversion, cold gas (J = 0, 1 only): dn_o/dt = k_op n_ion [9 exp(-170.6 K/T) n_p - n_o].  k_op ~4.15e-10 cm^3/s at
  10 K (Honvault et al. 2011); above ~300 K H atoms matter (Lique, Honvault & Faure 2014, arXiv 1402.5292).
* Ions from cosmic rays, zeta = 3e-17 /s (used only for heating now).  Hand estimates, rate constants from memory,
  good to a factor of a few:
| conditions | n_ion (cm^-3) | conversion time | time available |
|---|---|---|---|
| cloud, CO in the gas: zeta / (1.7e-9 x 1e-4) | 2e-4 | ~430,000 yr | ~130,000 yr |
| cloud, CO frozen out: 1e-5 sqrt(n_H2), upper limit | 5e-3 | >= ~17,000 yr | ~130,000 yr |
| first core | <= 2e-4 | >= ~430,000 yr | ~600 yr |
  So the mix may become mostly para in the cloud and then stays nearly fixed in the first core until it is hot.
* gamma of our H2 + He mixture (3:1 fixed / equilibrium / all para): 50 K 1.67 / 1.31 / 1.66; 100 K 1.60 / 1.45 / 1.47;
  150 K 1.51 / 1.48 / 1.37; 300 K 1.44 / 1.44 / 1.42.
* Heat: each ortho -> para change releases 2.36e-21 J; rough estimate a few to tens of times the cosmic-ray heating in
  the cold cloud.  Missing now.  CO freeze-out would also weaken the line cooling (now a formula without CO).
* Open inputs: starting mix / age of the cloud, cosmic-ray rate, dust grain sizes.  Vaytet, Tomida & Chabrier 2014
  (arXiv 1401.4299): the choice markedly affects the first core.
* Stages, each an opt-in flag: (a) ortho share per particle with its heat capacity; (b) ion balance, conversion and
  its heat; (c) CO freezing and evaporation, linked to the cooling.  Tests: 3:1 limit = current code, fast conversion
  = equilibrium, the times above, energy conservation.

## Angular momentum is lost in the collisions: rotating runs not valid yet (14 Dec; tools/t_rot.py, t_angmom.py)
* rot005_100k_bal_on / _off (100k, beta 0.005): first cores nearly without rotation: v_phi -0.02 to -0.08 (on) and
  +0.01 to +0.03 (off) of the circular speed, c/a 0.97 / 0.98, E_rot/|Egrav| 0.004 / 0.001.  Total Lz fell 29-30%
  (95.3 -> 67.6 / 66.7 M_sun AU km/s) while 1.8% of the mass left; the loss starts at t = 0, before any gas leaves.
  Specific Lz of the inner 2-10% of the mass: 9.9 -> 0.4 / -0.7 AU km/s.
* Ledger by stage (t_angmom, GPU, ~17,000 yr): collisions -4.38% of Lz at beta 0.5 and -4.21% at 0.005; heating/cooling
  -0.005%; gravity + pressure kicks, drift, radiation, splitting <= 0.0003%.  Rate -2.3 to -2.6% per 10,000 yr: FAIL.
* Reason: a DSMC pair a distance d apart is sent off in a random direction.  Momentum and energy are kept, but the
  pair's own spin mu d x g is erased, always in the sense that opposes the rotation.  Every run so far has this.
* So these runs do NOT test the Balsara switch in a collapse: there is no disk for it to act on.
* Candidate fix (not implemented): after the collisions of a cell, give its particles back the lost angular momentum as
  a rigid rotation d_omega = I^-1 dL about the cell's centre of mass, then rescale the random velocities to keep the
  energy (the standard correction in multi-particle collision methods).  Opt-in flag; sums without float64 atomics.
  It restores the total; the too-large DSMC viscosity still moves angular momentum outwards, to be measured after it.
* The earlier notes expected SPH viscosity to be the main problem for rotation; the loss in the envelope comes first.

## --t-bg 10 with the default cloud: it evaporates (14 Dec)
* runs/t10_100k_frozen and _equilibrium (--h2-spin): rho_c rose from 1.2e-18 to only ~1.55e-18, then the cloud spread and
  every particle left the box.  Nothing learned about the H2 option.
* Reason: a Bonnor-Ebert sphere is held together by outside pressure; ours sits in vacuum.  At T_bg 2.7 K it collapses
  because the gas cools to ~4 K.  Options: a denser start (preset arg overdensity; 1.355 gives 7500 AU as in run067) or an
  outside pressure.  A run should also stop by itself when no particles are left.

## 10 K cloud with overdensity 1.355: collapses, and --h2-spin equilibrium matches run067 (14 Dec, GTX 1050)
* runs/t10_od1.355_frozen and _equilibrium: 100k, --t-bg 10, --preset-args '{"overdensity": 1.355}' (R 7498 AU, as
  run067), recommended flags, one run each (same seed).  Both stopped on time in the first core: rho_c 4.1e-9 / 4.0e-9,
  T_c 1017 / 736 K, t 155,424 / 153,660 yr, 13 levels, ~1.5 h each.
| rho_c | run067 T_c | their 10 K family | frozen 3:1 | equilibrium |
|---|---|---|---|---|
| 1e-16 | 10.1 K | 10-10 | -8% | -10% |
| 1e-14 | 11.2 | 11-12 | +4% | +3% |
| 1e-13 | 13.1 | 13-17 | - | +28% |
| 1e-12 | 25.1 | 24-37 | - | +28% |
| 1e-11 | 55.4 | 54-78 | +85% | - |
| 1e-10 | 142 | 136-227 | +83% | +18% |
| 1e-9 | 399 | 383-611 | +68% | +1% |
| 3e-9 | 646 | 618-977 | +45% | +3% |
  (- : no log line near that density.)
* So the H2 heat capacity explains the hot first core: equilibrium is inside their family from 1e-14 on, frozen is above it
  from 1e-11.  This shows we agree when we make THEIR assumption, not that real H2 follows it (see the chemistry plan).
* The cold cloud was --t-bg 2.725: at 10 K the cloud phase is within ~10%.
* Still different: mass inside 8.66 AU 0.0179 / 0.0173 M_sun at 4e-9 and growing (run067 0.0357 at its end).  Not the same
  moment, so not settled; needs a run to the second core.
* Etot is +2.79e42 erg here because the box is filled with 10 K radiation (Erad 3.50e42; at 2.7 K ~180x less for the
  same box).  Change over the run -4.7e39 / -4.2e39 erg, ~0.1% of the final |Egrav|.
* For a regular 500k run: these settings.

## Energy step on resume (found 14 Dec, open)
* Resuming a rotating 100k run from ckpt 6860 gave Etot -3.4718e41 where the original had -3.4691e41 at the same time (0.08%).
  Suspected: the grids are rebuilt and the measured Egrav shifts.  Not confirmed.

## --coll-angmom and --pair-fix (14 Dec; tools/t_collam.py, t_angmom.py COLLAM=1 PAIRFIX=1)
* Per cell after its collisions: omega = I^-1 L_before; u' = v - v_cm - omega_after x r; v = v_cm + omega x r + s u'.
  K + E_int - E_rot is what u' and e may hold.
* Three ways to share that energy were tried (e_int / equilibrium at 2.5 / 5 / 10 / 20 particles per cell, 600 K):
  all from u' 0.81 / 0.96 / 0.995 / 0.995; in proportion 0.91 / 0.97 / 0.993 / 1.001; by degrees of freedom
  0.89 / 0.988 / 1.004 / 0.999.  Built: degrees of freedom from 4 particles on, in proportion below: 0.93 / 0.989 / 1.001 / 0.998.
* Cloud, 80 big steps: beta 0.5 -2.59 -> -0.004% per 10,000 yr; beta 0.005 -0.002%.
  Particles in cells of 1 / 2-4 / 5-7 / >= 8: 10 / 39 / 23 / 29%.  The bias acts only where the internal modes are active.
* Not restored: the spin inside a cell when kinetic pressure switches on (kp_switch: v = cell mean); not measured.
* --pair-fix: the stale pairs may also be the cause of the unexplained large corrections of --exact-rounding (a particle in two
  pairs at once breaks the pair-energy guard).  A guess, not tested.
* Seen in passing: the DSMC velocities are not quite Maxwellian once internal modes are active (4th moment 3.3 instead of 3,
  flag on or off).  Likely the Larsen-Borgnakke draw uses coefficients per gram (sum ~0.5) instead of half the degrees of freedom
  (beta_rv): right means, too wide a scatter.  Pressure and temperature use second moments only.  Not changed.

## Rotating collapses with --coll-angmom and --pair-fix: the total is kept, the inner gas still loses its spin (14 Dec; t_spin.py, t_rot.py)
* 100k, beta 0.005, 1.5 h each: rot005_fix (old cloud, Balsara on), rot005_t10_bal_on / _off (10 K, overdensity 1.355, H2 equilibrium).
* **Total Lz: fixed.**  Change since the first snapshot / carried off by escaped gas (estimate) / rest:
  before (rot005_100k_bal_on) -29.0 / -4.3 / -24.8%; rot005_fix -3.1 / -2.8 / -0.3%; 10 K on -7.5 / -7.3 / -0.2%, off -7.9 / -7.4 / -0.5%.
  (t_rot's "change" compares with the bulk rotation of the preset; the random thermal motions add -1.4% to it at t = 0.)
* **Inner gas: not fixed.**  <j_z> by mass shell [AU km/s], cloud's rotation law -> first core:
  | mass | old cloud | before | rot005_fix | 10 K cloud | on | off |
  |---|---|---|---|---|---|---|
  | 0-1% | 2.0 | -0.14 | 0.17 | 1.8 | 0.10 | 0.11 |
  | 1-2% | 4.5 | 0.13 | 0.66 | 4.0 | 0.25 | 0.17 |
  | 2-10% | 12.0 | 0.30 | 4.4 | 10.8 | 3.5 | 4.4 |
  | 10-25% | 28.8 | 4.7 | 17.6 | 26.0 | 17.6 | 16.1 |
  | 25-50% | 62 | 26 | 59 | 56 | 54 | 53 |
  Without friction, magnetic fields or spiral arms each shell should roughly keep its own.  The first core has ~10x too little,
  so no disk: v_phi 0.05-0.09 of circular, c/a 0.9-0.97.
* Likely cause: the DSMC viscosity (partners up to a cell apart), same origin as the artificial conduction.  Not proven.  Cells
  follow the Jeans length, so 500k particles are not expected to cure it (not tested).
* At 100k the thermal motions also give the innermost shells a random <j_z> of +-3 to 5 at the start, more than their rotation.
* **Balsara on/off: no verdict.**  At rho_c 2e-9: <j> 0.12 / 0.13, v_phi 0.046 / 0.052 of circular, c/a both ~0.95.  One run each,
  and the spin is gone before the gas reaches the SPH region.  It needs a core that rotates.
* So a rotating 500k run on a rented 5090 is not worth it yet.
* Tested: runs/rot005_t10_sphall, particle pressure from the start (--kinetic-pressure 1e-21 --kp-split 0, Balsara on, 2.5 h).
  Only ~53% of the particles are in that mode all run (the rest stay DSMC).
  - Shells 0-1 / 1-2 / 2-10 / 10-25%: cloud 1.8 / 4.0 / 10.8 / 26.0 -> 12,600 yr later -0.03 / 0.7 / 7.4 / 21.4 -> first core
    0.34 / 1.34 / 6.4 / 21.6.  The big drop happens at switch-on (kp_switch: bulk velocity = cell mean, which also erases the
    thermal noise), then the shells keep their spin within the noise until rho_c ~1e-16; the innermost 1% halves in the collapse.
  - First core: <j> 0.37-0.46 (DSMC runs 0.12-0.24), v_phi 0.05-0.16 of circular, c/a 0.86-0.95, E_rot/|E_grav| 0.009.  Better,
    still ~5x short of the cloud's rotation law for that mass; no disk.
  - Total Lz: rest +0.3 to +0.6% (escaped gas -2.9%).
  - NOT the same collapse: first core at 124,600 yr instead of ~162,000; Etot fell 5.5e39 erg from rho_c 1e-15 to 5e-10 (10x the DSMC
    runs); 1969 particles above 1e-12 (no kp split) against ~11,000.  Causes not looked into.
  - Next, if this route is taken: keep the cell's rigid rotation at switch-on (kp_switch), and find why the collapse is faster
    and the energy falls.

## The collapse time: the DSMC clouds are ~45% late; particle pressure in the whole cloud (30 Dec; t_collapse1d.py, t_kpspin.py)
* **Corrects the section above**: rot005_t10_sphall was not the wrong one.  Independent 1-D calculation of the same cloud (Lagrangian shells,
  no rotation, the run's own temperatures by shell and time), time to rho_c 1e-14 [yr]:
  | run | simulation | 1-D |
  |---|---|---|
  | t10_od1.355_equilibrium / frozen (DSMC, no rotation) | 152,577 / 154,502 | 108,282 / 108,836 |
  | rot005_t10_bal_on / off (DSMC) | 161,086 / 159,899 | 108,848 / 108,577 |
  | rot005_t10_sphall (half the gas in the mode) | 123,760 | 139,170 |
  1-D checks: 300 / 600 shells 103,169 / 103,062; outside pressure or vacuum the same; 9 / 10 / 11 / 12 K: 89,939 / 103,062 / 122,333 / 169,943.
* So the usual setup (DSMC envelope) holds the cloud up too long.  Not caused by --coll-angmom or rotation.  Likely the same cell-sized
  viscosity that spreads the spin; not proven.  It affects every run so far with a DSMC envelope, incl. the planned regular 500k run.
* "Etot fell 10x faster" was wrong too: over the same density range (1e-15 to 4e-10) it is 4.9e39 against 2.6e39 erg, ~2x.
* Why only ~53% were in the mode: 2h could not exceed one coarsest cell (375 AU), so thin gas found < 16 neighbours.
* Built (opt-in): --kp-spin, --sph-reach, --kp-split-rho (CHANGELOG 30 Dec).
* **Two collapses with them** (runs/rot005_spin_bal_on, _off: 100k, beta 0.005, 10 K, overdensity 1.355, --kinetic-pressure 1e-21
  --kp-spin on --sph-reach 4 --kp-split-rho 1e-13 + speed flags; 2.5 h each on the 1050; one run per setting, so small
  differences prove nothing):
  | | Balsara on | off |
  |---|---|---|
  | rho_c 1e-14 at [yr]; 1-D with the run's own T | 120,532; 116,399 (+3.5%) | 123,145; 116,761 (+5.5%) |
  | last rho_c, T_c; mass above 1e-12 | 2.6e-10, 247 K; 0.0099 | 3.3e-10, 285 K; 0.0116 M_sun |
  | <j> of mass shells 0-1 / 1-2 / 2-10 / 10-25%, end (start 1.78 / 4.04 / 10.8 / 26.0) | 0.94 / 2.95 / 9.9 / 25.7 | 0.85 / 2.78 / 9.7 / 25.6 |
  | core of 0.0090-0.0099 M_sun: <j>, v_phi/circular, c/a | 0.92, 0.31, 0.80 | 0.89, 0.29, 0.85 |
  | total Lz; carried off by escaped gas (estimate); rest | -4.6%; -5.4%; +0.7% | -7.6%; -4.8%; -2.8% |
  | Etot from rho_c 1e-15 to the end | -2.6e39 erg | -4.0e39 erg |
  DSMC envelope, for comparison: shells 0.10 / 0.25 / 3.5 / 17.6, core <j> 0.12-0.24.
* Reading: the spread of spin through the infalling gas is mostly gone; the innermost 1% still loses about half its spin (1.78 -> 0.94),
  partly before the core forms (1.40 at rho_c 2e-15).  **No disk**: a flattened first core at ~0.3 of circular speed (~10% rotational support).
* Why no disk yet: r_c = j^2 / (G M_inside) if spin is kept: ~2 AU for the 2-10% shell, ~4 for 10-25%, ~10 for 25-50%, against a core
  of R90 ~5 AU.  Gas that could orbit outside the core arrives after ~0.25 M_sun has fallen in: thousands of years at ~5e-5 M_sun/yr,
  and the run does ~45 yr/h.  So beta 0.005 needs the sink; a faster-rotating cloud (r_c grows as beta) may show one at the first core.
* Not done: larger beta; a non-rotating collapse with these flags; repeats; speed and memory at 500k; the second core.

## Star model inside the sink: 1D shells + quadrupole, 2D only if it spins very fast (plan, 14 Dec, changed 29 Dec, nothing implemented)
**Changed 29 Dec (owner): the main model is 1D plus a quadrupole**, f = f0(r) + f20(r) (3 cos^2 th - 1)/2 + f22(r) sin^2 th cos 2 phi.
* f0: the 1D star below.  f20: flattening by spin and the phi-free part of a tide.  f22: the two tidal bulges (section "Tides", 3).
  For steady rotation the centrifugal push is a round part (goes into f0) plus exactly the f20 shape, so spin and tides use the same
  equation in r (Clairaut-Radau): nearly the cost of plain 1D (estimate).
* Lost against 2D: strong flattening, spin varying with latitude, circulation between pole and equator (recipe only), narrow
  features such as gas landing in a band at the equator.  Convection loses nothing (a recipe in both).
* Error in shape ~ flattening squared (order of magnitude, not tested): spin 10% of break-up negligible, 30% ~0.3%, 50% ~1-2%, >= 80% fails.
* Go 2D only above ~50% of break-up, or if spin varying with latitude is itself the question.  Near contact: 3D.
* Tests: slow-rotation flattening and k2 of n = 1 and n = 1.5 polytropes against published values; zero spin and no companion gives
  the 1D star unchanged.
Idea (owner): use an equation of state for pressure and temperature inside the star, but let composition and nuclear energy
come from reactions tracked in each shell.  Needs the sink particle first.  This is the realistic route to fusion: the 3D
particles cannot follow a star for millions of years.
* **Departure from the emergent-pressure rule**, stated and limited to the inside of the sink: the form of the pressure law is
  imposed, P = sum n_i kT + a T^4 / 3 + electron degeneracy.  The n_i come from the reactions, so splitting H2, ionising H
  and fusion change P by themselves.  The 3D gas outside stays as it is.
* Each shell (a few hundred): mass, radius, energy, species (H2, H, H+, e-, D, 3He, 4He, Li, ...; ~20).
  Structure dP/dm = -G m / (4 pi r^4), heat by light and convection, solved implicitly (long steps).
* Reactions: rate = n1 n2 <sigma v> (halved for identical nuclei), <sigma v> from Maxwell speeds and tunnelling with measured
  or calculated S(E).  Expected numbers, not dice (a shell holds ~1e54 particles).  Fast reactions (H2 splitting, ionisation)
  as a balance.  No ignition switch: D at ~1e6 K (8.8e-13 J each), Li ~2.5-3e6 K, H ~1e7 K (4.3e-12 J per 4He, part of it
  lost as neutrinos).
* Convection: where grad_actual > grad_adiabatic; flux by mixing-length theory, alpha ~1.5-2 (an input; matters mostly in the
  outer layers); mixes the composition.  Rotation: one spin rate per shell, slightly flattened shells, fed by the sink.
* Other inputs: opacity tables, heat brought in by the arriving gas, transport of angular momentum between shells.
* What it needs from the sink: mass, momentum, energy, angular momentum AND composition of what falls in.
  What it gives back: luminosity, radius.
* Cost (estimate, not measured): ms to tens of ms per step on the CPU vs ~800 ms per 3D substep (100k, GTX 1050).  The 3D
  part covers ~1e5 yr, steady H fusion takes ~30-50 Myr: the star continues alone after the 3D run.
* Stages, each opt-in: (a) sink storing all of the above; (b) structure + equation of state + convection, checked against
  an n = 1.5 polytrope and published young-star tracks; (c) D fusion; (d) H chain, checked against a solar model (energy
  books must close in every stage); (e) rotation per shell with the f20 term; (f) f22 and the tidal torque, once there are several sinks.
* **2D later, only if needed:** axisymmetric balance grad P = -rho grad Phi + rho Omega^2 s with 2D gravity on a grid fitted to
  the surface (as ESTER, which was built mainly for heavier stars).  More accurate for a fast spinner, not for convection: it
  still needs the recipe and a law for Omega(r, theta).  Guess: seconds to minutes per step, much harder to write.
  Flattening ~ half the square of spin / break-up spin: 10% -> ~0.5%, 30% -> ~5%, 50% -> ~12%.  Decide when the sink has
  measured the angular momentum: above ~50% of break-up, go 2D (was ~30-50% before the quadrupole).  Equation of state, reactions, opacities and
  convection carry over from 1D.
* Not for long times: a 2D model that follows the gas flow (steps of ~1 minute; 2D swirls merge into too-strong rolls).
* Excited levels of H and H2 (3D gas, runs without a sink): a lookup table in T and density, almost free; not needed outside a
  sink.  Light in separate spectral lines: about one more radiation solve per band (that solve is ~64% of a run) - avoid.

## Tides: several sinks, outside tidal field, tides on the star (plan, 29 Dec, nothing implemented; owner: after the sink particle)
* Now: tides between gas inside the box come with the gravity.  Missing: masses outside the box (gravity is isolated), full
  resolution at a second centre (one chain of boxes), a trustworthy tidal spin-up (needs the right friction; ours is likely too strong).
1. **Several sinks.**  The sink proposal has one (D1).  Needs: creation at any peak that meets D1 outside existing sinks; every sink
   acts directly on every particle and on every other sink (D5), time-step limit from sink pairs too; a rule for close pairs
   (merge or keep, energy booked); a list of sinks in checkpoints, snapshots and log.  Write the first sink as a list of length one.
   A second sink away from the densest peak only gets the coarse boxes: r_acc must span ~4 of ITS cells, until boxes branch.
   Tests: two sinks on a circular and an eccentric orbit (energy, angular momentum, period); two sinks plus gas: totals kept.
2. **Outside tidal field** (opt-in): mass M, distance d, direction n (fixed first, on an orbit later).
   a = (G M / d^3) (3 (x . n) n - x), potential -(G M / d^3) (3 (x . n)^2 - x^2) / 2, x from the cloud's centre of mass.  In the kick, with
   the potential in the energy ledger; no float64 atomics.  A field that changes with time does work on the gas: book it.
   Valid for d much larger than the cloud.  Angular momentum is then NOT conserved (real torque): book it for t_spin / t_angmom.
   Tests: free particles against the exact solution (cosh along n, cos across); M = 0 gives unchanged results; Etot flat with the
   field fixed.  Size for our cloud (R 7500 AU, equal mass): tide / own gravity ~2 (R/d)^3 = 10% at 20,000 AU, 25% at 15,000 AU.
3. **Tides on the star itself**, with the star model; only matters within ~10 stellar radii.  Companion in the equatorial plane:
   Phi = -(G M r^2 / d^3) [ (3/4 sin^2 th - 1/2) + 3/4 sin^2 th cos 2(phi - phi_M) ].
   The first part has no phi: it goes into a 2D (r, theta) star directly.  The second (the bulge facing the companion, and all of
   the torque) cannot.  Add it as a small correction: Love number k2 from the star's density profile (Clairaut-Radau equation;
   ~0.29 for a fully convective star), torque (3/2) k2 G M^2 R^5 / d^6 sin(2 lag), taken from the orbit and given to the spin.
   The lag needs a friction recipe (convective turbulence), an input.  Works with the 1D star too: tides alone are no reason for 2D.
   Fails near contact (bulge no longer small, mass transfer): that needs 3D.

## Clouds with other starting compositions (plan, 14 Dec, nothing implemented; owner: after the sink particle)
* Now: Z scales dust, line cooling and opacity; it is stored in config.json (0.02) but has no run flag, only the preset
  "primordial" sets it (to 0).  X = 0.70, Y = 0.28 are built in (constants.py).  Single elements are not tracked.
* Steps, in this order:
  1. --metallicity flag, and X, Y as run settings (new runs only, stored in the config).  The mean particle mass 2.33 m_H is
     written out in presets.py, grid.py, hierarchy.py, dsmc.py, microphysics.py and run.py: compute it from X, Y, Z.
     Tests: the default mix gives unchanged results; t_eq with another X, Y keeps Etot flat.  First use: the same cloud at Z / 10.
  2. Composition per particle (C, O, D, ...), together with the CO / ion chemistry; the sink adds it up and hands it to the star
     model (D: length of the D-fusion phase; He: luminosity; CNO: fusion above ~1.3 M_sun; Z: opacity, so its tables must
     cover each mix).
  3. H2 line cooling, only if the first stars (Z = 0) are wanted.  The preset "primordial" is not valid without it; those clouds
     also start mostly atomic, with H2 forming on the way.
* Range: about Z / 10 to 3 Z should be usable after step 1 (cooling and dust simply proportional to Z, an approximation; the range
  is a judgement, not tested).  Much lower Z needs step 2.
