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
losses).  From the switch-on of kinetic pressure (t~160,590 yr, rho 7e-14) Etot ROSE to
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
