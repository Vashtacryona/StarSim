# CLAUDE.md - handover for Claude Code sessions on starsim

Read this first, then **PRINCIPLES.md** (the owner's rules - binding), **CHANGELOG.md**
(every change, why, how it was checked) and **NEXT_STEPS.md** (dated research notes with
the numbers behind each decision).  This project was developed in a long claude.ai
conversation until 1 Dec 2026; this file carries over what that conversation knew.

## The owner and how to work with them

* Goal: a physically faithful simulation of a collapsing cloud - first hydrostatic core,
  second collapse, protostar, eventually fusion.  Real units everywhere.
* **Pressure must be emergent** (from particle motions/collisions, no imposed equation of
  state; quantum-mechanical pressure such as degeneracy is the only exception).  Any
  method that departs from this must say exactly how (see "Pressure modes" below).
* **New solvers and speed-ups are opt-in flags**, off by default until validated on this
  GPU.  The old behaviour stays available for comparison.
* **Test before recommending**, with tests that can fail; record the result.
* **Be honest**: report failures, CPU-only checks, and earlier explanations that turned
  out wrong.  The owner values this more than optimism.
* **New GPU code must avoid float64 atomic adds** (owner, 5 Dec; PRINCIPLES.md rule 8):
  slow on RTX 40xx/50xx/H100 with Taichi 1.7.4.  Check the compiled PTX for
  `atom.add.f64` (tools/t_ptx.py shows how); old code still has ~70 such sums.
* For every change: a CHANGELOG.md entry (what / why / check / status), notes with
  numbers in NEXT_STEPS.md for anything investigative, then suggest a git commit.
* The owner often leaves work running overnight ("I'm going to sleep") and expects
  finished, tested work and a clear summary in the morning.  Never leave half-finished
  code in starsim/ - a run that is started or resumed loads whatever is on disk (a run
  already going keeps the code it started with).
* The owner asks physics questions and likes explanations with equations when asked.
  Other AI reviews (e.g. Gemini) are sometimes brought in: check their claims against the
  code and say what is right and what is not.

## Machine

* Windows, PowerShell, NVIDIA GTX 1050 (CUDA, limited memory: don't run a test and a
  500k-particle run at the same time).  Project: D:\starsim_project, venv: `.venv`.
* `.venv\Scripts\activate`, then `python -m starsim.run ...`.  Taichi 1.7.4.
* New computer: SETUP.md + requirements.txt (pinned, tested 3 Dec).  .venv cannot be copied
  (it points at the local Python 3.12 install); Python 3.12 must be installed there.
* Git repo with .gitignore excluding runs/, .venv/, *.npz, *.ssnp (data stays local).

## Running

* New run: `python -m starsim.run --out runs\NAME`.  Since 4 Dec (owner's decision) the
  defaults for a NEW run are the recommended setup: 500k particles, kinetic pressure above
  1e-13 with SPH (--kp-split 0.0625, --sph-nlist on), cfl 0.25, ff-frac 0.0167, 20 levels,
  --refine-jeans 16, --grav-stencil 4, --fast-radiation, --rad-rtol 1e-4.  The old
  behaviour stays available by flag (--kinetic-pressure 0, --kp-method mesh, --grav-stencil
  2, --refine-jeans 8, --fast-radiation off, --cfl 0.3 ...).
* Resume: `python -m starsim.run --resume runs\NAME` (settings are stored in the run's
  config.json, and a run started before 4 Dec keeps its old settings - its missing keys
  mean the old defaults; `--cfl`, `--ff-frac`, `--jeans-particles`, `--max-split`,
  `--kp-method`, `--grav-stencil`, `--refine-jeans`, `--fast-radiation` can be changed on
  resume and are then kept).  Keys while running: p pause, s snapshot, q save and quit.
* Checkpoints: runs\NAME\checkpoints\ckpt_<step>.npz, **only the last three are kept**
  (copy one aside if you need a restart point, e.g. just before kinetic pressure starts).
* Snapshots: runs\NAME\snapshots\snap_*.ssnp (u32 length + JSON header + arrays; reader
  pattern in tools/t_jets.py / the viewer).  `python -m starsim.plot_run runs\NAME`.
* Log lines: t, t/t_ff, yr per hour, rho_c, T_c, levels, n, Etot; then "kinetic pressure:
  N particles, energy correction ..." and, past 1e-12 g/cm^3, a "first core" line
  (M, R90, infall/free-fall, dM/dt, T_c/reference with T_ref = 8 (1 + (rho/1e-13)^0.4) K).
* Etot already adds back line cooling, escaping light (including dust emission from thin
  levels), mass loss and cosmic-ray input, so any change in it is numerical.  Expected
  for the 500k Bonnor-Ebert run: a slow fall of ~-4e35 to -1e36 erg per substep all run
  (-3.483e41 -> -3.51e41 by switch-on, ~-3.56e41 at rho_c 3e-10 in be_500k_sph2), i.e.
  ~2e-3 |Egrav| overall.  A rise, or a sudden step, means an energy error.
* T_c/reference in the log assumes gamma = 7/5; below ~150 K the code's H2 has gamma ~5/3
  (rotation frozen), so the ratio rises to ~2 in a correct first core.  Judge the core
  temperature against the adiabat with the code's own gamma(T) instead (NEXT_STEPS.md,
  be_500k_sph2).

## Tests (tools/)

Run from the project root; all take `STARSIM_ARCH=cuda` to use the GPU (default cpu):
`$env:STARSIM_ARCH="cuda"; python tools\t_eq.py 60`
* t_eq.py NBIG - Bonnor-Ebert sphere with no cooling/cosmic rays/dust coupling: Etot must
  stay flat.  env KR = kinetic-pressure threshold (1.03e-18: ~1000 of 20000 particles
  inside, tests the edge of the region; 1e-21: all), NP = particles.  Prints the parts
  of the energy correction.
* t_grid.py {static|contact|blast} n N levels - pressure tests without gravity.
  env KPSCHEME=0 (grid) / 1 (grid, checked) / 2 (SPH), DTF time-step factor, R0, CON,
  BOXC=1 centred fine box, NPRINT.  static: energy + grid-imprint measures; contact:
  dense ball in pressure balance, isotropy at its surface; blast: isotropy.
* t_self.py - force of a single particle on itself (grid schemes).
* t_jets.py NBIG - from a checkpoint of a run in the core phase: energy per big step and
  axis-vs-diagonal jet measures.  env CKPT_RUN (run folder with config.json), CKPT_FILE,
  KPM=mesh|sph, CFLX (scales cfl and ff_frac).  Originally used ckpt_00018448 of the first
  kinetic-pressure GPU run (not in this folder under that name - point CKPT_RUN/CKPT_FILE
  at a real checkpoint).
* t_probe.py - time-step limits and smoothing lengths after one SPH evaluation.
* t_core.py NBIG - from a first-core checkpoint with SPH kinetic pressure (default: latest
  in runs\be_500k_sph2_keep): viscous vs P dV heating by radius, axis-jet measure, then
  NBIG big steps with dEtot, kp_fix and its parts kp_Rp.  env CKPT_RUN, CKPT_FILE, CFLX.
* t_estage.py NBIG - energy ledger by stage of advance() from a checkpoint (what each
  stage changes, minus gravity work, vs what it books in kp_R).  env EXACTROUND,
  GRAV_SPLIT, SPH_NLIST, FASTRAD, RADRTOL.  ~6 min per big step at ckpt 31371.
* t_stencil.py (CPU, ~1 min) - energy consistency of difference stencils with CIC (env MODE=
  random|axis|node): CD2 1 - u^2/6, CD4 1 - O(u^4).
* t_gpair.py, t_gravb.py, t_core.py take env GRAV_LEVELS=sum|sum-gradient (--grav-levels);
  t_core.py also prints momentum |sum m v|/sum m|v| and the core centre of mass per big step.
* t_gravb.py env NADD: add that many levels on the core first (refinement test, B2);
  t_core.py env REFINE_JEANS (cells per Jeans length, default 8).
* t_gpair.py - reciprocity of the nested gravity between two particles (same level vs across
  a boundary; env NPAIR, GRAV_SPLIT; ~0.8 s per pair on the GPU).
* t_gravb.py - gravity alone from a checkpoint (default: latest in _keep): net force,
  mesh vs direct sum by distance to box faces, and work of the mesh force vs change of
  the booked Egrav along frozen straight paths (the Etot-drift test; ~10 min GPU).
  env PARTS (C, D), T, NT.
* t_nlist.py - --sph-nlist check: same state, cell search twice vs list; PASS if the
  list differs from the cell search no more than the cell search from itself.
* t_mem.py NADD - GPU memory per new level from a checkpoint (env NADV big steps first,
  MEMFRAC); t_radpack.py - packed radiation sizing/rebuild: same results, memory freed.
* t_core.py, t_speed.py, t_grid.py take env SPH_NLIST=1; t_core.py also SPH_RELAX,
  RADEVERY, CFLX, EXACTROUND, FRESHGRAV, ONERUNG=1 (every particle on the finest rung).
* PowerShell `*>` writes UTF-16 files: read them with `iconv -f UTF-16` in bash.
* t_radfuse.py - packed solver options (--rad-fused, --rad-precond mg) against the original
  from one state: round-off check at 1e-6, accuracy vs a converged reference, speed
  (env RADRTOL, MG, VARIANTS, STAGE1, NREP).  bench_gpu.py takes RADFUSED=1, RADPREC=mg.
* t_radcmp.py - radiation step from one state: default solver twice and packed
  (--fast-radiation) several times, then both at tolerances 1e-3/1e-4/1e-5 against a
  1e-6 reference.  t_radop.py - both solvers' operators and CG reductions compared.
* python -m starsim.radbench RUN --compare - packed vs default (agreement judged on
  converged solves).
* GPU portability (6 Dec): t_reduce.py (speed of each way of writing a grid sum, incl. the
  tree sum), t_ptx.py (PTX target + f64 atomic of one kernel), t_ptxscan.py (one big step,
  every compiled kernel: which use f64 atomics; PASS if the radiation CG has none; env
  RADSUMS, KICKSUMS), t_radsums.py (--rad-sums tree vs original: round-off, accuracy vs a converged
  reference, speed).  t_gpumode.py OPTS takes name=value (OPTS=rad_sums=tree).
* t_speed.py NBIG - from a checkpoint: time-step limits per level, profile per substep
  (SPH stages timed separately), SPH candidates scanned per particle.  NBIG=0: just the
  tables (~1 min).  Never profile with `--resume` on a folder whose checkpoints you
  want to keep: a resumed run keeps only its newest three.
* Quadrants (Taichi fork, LLVM 22; 6 Dec, test only; .venv-qd): t_quadrants.py (feature probe,
  either library; PTX=1 dumps target/atomics), qd_shim.py (run any script or `-m starsim.run`
  under Quadrants unchanged; GTX 1050 runtime work-around), t_qdstep.py (big steps from a
  checkpoint, default CPU).  Quadrants cannot run on the 1050 GPU (atomic adds do not compile
  for sm_61); CPU agrees with Taichi to round-off.  NEXT_STEPS "Quadrants".
* Vulkan (6 Dec, test only): t_vkops.py CASE (one kernel type per process); t_quadrants.py
  and t_qdstep.py take STARSIM_ARCH=vulkan.  On this laptop set
  DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1=1 (else Taichi silently falls back to the CPU);
  TI_VISIBLE_DEVICE 0 = GTX 1050, 1 = AMD integrated GPU - **never test on the AMD GPU
  (owner, 6 Dec: it freezes the laptop)**.  starsim does not run on Vulkan
  yet (f64 atomic max, f64 log/exp/pow, cuFFT); NEXT_STEPS "Vulkan".
* bench_gpu.py, t_ptxscan.py take RADFP64=1 / RADCG64=1; t_gpumode.py OPTS=rad_fp64 or rad_cg64.
* t_drift.py (7 Dec) - --compensated-drift kernel test: NSUB drifts from a checkpoint without
  forces vs a float64 reference, error in float32 spacings (ulp); env DTS, NSUB.  t_estage.py,
  t_ptxscan.py take COMPDRIFT=1.
* t_cellscan.py (8 Dec) - --cell-scan tiled vs the original collision-cell prefix sum: bit-for-bit
  equality at 12 sizes, speed, PTX without atomics (env STARSIM_ARCH, NREP, SCANT).  bench_gpu.py takes
  COMPDRIFT=1, CELLSCAN=tiled.
* t_radlean.py (8 Dec) - --rad-lean vs the cg64 tree solver: 1e-6 round-off check, 1e-4 accuracy vs
  a multigrid reference, speed per iteration.  bench_gpu.py / t_ptxscan.py take RADLEAN=1.
* t_radextrap.py [NBIG] (8 Dec) - --rad-extrap: at every radiation step of a run, paired solves from
  the same state with and without the extrapolated start (+ 1e-6 references): iterations, accuracy.
* t_radstop.py (8 Dec) - what stops the radiation CG: per check max-rel, weighted, percentiles, worst
  cell (level, x/E_floor).  t_radatol.py - one radiation step, --rad-atol / --rad-precond poly variants
  vs an rtol 1e-7 reference (env ATOLS, POLY=1, POLYC, PATOL).  t_ptxscan.py takes RADPREC=poly.
* bench_flags.py (8 Dec) - speed of several flag sets (dec6, dec8, dec8_atol, dec8_rtol3, dec8_poly,
  dec8_prof) from the same checkpoints, one process each, table at the end; for the rented 5090 before a
  500k run.  env CKPTS (';'-separated; default the two be_500k_5090_keep checkpoints 19148 / 46051),
  VARIANTS, NBIG, OUT, DRY=1.  bench_gpu.py now also takes RADRTOL, RADATOL.
* cmp_rtol.py REF REF2 TEST... (8 Dec) - compares runs (folders with console/log) along the density
  track: T_c(rho_c), t(rho_c), Etot, yr/h; noise = REF vs REF2; verdict inside/outside the noise.
* 30 Dec: t_kpspin.py (--kp-spin, --sph-reach, --kp-split-rho: conservation, neighbours, split; PASS), t_collapse1d.py RUN... (does a run
  collapse at the right time?  1-D calculation with the run's own temperatures; CPU).  t_ptxscan.py takes KPSPIN=1.
* Rotation (13-14 Dec): t_balsara.py (--sph-balsara: exact flows, shock, gas ring; env PARTS), t_rot.py RUN (rotation of a
  checkpoint's core; CPU), t_angmom.py NBIG (Lz ledger by stage; env BETA, CKPT; COLLAM=1 PAIRFIX=1:
  PASS; without: FAIL, ~2.5% of Lz lost per 10,000 yr), t_collam.py (--coll-angmom, --pair-fix: conservation per cell, equilibrium,
  pairing), t_spin.py ledger|shells|core RUN_NAME (Lz from snapshots; CPU).
* t_h2.py {frozen|equilibrium} - --h2-spin: slow compression vs isentropes.  cmp_vaytet.py RUN... - T_c(rho_c) against the 1-D
  collapses of Vaytet & Haugboelle 2017 (data in runs/ref_vaytet2017).
* Older: t_cond.py (heat conduction of a hot ball), t_kp3d.py, t_kpgrad.py, t_kpdiag.py,
  t_track.py, t_eleak.py, t_eops.py, proto_kp.py (1-D prototype).  Some point at run
  folders from the original sandbox (runs/be3, runs/kpgpu).

## Code map (starsim/)

* run.py - CLI, Simulation (advance = one big step with hierarchical time steps),
  diagnostics, checkpoints/snapshots, `_kp_energy_fix` (global energy correction).
* dsmc.py - class Gas: particle fields; DSMC collisions (Larsen-Borgnakke internal
  energy, chemistry: H2 dissociation, ionisation); splitting; kinetic-pressure
  switch/collide (`kp_switch`, `kp_switch_fix`, `kp_collide`).
* grid.py - class Mesh (one refinement level, N^3 cells): deposits, statistics cells,
  gravity field, radiation coupling, `kick_rung` (gravity + pressure kicks and their
  energy bookkeeping), the grid kinetic-pressure kernels.
* hierarchy.py - nested levels, refinement/moving boxes, per-level time steps (incl. the
  SPH Courant limit), `kp_forces`, `collide_levels`.
* sph.py - KPSPH: neighbour lists on the nested grids, density with adaptive h
  (Wendland C2, ~64 neighbours, grad-h factor), pair pressure forces, P dV heating, pair
  viscosity, signal speeds.
* microphysics.py, radpack.py / mg.py (FLD radiation, multigrid), presets.py,
  eoslab.py (emergent EOS check), plot_run.py, viewer/ (WebGL viewer).
* Taichi pitfalls met here: a `for` loop nested inside an `if` at the top of a kernel
  runs serially (one GPU thread) - keep parallel loops at the top level; fields created
  after kernels compile are fine, but don't swap a field attribute a compiled kernel uses;
  a field attribute and a method with the same name collide silently.

## Pressure modes (the central open topic)

1. Default: pure DSMC - particles stream with their full velocity and collide in
   statistics cells.  Fully emergent, but collision partners up to a cell apart conduct
   heat (diffusivity ~ dx^2/dt), so a compressing core stays too cool and the second
   collapse would start early.  More particles does not fix it (time grows ~N^0.2).
2. `--kinetic-pressure [RHO]` (above 1e-13 g/cm^3 by default): each particle has a bulk
   velocity v (moves it) and a random velocity w (does not); pressure = momentum flux
   of the random motions, P = rho <w w>.  Removes the artificial conduction.
   * `--kp-method mesh` (original): measured on the grids.  Imprints the grid (axis jets,
     energy drift).  Kept for comparison only.
   * `--kp-method mesh-checked`: test only.
   * `--kp-method sph` (experimental, current): measured among ~64 neighbours, pair forces.
     `--sph-nlist on`: same results, neighbour search once per evaluation (faster).
     Without gravity: energy 1e-7, no grid pattern.  With gravity: validated on the GPU
     through the first core (be_500k_sph2, 2 Dec): no energy rise, no axis jets.
   Switch-on: a particle's velocity is split into the cell's mean flow and the cell's
   thermal speed; energy differences go back to the newcomers (kp_switch_fix).
   Global correction (`kp_R` -> "energy correction" in the log) should now stay small.

## Current status (2 Dec 2026, night)

* be_500k_sph2 ran 12 h to rho_c 2.9e-10, T_c 403 K (first core 1.34e-2 M_sun, 3.2 AU).
  The 1 Dec SPH fixes work on the GPU: no Etot rise, correction ~1e-4 per big step,
  no axis jets, viscous heating <1% inside 2 AU, T_c at or below the code's own adiabat.
  Results in NEXT_STEPS.md ("Second GPU run ...").  Restart checkpoints (switch-on,
  early core, 1e-11, final) in runs\be_500k_sph2_keep; aborted first attempt in
  runs\be_500k_sph2_abort1.  Resume with `--resume runs\be_500k_sph2`.
* Night of 2 Dec: continued 4.1 h with the recommended command to rho_c 1.89e-9,
  T_c 899 K (gamma 7/5 adiabat: 875 K); stopped at ckpt 31371 (copy in _keep).
* Open: Etot falls ~6e37 erg/yr in the core phase, growing as the infall speeds up.
  3 Dec ledger (t_core, t_estage): `--exact-rounding on` (opt-in) cuts the non-gravity
  part 10x (GPU A/B, 10 big steps: rest -2.95e37 -> -2.8e36 erg/yr, same T_c/rho_c,
  same speed), but its DSMC pair-energy guard makes corrections far larger than
  expected (~1e39 erg per 2 yr, unexplained; NEXT_STEPS "Overnight 3 Dec") - not
  recommended until that is understood.  The rest is gravity, ~-1% of the gravity
  work per step: not stale potentials, not rungs (t_core ONERUNG=1), not the level
  split (--grav-split particle, opt-in), not the time step (CFLX=0.5): the mesh force is
  ~0.6-0.9% off the gradient of the booked Egrav (t_gravb C at ckpt 33146).  A force that is the exact
  gradient of each particle's own Egrav term was tried (t_gravb FORCE=grad) and made
  everything worse; likely cause now: asymmetric coupling between levels (NEXT_STEPS
  "Gravity: exact-gradient force tried and rejected", with the options).  Confirmed 3 Dec by
  tools/t_gpair.py (pairs across a level boundary: force asymmetry 1-20%, same level
  1e-6).  BUT the fix for that, `--grav-levels sum` (opt-in, 3 Dec afternoon: pairs
  reciprocal to 1e-7), leaves the drift unchanged, so the level coupling is NOT the cause:
  the drift is the single-level stencil (centred-difference force vs gradient of the CIC
  potential).  `--grav-levels sum-gradient` removes the energy error but compresses the core
  faster - not recommended (the "force noise" explanation was later withdrawn).
  3 Dec night: `--grav-stencil 4` (opt-in, 4th-order field): drift 2.5x smaller, interior
  energy error 28x smaller; left: the 2-cell band at box faces.  t_gravb B2 showed the mesh
  gravity is 4-12% too weak inside ~2 AU of the first core (CD4 less so), and with CD4 the
  core contracts faster (rho_c +12% vs nested in 5 yr): the first core is under-resolved in
  gravity.  NEXT_STEPS "--grav-stencil 4 tested on the GPU".
  4 Dec early: refinement test (t_gravb NADD, t_core REFINE_JEANS): with CD4 the core force
  converges (deficit 8.6 -> 2.1 -> 0.5% at 12/13/14 levels) and so does the contraction
  (+11/+34/+39% in 4 yr; CD2 at 12 levels +1%).  The run's first core at 12 levels was held
  up by too-weak gravity.  Refinement stops at 14 levels (particle number: the peak test
  needs 64 particles per 2x2x2 block).  Proposed, not yet done: a --refine-jeans flag and
  resuming with --grav-stencil 4 --refine-jeans 16.  NEXT_STEPS "Refinement convergence".
  4 Dec: --refine-jeans added and the recommended settings made the new-run defaults (owner).
  Advice given: start a new run (runs\be_500k_v2) rather than continue be_500k_sph2, whose
  whole first-core history was computed with too-weak central gravity.
  4-5 Dec: fhc_100k (new defaults, 100k) went through the first core (~630 yr) and the
  second collapse to a second core (rho_c 1e-2, T_c 2.3e4 K, ~1e-3 M_sun inside 0.65 R_sun).
  Etot rose +3.7e41 erg after refinement hit the 20-level cap (second core gravity 11% too
  weak at its centre).  Following the second core runs at ~0.01 yr/h.  NEXT_STEPS "Second
  collapse in fhc_100k"; checkpoints 28838 and 40862 in runs\fhc_100k_keep.
* 5 Dec: `--rad-fused on` and `--rad-precond mg` (opt-in, packed radiation).  Both give
  the original's results (round-off / tolerance).  On the 1050: fused ~1% faster, 42% fewer
  GPU launches (for fast GPUs: measure on the rental); mg 1.7x slower in the run (fewer
  iterations but ~4x cost each) - not recommended.  NEXT_STEPS "Packed radiation: fused CG
  and multigrid tested".
* 5-6 Dec, rented GPUs (NEXT_STEPS "Rented GPUs", GPU_5090_SUMMARY.md): RTX 5090 no faster
  than the 1050 (Taichi 1.7.4 does not know sm_120: f64 atomics emulated); RTX 3090 606 ms
  per substep = 1.9x the 1050, limited by f64 atomic sums in the radiation CG (~0.6 ms each).
  --fast-gpu / --rad-fused are slower on the 3090.  6 Dec: `--rad-sums tree` (opt-in) does
  those sums without atomics: same results (t_radsums, t_gpumode C PASS), same speed on the
  1050, no f64 atomics in the CG (t_ptxscan); expected ~2x on the 3090, not yet measured.
  6 Dec evening, RTX 5090: --rad-sums tree 1158 -> 225 ms per substep (5.1x, same physics);
  Quadrants emits native sm_120 f64 atomics that are just as slow, so the hardware, not the
  compiler, was the main cause; Quadrants gives no extra speed (NEXT_STEPS "RTX 5090:
  --rad-sums tree measured").  `--kick-sums tree` (opt-in, 6 Dec night): the kick energy ledger
  (kick_rung, ~half the 5090 GPU time after --rad-sums tree) without float64 atomics; 1050:
  PTX clean, A/B PASS (7.6e-6 |Egrav|); 5090 with both flags: 119 ms per substep at 100k
  (225 with --rad-sums tree alone; 1050: 1152), 121 yr/h.  A100 measured slower than the 5090
  (389 ms, rad tree only): not worth renting for speed.
* GPU memory: the run crashed twice (3 Dec 01:15, 01:40) adding the 13th level -
  allocations above ~2.7 GB fail intermittently on this card.  The packed radiation
  solver is now sized to the thick levels (~190 MB less).  More savings listed in
  NEXT_STEPS "GPU memory".  Never edit starsim/ while a run is going (a rebuild of the
  radiation arrays recompiles every kernel from the source on disk).
* Run restarted 3 Dec 03:22 from ckpt 33146 (no --exact-rounding).
  T_c/reference in the log is the wrong yardstick (proposed replacement in NEXT_STEPS).
  Speed: ~9 simulated yr per wall hour at the end; 86% of it was the SPH neighbour
  search (NEXT_STEPS.md "Speed profile").  `--sph-nlist on` (opt-in, 2 Dec) does the
  search once per evaluation into a tuned neighbour list: exact (tools/t_nlist.py),
  SPH 10x faster.  With cfl 0.25 and the packed radiation solver the run does ~77 yr/h
  (tolerance 1e-4) or ~93 yr/h (1e-3) instead of 8.5.  Recommended to continue the run:
  `python -m starsim.run --resume runs\be_500k_sph2 --sph-nlist on --cfl 0.25 --ff-frac 0.0167 --fast-radiation --rad-rtol 1e-4`
  (`--fast-radiation` is now stored in config.json once given.)  It was
  validated on 2 Dec (agrees with the default solver to 6e-6 when both are converged);
  an earlier note calling it buggy was wrong - the default solver is itself only
  reproducible to ~0.4% at its tolerance 1e-3 (CHANGELOG 2 Dec evening).
  GPU memory with the list: ~2.4 of 3 GB.
* 7 Dec: float32 positions lost most of each short substep's drift (26-65% of components frozen
  per substep in the first core, 92% in the second core).  `--compensated-drift on` (opt-in) fixes
  it (t_drift: 0.5 ulp); second-core energy error 150x smaller (t_estage at fhc_100k 40862), small
  effect in the first-core phase.  Second-core results of fhc_100k / be_500k_5090 need re-running
  with it.  NEXT_STEPS "--compensated-drift tested".
* 8 Dec: the float32 radiation CG loses its convergence to round-off (4-8x too many iterations).
  `--rad-cg64 on` (opt-in; float64 CG vectors, float32 operator/fields; use with --rad-sums tree):
  one solve 2.5x faster and more accurate, whole run 1.92x (first core) / 2.69x (second core,
  20 levels) on the 1050 (t_gpumode PASS).  Fits there since the default solver's unused arrays
  are made on first use (Mesh.ensure_cg).  `--rad-fp64` (all radiation float64) is slower and
  larger.  Recommended: `--rad-cg64 on --rad-sums tree --compensated-drift on`.
* 8 Dec (later): profile with those flags (28838: 893 ms per substep, radiation 64%, SPH 15%,
  collisions 11%).  `--cell-scan tiled` (opt-in): the collision-cell prefix sum 72-106 -> 8-11 ms,
  identical results (t_cellscan), whole run 8-10% faster (808 ms at 28838, 22.7 yr/h).  GPU only
  (slower on the CPU).  Recommended with the flags above.  NEXT_STEPS "--cell-scan tiled".  NEXT_STEPS "Speed: the radiation CG loses its convergence to float32 round-off".
* 8 Dec (night): `--rad-lean on` (opt-in, needs --rad-cg64/--rad-fp64 + --rad-sums tree): 7% faster
  per CG iteration, same results (t_radlean PASS).  Tolerance A/B (runs/ab_rtol_a/b/c, 20 yr from
  28838): --rad-rtol 1e-3 is inside the 1e-4 run-to-run noise in T_c(rho_c) and timing, same Etot
  drift, 1.26x faster - first-core phase.  Second core (runs/ab2_rtol_*, from 40862): borderline
  (~1% T_c differences, 2.2x the noise on one measure, inside on another), only 1.10x faster ->
  keep 1e-4 there.  `--rad-extrap on` (extrapolated CG start) tried: +2% iterations, no gain - not
  recommended (the CG stops on the worst single cell).  NEXT_STEPS "--rad-extrap".
  NEXT_STEPS "--rad-lean", "Radiation tolerance A/B".
* 8 Dec (late night): the two remaining ways to cut radiation iterations tried.  `--rad-atol 0.01`
  (opt-in; looser stop only for cells at the 10 K energy floor, where the CG spent ~40% of its
  iterations): one solve 0.60x iterations at near-original accuracy; in a run 1.21x in the first
  core (rtol 1e-3: 1.27x), inside the noise, 1.00x in the second core.  `--rad-precond poly`
  (opt-in): 0.62x iterations but dearer ones, no gain - not recommended.  The CG is memory-bound:
  what is left is cost per iteration.  NEXT_STEPS "What stops the radiation CG".
* 30 Dec: **the DSMC envelope collapses ~45% too slowly** (against t_collapse1d.py; rotating or not) and spreads the spin.  Particle pressure in the
  whole cloud (`--kinetic-pressure 1e-21 --kp-spin on --sph-reach 4 --kp-split-rho 1e-13`, opt-in) is within 3.5-5.5% and keeps most of the
  spin of the infalling gas; no disk at beta 0.005 up to rho_c 3e-10.  Untested at 500k.  NEXT_STEPS "The collapse time".
* 14 Dec: **rotating runs are not valid yet** (with the DSMC envelope).  The DSMC collisions erased angular momentum (30% by the first core).
  `--coll-angmom on` (opt-in) keeps the total (0.2-0.5% over a collapse), but the innermost gas still passes ~90% of its spin
  outwards, likely DSMC viscosity (NEXT_STEPS "Rotating collapses with --coll-angmom").
  `--pair-fix on` (opt-in, proposed default): stale entries made extra collision pairs in every hierarchical-time-step run.
  --t-bg 10 with the default cloud evaporates (no outside pressure).
  With --preset-args '{"overdensity": 1.355}' it collapses, and --h2-spin equilibrium then reproduces Vaytet's run067 first core
  (+1 to +28%; frozen 3:1 +45 to +85%): NEXT_STEPS "10 K cloud".  Use both for the regular 500k run.  Order of work: NEXT_STEPS "Order of work agreed".
* Rotation (owner asked to keep this for later): be_500k_sph2 has none; real first
  cores rotate.  Problems and tests are listed in NEXT_STEPS "Rotation: to come back
  to" (SPH viscosity needs a Balsara switch; DSMC envelope viscosity; switch-on shear
  heating; mesh-gravity torques).
* Then: (a) measure whether running the internal-energy exchange at every leaf step
  matters (review item 3, CHANGELOG); (b) GPU-run t_jets/t_eq variants; (c) second
  collapse.  Later: magnetic fields - plan agreed in outline (SPMHD on the SPH particles,
  divergence cleaning, Ohmic + ambipolar diffusion from a small ionisation network,
  rotation + field initial conditions, staged tests: Brio-Wu, Alfven wave, Orszag-Tang,
  field loop, collapse).  Its first decision (SPH pressure for all gas when the field is
  on) still needs the owner's go-ahead.
