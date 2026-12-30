# Changelog

What changed, why, and how it was checked.  Newest first.  Status: **default** (on for
every run), **opt-in** (needs a flag), **test only**.  Details and numbers are in
NEXT_STEPS.md under the same dates; the owner's requirements are in PRINCIPLES.md.

## 30 Dec 2026 - `--kp-spin on`, `--sph-reach K`, `--kp-split-rho RHO` (particle pressure in the whole cloud; opt-in)

* What: --kp-spin: gas switching to the kinetic-pressure mode keeps its statistics cell's rotation (Gas.kp_keep_spin; double precision,
  no atomics); in a new run, gas that starts above the threshold starts in the mode with the cloud's own flow as bulk velocity.
  --sph-reach: neighbours up to K (1-4) coarsest cells away.  --kp-split-rho: --kp-split only above RHO.
  New tools t_kpspin.py, t_collapse1d.py.
* Why: the switch-on erased the cell's rotation; thin gas never joined the mode; --kp-split would have split the whole cloud.
* Check: t_kpspin PASS (CPU and GTX 1050): Lz lost at switch-on 0.58 / 1.56% -> 0.000%; thin gas that qualifies 4 -> 100%, density and
  neighbours equal to a direct search.  Without the flags: t_nlist PASS, t_balsara A, B PASS; C (shock) -5.0% against a limit of 5%:
  FAIL, the same on the code before this change.  New kernels: no atomics in the PTX.  t_ptxscan (whole step) not finished (> 5 min).
* Collapses (100k, two runs): time within 3.5-5.5% of the 1-D calculation (DSMC envelope ~45% late); spin of the infalling gas mostly
  kept (innermost 1% still loses half); no disk at beta 0.005.  NEXT_STEPS "The collapse time".
* Status: opt-in; not run at 500k or into the second core.

## 14 Dec 2026 - t_spin.py (test only); three rotating collapses with --coll-angmom and --pair-fix

* What: t_spin.py reads a run's snapshots: Lz ledger with the escaped gas, spin by mass shell, spin of the core over time.
* Why: does the rotation fix hold through a whole collapse?
* Check (GTX 1050, 100k): total Lz kept to 0.2-0.5% apart from escaped gas (before: 25% lost).  But the innermost 2% of the mass
  still passes ~90% of its spin outwards: first cores have ~10x too little, no disk.  Balsara on/off: no verdict.
  With particle pressure from the start (--kinetic-pressure 1e-21): core spin 2-3x better, most of the rest lost at switch-on;
  but that collapse is faster and loses more energy (unexplained).
* Status: --coll-angmom does what it should; **rotating runs still not valid**.  NEXT_STEPS "Rotating collapses with --coll-angmom".

## 14 Dec 2026 - `--coll-angmom on` (collisions keep each cell's angular momentum; opt-in)

* What: Gas.restore_cell_L: after the DSMC collisions of a cell its rigid rotation is set back to the one of before them;
  the energy goes to or from the random motions and the internal energy.  Double precision, no atomics.  New tool t_collam.py.
* Why: random-direction pair collisions lost ~2.5% of the cloud's rotation per 10,000 yr.
* Check (GTX 1050): t_collam A: cell angular momentum kept to 3e-8, momentum 3e-7, energy 1e-6 (off: -29% in one round);
  B: equilibrium within 0.3% from 10 particles per cell, internal energy 1% low at 5 and 7% low at 2.5 (known bias; about half
  of the cloud's particles are in cells of 2-7).  t_angmom: -2.59 -> -0.004% per 10,000 yr, PASS.  t_ptxscan: no f64 atomics.
* Status: opt-in.

## 14 Dec 2026 - `--pair-fix on` (bug in the collision pairing; opt-in)

* What: _make_pairs ignores entries of sorted[] beyond the sorted total.
* Why: on sub-steps where some levels sit out, entries left over from earlier sub-steps made extra pairs (test with 70% idle:
  ~70% too many), always inside the right cell.  A particle could be in two collisions at once (on the GPU one result then
  overwrites the other, so momentum and energy of the pair are not kept) and collided too often.  Every run with
  hierarchical time steps so far had it.
* Check: t_collam C: exactly floor(n/2) pairs per cell, none twice (PASS; FAIL with PAIRFIX=0).
* Status: opt-in, so that older runs can be compared; proposed as the default.

## 14 Dec 2026 - angular-momentum tools: t_rot.py, t_angmom.py (test only); collisions lose rotation

* What: t_rot.py (from a checkpoint: total Lz against the starting cloud, core flattening, v_phi vs circular);
  t_angmom.py (change of Lz by stage of advance(), PASS below 0.1% per 10,000 yr).
* Why: the 100k rotating collapses made first cores that hardly rotate.
* Check (GTX 1050): FAIL, -2.3 to -2.6% of Lz per 10,000 yr, all of it in the DSMC collisions (NEXT_STEPS "Angular
  momentum is lost in the collisions").  Not fixed yet; rotating runs are not valid until it is.
* Status: test only.

## 13 Dec 2026 - `--h2-spin equilibrium` (H2 heat capacity with ortho/para following the temperature; opt-in)

* What: Gas(ortho_para=...) from the run's config (h2_spin; new runs only).  Default frozen 3:1, as before.
  New tool tools/t_h2.py.
* Why: the equation of state of Vaytet & Haugboelle 2017 appears to use it; it may explain our hotter first core.
* Check (CPU, t_h2: 1000-fold slow compression through the real collision kernels against isentropes from an independent
  level sum): frozen / equilibrium max error 0.9 / 1.8% (DSMC pairs), 0.3 / 0.3% (SPH mode); PASS.  GPU (14 Dec, 100k, 10 K,
  overdensity 1.355): first core within 1-28% of the published run067, 45-85% too hot without it (NEXT_STEPS "10 K cloud").
* Status: opt-in.

## 13 Dec 2026 - `--sph-balsara on` (shear switch for the SPH viscosity; opt-in)

* What: sph.py: pair viscosity times the mean of the two particles' f = |div v| / (|div v| + |curl v| + 1e-4 c_s/h),
  gradients matrix-corrected (exact for linear flows), from a neighbour pass of its own.  Two additions: f is at least
  min(1, -2 div v h/c_s) (strong compression keeps full viscosity) and f = 1 with too few neighbours.  New tool
  t_balsara.py; t_nlist.py and t_ptxscan.py (env BALSARA=1) follow.
* Why: SPH viscosity falsely heats and brakes shearing gas (a disk).
* Check (GTX 1050, t_balsara): A exact flows PASS; B viscous heating in shear removed, momentum 4e-10, energy 2e-9, list =
  cell search, PASS; D gas ring, 1 orbit: extra heating 128% -> 38% of the start, Lz kept to 3e-8, energy 1e-6, 3x shorter
  step changes 0.8%, PASS; t_nlist PASS; PTX without f64 atomics PASS.  C shock without shear: FAIL, temperature 11% low
  (limit 10%; 5% low without the switch); with shear PASS.  In a collapse: not tested, the 100k cores did not rotate
  (entry above); on and off agree in T_c(rho_c) within ~7% from 1e-11 to 1.6e-9.
* Status: opt-in, for rotating runs only.

## 8 Dec 2026 - tools/bench_flags.py: flag-set benchmark for the rented GPU (test only)

* What: runs tools/bench_gpu.py once per flag set (6 Dec 5090 flags; + rad-cg64, compensated drift,
  cell-scan tiled, rad-lean; + --rad-atol 0.01; + --rad-rtol 1e-3; + poly; + kernel profiler) from the
  same checkpoints and prints ms per substep and the speed-up vs the 6 Dec set.  Every set names every
  flag, so the checkpoint's config.json does not leak in.  bench_gpu.py takes RADRTOL and RADATOL.
* Why: all flags since 6 Dec were measured only on the GTX 1050; the 5090 is limited by other things
  (launch overhead ~half of the 100k substep), so they may pay off differently there.
* Check (GTX 1050, fhc_100k 28838, NBIG 1): dec6 1185 ms, dec8 + atol 0.01 686 ms (1.73x), dec8 + poly
  + atol 748 ms, profiler set ran; each log shows the flags it set.  The 500k checkpoints were not run
  here (memory).
* Status: test only.

## 8 Dec 2026 - `--rad-atol` (stop test) and `--rad-precond poly` (preconditioner) for the radiation CG (opt-in)

* What: `--rad-atol X` (packed solver; stored in config.json, can be changed on resume): a cell
  counts as converged where |r|/diag <= max(rtol |E|, X E_floor) (E_floor = a (10 K)^4); the
  original is X = rtol.  `--rad-precond poly` (needs --rad-sums tree, not --rad-fused): first-order
  polynomial preconditioner z = 2 D^-1 r - D^-1 B D^-1 r / c within each level (SPD; new kernels
  poly_y, poly_t with tree sums).  New tools: t_radstop.py (what stops the CG, per check),
  t_radatol.py (one radiation step, variants vs an rtol 1e-7 reference; env ATOLS, POLY, POLYC,
  PATOL); t_ptxscan.py takes RADPREC.
* Why: the owner asked for the two remaining ways to cut radiation iterations.  t_radstop showed the
  last cells to converge sit at the energy floor on the outermost thick level (~1e-9 of the peak).
* Check (GTX 1050; NEXT_STEPS "What stops the radiation CG"): one step at 28838: atol 0.01 544 -> 328
  iterations (solve 2.37 -> 1.51 s), exchange q as accurate as the original (1.4e-5), coldest-cell
  T_rad within 0.44%; at 40862 0.88x, all measures as the original.  Poly: 0.62x iterations but
  ~7 vs 4.3 ms each - no gain, slower combined with atol; PTX without f64 atomics (PASS).
  Run A/B (runs/ab_atol, ab2_atol vs the 1e-4 noise pairs): first core inside the noise (1.8x
  noise max, criterion 2x), same Etot drift, 1.21x faster (rtol 1e-3: 1.27x); second core just
  inside (1.95x), 1.00x - no gain.
* Status: both opt-in, off by default.  --rad-atol 0.01: acceptable in the first core, no better
  than --rad-rtol 1e-3 there; not useful in the second core.  --rad-precond poly: not recommended.

## 8 Dec 2026 - `--rad-extrap`: extrapolated start for the radiation CG (opt-in, not recommended)

* What: new `--rad-extrap on|off` (packed solver): the CG starts from E + (dt/dt_prev)(E - E_prev)
  instead of E (per level, unmoved boxes only, limited to [E/2, 2E]; float32 history array made on
  first use).  Stored in config.json, can be changed on resume.  tools/t_radextrap.py (new).
* Why: radiation is ~60% of a substep; a better start might need fewer iterations.
* Check (GTX 1050, ckpt 28838, 16 paired solves; NEXT_STEPS "--rad-extrap"): +2% iterations, +4%
  solve time, same accuracy against 1e-6 references: FAIL.  The stop test is the worst single
  cell's residual, which a better start guess barely shortens.
* Status: opt-in, off by default, not recommended.

## 8 Dec 2026 - Radiation tolerance A/B, 1e-3 vs 1e-4 (test only, measurement); tools/cmp_rtol.py

* What: three ~20 yr resumes of fhc_100k ckpt 28838 with all recommended flags + --rad-lean on:
  1e-4, 1e-3, 1e-4 (runs/ab_rtol_a/c/b).  tools/cmp_rtol.py (new) compares runs along the density
  track (T_c(rho_c), t(rho_c), Etot, yr/h) against the noise between two reference runs.
* Why: --rad-rtol 1e-3 is faster; check whether it biases the core's thermal track.
* Check: 1e-3 differs from the 1e-4 runs by d ln T_c max 6.2e-3 (noise 5.3e-3), +2.3e-4 at the end,
  time to reach each density within the noise, same Etot drift: inside the noise.  1.26x faster
  (20.4 vs 16.2 yr/h).  First-core phase only.
* Second core (ckpt 40862, runs/ab2_rtol_a/c/b): 1e-3 borderline (max d ln T_c 2.0e-2 vs noise
  9.1e-3 on 200 points, inside on a 60-point grid; log too coarse to decide), same Etot, only 1.10x
  faster.
* Status: 1e-3 acceptable in the first-core phase; keep 1e-4 (the default) in the second core.

## 8 Dec 2026 - `--rad-lean`: fewer memory passes in the packed radiation CG (opt-in)

* What: new `--rad-lean on|off` (packed solver; only with --rad-cg64 on or --rad-fp64 on, --rad-sums
  tree, Jacobi, not --rad-fused - otherwise ignored with a message).  p.Ap summed inside the matvec
  (new kernel matvec_dot_t, tree sum, no atomics), z not stored (newdir_lean), interface loops over a
  fixed range.  Stored in config.json, can be changed on resume.  tools/t_radlean.py (new);
  bench_gpu RADLEAN, t_ptxscan RADLEAN.
* Why: the profile showed the CG limited by memory bandwidth (~150 bytes per cell per iteration).
* Check (GTX 1050, ckpt 28838; NEXT_STEPS "--rad-lean"): t_radlean stage 1 (1e-6) differs from the
  original by E 3.5e-18 (round-off of the p.Ap sum) PASS; stage 2 (1e-4) same error vs reference,
  same 544 iterations, PASS; 4.67 -> 4.33 ms per iteration (-7%, less than estimated).  t_ptxscan
  PASS.  Also found: --rad-cg64 with tree sums is bit-reproducible from one state.
* Status: opt-in.  Ran without problems in all three A/B runs (separate whole-run speed not measured).

## 8 Dec 2026 - `--cell-scan tiled`: faster prefix sum over the collision cells (opt-in)

* What: new `--cell-scan blocks|tiled` (default blocks, the original).  tiled: the prefix sum of
  the DSMC collision-cell counts (dsmc.py, before pairing, every substep) done in a tree of tile
  levels, 4 cells per thread, integer adds only, no atomics (Gas.scan_cells, _tile_* kernels; the
  small tile-sum array is made on first use).  Stored in config.json, can be changed on resume.
  tools/t_cellscan.py (new); bench_gpu.py env CELLSCAN.
* Why: the profile with the recommended flags showed the original scan as one kernel of 60-88 ms
  per substep (7-8%): each thread scanned 512 consecutive cells, so neighbouring threads read
  2 KB apart.
* Check (GTX 1050; NEXT_STEPS "--cell-scan tiled"): t_cellscan A: the same starts as the original
  and numpy, bit for bit, at 12 sizes up to 28.9M cells (cuda and cpu) PASS; B: 72.5 -> 7.8 ms
  (14 levels), 105.8 -> 10.9 ms (20 levels); C: no atomics in the new kernels PASS.  Whole run
  (bench_gpu, recommended flags): 893 -> 808 ms per substep at 28838, 1113 -> 1020 at 40862.
  CLI resume check on a checkpoint copy.  On the CPU the tiled scan is slower (22 vs 12 ms).
* Status: opt-in; recommended on GPUs (results identical by construction and test).

## 8 Dec 2026 - bench_gpu.py COMPDRIFT=1; profile with the recommended flags (test only)

* What: tools/bench_gpu.py takes env COMPDRIFT=1 (--compensated-drift on) and prints the rad-cg64
  and compensated-drift settings.  starsim/ unchanged.
* Why: profile the recommended setup (--rad-cg64 on --rad-sums tree --kick-sums tree
  --compensated-drift on) to choose the next speed-up.
* Check: fhc_100k 28838: 893 ms per substep, 20.5 yr/h (radiation 64%, SPH 15%, collisions
  11%); 40862: 1113 ms, 0.029 yr/h (radiation 62%).  Found: the DSMC collision-cell prefix scan
  (_scan_blocks) takes 60-88 ms per substep in one uncoalesced kernel.  NEXT_STEPS "Profile
  with the recommended flags".
* Status: test only.

## 8 Dec 2026 - `--rad-cg64` (float64 CG vectors) and `--rad-fp64` made usable (opt-in)

* What: (1) new `--rad-cg64 on|off` (packed radiation solver): the CG vectors x, r, z, p, Ap in
  float64, the operator coefficients and all radiation fields float32.  (2) `--rad-fp64` (all
  radiation float64, existed) now takes on|off and can be changed on resume.  (3) With
  `--rad-sums tree` and float64 vectors, the level-interface terms of matvec/make_diag are
  gathered per cell (interface list sorted once per Newton pass on the host; new kernels
  matvec_t, make_diag_t) instead of scattered with atomic adds, so no float64 atomics.
  (4) update_t stores x instead of `+=` (Taichi compiles += on a field to an atomic add; one
  writer per cell).  Float32 keeps the original scatter (matvec renamed matvec_a).  Tools:
  bench_gpu RADFP64/RADCG64, t_ptxscan RADFP64/RADCG64, t_gpumode OPTS=rad_fp64 / rad_cg64.
* Why: profiling for speed (radiation = 78% of a first-core substep on the 1050) showed the
  float32 CG losing its convergence to round-off: ~2100-2300 iterations per solve, a different
  number every repeat, residual falling only ~10% per 8 iterations; in float64 the same solve
  takes 544 iterations (264 in the second core, against 2248).
* Check (GTX 1050; NEXT_STEPS "Speed: the radiation CG loses its convergence ..."): one solve
  from fhc_100k 28838: float32 6.2 s, --rad-fp64 3.0 s, --rad-cg64 2.5 s; errors vs a float64
  1e-6 reference: E mean 1.8e-6 / 3.1e-7 / 3.5e-7, exchange q 1.5e-3 / 1.3e-5 / 3.5e-4.
  t_ptxscan RADFP64=1 and RADCG64=1 (tree sums): PASS, no float64 atomics in the CG.
  t_gpumode C, 4 big steps: --rad-fp64 PASS 1.66x, --rad-cg64 PASS 1.92x (same rho_c, T_c;
  dEtot within 1e-5 |Egrav|).  t_radsums (float32 path after the change): PASS, 14% faster per
  iteration.  Resume on/off tested on a checkpoint copy.
  Failures: at fhc_100k 40862 (second core, 20 levels) --rad-fp64 filled the 3 GB card and ran
  6x slower (paging), and --rad-cg64 ran out of GPU memory rebuilding the packed solver.
* Later the same night: the default solver's work arrays (diag, cg_r, cg_p, cg_Ap, cg_z per
  level) are made on first use (Mesh.ensure_cg), so --fast-radiation runs no longer allocate them
  (~100 MB at 20 levels).  t_radcmp: default solver unchanged.  Then --rad-cg64 fits the 1050 at
  40862: bench 2772 -> 1047 ms per substep (peak 2703 MB), t_gpumode C 2 big steps PASS 2.69x
  (rho_c same, T_c 23611 vs 23607 K).
* Status: opt-in.  --rad-cg64 with --rad-sums tree recommended for new runs and resumes on the
  1050 (tested at 100k through the second core) and on rented GPUs (not measured there yet).
  --rad-fp64 is slower and needs far more memory: not recommended.

## 7 Dec 2026 - `--compensated-drift`: positions keep what float32 rounding drops (opt-in)

* What: particle positions are float32 in AU and every particle drifts every finest substep.
  Near the core (~20 AU from the origin, float32 spacing ~2e-6 AU) a short substep's move
  v dt is often below half that spacing and was rounded away.  New Mesh.drift_c: the new
  position is formed in float64 as x + (v dt + xr), rounded to float32, and the dropped part is
  kept in the new per-particle field Gas.xr (float32 vector, saved in checkpoints, zero when the
  flag is off; split particles inherit it).  Escaping particles' energy is collected in
  Gas.eesc and summed on the host only in substeps where one left, so the kernel has no
  float64 atomic (the original drift had one).  `--compensated-drift on|off`, stored in
  config.json, can be changed on resume.  Tools: t_drift.py (new), t_estage.py COMPDRIFT=1,
  t_ptxscan.py COMPDRIFT=1, t_gpumode.py OPTS=compensated_drift.
* Why: found 7 Dec while asking what drifting every particle every substep costs: 26-65% of
  position components did not move in one substep in the first-core phase (checkpoints of
  fhc_100k and be_500k_5090), 92% in the second-core phase - particles were kicked but not moved.
* Check (GTX 1050; NEXT_STEPS "--compensated-drift tested"): t_drift (64 substeps, no forces,
  vs a float64 reference): original max 121 ulp, compensated max 0.50 ulp - PASS.  t_ptxscan
  COMPDRIFT=1: PASS, no float64 atomics (11 kernels with them left).  t_gpumode C, 4 big steps
  from ckpt 28838: PASS (dEtot difference 2.8e-5 |Egrav|, same rho_c and T_c).  t_estage
  first-core phase (28838, 3 big steps): dEtot -1.40e38 -> -1.29e38, gravity error -12%: small
  there.  Second-core phase (40862, 2 big steps): dEtot +5.7e40 -> +3.8e38 erg, gravity error
  +5.7e40 -> +6.7e38: the energy error after the 20-level cap was mostly this rounding, not
  (as written on 5 Dec) the under-resolved central gravity.
* Status: opt-in, recommended for new runs and resumes.  Results of the second-core phase
  computed without it (fhc_100k, be_500k_5090) are affected.

## 6-7 Dec 2026 - tools/cmp_runs.py: 100k vs 500k through both collapses (test only, analysis)

* What: new tools/cmp_runs.py RUN1 RUN2 ...: from each log.txt, times from rho_c = 1e-13,
  T_c / first-core M / R90 / level count at fixed rho_c, the Etot drift before and after the
  20-level cap; from the snapshots, second-core profiles (rho, T, M(<r)) at the same delay
  after rho_c passed 1e-3; plot runs/cmp_<runs>.png.  starsim/ unchanged.
* Why: owner's step 1 after be_500k_5090 (500k, RTX 5090) reached the second core: does the
  100k run (fhc_100k, same settings) give the same answers?
* Check / result (NEXT_STEPS "Particle number: fhc_100k vs be_500k_5090"): T_c(rho_c), the
  inner first core (< 0.6 AU), the start and length of the second collapse and the second core
  (M(<0.01 AU) 3.3e-3 vs 3.4e-3 M_sun) agree; the outer first core (1-5 AU) does not: at 500k
  21% less mass (1.25e-2 vs 1.58e-2 M_sun), R90 0.55 vs 1.5 AU, cooler at 1-2 AU.  Cause not
  established.
* Status: test only.

## 6 Dec 2026 - `--kick-sums tree`: kick energy ledger without float64 atomics (opt-in)

* What: Mesh.kick_rung's per-particle body is now one function, `_kick_one`, returning the
  particle's five float64 ledger contributions (kp_R, kp_Rp[0], kp_Rp[1], kp_Rp[3], kp_Rp[4]);
  the physics is unchanged and in one place.  Default (`atomic`, the original): one atomic
  add per contribution, as before.  `--kick-sums tree`: kick_rung_t / kick_all_t (with
  --lev-loops), 65536 threads each kick every 65536th particle with private float64 totals,
  then one 256-thread block adds them in shared memory; thread 0 adds the result to the
  ledger with a plain read-modify-write.  New field Gas.kpart (2.6 MB).  Stored in
  config.json, can be set on resume.  Tools: t_ptxscan.py KICKSUMS, bench_gpu.py KICKSUMS,
  t_gpumode.py / t_qdstep.py OPTS=kick_sums=tree.
* Why: RTX 5090 profile with --rad-sums tree: kick_rung's float64 atomic ledger adds took
  ~100 of the ~212 ms GPU time per substep (NEXT_STEPS "5090 profile"); PRINCIPLES rule 8.
* Check (GTX 1050, fhc_100k ckpt 28838; NEXT_STEPS "--kick-sums tree"): t_ptxscan KICKSUMS=tree:
  no float64 atomics in the kick kernels (12 other kernels left); refactor, default path, CPU
  1 big step vs before the change: same rho_c, T_c 1569.5653 vs 1569.5646 K, Etot difference
  9.8e-8 |Egrav| (Taichi vs Quadrants on the CPU: 5.5e-8); t_gpumode C, 2 big steps atomic vs
  tree: PASS (dEtot difference 7.6e-6 |Egrav|, same rho_c and T_c), same speed on the 1050
  (310 vs 307 s); CLI `--resume ... --kick-sums tree`: stored in config.json, step 28904 the
  same as the original log.  RTX 5090 (bench_gpu.py, same 100k checkpoint, with --rad-sums
  tree): 225 -> 119 ms per substep (1.9x), 121 simulated yr per hour.
* Status: opt-in.  Recommended together with --rad-sums tree for runs on newer GPUs.

## 6 Dec 2026 - RTX 5090: --rad-sums tree 5.1x faster; Quadrants checked on the GPU (measurement)

* What: no code change (qd_shim.py now runs scripts by absolute path, found on the 5090).
  t_quadrants.py and t_qdstep.py on a rented RTX 5090 (Linux).
* Check: Taichi 1158 ms per substep (atomic sums) -> 225 ms with --rad-sums tree; Quadrants
  with tree also 225 ms; same rho_c, T_c; Etot within 5e-6 |Egrav|.  Quadrants emits sm_120
  with native f64 atomics, which are as slow as Taichi's emulated ones: the earlier
  explanation (compiler fallback) was incomplete - the hardware cost of same-address f64
  atomics is the main cause.  NEXT_STEPS "RTX 5090: --rad-sums tree measured".
* Status: --rad-sums tree stays opt-in (validated on the 1050 and now on the 5090);
  recommended for runs on newer GPUs.

## 6 Dec 2026 - Vulkan (AMD + NVIDIA) tried with Taichi (test only)

* What: tools/t_vkops.py (one kernel type per process on a chosen Vulkan device); the feature
  probe t_quadrants.py and t_qdstep.py run with STARSIM_ARCH=vulkan.  Nothing in starsim/
  changed.
* Why: owner asked whether starsim could run on AMD as well as NVIDIA GPUs.
* Check (GTX 1050 and the laptop's AMD Radeon integrated GPU; NEXT_STEPS "Vulkan"): AMD's
  switchable-graphics layer hides every Vulkan device (Taichi falls back to the CPU without
  an error) unless DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1=1.  Then: f32/f64 copies, f64/f32/i32
  atomic adds, shared-memory tree sums, FieldsBuilder, ndarrays, random numbers work on
  both; f64 log/exp/pow do not compile on either (Vulkan's built-in maths is 32-bit);
  f64 atomic max fails pipeline creation on the 1050 and silently gives a wrong answer on
  the AMD GPU.  starsim itself stops at the first such kernel on the 1050; on the AMD GPU it
  cannot allocate its fields (256 MB of video memory).
* Status: test only.  Not usable for runs; blockers listed in NEXT_STEPS.

## 6 Dec 2026 - Quadrants (Taichi fork, LLVM 22) tried as a route to newer GPUs (test only)

* What: tools/t_quadrants.py (feature probe: one small kernel per Taichi feature starsim uses,
  against NumPy, runs under Taichi or Quadrants), tools/qd_shim.py (runs starsim/tools under
  Quadrants without editing starsim/: maps `import taichi` to Quadrants; work-around for the
  GTX 1050 runtime-load failure), tools/t_qdstep.py (big steps from a checkpoint, either
  library).  Separate environment .venv-qd (Quadrants 1.5.0; added to .gitignore).  Nothing
  in starsim/ changed.  Summary for review: QUADRANTS_SUMMARY.md.
* Why: Taichi 1.7.4 (LLVM 15) does not know GPUs newer than sm_86 (5090 slowdown); upstream
  Taichi has no newer release; Quadrants (Genesis AI fork) uses LLVM 22.
* Check: every ti.* name starsim uses exists in Quadrants; its NVPTX targets include sm_89,
  sm_90, sm_120.  On the GTX 1050 Quadrants cannot run on the GPU (1.3.3, 1.4.0, 1.5.0): (a)
  the driver refuses its runtime module (one atom.sys.cas.b64; work-around in qd_shim.py),
  (b) every atomic add fails to compile for sm_61 (llvm.nvvm.activemask; no work-around).
  CPU, one big step from fhc_100k ckpt 28838 (111k particles, 14 levels, SPH, packed
  radiation): Quadrants vs Taichi same rho_c (2.045788e-08), T_c 1569.561 vs 1569.565 K,
  Etot differs by 5.5e-8 |Egrav|, same substeps and particle number; 501 s vs 701 s.
* Status: test only.  Local runs stay on Taichi 1.7.4.  Next: GPU test on a rental.

## 6 Dec 2026 - `--rad-sums tree`: radiation-solver sums without float64 atomics (opt-in)

* What: with --fast-radiation, `--rad-sums tree` replaces the float64 sums (and the maximum
  of the convergence test) of the packed CG kernels resid_precond, dot_pAp, update and rel by
  sums without atomic operations: pass 1, 65536 threads each with a private float64 total
  over every 65536th cell; passes 2+3 in one thread block (256 threads, shared-memory
  halving tree).  Same per-cell arithmetic, same equations, same convergence test.  Stored
  in config.json, can be set on resume, off by default (`atomic`, the original).  The fused
  and multigrid paths keep their own atomic sums.  Tools: t_radsums.py, t_ptxscan.py (new),
  t_reduce.py (tree patterns), t_gpumode.py (OPTS name=value), bench_gpu.py (RADSUMS),
  bench_vast.sh (tree cases).
* Why: rented RTX 5090 no faster than the GTX 1050, RTX 3090 only 1.9x: float64 atomic adds
  cost ~0.6 ms per sum on the 3090 and are emulated (~1.3 ms) on GPUs newer than Taichi
  1.7.4 knows; the four CG sum kernels took ~370 of 606 ms per substep on the 3090
  (NEXT_STEPS "Rented GPUs").  Also PRINCIPLES rule 8 (owner, 5 Dec).
* Check (GTX 1050, fhc_100k ckpt 28838; NEXT_STEPS "--rad-sums tree"): t_radsums stage 1
  (round-off) PASS, stage 2 (vs a converged reference) PASS (error 1.4e-6 vs 1.7e-6);
  t_ptxscan: no float64 atomics in the CG kernels (PASS; 13 other kernels still use them);
  t_gpumode C, 2 big steps: PASS (dEtot difference 3.4e-6 |Egrav|, same rho_c, T_c);
  CLI `--resume ... --rad-sums tree`: stored in config.json, step 28904 identical to the
  original log.  Speed on the 1050 unchanged (2.90 ms per CG iteration, 1.58 s per substep).
  Found while testing: `+=` on a Taichi shared array is compiled as an atomic add (fixed);
  a separate one-thread pass cost one more launch per sum (8% on the 1050, removed).
  Not bit-reproducible as first expected: float32 atomic adds at the level interfaces
  (matvec, make_diag) remain.
* Not yet checked: the speed on the 3090 / newer GPUs (expected ~2x on the 3090).
* Status: opt-in, experimental.

## 5 Dec 2026 - launch/wait reductions: `--lev-loops`, `--gpu-gravity`, `--few-reads`, `--fast-gpu` (opt-in)

* What: three options aimed at a fast rented GPU, where launch and host-wait overhead
  matters more than on the 1050; stored in config.json, can be set on resume, off by default.
  `--lev-loops on`: the per-level loops of deposit / assign / statistics, the half kicks and
  particle_locals in one kernel each for all levels (the same ti.funcs, moved out of the
  Mesh kernels; new kernels made when the levels change).  `--gpu-gravity on`: the nested
  potential's FFTs and the parent interpolation in GPU memory with CuPy (zero-copy Taichi
  ndarray views, no host round trip; same algorithm as the host path).  `--few-reads on`:
  the packed CG's residual-drift restart test done on the device (one host read per check
  instead of three).  `--fast-gpu`: turns on --rad-fused, --lev-loops, --gpu-gravity and
  --few-reads unless given otherwise.  tools/t_gpumode.py (new), tools/t_launch.py (new,
  calls / tasks / host reads per substep), tools/bench_gpu.py (env LEVLOOP, GPUGRAV,
  FEWREADS, ALLFAST), tools/bench_vast.sh (ALLFAST cases).
* Why: the overhead study (NEXT_STEPS "Where a substep's time goes", options 3-5); the
  owner wanted everything built before renting GPU time.
* Check (GTX 1050, fhc_100k ckpt 28838, NEXT_STEPS "Launch/wait options tested"):
  t_gpumode A deposit PASS (labels identical; float64 error as the original's), 18.0 ->
  17.2 ms; B gravity PASS (phi 8.5e-8, field 1.7e-6), full recompute 393 -> 90 ms; C two big
  steps, original vs all four: PASS (dEtot -9.9e37 vs -8.5e37 and -1.70e38 for the original
  run twice; difference 1.4e-5 |Egrav|, threshold 3e-4), rho_c and T_c identical to 4
  digits.  Each option alone: one big step, normal.  Speed on the 1050: none (276-300 s
  original, 303 s all four; within the scatter of the radiation iteration counts).
  First attempt: the all-options child hung for 2 h 40 min; not reproduced in five later
  runs (each option alone, fused+few-reads, all four); it coincided with the laptop being
  unplugged and the session locked (15:49-16:06); cause not established.  t_gpumode part C
  now has a time limit (TIMEOUT, FAIL on a hang), progress lines, OPTS, and refuses to run
  in the same process as A/B.
* CLI check (copy of fhc_100k ckpt 28838 in runs/_cli_check, `--resume ... --fast-gpu
  --max-steps 29000`): start-up line lists the options, config.json stores rad_fused,
  lev_loops, gpu_gravity, few_reads = true; at step 29024 rho_c 2.088e-8, T_c 1575.9 K,
  n 111210 as in the original run's log, Etot -3.5408e41 vs -3.5406e41 (2e37, inside the
  scatter above), 12.1 vs 12.2 yr/h.
* Not yet checked: the speed gain on a fast GPU (bench_vast.sh ALLFAST cases).
* Also: tools/plot_theory.py (new, test only): fhc_100k core values from the snapshots
  against the reference equilibrium EOS (NEXT_STEPS "fhc_100k against theory").
* Status: opt-in, experimental.

## 5 Dec 2026 - packed radiation solver: `--rad-fused`, `--rad-precond mg` (both opt-in)

* What: two options for the packed radiation solver (--fast-radiation), stored in
  config.json, can be set on resume, off by default.
  `--rad-fused on`: the CG iteration in two kernels (direction + matrix-vector product +
  p.Ap; update) instead of four; the scalars in 0-D fields, alpha and beta computed once
  per iteration by one thread.  `--rad-precond mg`: a multigrid V-cycle per level
  (aggregation, Galerkin coarse operators, damped Jacobi 1+1 sweeps, 8 on the 4^3 grid;
  all levels in one launch; symmetric, so CG stays CG) instead of the diagonal.  Same
  equations, same convergence test.  tools/t_radfuse.py (new), tools/bench_gpu.py (env
  RADFUSED, RADPREC, MG; GPU time per task), tools/bench_vast.sh (fused case added).
* Why: the overhead study (NEXT_STEPS "Where a substep's time goes", options 1 and 2).
* Check (GTX 1050, fhc_100k ckpt 28838, NEXT_STEPS "Packed radiation: fused CG and
  multigrid tested"): t_radfuse stage 1 (tol 1e-6, round-off): fused vs original E 7.8e-9,
  q 4.1e-7 (original twice: 6.1e-9, 2.8e-6) PASS; fused+mg vs mg PASS.  Stage 2 against a
  converged reference: all variants PASS; mg 4.5x (1e-4) / 12x (1e-3) fewer iterations, and
  7x / 3x more accurate at the same tolerance.  Whole run (bench_gpu, one big step):
  original 1180 ms per substep, fused 1167 (task launches 5148 -> 2974), mg 2003, both 1905.
  In the run mg saves only ~1.7x iterations and costs ~4x per iteration (~75 GPU tasks per
  V-cycle): slower on this card.  An error found and fixed while testing: sums with
  `S[i] += ...` into an array element are not reduced per thread block by Taichi (8x
  slower; the first fused version was 2.6x slower than the original).
* Status: opt-in, experimental.  Fused: correct, ~1% faster on the 1050, 42% fewer
  launches - to be measured on a fast GPU (bench_vast.sh).  mg: correct, not recommended
  (slower in the run).

## 5 Dec 2026 - rented-GPU tools (test only); second-collapse notes; sink proposal

* What: tools/bench_gpu.py (GPU/driver/Taichi/CuPy checks, launch and wait costs, one
  warm-up + timed big steps from a checkpoint with the run's settings, stage profile; with
  KPROF=1 GPU-busy time and GPU task launches per substep).  tools/setup_vast.sh (Linux
  venv + checks), tools/bench_vast.sh (bench_gpu on the kept checkpoints, with and without
  the profiler), SETUP.md "Rented Linux GPU", .gitattributes (LF for *.sh).
  NEXT_STEPS: sink-particle + protostar PROPOSAL (decisions D1-D7, tests S1-S6, not
  implemented); "Where a substep's time goes".
* Check (GTX 1050, ckpt 28838 of fhc_100k): 1152 ms per substep, 12.4 yr/h (matches the
  run's log); radiation 72%; GPU-bound on this card; 5148 GPU task launches per substep,
  71% in the packed radiation CG.  CuPy FFT vs numpy 3e-7.  The Linux scripts are not
  tested yet (no Linux machine here).
* Status: test only.

## 4 Dec 2026 - `--refine-jeans`; recommended settings are now the new-run defaults

* What: --refine-jeans CELLS (new runs and resume; stored in config.json).  New-run
  defaults (owner's decision, 4 Dec, overriding the opt-in rule for these): particles
  500000, max levels 20, kinetic pressure at 1e-13 with --kp-method sph, --kp-split 0.0625,
  --sph-nlist on, cfl 0.25, ff-frac 0.0167, --rad-rtol 1e-4, --fast-radiation (now stored in
  config.json, `--fast-radiation off` to disable), --grav-stencil 4 (2 if --grav-levels is not
  nested), --refine-jeans 16.  Runs started before keep their settings on resume (missing
  config keys mean the old defaults).  Old behaviour by flag.
* Why: the settings recommended after the tests of 2-4 Dec (NEXT_STEPS "Refinement
  convergence", "Speed profile", --fast-radiation validation).
* Check (GPU): new run with no flags - config.json and start-up lines show every setting;
  ran 9 min to 0.64 t_ff, Etot flat (-3.4830e41 +- 2e37).  The early collapse is ~3x slower
  per simulated year than be_500k_sph2 (5 levels vs 2 at 0.6 t_ff: the threshold 16 adds
  levels earlier).  Resume of a copy of be_500k_sph2 ckpt 33146 with --grav-stencil 4
  --refine-jeans 16 --fast-radiation: adds levels 12-13 at once, runs a big step, the three
  settings are written to its config.json.  `--help` parses.
  Not validated: cfl 0.25 / ff 0.0167, stencil 4 and refine 16 before switch-on (tested in
  the core phase only); the first new run is that test (watch Etot and the switch-on).
* Status: default for new runs.

## 4 Dec 2026 (early) - refinement convergence of the first core (test only)

* What: t_gravb env NADD (extra levels on the core), t_core env REFINE_JEANS and a `levels=`
  field per big step.  No change in starsim/.
* Why: --grav-stencil 4 showed the core gravity 4-12% too weak; does it converge with
  finer levels, and does the core evolution?
* Check (GPU, CD4): B2 force deficit inside 0.45 AU -8.6% (12 levels) -> -2.1% (13) ->
  -0.5% (14), ~4x per level.  t_core 10 big steps from 31371: compression in 4 yr +11%
  (12 levels), +34% (13), +39% (14), CD2 at 12 levels +1%; T_c on the adiabat.  Refine
  16/32/48 all stop at 14 levels: the refinement test needs blocks of >= 64 particles and
  the centre has ~80 particles within 0.11 AU.  Energy drift 3-8e37 erg/yr (CD2: 1.1e38).
  No memory failure at 14 levels; ~30% slower per simulated year.
* Status: test only.  Finding: the first-core evolution of be_500k_sph2 at 12 levels was
  not converged in gravity; proposed: --grav-stencil 4 with refine threshold 16 (needs a
  --refine-jeans flag, added the same day).  NEXT_STEPS "Refinement convergence".

## 3 Dec 2026 (night) - `--grav-stencil 4` (opt-in); t_gravb radial bins (B2)

* What: --grav-stencil {2,4} (default 2): 4th-order antisymmetric difference (2/3, -1/12) for
  the gravity field on each level, 2nd order within 2 cells of a box face; nested only
  (refused with --grav-levels sum); can be switched on resume (Egrav is unchanged).
  grid.py Mesh.grad, run.py.  t_gravb: env GRAV_STENCIL, EPSR; new section B2 (inward force
  vs direct sum with 0.1-cell softening in radial bins around the core).  t_core: env
  GRAV_STENCIL.
* Why: t_stencil/Gemini review: the CD2 force does 1 - (k dx)^2/6 of the work the booked
  Egrav needs; CD4 1 - O(u^4).
* Check (GPU): kernel vs numpy 1.5e-7 (PASS).  t_gravb ckpt 33146: interior mismatch
  -1.32e-2 -> -4.6e-4; the 2-cell face band unchanged (+1.35 of its dEgrav), so the total goes
  -8.9e-3 -> +3.6e-3.  B2: mesh inward force too weak in the core, CD2 -11.6/-8.0/-4.6/-1.1%
  at 0-0.45/0.9/1.8/3.6 AU, CD4 -8.6/-5.7/-3.3/-0.7%.  t_core 10 big steps from 31371: drift
  -4.5e37 erg/yr (nested -1.12e38); the core contracts like sum-gradient (rho_c +11.7% vs
  nested after 9 steps, T_c 949 vs 908 K).  Same speed.  My earlier dismissal of Gemini's
  "soft at the peak" was wrong (section B's reference was over-softened).
* Status: opt-in, experimental; proposed for the continued run.  Found: the first core is
  under-resolved in gravity (NEXT_STEPS "--grav-stencil 4 tested").

## 3 Dec 2026 (late evening) - Gemini second round checked; t_stencil PATHL

* What: tools/t_stencil.py takes env PATHL (path length in cells, random mode).
* Why/check: Gemini agreed CD4 (2/3, -1/12) is the stencil; its short-path nuance confirmed
  (PATHL=0.1 shifts the per-path ratio) but irrelevant for the drift (work and Egrav
  changes telescope along a trajectory).  Its "+4.7% in one step" puzzle came from my
  mis-stated table; per step the sum-gradient compression matches a uniform 1.3% stronger
  force (+0.5/1.9/2.8/4.7% observed vs +0.3/1.4/3.1/5.4% estimated).  NEXT_STEPS "Gemini
  review, second round".
* Status: test only.

## 3 Dec 2026 (evening) - Gemini review checked; tools/t_stencil.py

* What: tools/t_stencil.py (CPU, test only): work of a CIC-read difference-stencil force
  vs change of the CIC-read potential for plane waves, paths node-to-node / along an axis /
  random.
* Why: Gemini's review proposed a stencil (3/4, -1/8) to remove the gravity energy error.
* Check: Gemini's formula cos^2(u/2) reproduced exactly, but only for node-to-node paths;
  for paths starting anywhere the ratio is D(u)/k: CD2 1 - u^2/6, Gemini's stencil
  1 + u^2/12 (over-corrects), standard CD4 (2/3, -1/12) 1 - O(u^4).  Also: my earlier
  force-noise explanation of the sum-gradient compression is withdrawn (T_c on the
  adiabat; frozen-path work only +1.3%).  Details: NEXT_STEPS "Gemini review".
* Status: test only; no code change in starsim/.

## 3 Dec 2026 (afternoon) - `--grav-levels sum|sum-gradient` (opt-in, not recommended)

* What: gravity summed over levels: each level keeps the potential of its own leaf
  particles (phs) and of its whole box (phb) on ghost-layered grids; a particle on leaf L
  reads sum_{k<L} phs_k + phb_L.  `sum`: centred-difference force (reciprocal);
  `sum-gradient`: exact gradient of the CIC-read potential.  Flag `--grav-levels`
  (default nested; switchable on resume with the Egrav change booked).  grid.py
  (fft_conv_g, green_g, grav_gather, potential_energy_sum, grav_acc), hierarchy.py,
  run.py; tests t_gpair/t_gravb/t_core take GRAV_LEVELS; t_core prints momentum.
* Why: the pair test had shown non-reciprocal coupling across level boundaries and it was
  thought to cause the Etot drift.
* Check (GPU): pairs reciprocal to 1e-7 (nested: up to 21%).  But 10 big steps from ckpt
  31371: sum drifts as nested (-6.5e37 vs -6.3e37 erg/yr), same T_c/rho_c; sum-gradient
  has no gravity error (+5e35 erg/yr) but 2.8x the gravity work and a core compressing
  ~6x faster.  So the earlier conclusion (level coupling causes the drift) was wrong; it is
  the single-level stencil.  Numbers: NEXT_STEPS "Sum-over-levels gravity implemented and
  tested".
* Status: opt-in, test only, not recommended.  Default unchanged.

## 3 Dec 2026 (afternoon) - requirements.txt and SETUP.md (setup on a new computer)

* What: requirements.txt pins the tested package versions (taichi 1.7.4, numpy 2.5.5,
  scipy 1.18.1, matplotlib 3.11.2, cupy-cuda12x[ctk] 14.2.0); SETUP.md gives step-by-step
  setup on a new Windows computer, checks and troubleshooting.  README step 3 now uses
  `pip install -r requirements.txt`; README says Python 3.12 (Taichi 1.7.4 has no 3.13
  packages).
* Why: the owner asked whether copying the folder is enough.  It is not: `.venv` points
  at the Python installation it was built from (pyvenv.cfg `home = ...\Python312`), so
  Python must be installed and the venv rebuilt on the new machine.
* Check: fresh venv from `py -3.12` + `pip install -r requirements.txt` resolved exactly
  the versions of the working .venv; all starsim modules import; `starsim.eoslab --arch
  cpu --n 5000` ran to the end (3 min); on the GPU Taichi started on arch=cuda, the CuPy
  FFT ran and starsim.grid uses GPU FFTs.  Not checked on a second physical computer.
* Status: docs/packaging only, no code change.

## 3 Dec 2026 (late morning) - gravity pair-symmetry test (tools/t_gpair.py)

* What: new test tools/t_gpair.py: force and potential of particle A at B vs B at A,
  through the full nested solve, for pairs on one level and across a level boundary.
* Why: to confirm that the Etot drift is non-reciprocal coupling between levels.
* Check (GPU, ckpt 33146, run stopped): same-level pairs reciprocal to 1e-6; across a
  boundary the force asymmetry is 13-21% at 1-2 coarse cells, 6-8% at 2-4, 1-2% at 4-8;
  --grav-split particle halves the potential asymmetry but not the force asymmetry.
  Confirmed.  Fix proposed in NEXT_STEPS ("Gravity pair-symmetry test"), not implemented.
* Status: test only; starsim/ unchanged.

## 3 Dec 2026 (morning) - exact-gradient gravity force tried, rejected

* What: tools/t_gravb.py gets env FORCE=grad, a numpy prototype of the force as the
  exact gradient of the booked energy term (-grad phi_CIC + m grad phi_self / 2).  A code
  version (--grav-force gradient, Mesh.grav_acc) was written in a separate worktree,
  never in starsim/, and discarded.
* Why: the Etot drift is the mesh force not matching the booked Egrav (~1%); the
  hypothesis was the single-level stencil.
* Check (CPU, ckpt 33146): one-level mismatch -6.0e-3 -> +6.5e-3 (sign flips, size
  stays), force vs direct sum 0.4% -> 1.0% median, 64% in a box's outer cell, net force
  2.8e-6 -> 1.9e-4.  Worse on every measure.  The earlier explanation (stencil) was wrong;
  the likely cause is asymmetric coupling between levels (NEXT_STEPS "Gravity:
  exact-gradient force tried and rejected").  Also found: t_gravb's "root only" control is
  not valid (lev_leaf not reset).
* Status: nothing changed in starsim/.  Gravity fix not done; options in NEXT_STEPS.

## 3 Dec 2026 (early morning) - run crash (GPU memory); packed radiation sized to the thick levels; gravity error located

* **Run crash, 01:15 and 01:40**: CUDA_ERROR_OUT_OF_MEMORY in add_level (Mesh fields of
  the 13th level, ~73 MB) after resuming at ckpt 31371 / 33146 with --fast-radiation.
  New tools/t_mem.py (test only): load a checkpoint, optionally NADV big steps, then add
  levels one at a time; prints the process's GPU memory (Windows counters), the fields
  waiting to be allocated, and what still allocates after a failure.  Findings: no leak
  (memory flat over a big step), nothing waiting to be allocated (0 pending fields), the
  pool fraction (0.7 vs 0.9) makes no difference.  A fresh process on this GPU can
  allocate up to ~6.4 GB (3 GB card + Windows shared memory), but after big steps with
  --fast-radiation an allocation above ~2.7 GB failed in 2 of 3 tries and succeeded in
  the third (to 17 levels, 2.95 GB): the top ~300 MB of the card is unreliable under the
  Windows driver.  The cause inside the driver is not known.
* **Fix (applies to --fast-radiation only)**: the packed radiation solver allocated its
  arrays for all max_levels (20 levels, ~290 MB) though only the thick levels (4 now)
  are solved.  Now (radpack.PackedSolver in its own SNode tree, release();
  Hierarchy._composite_solve) it holds the thick levels + 2 and, when more levels become
  thick, frees its arrays and builds larger ones.  Note: freeing a Taichi SNode tree makes
  Taichi recompile every kernel (from the offline cache, i.e. the source on disk is read
  again): **never edit starsim/ while a run is going**.  Check (new tools/t_radpack.py,
  ckpt 33146, solver tolerance 1e-6): the same radiation step with the old sizing twice,
  the new sizing, after a forced rebuild and after rebuilding to the old size agree to
  <= 6e-7 (the solver's converged floor; at tolerance 1e-3 its own scatter is 1e-4 -
  6e-4, so the test runs at 1e-6); GPU memory 1930 -> 1738 MB, flat over five forced
  rebuilds.  Crash reproduction (t_mem NADV=2): levels 13-14 then failed at 2.70 GB
  once, levels 13-17 fine in the next try.  So this buys ~190 MB of distance from the
  unreliable zone (~2-3 levels), not a cure.  Status: default behaviour of
  --fast-radiation (results unchanged).
* **Gravity error located** (part of the drift ledger, 2-3 Dec):
  - Not the time step: t_core.py CFLX=0.5 from ckpt 31371 (10 big steps, 4.8 yr,
    exact rounding on): gravity error -5.1e37 erg/yr vs -4.3e37 at the run's step over
    the same 4.8 yr.  A leapfrog error would have fallen ~4x.
  - It is the force field: t_gravb part C from ckpt 33146 (frozen straight paths,
    0.4 yr): dEgrav + W = -1.68e38 erg/yr, -0.9% of dEgrav, independent of the path
    step count (10/20/40), matching the dynamic gravity error at this stage (~-1e38
    erg/yr, ~-1% of the work).  -1.13e38 of it (-0.6%) from particles that stay on one
    level, -5.6e37 from the 43 that cross a box face.  (At ckpt 31371 the same test gave
    -1.0e37/yr; the mismatch has grown with the core.)  So the mesh force is ~0.6-0.9%
    "weaker" than the gradient of the Egrav the code books: a CIC deposit + gradient
    of the CIC-interpolated finite-difference force is not an energy-consistent pair.
    Which of the two (force or booked Egrav) is closer to the truth is not yet tested
    (direct-sum Egrav).  Options in NEXT_STEPS.
* Run restarted 03:22 from ckpt 33146 with the recommended command.

## 3 Dec 2026 (night) - A/B of --exact-rounding; DSMC pair guard (unresolved); rung test

* **A/B on the GPU** (tools/t_core.py, ckpt 31371, run settings, 10 big steps each,
  ~9.6 yr): exact rounding off: dEtot -1.23e38 erg/yr = gravity error -9.39e37 + rest
  -2.95e37; on: -9.74e37 = -9.46e37 + -2.80e36.  The non-gravitational drift falls 10x;
  T_c 925 K and rho_c 2.05e-9 at the end in both, wall time 1892 s vs 1849 s.  (The
  first "off" attempt crashed: I edited dsmc.py while it compiled kernels - Taichi reads
  the source at compile time.  Re-run afterwards with unchanged code.)
* **DSMC pair-energy guard** (part of `--exact-rounding on`, added 3 Dec night;
  Gas.pair_energy64 / pair_energy_guard in collide_pairs): the pair's energy before the
  collision is summed in f64 and the difference after it is put back into the pair's
  relative motion (momentum unchanged), tallied in coll_fix.  **Result unresolved**:
  t_estage (2 big steps) gives a DSMC stage of -2.0e36 erg in one run and -8.1e36 in a
  second (same code, only the radiation tolerance differed; without the guard: -8.0e36),
  so its effect on the stage is within run-to-run scatter, and its corrections are far
  larger than round-off of the stage: net +1.6e39 erg, sum |d| 2.1e39 erg in 1.95 yr
  (second run +6.8e38 / 8.5e38).  If the collisions really lost 1.6e39 the stage without
  the guard would show it, and it does not.  Not explained yet (candidates in
  NEXT_STEPS).  The A/B "on" run above included the guard.  **Because of this the run
  was resumed without --exact-rounding.**  The flag stays opt-in, default off.
* **Radiation**: stage loss -1.06e36 erg/yr at rtol 1e-6 and at 1e-4 (identical to 3
  digits): not solver convergence.  **Drift**: -1.1e36 erg/yr, identical in every run;
  bookkeeping - an escaping particle's m phi (edge cell) is booked in the escape tally,
  and the same amount appears in Egrav (part of the "gravity error" column).
* **Gravity, hierarchical kicks ruled out**: t_core.py env ONERUNG=1 (new, test only)
  puts every particle on the finest rung (kicked every substep).  6 big steps: gravity
  error -5.77e37 erg/yr vs -5.6e37 for the same 6 steps with hierarchical kicks; per
  step similar.  Leaf-level changes (~88 inward, ~14 outward per big step) correlate
  weakly with the error in the 10-step runs (-0.19, -0.25).  The gravity error is
  ~-1% of the gravity work each step (0.4-1.4%) and grows with it (3e39 -> 1.5e40 erg
  per step over 10 steps as the infall speeds up).  Still open.
* **Run resumed** (owner's request) at 00:30 with the recommended command (no
  --exact-rounding).

## 3 Dec 2026 (early) - where the Etot drift goes; --exact-rounding (opt-in)

* **Energy ledger** (tools/t_core.py, ckpt 31371, run settings, 4 big steps): dEtot
  -5.96e37 erg/yr = gravity's own balance (dEgrav + work of the gravity kicks, re-mesh
  removed) -3.25e37 + everything else -2.70e37.  For this the diagnostic kp_Rp[4]
  (gravity work) now uses the mean velocity over the whole kick (gravity + pressure);
  with the gravity-only velocities a core near equilibrium booked +-m (g h)^2 / 2 per kick
  on each side (+8.4e38 / -8.5e38 erg per big step, cancelling).  Diagnostic only.
* Ruled out: the radiation tolerance (rtol 1e-6: rest -2.88e37 erg/yr vs -2.70e37);
  stale coarse potentials (all levels every substep: gravity -2.83e37 vs -3.25e37 erg/yr;
  per-step scatter +-5e37); the kinetic-pressure correction itself (it returns exactly
  what was booked); splitting (~1e31 erg).
* **New tools/t_estage.py (test only)**: every energy-changing stage of advance() wrapped;
  the change of the non-gravitational energy (device sum; equals diagnostics() to 9
  digits) minus the gravity work, and what the stage booked in kp_R.  Over 2 big steps
  (1.95 yr) the unbooked losses were: kinetic-pressure collisions -2.52e37 erg, kicks
  -2.36e37, DSMC collisions -6.9e36, drift -2.2e36, radiation -2.1e36 (sum = the rest,
  -6.0e37).  The mode switch and its fix cancel exactly (+3.9e37 / -3.9e37 booked).
* **Cause: biased float32 rounding on the GPU.**  Taichi's default fast math makes
  sin/cos approximate: the random direction iso() has mean squared length 1 - 9.8e-8,
  so w = sqrt(w2) iso() loses 9.8e-8 of the energy per collision (x E_w ~1.0e42 erg x
  253 calls = 2.5e37 erg: the whole kinetic-pressure collision loss).  The kicks'
  rescale w0 sqrt(E1/E0) in f32 loses 2.1e-8 per rescale (fast division).
* **New `--exact-rounding on|off` (opt-in, experimental; default off = unchanged)**:
  iso() built in f64 and rounded per component (bias 1e-11), and the kicks' three
  energy rescales through Gas.sqrt_ratio (ratio and root in f64; bias <3e-9).  Same
  stage ledger, same checkpoint: kinetic-pressure collisions -1.3e36 (was -2.5e37),
  kicks -8e35 (was -2.4e37), rest -1.43e37 (was -6.0e37); dEtot -3.6e37 over 1.95 yr
  (-1.8e37 erg/yr, was ~-6e37).  T_c / rho_c unchanged.  Left: gravity (~-1e37 to
  -3e37 erg/yr, dynamic, not stale potentials), DSMC collisions -4e36/yr (also f32,
  not yet traced), drift -1e36/yr, radiation -1e36/yr.  Old checkpoints load; resuming
  with the flag changes only future rounding.
* t_core.py: energy ledger per big step; env FRESHGRAV=1, EXACTROUND.  t_estage.py:
  env EXACTROUND, GRAV_SPLIT.

## 2 Dec 2026 (night) - be_500k_sph2 continued; gravity energy test; --grav-split (opt-in)

* **Run continued** with the recommended settings (--sph-nlist on, cfl 0.25,
  --fast-radiation --rad-rtol 1e-4) from ckpt 16787 for 4.1 h: t 158298 -> 158472 yr,
  rho_c 3.2e-10 -> 1.89e-9, T_c 431 -> 899 K (gamma 7/5 adiabat from the start point:
  875 K), core 1.73e-2 M_sun, R90 1.8 AU.  Speed fell from ~80-100 to ~18-35 yr/h as the
  core contracted.  Etot -3.5664e41 -> -3.6730e41.  Stopped on request (control file)
  at ckpt 31371, copied to runs\be_500k_sph2_keep\checkpoints.
* **New test tools/t_gravb.py (test only)**: gravity alone from a checkpoint.  A: net
  force; B: mesh force vs direct summation by distance to level-box faces, force jump on
  entering a finer box; C: particles moved along straight paths with everything else
  frozen, work of the mesh force vs change of the measured Egrav (the Etot term), three
  step counts, root-level-only control; D: breakdown by subset.  PARTS env selects C/D.
* **Gravity alone (frozen straight paths):** the mismatch dEgrav + W is -1.0e37 erg/yr,
  independent of the step count (10/20/40): the mesh force is not exactly minus the
  gradient of the Egrav the code books.  It is the sum of larger parts of both signs:
  36 particles that cross a box face in 0.4 yr -6.4e37/yr; non-crossing particles within
  2 cells of a face +3.5e37/yr (17% of their dEgrav); all others +1.8e37/yr (0.9%).
  Forces themselves are good: net force 6e-6 of sum m|a|; vs direct sum ~0.3-0.6% inside
  boxes, ~1% (90%: 3%) in the outermost cell; force jump on entering a finer box 1-4%
  median (90%: up to 9% at levels 9-10).
* **CORRECTION (same night): this is NOT the main cause of the Etot drift.**  I first
  wrote that -1.0e37 erg/yr "equals the run's drift"; I had misread the log by a factor
  10.  The run lost 1.07e40 erg in the 174 yr since the resume (-3.5664e41 ->
  -3.6730e41), ~6e37 erg/yr, and t_core.py from ckpt 31371 gives -6.4e37 erg/yr
  (4 big steps, steps between -4e36 and -1e38).  Gravity's frozen-path inconsistency is
  ~1/6 of that, and changing it (--grav-split particle, below) did not change the drift
  measurably.  The cause of most of the drift is still open (NEXT_STEPS.md).
* **New `--grav-split cell|particle` (opt-in, experimental; default cell = unchanged).**
  particle: a box's own mass is the particles whose leaf is that box or finer, deposited
  whole (one ghost layer, fft_conv_x), as two disjoint parts (shell = leaf exactly k,
  inner = leaf > k), so the child gets outside + shell potential without subtraction.
  Every particle is counted once on every level (cell: weight 0.75-1.25 within one cell
  of a face).  Checks (t_gravb.py, ckpt 31371): net force 6e-6 -> 1e-6; frozen-path
  mismatch: crossers -6.4e37 -> -6.2e36/yr (now exactly their own-term jump, the
  unavoidable change of resolution), near faces +3.5e37 (17%) -> +7.5e36/yr (3%),
  interior unchanged +1.85e37/yr (0.9%, ordinary PM force/energy inconsistency); total
  -1.0e37 -> +2.0e37/yr (the old total was a cancellation).  Booked Egrav run-to-run
  noise 1.6e35 erg (cell 1.5e35); a first version that subtracted a second deposit had
  5e36 (float32 round-off of the core's potential did not cancel) - fixed before any
  run.  Full physics (t_core.py, 4 big steps, ckpt 31371, run settings): Etot
  -2.47e38 (cell) vs -2.91e38 erg (particle) over 3.87 yr - the same within the
  step-to-step scatter; T_c, rho_c, jets the same; wall +4%.  Resuming with a different
  split books the change of the measured Egrav (2.2e38 erg here) like a re-mesh.
  Status: opt-in, correct at the boundaries, no measured benefit to the drift yet; not
  recommended for the run.
* **Speed at ckpt 31371** (t_speed.py, default radiation solver): finest step 0.0154 yr
  (SPH limit), 2.5x shorter than at ckpt 16787 for the same cfl (as expected: h ~ rho^-1/3,
  v_sig ~ T^1/2); cost per substep up ~1.6x (SPH 770 ms: 70.6k kinetic-pressure particles
  vs 56k, list build 242 ms, some particles searched on coarse levels with ~30k
  candidates).  Together ~4x slower per simulated year, as seen in the log.
* No code in starsim/ changed except the opt-in --grav-split.

## 2 Dec 2026 (evening) - radiation solver tolerance; --fast-radiation validated

* **`--fast-radiation` (packed solver, radpack.py) has no bug.**  The earlier verdict
  "results differ by 0.4% in some program runs" (below) was wrong: the DEFAULT solver
  does the same.  At the run's tolerance (largest relative residual 1e-3) a solve is not
  converged well enough to be reproducible: from one restored state the default solver
  gave gas->radiation 1.06547e-2 in one call and 1.06964e-2 in the next (both solvers
  flip between these two values; float round-off decides).  The converged answer
  (tolerance 1e-6) is 1.06058e-2.  Checks (tools/t_radop.py, tools/t_radcmp.py, GPU,
  ckpt 16787):
  * operators identical: same rhs and starting vector (bit-identical), diagonal and A x
    within 3e-7, the packed kernels' dot products and max residual equal numpy's;
  * at tolerance 1e-4 and 1e-5 both solvers agree with each other (q within 1e-6) and
    with the converged answer (1e-3 and 3e-5 off);
  * radbench --compare now judges agreement on converged solves (1e-5) and restores the
    previous solve's escaped luminosity H.L_out and H.k_thick (they carry over between
    solves): field within 6e-6, velocities 5e-7 km/s - "the packed solver agrees".
  * a different explanation tried first (H.L_out not restored) was not the cause.
* **Accuracy found on the way:** at the default tolerance 1e-3 each radiation solve's
  gas-radiation exchange is off by 0.5-0.9% (and the gas heating of that solve by up to
  ~5% between the two round-off branches).  Error per solve vs tolerance: 1e-3 0.5-0.9%,
  1e-4 0.10%, 1e-5 0.003%.  Cost per solve (default / packed): 1e-3 2.9-3.3 / 0.73-0.78 s,
  1e-4 6.3-7.1 / 1.6-1.9 s, 1e-5 11-20 / 2.6-3.4 s.  The packed solver at 1e-4 is faster
  than the default at 1e-3 and 8x more accurate.  Whether the 1e-3 error matters over a
  run (each solve warm-starts from the last) is not yet measured.
* **New `--rad-rtol` flag** (default 1e-3, unchanged; stored, changeable on resume).
* **Whole run with --fast-radiation** (t_core.py from ckpt 16787, --sph-nlist on, cfl
  0.25, 3 big steps of ~2.2 yr): T_c 416/432/438 K and rho_c identical to the default
  solver; energy drift, kp_fix, jets unchanged.  Wall per big step: default solver
  120-123 s (~66 yr/h); packed, tolerance 1e-3: 86-88 s (~93 yr/h); packed, 1e-4:
  100-110 s (~77 yr/h).  Over these 7 yr the 1e-3 vs 1e-4 difference did not show in
  T_c or rho_c.  Recommended: --fast-radiation --rad-rtol 1e-4 (more accurate than
  before and still faster than the default solver at 1e-3); --rad-rtol 1e-3 for the
  most speed.  Versus the morning (8.5 yr/h): ~9x (1e-4) / ~11x (1e-3).
* New tests: tools/t_radop.py (operators and reductions of both solvers), t_radcmp.py
  (tolerance comparison, full state restore); t_core.py takes FASTRAD=1, RADRTOL.

## 2 Dec 2026 (afternoon) - SPH neighbour list (opt-in speed-up)

* **`--sph-nlist on|off`** (opt-in, default off; stored in config.json, can be changed
  on resume).  Within one SPH evaluation the neighbour search (27 cells of the finest
  grid with cells >= 2h, ~1400-3700 candidates per particle) was repeated for each of the
  4 density passes and the force pass.  Now it is done once into a list (radius 2h x 1.2,
  192 slots per particle, ~190 MB on the GPU, allocated only when on); the passes loop
  over the list.  Particles whose h grows past the list radius during the relaxation
  passes, whose list overflows, or for which no level has cells wide enough, use the
  cell search as before, so the pairs are exactly those of the cell search.  With the
  flag off the cell-search code is unchanged and the list code is not compiled.
  Files: starsim/sph.py (_nl_build, _use_list, _fpair, nl branch in _density/_forces),
  hierarchy.py (passes the flag), run.py (flag, config).
  Checks (GPU, be_500k_sph2 final checkpoint):
  * tools/t_nlist.py, same state evaluated with the cell search twice and the list:
    h, neighbour counts, signal speeds bit-identical; density, force, heating differ by
    <= 8e-6 of typical, the cell search differs from itself by <= 3e-6 (float sums in
    a different order).  PASS.  97% of particle-passes used the list (570 overflows,
    1078 particles without a wide enough level fall back).
  * tools/t_core.py SPH_NLIST=1, 4 big steps: T_c, rho_c identical to the cell search
    (409/418/425/431 K, 3.350e-10 at the end); dEtot -2.1e38 vs -2.9e38 erg over 5.6 yr
    (same size, step-to-step scatter +-50% in both); kp_fix parts and jets unchanged.
  * tools/t_grid.py static (CPU, 20 steps): dE/E -2.10e-4 vs -2.00e-4 with the cell
    search, same imprint measures (this set-up loses gas at its free edge; comparison
    only).
  Speed (first version, list radius 2h x 1.2, 27-cell build): SPH evaluation 3958 ->
  1573 ms; whole big step 570 -> 270 s, i.e. 8.5 -> 18.5 simulated yr per wall hour in
  the first core.  One-time compile ~85 s.  Tuned the same day (below): 384 ms.
* **Faster list build, same day** (all within --sph-nlist, all exact - t_nlist.py PASS
  after each step; SPH evaluation time in brackets, cell search 3960 ms):
  * build searches the (2k+1)^3 cells, k <= 2, of the finest level with cells >= R/k
    instead of 27 cells >= R: less volume, and every particle finds a level (the 1078
    that fell back now use the list) [1573 -> 1207 ms];
  * 320 list slots instead of 192 (overflows 570 -> 165) [-> 1042 ms];
  * positions copied into cell-list order before the build, so the candidate scan reads
    memory sequentially instead of gathering x[entries[k]] [-> 734 ms];
  * build runs over each particle's own leaf-cell entry, i.e. neighbouring GPU threads
    handle neighbouring particles [-> 636 ms, 6.2x the cell search].
  * list radius 2h x 1.1 instead of 1.2, and the build block up to 9^3 cells of size
    >= R/4 (k <= 4) [-> 384 ms, 10.3x the cell search; build 92 ms, density pass 30,
    forces 75].  Variants measured (t_nlist.py, ms per evaluation): skin 1.2 k<=2 612,
    skin 1.1 k<=2 510, skin 1.2 k<=3 493, skin 1.1 k<=3 404, skin 1.1 k<=4 384,
    skin 1.05 k<=4 393 (more fall-backs).
  * tried and dropped: running the density and force passes in the same spatial order
    (51 vs 44 ms per density pass - slower).
* Default path unchanged (check after all of the above): with --sph-nlist off, one big
  step from ckpt 16787 gives T_c 409 K, rho_c 3.075e-10, kp_fix parts as before the
  changes (t_core.py; same as the morning's cell-search result).
* New tests: tools/t_nlist.py (list vs cell search on the same state, with timings of
  the pieces; env SKIN, NLK, NLKMAX, SPH_RELAX), tools/t_radcmp.py (radiation solvers).
* **`--sph-relax N`** (opt-in, default 3): smoothing-length passes per SPH evaluation.
  Tested N = 1 and found NOT useful: with one pass h is less settled, list overflows
  rise 165 -> 1370 and more particles fall back to the cell search, so the evaluation
  is slower (850 vs 612 ms) although the core evolves the same (T_c identical, rho_c
  +0.4% after 9 yr).  Keep 3.
* **Time-step settings tested from the final checkpoint with the list** (t_core.py):
  * cfl 0.25, ff_frac 0.0167 (x1.67): over 9.1 yr T_c and rho_c follow the cfl 0.15 run
    to ~1% (434 K / 3.375e-10 vs 431 K / 3.350e-10 at the same time), Etot drift per year
    unchanged (-5.3e37 vs -4.7e37 erg/yr), kp_fix ~1e-4 per big step, floors 0, no jets.
    1.67x faster.  Recommended (--cfl 0.25 --ff-frac 0.0167 on resume).
  * --rad-every 8 (with cfl 0.25): T_c, rho_c identical to --rad-every 4 over 9.1 yr,
    energy the same; only ~7% faster.  Optional.
  The cell-search kernels now share their per-particle tail (_dens_store) with the list
  path; t_nlist compares both on the same state each time.
  GPU memory with the list: rows 187k x 320 slots (240 MB), ordered positions (144 MB),
  flags.  Measured: 2.39 GB of 3 GB on the GTX 1050 during a 540k-particle test with the
  list on (so never run a second GPU job next to such a run).
* **[CORRECTED later the same day, see "radiation solver tolerance" above: the packed
  solver has no bug; the default solver itself is not reproducible at its tolerance.]**
  Original note: **`--fast-radiation` has a bug - do not use** (radbench --compare, and
  the sharper new test tools/t_radcmp.py).  4-5x faster per solve (740-870 vs 3200-3900 ms, same 336 CG
  iterations), but its result is not reproducible between program runs: in one run its
  solves matched the default to 1e-6 (the default's own scatter is 1e-7 in the totals,
  7e-6 per cell); in two other runs from the same checkpoint every packed solve gave
  gas->radiation 1.06964e-2 vs the default's 1.06547e-2 (+0.39%), escaped +0.33%, field
  up to 1e-2 relative - identical in four consecutive solves, i.e. not noise.  The
  default solver agrees with itself every time.  Cause not found by reading radpack.py
  (fields are zero-initialised; every kernel writes what it reads); a state-dependent
  difference in the assembled operator (e.g. a level-interface coupling) is suspected.
  Left off.  Worth up to ~25-35% of the remaining wall time if fixed.
* **Combined, final checkpoint of be_500k_sph2 (rho_c 3e-10, 536k particles, 56k in
  kinetic pressure), GPU:** --sph-nlist on with the tuned list + --cfl 0.25 --ff-frac
  0.0167: 120-123 s per big step of ~2.2 yr = ~66 simulated yr per wall hour, vs 8.5
  before (570 s per 1.4-yr big step): ~7.8x.  Physics as with the cell search at cfl
  0.15 (T_c, rho_c track to ~1%; Etot drift per year, kp_fix, jets unchanged).
  Remaining cost per substep (t_speed.py, cfl 0.15, timers add some overhead; 1370 ms):
  radiation 475, SPH 335 (density 144, forces 94, build 80), heating/cooling 133 (first
  big step), collisions 117, deposit 56, kick+drift 56, gravity 38.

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
* **New test tools/t_speed.py** (test only): from a checkpoint, each level's time-step
  limits, the profile per substep with GPU-synchronised timers on the SPH stages, and
  the SPH neighbour-search candidates per particle.  Result (NEXT_STEPS.md, "Speed
  profile"): 86% of the wall time is the SPH kinetic pressure, because the neighbour
  search scans ~1400-3700 candidates per particle for 64 neighbours; the time step itself
  is not unusually small.  No code changed yet.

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
