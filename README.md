# StarSim: collapse of a gas cloud towards a star

**Read first:** [PRINCIPLES.md](PRINCIPLES.md) (how the simulation is meant to work) and
[CHANGELOG.md](CHANGELOG.md) (every change, why it was made, and how it was checked).

A standalone GPU program (Python + Taichi) that runs in the background on your
computer and writes snapshots you can play back later in a browser viewer.
The gas is made of particles (DSMC parcels); its pressure, temperature,
adiabatic index and chemistry *emerge* from collisions between them.  Quantum
mechanics only supplies the inputs (H₂ energy levels, binding energies,
statistical weights, the Planck spectrum, opacities).

This is the foundation described in the design doc: microphysics, EOS lab,
heating and cooling, radiation, self-gravity on nested refinement levels, the
runner and the viewer.  Block-structured AMR (several refinement centres),
MHD, sink particles and the accelerated fusion clock are the next stages.

## What is in here

| Path | What it does |
| --- | --- |
| `starsim/microphysics.py` | Inputs and reference curves: H₂ partition functions, equilibrium constants, rates, combined opacity (Planck and Rosseland), line cooling, gas–dust coupling, cosmic-ray heating |
| `starsim/dsmc.py` | The particle gas on the GPU: collisions, Larsen–Borgnakke energy exchange with rotation/vibration, H₂ splitting and ionisation |
| `starsim/eoslab.py` | EOS lab: compresses a box of particles and plots the measured equation of state against theory |
| `starsim/grid.py` | One mesh level: particle statistics per cell, heating/cooling, implicit flux-limited-diffusion radiation, gravity pieces |
| `starsim/hierarchy.py` | Nested levels: adds a finer box (half the size) around the density peak whenever the Jeans length gets short; nested gravity; radiation coupled conservatively across levels |
| `starsim/presets.py` | Initial clouds: Bonnor–Ebert, singular isothermal, rotating m=2, turbulent core, massive core, colliding clouds, filament, primordial |
| `starsim/run.py` | Headless runner with snapshots, checkpoints, pause/resume |
| `viewer/viewer.html` | Playback viewer: open in Chrome or Edge, pick a run's `snapshots` folder |

## Setting up on Windows (GTX 1050)

1. **Python**: install Python **3.12 (64-bit)** (3.11 may work; 3.13+ does not, Taichi 1.7.4 has no packages for it) from python.org. Tick
   "Add python.exe to PATH" in the installer.
2. **NVIDIA driver**: update to a recent driver (GeForce Experience or nvidia.com).
   Taichi brings its own CUDA runtime; you do not need the CUDA toolkit.
3. **Packages**, in their own virtual environment so they cannot clash with
   other Python packages on your computer.  In *Command Prompt*, in this folder:
   ```
   py -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
   (`requirements.txt` pins the tested versions; full steps, checks and
   troubleshooting, including moving to another computer, are in SETUP.md.
   A `.venv` folder cannot be copied between computers.)
   Run `.venv\Scripts\activate` in every new window before using StarSim (the
   prompt then starts with `(.venv)`).  In PowerShell, allow it once with
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
   `cupy-cuda12x[ctk]` puts the gravity FFTs on the GPU; the `[ctk]` part
   installs the CUDA libraries it needs (cuFFT), so no CUDA toolkit install is required.  Without it the gravity FFTs run on the CPU, which costs roughly 0.2–0.5 s per
   refinement level per step at `--grid 64` and becomes the bottleneck.
4. **Check the GPU works** (about a minute):
   ```
   python -m starsim.eoslab --arch cuda --n 100000 --out eos_lab.png
   ```
   Open `eos_lab.png`: the measured points should sit on the theory curves.
   If CUDA fails, try `--arch vulkan`, or `--arch cpu` as a fallback.

## Running a simulation

```
python -m starsim.run --out runs\be1
```

Since 4 Dec 2026 a new run uses the recommended settings without any flags: a 1 M☉
Bonnor-Ebert sphere with 500,000 particles, kinetic pressure (SPH) above 1e-13 g/cm³,
4th-order gravity field, a new refinement level below 16 cells per Jeans length, the
packed radiation solver at tolerance 1e-4, cfl 0.25 (CHANGELOG.md, 4 Dec).  Every
setting can still be given by flag; a resumed run keeps the settings it was started with.

* `--list-presets` shows all presets; `--preset-args "{\"mass\": 2, \"beta\": 0.02}"`
  changes their physical parameters (mass in M☉, temperature in K, β = rotational
  / gravitational energy, Mach number, ...).
* `--t-bg 2.725` (default) bathes the isolated cloud in the cosmic microwave
  background only.  Real cores sit in starlight that keeps their dust near 8–10 K;
  `--t-bg 8` mimics that.  With CMB only, dense gas cools to 3–5 K.
* `--zeta-cr 3e-17` sets the cosmic-ray ionisation (heating) rate.
* `--profile` prints, every 50 steps, how many milliseconds each part of a
  step takes (also available for `starsim.eoslab`).
* `--rad-solver jacobi|mg` picks the radiation solver's preconditioner:
  `jacobi` (default) does many cheap iterations, `mg` (multigrid) does about
  3–8 times fewer but heavier ones.  Which is faster depends on the GPU, so try
  both with `--profile`.
* `--rad-every 4` solves the radiation every 4 steps with the combined time
  step (it is implicit, so this is stable); `--rad-fp64` uses 64-bit numbers in
  the radiation solver (more accurate far from the core, much slower on GeForce cards).
* **Hierarchical time steps are on by default.** Each refinement level steps
  with the time step its own cells and particles allow (Courant condition and a
  fraction of the free-fall time), a power of two times the finest level's
  step.  All particles drift every fine sub-step, but are kicked, collided and
  heated or cooled only with their own level's step, so the outer cloud costs
  little while the core sets the pace.  A log line's `step` counts fine
  sub-steps.  `--max-rung 6` caps the coarsest step at 64x the finest;
  `--no-hts` restores one global step for everything.
* **Particle splitting is on by default.** Wherever the local Jeans mass holds
  fewer than `--jeans-particles` (default 1000) particles, neighbouring pairs
  of particles are split into four half-mass particles: half of each keeps its
  velocity, half takes the velocity of an elastic collision between the two,
  and they are spread over the parent's volume.  Mass, momentum and energy are
  conserved exactly.  `--max-split 256` sets the lightest particle (starting
  mass / 256), `--split-factor 3` the particle capacity (3x `--particles`;
  each extra million particles needs roughly 100 MB of GPU memory),
  `--no-split` turns it off, and `--split` turns it on when resuming a run that
  was started without it.
* `--max-levels 12` caps the number of nested refinement levels; each level
  halves the cell size.  With `--grid 64` each level costs about 40 MB of GPU memory.

**A first test run** (about 10–30 minutes):
```
python -m starsim.run --preset bonnor_ebert --particles 100000 --grid 32 --out runs\test --max-hours 0.5
```

**While it runs** (keys work in the console window):

| Key | Action |
| --- | --- |
| `p` | pause and save a checkpoint (`r` resumes, `q` quits) |
| `s` | write a snapshot now |
| `q` or Ctrl+C | save a checkpoint and quit |

You can also write `pause`, `resume`, `stop` or `snapshot` into `runs\be1\control.txt`.
Checkpoints are written automatically every 20 minutes (`--ckpt-min`), and
the program keeps Windows from sleeping while it runs.

**Resume later**, even days later or after a reboot:
```
python -m starsim.run --resume runs\be1
```
When resuming you can raise the limits, e.g. `--max-levels 20 --max-hours 8`.

**A run ends on its own** (always writing a checkpoint and a snapshot) when it
reaches `--max-hours` of wall-clock time (default 12), `--max-steps` if given,
or when all `--max-levels` refinement levels are in use and the centre needs
more resolution.

**Windows GPU timeout**: if the GTX 1050 also drives your monitor, Windows resets
the GPU when one job runs for more than ~2 s.  The kernels here are short, so
this should not happen at these sizes; if a run crashes with a device-lost
error, lower `--particles` or plug the monitor into the motherboard output.

## Watching a run

Open `viewer\viewer.html` in Chrome or Edge, click the folder picker and choose
`runs\be1\snapshots` (or drag the `.ssnp` files onto the page).

* Timeline slider and ▶ to play; space / arrow keys also work.
* Colour by density, temperature, H₂ fraction, ionised fraction, speed, radial
  velocity, refinement level or luminosity, with a colour bar showing the numbers.
* **Luminosity: emitted** is the thermal dust emission of each particle,
  4 κ_P(ρ,T) σ T⁴ m in L☉, using the same combined opacity as the simulation.
  It includes light that is absorbed again inside an opaque core.
* **Luminosity: seen from this side** dims each particle's emission by e^−τ,
  with τ summed over the particles in front of it along your line of sight
  (256×256 columns across the view).  An opaque core then shows its glowing
  surface rather than its hot interior.  τ depends on the view, so it is
  recomputed shortly after the camera stops moving.  Both modes have a
  "decades shown" slider (how far below the brightest particle the colour
  scale reaches) and print the total luminosity.  Snapshots from before this
  version have no particle masses; equal masses are assumed for them.
* Mid-plane slices of density, temperature and radiation energy.
* Charts of central density over time, the central temperature–density track,
  and the energy budget.

Snapshots are spaced by central density (every 0.05 dex), not by equal time,
because the collapse speeds up enormously.  When the centre stops getting
denser (a pressure-supported core), snapshots continue every 0.02 free-fall
times of the core, and at least every 10 minutes of wall-clock time.

`python -m starsim.plot_run runs\be1` draws a summary figure (central temperature
against density with the reference curve, collapse history, energy budget,
refinement levels, and, once there is one, the first core).

**First core.** Gas denser than 10⁻¹² g/cm³ counts as first core.  Once there
is some, every log line is followed by a line such as
`first core (rho > 1e-12): M=2.2e-03 M_sun  R90=3.6 AU  infall/free-fall=0.03
dM/dt=5e-06 M_sun/yr  T_c/reference=0.51`: its mass, the radius holding 90% of
it, its mass-weighted infall speed relative to free fall (well below 1 means
pressure holds it up; close to 1 means it is still collapsing), how fast it
gains mass (noisy from line to line), and the centre's temperature relative to
the reference curve 8 K [1 + (ρ/10⁻¹³)^0.4].

## Current limits (next stages of the roadmap)

* **Nested boxes, one refinement centre.** New levels are centred on the main
  density peak, and every 10 steps the boxes are moved (by whole parent cells)
  to stay on the core if it drifts; the log reports each move.  A second core forming elsewhere (binary, turbulent and
  colliding presets) is only resolved at coarser levels until block-structured
  AMR replaces the nested boxes.
* **Time steps.** With hierarchical steps (default) each level steps at its
  own pace; the radiation solve covers only the optically thick inner levels
  and runs every `--rad-every` fine sub-steps; outer, transparent levels get
  the free-streaming field of the inner luminosity.
* **Mass resolution.** Splitting keeps about 1000 particles per Jeans mass in
  the collapsing centre, down to 1/256 of the starting particle mass.
  Collisions between particles of different mass act on the overlapping mass
  only, so light and heavy particles share one temperature per gram.  Collision
  and temperature statistics use the finest level whose cell holds at least 8
  particles.
* **Radiation: one composite solve.** All optically thick levels are solved
  together as one implicit system over their uncovered cells; a fine cell on
  a box edge exchanges flux with the coarse cell beside it, with the same
  coefficient in both equations, so energy is conserved without any rescaling.
  The gas coupling is re-linearised twice per solve (Newton passes), which
  stops cold gas next to a hot radiation field from being credited with
  absorbing far more than it can.  The solver stops only when every cell's
  residual is small against that cell's own value and uses the true residual,
  not the recursively updated one.  Tested on a static hot core: identical to
  a single uniform grid at the same resolution; nested runs cool faster only
  where they resolve the cooling surface more finely.
* **Dense-core heating (being tested).** With every kind of cooling switched
  off, a CPU collapse from 4×10⁻¹² g/cm³ heats along the adiabat
  (T ∝ ρ^0.65) and stalls as a first core at ~6×10⁻¹¹ g/cm³ and ~55 K; with
  radiation on it follows nearly the same track at that resolution.  The
  500k GPU run (before the radiation fixes) was colder above 10⁻¹¹ g/cm³ and
  never stalled; a rerun is needed.
* **Gravity at level boundaries.** Gas falling into a finer level gains about
  10% less kinetic energy than the potential it loses while crossing a level
  boundary (forces are coarser on the outside).  Overall drift stays at a
  couple of percent of the starting gravitational energy; `--grid 64` reduces it.
* **Energy diagnostic noise.** Adding a refinement level changes how the
  gravitational energy is measured (finer softening), which shows up as a small
  step of about 1–3% in the energy chart.
* Photo-ionisation uses local thermodynamic equilibrium with the gas; helium is
  kept neutral; H₂ cooling of metal-free (primordial) gas is not yet modelled.
* MHD, sink particles and the accelerated thermal clock for fusion are later stages.

## How to check the physics

* `python -m starsim.eoslab` – the emergent equation of state against theory.
* The viewer's third chart shows the total energy (gas + gravity + radiation +
  everything radiated or carried away − cosmic-ray input) relative to the
  starting gravitational energy; it should stay within about a percent.

## If the computer shuts down unexpectedly

* A checkpoint is written every 20 minutes of wall-clock time (`--ckpt-min`,
  also changeable when resuming), the last three are kept, and one is written
  on every normal stop (q, Ctrl+C, Ctrl+Break, `stop` in control.txt, a
  termination request, the time limit, the resolution limit).
* Each checkpoint is written to a temporary file and renamed only when complete,
  so a power cut during a save cannot damage the earlier ones; a checkpoint that
  cannot be read is renamed `.bad` on resume and the next older one is used.
* While running, the program keeps Windows from going to sleep.  It cannot stop
  a forced restart (Windows Update) or a power cut: at most `--ckpt-min` minutes
  of work are lost.  Continue with `python -m starsim.run --resume <run folder>`.
* If non-finite numbers (NaN) ever appear, the run stops at once WITHOUT writing
  a checkpoint, so the last good one survives; resuming also skips (renames to
  `.bad`) any checkpoint containing them.  `--safe` switches to the earlier,
  slower code paths for the radiation solver and the per-step statistics.
* Closing the console window with its X ends the program without a checkpoint;
  use q or Ctrl+C instead.

## Where does the time go?  (radiation benchmark)

`python -m starsim.radbench runs\be_500k_v2` loads the newest usable checkpoint
of a run (it changes nothing in the run folder), times a few radiation solves,
the GPU time spent in kernels, the cost of launching a kernel and of waiting for
a result, and the pieces of one solver iteration, then says whether the solver
is GPU-bound or overhead-bound.  Run it while the main run is paused or
stopped.  `--no-kernel-profiler` repeats it without the per-kernel timing.

On a GTX 1050 under Windows it showed the default radiation solver to be ~90%
overhead (launching ~44 small kernels and waiting ~18 times per iteration).
`--fast-radiation` uses a solver that packs all optically thick levels into one
set of arrays (radpack.py): the same equations and results, a few kernels per
iteration and one wait every 8.  `python -m starsim.radbench <run> --compare`
solves one radiation step both ways from the same state and reports the speed-up
and the largest difference; use `--fast-radiation` when it says they agree.

`--robust-dt` (opt-in, can be switched on when resuming) sets each level's
Courant step from the gas itself — the largest cell bulk speed plus sound speed,
over cells with at least 4 particles — instead of the single fastest particle.
With `--profile`, every 250 steps a line compares the finest level's fastest
particle, its 99.9th percentile, the median and the gas speed; if the fastest
particle is far above the others, `--robust-dt` lets the step grow accordingly.
The progress line shows the time in years with two decimals and the simulated
years per wall-clock hour since the previous line.

### Known limitation: artificial heat conduction in the first core
The particle method conducts heat numerically: collision partners can be a whole
collision cell apart, and in a first core that cell is comparable to the core's
inner region.  The core then stays nearly isothermal while it is compressed, runs
too cool (about 0.3 of the reference temperature by 1e-7 g/cm^3) and reaches the
second collapse too early.  See NEXT_STEPS.md.  `--low-conduction` is an
experimental collision rule that reduces the conduction in uniform gas but does
not fix the core; it is not recommended for runs yet.

`--jeans-particles` and `--max-split` can now be changed when resuming.
The energy-drift diagnostic no longer counts the change in measured gravitational
energy when a refinement level is added or moved.

### Experimental: kinetic-pressure mode (`--kinetic-pressure`)
Above a density (default 1e-13 g/cm^3) particles move with a bulk velocity; their
random velocities give the pressure through the mesh (no equation of state) and stop
carrying heat between particles.  It passes the uniform-gas, pressure-gradient and
hot-ball tests, but in first-core formation at test resolution the core collapses too
fast because the mesh cannot resolve the core's pressure profile.  Not recommended for
production runs; see NEXT_STEPS.md for the numbers and the possible ways forward.
`--kp-split F` additionally splits the dense gas down to F x the starting particle mass.

**Grid artefacts of the mesh version (found 29 Nov).**  In the GPU run be_500k_kp2 the gas
within ~30 AU of the first core streamed out along the six grid axes (5-13x denser than
along the diagonals, +1 to +1.5 km/s outward, while the diagonals fall in).  Cause: the
kinetic-pressure particles do not move with their random velocity, so they are "cold" in
position, and a pressure force computed on a grid imprints the grid on cold particles
(the finite-grid instability of particle-mesh codes).  Tests without gravity
(`tools/t_grid.py`): a single particle pushes itself from cell centres towards faces
(force ~ w^2/dx); gas at rest develops a 15-sigma in-cell pattern and 4x Poisson cell
counts, and its energy drifts by ~9% in 200 steps.  Checking cell occupancy and smoothing
the stencil (`--kp-method mesh-checked`) removes the self-force but not the pattern.

**`--kp-method sph` (new, experimental).**  The pressure of the random motion is measured
among each particle's ~64 nearest neighbours (smoothed-particle hydrodynamics with a
Wendland kernel) instead of on the grids: P_i = rho_i |w_i|^2 / 3, equal-and-opposite pair
forces, P dV heating of each particle's own random motion, and a pair viscosity for the
(unresolved) accretion shock.  No equation of state is used.  Without gravity it keeps
energy to 1e-7, shows no grid pattern (cell counts become sub-Poisson, as in an SPH
"glass"), and a blast and a dense ball in pressure balance stay isotropic.  Each level's
time step is also limited by the kernels' Courant condition (cfl h / signal speed); use
`--cfl 0.15`.  Not yet validated with gravity: see NEXT_STEPS.md (29 Nov).

