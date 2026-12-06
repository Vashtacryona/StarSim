# How this simulation is meant to work (the owner's requirements)

These are the instructions the project owner has given for starsim.  Every change
should be checked against them, and anything that departs from them must say so
plainly (in the code, the README and CHANGELOG.md).

## Physics

1. **Pressure must be emergent.**  Pressure, temperature and the equation of state
   come from the motions and collisions of the particles, not from an imposed
   equation of state P(rho, T).  The only accepted exception is pressure that
   comes from quantum mechanics (for example electron degeneracy), where a
   particle description is not possible.
   * Where a method moves away from this (for example the kinetic-pressure mode,
     which measures the momentum flux of the particles' random motions instead of
     letting them stream), the documentation says exactly how and why.
2. **Real physical units throughout** (AU, years, M_sun, K, g/cm^3).
3. **Goal:** follow a collapsing cloud to the first hydrostatic core, through the
   second collapse to the protostar, and eventually to the onset of fusion.
   Magnetic fields (jets, braking) are a planned later addition; see the plan in
   the conversation of 1 Dec, summarised in NEXT_STEPS.md when work starts.

## How changes are made

4. **New solvers and speed-ups are opt-in** (a command-line flag) and stay off by
   default until they have been validated, first on the owner's GPU.  The existing
   behaviour remains available for comparison.
5. **Validate before recommending.**  Each change gets a test that can fail
   (conservation, a known solution, or a comparison with the previous method), and
   its result is recorded in CHANGELOG.md / NEXT_STEPS.md.
6. **Be honest about results**, including when a fix did not work, when something is
   only tested on the CPU, or when an earlier explanation was wrong.
7. **Old checkpoints keep loading** after code changes, and settings that can safely
   change mid-run (time-step factors, splitting limits) can be changed on resume.
8. **New code must stay fast on newer GPUs** (owner, 5 Dec 2026).  Taichi 1.7.4's
   compiler knows NVIDIA chips only up to sm_86 (RTX 30xx, A100); on newer ones (RTX
   40xx sm_89, H100 sm_90, RTX 50xx sm_120) it emulates the 64-bit atomic add with a slow
   compare-and-swap loop: every float64 sum (`+=` into a field, or a local f64
   accumulator in a parallel loop) cost ~1.3 ms per kernel on an RTX 5090
   (GPU_5090_SUMMARY.md).  So new kernels must not use float64 atomic adds: use float32
   where its accuracy is shown to be enough, or a float64 sum written without atomics
   (per-thread partial sums + further passes), or an integer atomic.  Checked by the
   compiled code (no `atom.add.f64`, tools/t_ptx.py approach), recorded in CHANGELOG.
   Existing code is not yet converted (planned before moving to a newer GPU).

## Practical setup

* GPU: NVIDIA GTX 1050 (CUDA), Windows, PowerShell, project in D:\starsim_project
  with a virtual environment (`.venv\Scripts\activate`).
* Long runs are resumed from checkpoints (`--resume runs\NAME`); logs report the
  simulated years per hour of wall time.
