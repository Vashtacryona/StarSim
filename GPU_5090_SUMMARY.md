# Why starsim ran no faster on an RTX 5090 than on a GTX 1050 (5 Dec 2026)

## Setup
* starsim: GPU simulation of a collapsing gas cloud, Python + **Taichi 1.7.4** (latest
  release; Python 3.12; CUDA backend).  ~7,300 lines, 160 Taichi kernels.
* Local: GTX 1050 (Pascal, sm_61).  Rented: RTX 5090 (Blackwell, sm_120, driver 580,
  vast.ai, Ubuntu, same pinned packages).

## What was measured
Benchmark from the same checkpoint (one big step, 100k particles, first hydrostatic core):

| | GTX 1050 | RTX 5090 |
|---|---|---|
| ms per substep | 1152 | 1119 |
| GPU busy (profiler) | ~72% | 93% |

On the 5090 most kernels are fast (a matrix-vector kernel: 0.013 ms per call), but every
kernel containing a **whole-grid sum in float64** takes ~1.27 ms per call.  These are the
radiation solver's conjugate-gradient reductions (dot products, residual norms), and they
take ~90% of the time.

Micro-benchmark (tools/t_reduce.py): sum of x*x over 2,097,152 float32 cells, ms per call:

| pattern | GTX 1050 | RTX 5090 |
|---|---|---|
| plain copy kernel (no sum) | 0.52 | 0.021 |
| local f64 accumulator + one store (Taichi turns it into a reduction) | 0.47 | 1.27 |
| f64 atomic add into a 0-D field | 0.45 | 1.27 |
| f64 atomic add into an array element | 10.3 | 2.54 |
| two-stage: f32 per-row partials, then f64 sum of 32k partials | 0.77 | 1.28 |
| f32 atomic into a 0-D field | 0.35 | 0.045 |
| f32 local accumulator + store | 0.32 | 0.048 |

So on the 5090: **every f64 atomic/reduction costs ~1.3 ms almost regardless of how many
values it adds** (2M or 32k); f32 reductions are fast.

## Explanation (inferred, not proven)
* The LLVM inside Taichi 1.7.4 (LLVM 15) lists NVPTX targets only up to **sm_86**
  (strings in the Taichi binary: sm_20 ... sm_86, plus LLVM's "'...' is not a recognized
  processor for this target").
* For sm_120 (5090) LLVM therefore falls back to a generic old target.  Hardware f64
  atomic add (`atom.add.f64`) needs sm_60+, so on the generic target an f64 atomic add is
  emulated with a compare-and-swap retry loop - very slow under contention.  f32 atomic add
  exists on all targets, so f32 stays fast.
* On the 1050 (sm_61, in the list) Taichi emits native f64 atomics after a per-block
  reduction - fast.
* Taichi has no option to override the target (only env vars TI_ENABLE_CUDA, TI_LIB_DIR,
  TI_VISIBLE_DEVICE, TI_PLT, TI_INSTANCE; compute capability is read-only).
* Consequence if right: RTX 4090 (sm_89) and H100 (sm_90) would be affected too; A100
  (sm_80) and RTX 3090 / A6000 (sm_86) would not.

## Decision for now
Rent an A100 (sm_80) and first run tools/t_reduce.py (1 min): if no pattern is "SLOW",
the explanation is confirmed and the run can start without code changes.

## Options for newer GPUs (sm_89 / sm_90 / sm_120)
1. **Keep Taichi, avoid f64 atomic adds** (~70 places: energy bookkeeping in grid.py, the
   radiation solver in radpack.py, dsmc.py).  Replace with (a) fixed-point int64 atomic
   sums (exact, order-independent; needs a scale per quantity) or (b) tree sums with plain
   f64 adds and no atomics (2-3 passes).  f32 sums would be accurate enough for the solver
   (error ~2e-6 vs tolerance 1e-4) but not for the energy ledger (Etot tracked to ~1e-6).
   Estimate: 1-3 days, opt-in flag, validated with the existing energy tests.  Bonus: sums
   become deterministic (less run-to-run scatter).
2. **A Taichi that knows new chips**: rebuild Taichi with LLVM 17+ (sm_89/90) or ~20
   (sm_120) - large C++ job; Taichi development has slowed.  Or a hack that makes Taichi
   see compute capability 8.6 (the driver JIT-compiles sm_86 PTX for newer chips) -
   untested, fragile.
3. **Port off Taichi** to NVIDIA Warp (maintained, similar Python kernel model, supports
   Blackwell, can capture a whole step as a CUDA graph to remove launch overhead).
   160 kernels to rewrite and all physics to re-validate: weeks.

## Questions worth checking
* Is the generic-target fallback really what happens (e.g. dump the PTX Taichi generates on
  the 5090 and look for `atom.global.add.f64` vs a `atom.cas` loop)?
* Is there a maintained Taichi fork or nightly with a newer LLVM?
* For option 1: fixed-point int64 or tree sums - which is better for an energy ledger that
  must conserve to ~1e-6 relative over long runs?

## Update 6 Dec
* RTX 3090 (sm_86): t_ptx `.target sm_86`, `atom.add.f64` (native) - the fallback
  explanation holds.  But float64 sums still cost ~0.6 ms there (9x a copy): 606 ms per
  substep, 1.9x the 1050.
* `--rad-sums tree` (opt-in) now does the radiation solver's sums without atomics; tested
  on the 1050 (CHANGELOG 6 Dec).  Speed on the 3090 / 5090 still to be measured.

## Update 6 Dec (evening): RTX 5090 measured again - the explanation above was incomplete
* Quadrants 1.5.0 (Taichi fork, LLVM 22) emits real sm_120 code with native `atom.add.f64`,
  and the f64 atomic sum still costs 1.31 ms (Taichi's emulated one: 1.27 ms).  So the slow
  sums are mostly the hardware (same-address f64 atomic adds serialise), not the compiler
  fallback.  A tree sum without atomics takes 0.043 ms.
* starsim with `--rad-sums tree` on the 5090: 225 ms per substep instead of 1158 (5.1x),
  same physics (Etot difference 3e-6 of |Egrav|), same speed under Taichi and Quadrants.
  Details: NEXT_STEPS "RTX 5090: --rad-sums tree measured" and QUADRANTS_SUMMARY.md.

