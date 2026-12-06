# Quadrants (Taichi fork with LLVM 22) as a route to newer GPUs - findings (6 Dec 2026)

Background: GPU_5090_SUMMARY.md.  starsim (collapsing-cloud simulation, ~160 Taichi kernels)
ran no faster on an RTX 5090 than on a GTX 1050, because Taichi 1.7.4's LLVM 15 knows NVPTX
targets only up to sm_86: on sm_89/90/120 float64 atomic adds are emulated with
compare-and-swap loops (~1.3 ms per whole-grid sum).  Even on a 3090 (sm_86, native atomics)
same-address f64 atomics cost ~0.6 ms per sum.  Already done: `--rad-sums tree` removes f64
atomics from the radiation solver (tested on the 1050; 3090/5090 speed still unmeasured).
Question here: is there a maintained Taichi with a newer LLVM?

## Research
* Upstream Taichi: latest release still v1.7.4 (LLVM 15).  The LLVM 20 / Blackwell PR
  (taichi-dev/taichi#8735, opened June 2025) is still open, unmerged.
* **Quadrants** (github.com/Genesis-Embodied-AI/quadrants, by Genesis AI): forked from Taichi in
  June 2025, independent, active (v1.4.0 4 Nov 2026, v1.5.0 2 Dec 2026).  LLVM 15 -> 18 (Nov 2025,
  based on the Taichi PR) -> **22.1.0** (v1.4.0).  `pip install quadrants`, Windows/Linux/macOS
  wheels, Python 3.12-3.14, CUDA backend.  README: does not keep backward compatibility with
  Taichi; removed GUI, AOT, C-API, OpenGL, DX11/12 and others (starsim uses none of them).
  Import name `quadrants` (prefix `qd.`).

## Tests (local: GTX 1050, sm_61, Windows 11, driver 581.83 / CUDA 13.0)
Separate venv (.venv-qd, Quadrants 1.5.0); the Taichi setup is untouched.

1. **API coverage.** Every `ti.*` name starsim uses exists in Quadrants (incl.
   `simt.block.SharedArray/sync`, `loop_config`, `FieldsBuilder`, `ndarray`, `profiler`).
2. **New-chip support.** The Quadrants binary's NVPTX target list includes sm_89, sm_90,
   sm_100, sm_120 (5090) and PTX ISA up to 9.0, so the cause of the 5090 slowdown should be gone.
   Not yet verified on a real 5090 (needs a rental: tools/t_quadrants.py with PTX=1).
3. **The 1050 cannot run Quadrants on the GPU** - two independent problems, same in 1.3.3,
   1.4.0 and 1.5.0:
   * a) `qd.init(arch=cuda)` fails: `CUDA_ERROR_NOT_SUPPORTED` in `cuModuleLoadDataEx`.  The
     runtime module PTX (`.version 5.0`, `.target sm_61`) contains one `atom.sys.cas.b64` (in
     `runtime_eval_adstack_max_reduce`, the autodiff stack).  Loading that PTX directly through
     the driver fails the same way; with that one instruction changed to `atom.cas.b64` it loads.
     Work-around (tools/qd_shim.py): Quadrants can load a replacement runtime PTX
     (`QUADRANTS_LOAD_PTX=1`, `runtime_bitcode.ptx` in `debug_dump_path`, caching off).  After it
     Quadrants starts on the 1050.  Not established: whether this is Pascal-only or any GPU
     under Windows WDDM.
   * b) Every kernel with an atomic add fails to compile: `LLVM Fatal Error: Cannot select:
     intrinsic %llvm.nvvm.activemask`.  Quadrants' atomic code uses `activemask` (warp
     aggregation), which needs PTX ISA >= 6.2, but for sm_61 it emits PTX 5.0.  No setting
     changes that; it would need a change in Quadrants (raise the PTX version or skip
     warp-aggregation below sm_70).  Not a problem from sm_70 on.
4. **Feature probe** (tools/t_quadrants.py: small kernels per feature against NumPy, same
   script under both libraries):
   * GPU (1050, with the work-around): identical results to Taichi for tree sum and max
     (shared memory, block sync, bit-reproducible), FieldsBuilder build/destroy, vector/matrix
     fields, ndarray arguments, cupy hand-over, random-number statistics, f32/f64 maths,
     profiler.  FAIL: all atomic-add kernels (3b).
   * CPU: identical results under both (12 PASS; tree sum and profiler-on-tree fail in both
     because shared memory is GPU-only).
5. **starsim itself under Quadrants** (tools/t_qdstep.py through qd_shim.py, no edits to
   starsim/): one big step from a first-core checkpoint (fhc_100k, step 28838, 111k particles,
   14 levels, SPH kinetic pressure, packed radiation) on the CPU, Taichi vs Quadrants.
   Result: same physics to round-off.  rho_c 2.045788e-08 in both; T_c 1569.5646 vs
   1569.5608 K; Etot -3.53968151e41 vs -3.53967865e41 (difference 5.5e-8 of |Egrav|); same
   66 substeps and 112,056 particles.  Wall time incl. compiling: Taichi 701 s, Quadrants
   501 s.  So starsim compiles and runs under Quadrants with no source changes.

## Conclusions so far
* Quadrants is the only maintained Taichi with new-chip support found; it is the cheapest route
  to sm_89/90/120 (versus rebuilding Taichi with a newer LLVM, or porting to NVIDIA Warp).
* One codebase can serve both: starsim keeps `import taichi as ti`; the shim maps it to
  Quadrants.  Cost: use only the common feature subset, test under both, pin versions.
* Local development stays on Taichi 1.7.4 (Quadrants unusable on Pascal GPUs, problem 3b).
* Removing f64 atomics (owner's rule 8, `--rad-sums tree`) is still worth it under Quadrants:
  native same-address f64 atomics are slow even where supported (3090: 0.6 ms per sum).

## Next steps
* On the next rental (sm_86+ or 5090): `tools/t_quadrants.py` with and without `PTX=1`
  (target, native `atom.add.f64`, sum timings) and `QD_NOPATCH=1` (does the original runtime
  load there?), then the starsim checkpoint step under both libraries on the GPU (energy, rho_c,
  T_c, ms per substep).

## Questions worth checking
* Is the `atom.sys` refusal Pascal-specific or WDDM-wide?  (Quadrants ships Windows wheels, so
  probably Pascal-specific.)
* Would Quadrants accept a fix for sm_6x (problem 3b), or is Pascal officially unsupported?
* Does Quadrants' CUDA graph support (`qd.graph`) reduce the per-launch overhead (~0.1 ms per
  launch on Windows, ~hundreds of launches per substep)?

## Update 6 Dec (evening): tested on an RTX 5090 (Linux)
* t_quadrants.py: 16 PASS, 0 FAIL without the 1050 work-around; PTX target sm_120, native
  atom.add.f64.  But the native f64 atomic sum is as slow as Taichi's emulated one (1.31 vs
  1.27 ms per 2M cells); a tree sum takes 0.043 ms.  So the 5090 slowdown was mostly the
  hardware cost of same-address f64 atomics, not the old compiler.
* starsim, 2 big steps from fhc_100k ckpt 28838: Taichi atomic 1158 ms per substep, Taichi
  --rad-sums tree 225 ms, Quadrants --rad-sums tree 225 ms; same rho_c and T_c, Etot within
  5e-6 of |Egrav|.
* Conclusion: removing f64 atomics is the fix and works under plain Taichi; Quadrants adds no
  speed today and stays the fallback.

