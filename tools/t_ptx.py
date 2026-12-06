# Which GPU target Taichi compiles for, and how it does a float64 atomic add (test only).
#   python tools/t_ptx.py          (CUDA; a few seconds; writes no files in the project)
# Taichi 1.7.4's LLVM 15 knows NVPTX targets up to sm_86.  On a newer GPU (sm_89 RTX 4090,
# sm_90 H100, sm_120 RTX 5090) it is suspected to fall back to a generic target without the
# hardware f64 atomic add, emulating it with a compare-and-swap loop (slow; see
# GPU_5090_SUMMARY.md, tools/t_reduce.py).  This prints the PTX ".target" and the atomic
# instructions of one f64 sum kernel.
#   GTX 1050 (5 Dec): .target sm_61, atom.add.f64 -> native.
# Expected on a known chip (A100 sm_80, RTX 3090 sm_86): its own sm_XX and atom.add.f64.
# Fallback confirmed if the target is not the card's own and atom.cas.b64 appears instead.
import glob
import os
import re
import shutil
import tempfile

work = tempfile.mkdtemp(prefix="starsim_ptx_")
os.chdir(work)                                  # Taichi writes the .ptx files to the cwd
import taichi as ti

ti.init(arch=ti.cuda, print_kernel_asm=True, offline_cache=False)
from taichi.lang import impl

x = ti.field(ti.f32, 1 << 20)
s = ti.field(ti.f64, ())


@ti.kernel
def k():
    for i in x:
        s[None] += ti.cast(x[i], ti.f64)


k()
ti.sync()
cc = impl.get_cuda_compute_capability()
print(f"\nGPU compute capability {cc // 10}.{cc % 10} (sm_{cc})")
files = sorted(glob.glob("taichi_kernel_nvptx_*.ptx"))
txt = open(files[-1], errors="replace").read() if files else ""
tgt = re.findall(r"\.target\s+(\S+)", txt)
ops = sorted(set(re.findall(r"atom\.[a-z0-9.]+|red\.[a-z0-9.]+", txt)))
print(f"PTX of the sum kernel: .target {tgt[0] if tgt else '?'}; atomics: {', '.join(ops) or 'none'}")
native = any("add.f64" in o for o in ops)
cas = any("cas" in o for o in ops)
own = bool(tgt) and tgt[0] == f"sm_{cc}"
if native and own:
    print("native f64 atomic add for this chip: OK")
elif cas or not native:
    print("NO native f64 atomic add (compare-and-swap emulation): f64 sums will be slow here")
else:
    print(f"native f64 atomic add, but compiled for {tgt[0] if tgt else '?'} rather than sm_{cc}")
os.chdir(os.path.expanduser("~"))
shutil.rmtree(work, ignore_errors=True)
