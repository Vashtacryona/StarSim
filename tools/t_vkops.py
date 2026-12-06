# Which kernel types work on a Vulkan GPU (Taichi arch=vulkan)?  Test only (6 Dec 2026).
#   python tools/t_vkops.py CASE      CASE: copy32 f64plain f64atomic f32atomic i32atomic f64max f64log
#   env TI_VISIBLE_DEVICE=N picks the Vulkan device (0 = GTX 1050; never 1, the AMD integrated GPU:
#   it freezes the owner's laptop).  On this laptop the AMD switchable-graphics
#   layer hides all Vulkan devices: set DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1=1.
# One case per process: a pipeline-creation failure aborts the process.  Results 6 Dec
# (NEXT_STEPS "Vulkan"): GTX 1050 fails f64max (vkCreateComputePipelines), AMD Radeon iGPU
# gives a wrong f64max (0 instead of 1.5); f64log does not compile on either.
import sys, taichi as ti
ti.init(arch=ti.vulkan, log_level=ti.ERROR)
case = sys.argv[1]
a = ti.field(ti.f32, (1024,)); d = ti.field(ti.f64, (1024,)); s64 = ti.field(ti.f64, ()); s32 = ti.field(ti.f32, ()); i32 = ti.field(ti.i32, ())
a.fill(1.5)
@ti.kernel
def copy32():
    for i in a: a[i] = a[i] * 2
@ti.kernel
def f64plain():
    for i in d: d[i] = ti.cast(a[i], ti.f64) * 2.0
@ti.kernel
def f64atomic():
    for i in a: s64[None] += ti.cast(a[i], ti.f64)
@ti.kernel
def f32atomic():
    for i in a: s32[None] += a[i]
@ti.kernel
def i32atomic():
    for i in a: i32[None] += 1
@ti.kernel
def f64max():
    for i in a: ti.atomic_max(s64[None], ti.cast(a[i], ti.f64))
@ti.kernel
def f64log():
    for i in d: d[i] = ti.log(ti.cast(a[i], ti.f64))
fn = globals()[case]; fn(); ti.sync()
print("RESULT", case, "s64", s64[None], "s32", s32[None], "i32", i32[None], "d[3]", d[3], "a[3]", a[3],
      "(expected: f64atomic s64 1536, f32atomic s32 1536, i32atomic 1024, f64max s64 1.5, f64plain d 3, copy32 a 3)")
