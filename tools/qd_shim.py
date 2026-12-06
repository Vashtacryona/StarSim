# Run starsim / tools under Quadrants (the Taichi fork with LLVM 22) instead of Taichi, without
# editing starsim/.  Test only (6 Dec 2026).  Use from the .venv-qd environment:
#   .venv-qd\Scripts\python tools\qd_shim.py -m starsim.run --resume runs\X ...
#   .venv-qd\Scripts\python tools\qd_shim.py tools\t_quadrants.py
# or `import qd_shim` at the top of a script.
#
# What it does:
# 1. Registers quadrants under the module name `taichi`, so `import taichi as ti` gets Quadrants.
# 2. GTX 1050 / Windows work-around: Quadrants' GPU runtime module contains one system-scope
#    atomic (atom.sys.cas.b64, in runtime_eval_adstack_max_reduce, the autodiff stack - starsim
#    never calls it), and this driver refuses to load any module containing one
#    (CUDA_ERROR_NOT_SUPPORTED; found 6 Dec: the same PTX loads once that instruction is made
#    GPU-scope).  Quadrants can load a replacement runtime PTX (env QUADRANTS_LOAD_PTX, file
#    runtime_bitcode.ptx in debug_dump_path), so: dump the runtime PTX once, patch that one
#    instruction, and point Quadrants at it.  That requires offline_cache=False and
#    src_ll_cache=False (every kernel compiles at each start).  Env QD_NOPATCH=1 turns the
#    work-around off (for GPUs/drivers that load the original, e.g. Linux rentals).
import os, sys, re, glob, runpy, shutil, subprocess, tempfile

import quadrants
sys.modules['taichi'] = quadrants
NOPATCH = os.environ.get('QD_NOPATCH') == '1'
_v = quadrants.__version__
PATCHDIR = os.path.join(tempfile.gettempdir(),
                        "starsim_qdptx_" + (".".join(map(str, _v)) if isinstance(_v, tuple) else str(_v)))


def _make_patch():
    rt = os.path.join(PATCHDIR, "runtime_bitcode.ptx")
    if os.path.exists(rt):
        return
    os.makedirs(PATCHDIR, exist_ok=True)
    dump = tempfile.mkdtemp(prefix="qddump_")
    # the first module compiled is the runtime; its load fails here, after it is dumped
    code = ("import quadrants as qd\n"
            "try:\n    qd.init(arch=qd.cuda, print_kernel_asm=True, offline_cache=False, src_ll_cache=False)\n"
            "except Exception:\n    pass\n")
    env = dict(os.environ); env.pop('QUADRANTS_LOAD_PTX', None)
    subprocess.run([sys.executable, "-c", code], cwd=dump, env=env, capture_output=True)
    files = sorted(glob.glob(os.path.join(dump, "quadrants_kernel_nvptx_*.ptx")))
    if not files:
        raise RuntimeError("qd_shim: could not dump the Quadrants runtime PTX")
    src = open(files[0], "rb").read().split(b"\x00")[0]
    n = len(re.findall(rb"atom\.sys\.", src))
    src = re.sub(rb"atom\.sys\.", b"atom.", src)               # system scope -> default (GPU) scope
    with open(rt + ".tmp", "wb") as f:
        f.write(src)
    os.replace(rt + ".tmp", rt)
    print(f"qd_shim: patched {n} system-scope atomic(s) in the runtime PTX -> {rt}", flush=True)


_init = quadrants.init


def _patched_init(*a, **kw):
    arch = kw.get('arch', a[0] if a else None)
    if not NOPATCH and arch == quadrants.cuda:
        _make_patch()
        # a fresh folder per process holding only the patched runtime: Quadrants would also load
        # any quadrants_kernel_nvptx_NNNN.ptx it finds there in place of compiling that kernel
        d = tempfile.mkdtemp(prefix="qdrt_")
        shutil.copy(os.path.join(PATCHDIR, "runtime_bitcode.ptx"), d)
        os.environ['QUADRANTS_LOAD_PTX'] = '1'
        kw.update(offline_cache=False, src_ll_cache=False, debug_dump_path=d + os.sep)
    return _init(*a, **kw)


quadrants.init = _patched_init

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit("usage: qd_shim.py script.py [args] | -m module [args]")
    if args[0] == "-m":
        sys.argv = [args[1]] + args[2:]
        runpy.run_module(args[1], run_name="__main__", alter_sys=True)
    else:
        # absolute path: Quadrants re-reads kernel source from the file, and a script may chdir
        # (t_quadrants.py PTX=1 does) - a relative path then breaks class-kernel detection
        # ("Quadrants kernels parameters must be type annotated"; found on the 5090, 6 Dec)
        script = os.path.abspath(args[0])
        sys.argv = [script] + args[1:]
        sys.path.insert(0, os.path.dirname(script))
        runpy.run_path(script, run_name="__main__")
