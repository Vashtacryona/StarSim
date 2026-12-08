# --cell-scan tiled vs the original blocks prefix sum of the DSMC collision-cell counts (test only).
#   python tools/t_cellscan.py        env STARSIM_ARCH (default cpu; cuda for the GPU), NREP (timing
#                                     repeats, default 20), M (statistics cells per side, default 113),
#                                     SCANT (cells per thread, experiment; default dsmc.SCAN_T)
# A. exactness: counts drawn like a run's (mostly empty cells, a few with 1-200 particles), at sizes
#    that hit every edge of the tile tree (1, 2, 15-17 cells, one more/less than a full level,
#    14 and 20 levels of M^3 cells); values beyond ncells are set to garbage and must be ignored.
#    PASS only if the tiled starts equal both the blocks starts and numpy's cumsum, bit for bit,
#    for every cell < ncells, and neither method writes at or beyond ncells.
# B. speed: ms per prefix sum, each method, at 14 and 20 levels (cuda: the run's sizes).
# C. (cuda only) the PTX of the tiled kernels: PASS if they contain no atomic instruction at all.
import os as _o, sys as _s, time, glob, re, shutil, tempfile
ROOT = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path.insert(0, ROOT)
import numpy as np
import taichi as ti

ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
NREP = int(_o.environ.get('NREP', '20'))
M = int(_o.environ.get('M', '113'))
work = tempfile.mkdtemp(prefix='starsim_cellscan_') if ARCH == 'cuda' else None
if work:
    _o.chdir(work)
ti.init(arch=getattr(ti, ARCH), offline_cache=False, print_kernel_asm=(ARCH == 'cuda'))
import starsim.dsmc as _dsmc
if 'SCANT' in _o.environ:                            # tile size experiment (before any kernel compiles)
    _dsmc.SCAN_T = int(_o.environ['SCANT'])
from starsim.dsmc import Gas, SCAN_TOP
SCAN_T = _dsmc.SCAN_T

cap = 20 * M ** 3
g = Gas(1024)
g.alloc_cells(cap)
rng = np.random.default_rng(1)


def counts_like_run(n):
    c = np.zeros(cap, np.int32)
    occ = rng.random(n) < 0.03                       # ~3% of cells hold particles
    c[:n][occ] = rng.integers(1, 200, occ.sum())
    c[n:] = 7                                        # garbage beyond ncells: must not be read
    return c


lev = lambda n: len(g._scan_levels(n)[0])
top = SCAN_T * SCAN_TOP
sizes = [1, 2, 15, 16, 17, 1000, top - 1, top, top + 1, SCAN_T * top + 5, 14 * M ** 3, 20 * M ** 3]
print(f"arch {ARCH}, cap {cap} cells, SCAN_T {SCAN_T}, SCAN_TOP {SCAN_TOP}", flush=True)
ok = True
for n in sizes:
    c = counts_like_run(n)
    g.counts.from_numpy(c)
    ref = np.cumsum(c[:n].astype(np.int64))
    res = {}
    for meth in ("blocks", "tiled"):
        g.cell_scan = meth
        g.starts.from_numpy(np.full(cap, -123, np.int32))
        g.scan_cells(n)
        s = g.starts.to_numpy()
        res[meth] = s
    b, t = res["blocks"], res["tiled"]
    eq_bt = np.array_equal(b[:n], t[:n])
    eq_ref = np.array_equal(t[:n].astype(np.int64), ref)
    untouched = bool(np.all(t[n:] == -123)) and bool(np.all(b[n:] == -123))
    good = eq_bt and eq_ref and untouched
    ok &= good
    print(f"  ncells {n:9d} ({lev(n)} tile levels): tiled == blocks {eq_bt}, == cumsum {eq_ref}, "
          f"beyond ncells untouched {untouched}  {'ok' if good else 'FAIL'}", flush=True)
print(f"A exactness: {'PASS' if ok else 'FAIL'}", flush=True)

print("B speed (ms per prefix sum):", flush=True)
for nl in (14, 20):
    n = nl * M ** 3
    g.counts.from_numpy(counts_like_run(n))
    line = f"  {nl} levels ({n} cells):"
    for meth in ("blocks", "tiled"):
        g.cell_scan = meth
        g.scan_cells(n); ti.sync()
        t0 = time.perf_counter()
        for _ in range(NREP):
            g.scan_cells(n)
        ti.sync()
        line += f"  {meth} {1e3 * (time.perf_counter() - t0) / NREP:.2f}"
    print(line, flush=True)

if work:
    names = ('_tile_up0', '_tile_up', '_tile_top', '_tile_down', '_tile_down0')
    found, bad = set(), set()
    for f in glob.glob('taichi_kernel_nvptx_*.ptx'):
        txt = open(f, errors='replace').read()
        for blk in re.split(r'(?=\.entry\s)', txt)[1:]:
            name = re.match(r'\.entry\s+([A-Za-z0-9_]+)', blk).group(1)
            base = re.sub(r'_c\d+_\d+_kernel_\d+_\w+$', '', name)
            if base in names:
                found.add(base)
                if re.search(r'\b(?:atom|red)\.', blk):
                    bad.add(base)
    _o.chdir(ROOT)
    shutil.rmtree(work, ignore_errors=True)
    miss = set(names) - found
    print(f"C PTX of the tiled kernels: " + ("FAIL - not found: " + ', '.join(sorted(miss)) if miss else
          ("PASS - no atomic instructions" if not bad else "FAIL - atomics in " + ', '.join(sorted(bad)))))
