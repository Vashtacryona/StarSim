# Speed of several flag sets from the same checkpoints, one process per set (clean GPU state,
# fresh compile), with a table at the end.  Test only; starsim/ is not changed.  Made for the
# rented RTX 5090 before a long 500k run (8 Dec): which of the flags measured only on the GTX 1050
# (--rad-cg64, --compensated-drift, --cell-scan tiled, --rad-lean, --rad-atol, --rad-rtol 1e-3,
# --rad-precond poly) pay off there, and a kernel profile of what is left.
#
#   python tools/bench_flags.py
#   env CKPTS    checkpoints, ';'-separated (each a .npz inside a run folder with config.json, or in
#                its checkpoints/ subfolder).  Default: runs/be_500k_5090_keep/ckpt_00019148.npz
#                (500k, first core, 15 levels) and ckpt_00046051.npz (500k, second collapse), else
#                runs/fhc_100k_keep/ckpt_00028838.npz.
#       VARIANTS which sets to run, ','-separated names from the list below (default: all)
#       NBIG     timed big steps per set after the warm-up (default 1)
#       OUT      folder for the full output of each set (default runs/bench_flags)
#       DRY=1    only print what would run
# Each set runs tools/bench_gpu.py; its full output (stage profile, kernel profile) is kept in
# OUT/<checkpoint>_<set>.txt.  Compare ms per substep: the sets change only speed and solver
# tolerance, not the time step (except through slightly different states after the warm-up).
import os, sys, re, subprocess, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

# all sets name every flag, so the checkpoint's config.json cannot leak into the comparison
BASE6 = dict(RADSUMS='tree', KICKSUMS='tree', RADCG64='0', COMPDRIFT='0', CELLSCAN='blocks',
             RADLEAN='0', RADPREC='jacobi', RADRTOL='1e-4', RADATOL='0', RADFUSED='0', KPROF='0')
BASE8 = dict(BASE6, RADCG64='1', COMPDRIFT='1', CELLSCAN='tiled', RADLEAN='1')
SETS = [
    ('dec6',       BASE6,                                  'flags of the 6 Dec 5090 runs (rad/kick sums tree)'),
    ('dec8',       BASE8,                                  '+ rad-cg64, compensated drift, cell-scan tiled, rad-lean'),
    ('dec8_atol',  dict(BASE8, RADATOL='0.01'),            'dec8 + --rad-atol 0.01'),
    ('dec8_rtol3', dict(BASE8, RADRTOL='1e-3'),            'dec8 + --rad-rtol 1e-3 (first core only)'),
    ('dec8_poly',  dict(BASE8, RADPREC='poly', RADATOL='0.01'), 'dec8 + --rad-precond poly + atol 0.01 (lean off)'),
    ('dec8_prof',  dict(BASE8, KPROF='1'),                 'dec8 with the kernel profiler (slower; for the breakdown)'),
]

def default_ckpts():
    k = [f'runs/be_500k_5090_keep/ckpt_000{s}.npz' for s in ('19148', '46051')]
    k = [c for c in k if os.path.exists(c)]
    return k or ['runs/fhc_100k_keep/ckpt_00028838.npz']

ckpts = [c for c in os.environ.get('CKPTS', '').split(';') if c.strip()] or default_ckpts()
want = [v for v in os.environ.get('VARIANTS', '').split(',') if v.strip()]
sets = [s for s in SETS if not want or s[0] in want]
nbig = os.environ.get('NBIG', '1')
out = os.environ.get('OUT', 'runs/bench_flags')
os.makedirs(out, exist_ok=True)

def run_folder(ck):
    d = os.path.dirname(os.path.abspath(ck))
    return os.path.dirname(d) if os.path.basename(d) == 'checkpoints' else d

for ck in ckpts:
    if not os.path.exists(ck) or not os.path.exists(os.path.join(run_folder(ck), 'config.json')):
        sys.exit(f"missing checkpoint or its config.json: {ck}")
print(f"{len(ckpts)} checkpoint(s) x {len(sets)} sets, NBIG {nbig}; output in {out}", flush=True)

res = []
for ck in ckpts:
    tag = os.path.basename(run_folder(ck)) + '_' + re.sub(r'\D', '', os.path.basename(ck)).lstrip('0')
    for name, env, desc in sets:
        log = os.path.join(out, f'{tag}_{name}.txt')
        e = dict(os.environ, STARSIM_ARCH=os.environ.get('STARSIM_ARCH', 'cuda'),
                 CKPT_RUN=run_folder(ck), CKPT_FILE=ck, PYTHONUNBUFFERED='1', **env)
        print(f"\n== {tag} {name}: {desc}  -> {log}", flush=True)
        if os.environ.get('DRY') == '1':
            continue
        t0 = time.time()
        with open(log, 'w', encoding='utf-8') as f:
            p = subprocess.run([sys.executable, 'tools/bench_gpu.py', nbig], env=e, stdout=f,
                               stderr=subprocess.STDOUT, text=True)
        txt = open(log, encoding='utf-8', errors='replace').read()
        m = re.search(r'SUMMARY .*?: (\d+) ms per substep, ([\d.e+-]+) simulated yr per hour', txt)
        lv = re.search(r'levels (\d+), particles (\d+)', txt)
        if p.returncode or not m:
            last = [l for l in txt.splitlines() if l.strip()][-3:]
            print(f"   FAILED (exit {p.returncode}): " + ' | '.join(last), flush=True)
            res.append((tag, name, None, None, lv, time.time() - t0))
            continue
        print(f"   {m.group(1)} ms per substep, {m.group(2)} yr/h  ({time.time() - t0:.0f} s incl. compile)", flush=True)
        res.append((tag, name, int(m.group(1)), float(m.group(2)), lv, time.time() - t0))

if res:
    print("\n== SUMMARY (ms per substep; speed-up vs dec6 of the same checkpoint)")
    print(f"{'checkpoint':28s} {'set':12s} {'ms':>6s} {'yr/h':>9s} {'vs dec6':>8s}  levels/particles")
    for tag, name, ms, yh, lv, _ in res:
        ref = next((r[2] for r in res if r[0] == tag and r[1] == 'dec6' and r[2]), None)
        sp = f"{ref / ms:.2f}x" if (ms and ref) else '-'
        lvs = f"{lv.group(1)} / {lv.group(2)}" if lv else ''
        note = '  (profiler on)' if name.endswith('prof') else ''
        print(f"{tag:28s} {name:12s} {ms if ms else 'FAIL':>6} {yh if yh else '-':>9} {sp:>8s}  {lvs}{note}")
    print("Kernel breakdown: the 'GPU time by task' and 'launches' lines in the *_dec8_prof.txt files.")
