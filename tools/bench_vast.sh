#!/usr/bin/env bash
# Speed of starsim on this GPU from the kept checkpoints (after tools/setup_vast.sh).
#   bash tools/bench_vast.sh            results in bench_results/<gpu>_<time>/
# Upload first (not in git): runs/fhc_100k_keep/ (config.json, ckpt_00028838.npz,
# ckpt_00040862.npz) and, for the 500k estimate, runs/fhc_500k/ (config.json + checkpoints/).
# Each case: one warm-up big step (compiling) + one timed big step, with and without the
# kernel profiler (the profiler gives the GPU-busy fraction, i.e. how much CPU overhead
# remains).  Reference on the GTX 1050: runs/fhc_100k_keep/bench_1050_*.txt.
set -uo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
export STARSIM_ARCH=cuda
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT=bench_results/${GPU}_$(date +%Y%m%d_%H%M)
mkdir -p "$OUT"
nvidia-smi > "$OUT/nvidia-smi.txt"

run_case () {   # name run_folder checkpoint
    local name=$1 run=$2 ck=$3
    if [ ! -f "$ck" ]; then echo "skip $name: $ck not uploaded"; return; fi
    for kp in 0 1; do
        echo "== $name (kernel profiler $kp)"
        KPROF=$kp CKPT_RUN=$run CKPT_FILE=$ck python tools/bench_gpu.py 1 > "$OUT/${name}_kprof$kp.txt" 2>&1
        grep -E "PASS|FAIL|SUMMARY|Traceback|Error" "$OUT/${name}_kprof$kp.txt"
    done
}

run_case first_core_100k   runs/fhc_100k_keep runs/fhc_100k_keep/ckpt_00028838.npz
RADFUSED=1 run_case first_core_100k_fused runs/fhc_100k_keep runs/fhc_100k_keep/ckpt_00028838.npz
RADSUMS=tree run_case first_core_100k_tree runs/fhc_100k_keep runs/fhc_100k_keep/ckpt_00028838.npz
ALLFAST=1 run_case first_core_100k_allfast runs/fhc_100k_keep runs/fhc_100k_keep/ckpt_00028838.npz
run_case second_core_100k  runs/fhc_100k_keep runs/fhc_100k_keep/ckpt_00040862.npz
RADSUMS=tree run_case second_core_100k_tree runs/fhc_100k_keep runs/fhc_100k_keep/ckpt_00040862.npz
ALLFAST=1 run_case second_core_100k_allfast runs/fhc_100k_keep runs/fhc_100k_keep/ckpt_00040862.npz
CK500=$(ls runs/fhc_500k/checkpoints/*.npz 2>/dev/null | tail -1)
[ -n "$CK500" ] && run_case first_core_500k runs/fhc_500k "$CK500"
[ -n "$CK500" ] && RADSUMS=tree run_case first_core_500k_tree runs/fhc_500k "$CK500"
[ -n "$CK500" ] && ALLFAST=1 run_case first_core_500k_allfast runs/fhc_500k "$CK500"

echo
echo "All output in $OUT.  Paste the SUMMARY lines (and any FAIL) into the chat."
grep -h SUMMARY "$OUT"/*.txt
