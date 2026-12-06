#!/usr/bin/env bash
# Set up starsim on a rented Linux GPU machine (vast.ai or similar) and check the GPU.
#   bash tools/setup_vast.sh            (from the project folder)
# Needs: an Ubuntu image with Python 3.12 (Ubuntu 24.04 has it; Taichi 1.7.4 supports
# 3.9-3.12 only) and an NVIDIA driver for CUDA 12.8 or newer (RTX 50xx need it).
# Afterwards: bash tools/bench_vast.sh   (speed on this GPU, ~10-30 min)
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv || {
    echo "nvidia-smi failed: no NVIDIA driver visible - pick another instance"; exit 1; }

PY=python3.12
if ! command -v $PY >/dev/null; then
    echo "== installing Python 3.12"
    if command -v apt-get >/dev/null; then
        SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO=sudo
        $SUDO apt-get update -qq
        $SUDO apt-get install -y -qq python3.12 python3.12-venv || {
            echo "python3.12 not in this image's package lists: use an Ubuntu 24.04 image"; exit 1; }
    else
        echo "no python3.12 and no apt-get: use an Ubuntu 24.04 image"; exit 1
    fi
fi
$PY -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'

if [ ! -d .venv ]; then
    echo "== creating .venv"
    $PY -m venv .venv
fi
. .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt

echo "== Taichi on the GPU"
# Taichi reads a kernel's source from its file: the check must be a file, not stdin
CHK=$(mktemp /tmp/starsim_chk_XXXX.py)
cat > "$CHK" <<'EOF'
import taichi as ti
ti.init(arch=ti.cuda)
f = ti.field(ti.f32, 1000)
@ti.kernel
def k() -> ti.f32:
    s = 0.0
    for i in f:
        f[i] = i
        s += f[i]
    return s
s = k()
print("taichi cuda kernel:", "PASS" if abs(s - 499500) < 1 else f"FAIL ({s})")
EOF
python "$CHK"; rm -f "$CHK"
echo "== CuPy FFT"
python -c "import cupy as cp, numpy as np; a=np.random.rand(64,64,64).astype(np.float32); e=abs(cp.asnumpy(cp.fft.rfftn(cp.asarray(a)))-np.fft.rfftn(a)).max()/abs(np.fft.rfftn(a)).max(); print('cupy fft:', 'PASS' if e<1e-5 else 'FAIL', e)"

echo
echo "Setup done.  If Taichi failed on CUDA, try: python -m starsim.eoslab --arch vulkan --n 20000"
echo "Next: bash tools/bench_vast.sh"
