# Setting up StarSim on a new computer

The `.venv` folder **cannot be copied** to another computer.  It is not a
self-contained Python: `.venv\pyvenv.cfg` points at the Python installation it
was made from (`C:\Users\<name>\AppData\Local\Programs\Python\Python312`), and
`.venv\Scripts\python.exe` is only a launcher for it.  Install Python on the
new computer and build a fresh `.venv` there, as below.  It takes about 10-15 minutes,
mostly downloads (~1.5 GB, most of it CUDA libraries).

## What you need

| | |
| --- | --- |
| Windows 10/11, 64-bit | the instructions below are for PowerShell |
| **Python 3.12** (64-bit) | Taichi 1.7.4 has no packages for 3.13 or newer |
| NVIDIA GPU + recent driver | for `STARSIM_ARCH=cuda` / `--arch cuda`. The CUDA toolkit is **not** needed. Without a GPU everything still runs on the CPU, much more slowly |
| ~3 GB free disk | ~1.5 GB for `.venv`, plus run data |

## 1. Install Python 3.12

1. Download the "Windows installer (64-bit)" of the latest **3.12.x** from
   <https://www.python.org/downloads/windows/>.
2. In the installer, tick **"Add python.exe to PATH"**, then "Install Now".
3. Check, in a new PowerShell window:
   ```powershell
   py -3.12 --version
   ```
   It should print `Python 3.12.x`.  If `py` is not found, use `python --version`
   instead (and `python` in place of `py -3.12` below).

## 2. Update the NVIDIA driver

From <https://www.nvidia.com/Download/index.aspx> or the NVIDIA app.  CuPy here
is built for CUDA 12, which needs driver version 525 or newer.  Check with:
```powershell
nvidia-smi
```
(top right: "CUDA Version" must be 12.0 or higher).

## 3. Copy the project

Copy the project folder (e.g. to `D:\starsim_project`), **without** `.venv`.
Bring along:
* `starsim\`, `tools\`, `viewer\`, `requirements.txt` and the `.md` files: the code and docs
  (or `git clone` the repository).
* `runs\`, only if you want to look at or resume existing runs.  It is not in
  git (excluded by `.gitignore`), so copy it by hand.  A run can be resumed on
  the new computer with `--resume runs\NAME`.

## 4. Build the virtual environment

In PowerShell, in the project folder:
```powershell
cd D:\starsim_project
```
```powershell
py -3.12 -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install --upgrade pip
```
```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

To use `activate` (so that plain `python` means the venv's Python), PowerShell
must first be allowed to run local scripts, once per user:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
Then, in every new window:
```powershell
.venv\Scripts\activate
```
The prompt starts with `(.venv)` when it is active.  Without activating, you can
always write `.venv\Scripts\python` instead of `python`.

## 5. Check that it works

1. Packages and GPU:
   ```powershell
   .venv\Scripts\python -c "import taichi as ti; ti.init(arch=ti.cuda); import cupy; print('cupy FFT ok', cupy.fft.rfftn(cupy.zeros((4,4,4),'f')).shape)"
   ```
   It should print a `[Taichi] Starting on arch=cuda` line and `cupy FFT ok (4, 4, 3)`.
   A `UserWarning: CUDA path could not be detected` from CuPy is harmless here (it
   finds the pip-installed CUDA libraries anyway; StarSim hides the warning).
   If Taichi falls back to `arch=x64`, the driver is missing or too old (step 2).
2. A physics check (about a minute): the emergent equation of state
   ```powershell
   .venv\Scripts\python -m starsim.eoslab --arch cuda --n 100000 --out eos_lab.png
   ```
   In `eos_lab.png` the measured points should sit on the theory curves.
3. A short run (10-30 minutes):
   ```powershell
   .venv\Scripts\python -m starsim.run --preset bonnor_ebert --particles 100000 --grid 32 --out runs\test --max-hours 0.5
   ```
   If StarSim prints `note: cupy is installed but its FFT library could not be
   loaded`, the gravity FFTs run on the CPU: reinstall with
   `.venv\Scripts\python -m pip install --force-reinstall "cupy-cuda12x[ctk]==14.2.0"`.

## Troubleshooting

* **`No Python at '...Python312\python.exe'`**: a `.venv` copied from another
  computer.  Delete `.venv` and do step 4.
* **`No matching distribution found for taichi==1.7.4`**: the venv uses
  Python 3.13 or newer.  Delete `.venv`, install 3.12, use `py -3.12 -m venv .venv`.
* **Out of GPU memory**: cards with less than ~3 GB cannot hold the 500k-particle
  runs with 13+ levels; use fewer particles or `--max-levels`.  Don't run a test
  and a large run on the GPU at the same time.
* **Windows resets the display driver during long kernels** (screen flickers, run
  crashes): see "Windows GPU timeout" in README.md.
* **No NVIDIA GPU**: leave out `cupy-cuda12x[ctk]` (delete that line from
  requirements.txt before installing) and run with `--arch cpu`; tests use
  CPU by default unless `STARSIM_ARCH=cuda` is set.

## Rented Linux GPU (vast.ai or similar)

1. Pick an instance with an Ubuntu 24.04 image (Python 3.12), an NVIDIA driver for
   CUDA 12.8 or newer (needed by RTX 50xx cards), a fast CPU (Python starts every GPU
   kernel from one thread) and ~30 GB disk.
2. Get the code there: `git clone` your repository, or copy the project folder without
   `.venv` and `runs` (e.g. `scp -r` or the vast.ai file upload).  Line endings: the `.sh`
   scripts must have LF endings (the repository's .gitattributes keeps them so).
3. Copy the checkpoints the benchmark uses (they are not in git): `runs/fhc_100k_keep/`
   (config.json, ckpt_00028838.npz, ckpt_00040862.npz) and, for a 500k estimate,
   `runs/fhc_500k/` (config.json + checkpoints/).
4. `bash tools/setup_vast.sh` - builds `.venv`, checks Taichi on CUDA and the CuPy FFT.
5. `bash tools/bench_vast.sh` - times one big step from each checkpoint, with and without
   the kernel profiler; paste the SUMMARY lines into the chat.  Reference numbers for the
   GTX 1050: runs/fhc_100k_keep/bench_1050_*.txt.
6. Start the run in `tmux` (so it survives a dropped connection):
   `tmux new -s run`, then `. .venv/bin/activate` and the `python -m starsim.run ...`
   command; detach with Ctrl+B D, re-attach with `tmux attach -t run`.  Use
   `--max-hours` an hour shorter than the rental and download `runs/<name>/` before it ends.
