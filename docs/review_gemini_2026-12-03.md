# Review request: gravity energy drift in starsim (3 Dec 2026)

Please check the reasoning, the numbers and the conclusions below.  Point out anything
that is wrong, unproven, or that has a better explanation.  The code is in the repository
(paths given).  Commit `bf6254b`.

## 1. The setup

starsim simulates the collapse of a 1 M_sun Bonnor-Ebert cloud to a first hydrostatic
core (rho_c ~2e-9 g/cm^3, T_c ~900 K, core ~0.018 M_sun, ~2-3 AU).  It uses ~550k particles
on an NVIDIA GTX 1050 (Taichi 1.7.4).
* **Gas**: DSMC particles in the envelope.  In the core, "kinetic pressure": each particle
  has a bulk velocity v and a random velocity w, and the pressure P = rho <w w> acts through
  SPH pair forces (Wendland C2, ~64 neighbours).
* **Gravity**: particle-mesh on up to 20 nested levels, N = 64 cells per side each.  Each
  level halves the cell size and is a box centred on the density peak.
* **Time steps**: hierarchical (rungs), kick-drift-kick per rung.
* **Energy check**: Etot = kinetic + internal + chemical + radiation + Egrav, plus booked
  losses (line cooling, escaping radiation, mass loss, cosmic-ray input).  Any change in
  it is a numerical error.

**The problem.** In the core phase Etot falls by ~1e38 erg/yr, against a gravity work of
~4-6e39 erg per big step (~0.58 yr).  Over the whole run it adds up to ~2e-3 |Egrav|.  An
energy ledger per big step (`tools/t_core.py`) splits dEtot into:
* the **gravity error**: dEgrav (booked) + W_grav, where W_grav = Σ m a_grav · v̄ Δt is the
  work of the gravity kicks at the mean velocity over each kick;
* the **rest**.

The gravity error is ~60% of the drift: about −1% of the gravity work every step.

## 2. The default ("nested") gravity scheme

Code: `starsim/hierarchy.py` `gravity()` (non-split branch); `starsim/grid.py` `grad`,
`cic_vec`, `potential_energy`, `green`.

For level k (cell size dx_k, box of N^3 cells):
1. **Deposit.** ρ_k is the CIC (cloud-in-cell) deposit of all particles in box k.
2. **Potential.**
   φ_k = φ_ext,k + G_k * ρ_k.
   * G_k * ρ_k is an isolated FFT convolution on a 2N grid.  Its Green function is
     −G/r between cell centres, with r = dx/2 in the self cell.
   * φ_ext,k is the parent's potential minus the parent's own deposit of the mass inside
     box k, trilinearly interpolated onto the child's cell centres (`_interp_child`).
3. **Force.**
   * The field is a centred difference on the grid, a = −(φ[i+1] − φ[i−1]) / 2dx.  It is
     one-sided at the box edges.
   * The field is CIC-interpolated to the particle, on the particle's leaf level only (the
     finest box containing it).
4. **Booked energy.**
   Egrav = Σ_p ½ m_p [ CIC_L(φ_L)(x_p) − m_p φ_self(x_p) ], read on the particle's leaf
   level L.
   * φ_self = Σ_{o,o'} w_o w_o' G(o − o') is the particle's own CIC cloud acting on
     itself.
   * It is subtracted because it exerts no force but changes as the particle crosses cells.

## 3. What was tested and found (all at checkpoints of run be_500k_sph2)

### Ruled out earlier (2-3 Dec)

These were each changed or switched off, and the gravity error stayed at ~−1% of the
gravity work:
* stale coarse-level potentials (recomputed every step);
* rungs (`ONERUNG=1`, every particle on the finest rung);
* the shell/box split of each level by particle (`--grav-split particle`);
* the time step (cfl and ff_frac halved).

### Static test (`tools/t_gravb.py`, ckpt 33146)

Particles are moved along frozen straight paths.  The work of the mesh force is compared
with the change of the booked Egrav.  Ratio (work + ΔEgrav) / work:

| | all particles | only particles staying on one level | net force / Σ|F| | force vs direct sum |
|---|---|---|---|---|
| nested | −8.9e-3 | −6.0e-3 | 2.8e-6 | 0.4% |

The mismatch is already present for particles that stay on one level.

### Exact-gradient force in the nested scheme (rejected)

* Force = exact gradient of the particle's own CIC-read Egrav term.
* The one-level mismatch went from −6.0e-3 to +6.5e-3.
* The force error rose from 0.4% to 1% overall, and to 64% at box edges (clamped stencil).
* The net force rose to 1.9e-4.

### Pair reciprocity test (`tools/t_gpair.py`, new)

* All masses are set to zero except one source, and the full solve is run.  The field is
  read at a probe on the probe's own leaf level; then source and probe are swapped.
* Same level: force asymmetry |a_AB + a_BA| / |a| = 1-3e-6.
* Across a level boundary: 13-21% at 1-2 cells separation, 6-8% at 2-4 cells, 1-2% at
  4-8 cells.

The conclusion at the time was "non-reciprocal coupling between levels causes the drift".
**That turned out to be wrong; see below.**

## 4. The new opt-in scheme: `--grav-levels sum | sum-gradient`

Code: `starsim/grid.py` `fft_conv_g`, `green_g`, `g_read`, `g_dread`, `grav_gather`,
`potential_energy_sum`; `starsim/hierarchy.py` `gravity()` (sum branch), `grav_gather`.

**Fields.** Each level k holds two fields on (N+4)^3 grids, with two ghost layers so that
clouds overhanging a box face are read the same way they are deposited (isolated FFT,
period 2N+8):
* phs_k: the potential of the particles whose leaf level is exactly k;
* phb_k: the potential of all particles in box k.

**What a particle reads.** A particle on leaf L reads

  φ(x) = Σ_{k<L} CIC_k[phs_k](x) + CIC_L[phb_L](x).

Every pair of particles then interacts through exactly one grid, with the same CIC
weights both ways.

**Force: two variants.**
* `sum`: the centred difference of each field, CIC-read.  The forces are reciprocal and
  momentum is exact.
* `sum-gradient`: the exact gradient of the CIC-read potential, ∇_x Σ_o w_o(x) φ[c_o],
  plus the own-level self term m ∇φ_self / 2.  This is energy-consistent, but it does not
  conserve momentum exactly.

**Booked energy.**
* For a particle on level k with leaf L > k: ½ m phs.
* For a particle on its own leaf level: ½ m (phb − m φ_self).

### Results

**Pair test, `sum`:** force asymmetry 1.4-6e-7 and potential asymmetry ~5e-7 for all pair
types.  The kernel agrees with an independent numpy evaluation to a median of 7.7e-7.

**Static test (`t_gravb`, ckpt 33146):**

| | all | one level | net force | force vs direct |
|---|---|---|---|---|
| nested | −8.9e-3 | −6.0e-3 | 2.8e-6 | 0.4% |
| sum | −1.30e-2 | −1.30e-2 | 5.9e-8 | 0.4-0.7% |
| sum-gradient | −3e-5 | −3e-5 | 1.9e-4 | ~1% |

**Dynamic test:** `t_core.py`, 10 big steps (~5.7 yr) from ckpt 31371, same settings for all
three; files `runs/be_500k_sph2_keep/t_core_31371_{nested10,sum,sumgrad}.txt`:

| | gravity error | rest | gravity work per step | T_c | rho_c [g/cm^3] |
|---|---|---|---|---|---|
| nested | −6.34e37 erg/yr | −4.89e37 | 3.6 → 5.7e39 erg | 899 → 909 K | 1.907 → 1.941e-9 |
| sum | −6.55e37 erg/yr | −4.27e37 | 3.6 → 5.5e39 | 899 → 909 K | 1.907 → 1.942e-9 |
| sum-gradient | +5.4e35 erg/yr | −3.85e37 | 1.0 → 1.5e40 | 917 → 953 K | 1.997 → 2.180e-9 |

* Momentum |Σ m v| / Σ m|v| is ~1.2-1.3e-3 in all three.
* The core's centre of mass drifts ~0.003 AU/yr in all three.

## 5. Our conclusions (please challenge these)

**C1. Level coupling is not the cause.** The asymmetry across level boundaries is real,
but making every pair exactly reciprocal (`sum`) leaves both the drift and the dynamics
unchanged.

**C2. The cause is the single-level stencil.** The drift comes from the mismatch between
the centred-difference force and the gradient of the CIC-read potential that Egrav books.
Evidence: `sum` has the same mismatch on one level (−1.3e-2) as overall, while
`sum-gradient` has none.

**C3. `sum-gradient` conserves energy but gives the wrong dynamics.**
* Its gravity work is 2.8× nested's from the first step, kinetic energy grows 4-7× faster,
  and the core compresses ~6× faster.
* Our explanation, not verified: the gradient of a trilinear CIC read is discontinuous at
  every cell face.  This force noise pumps energy into particle motions (energy-conserving
  numerical heating), on top of a ~1% stronger mean inward pull.
* An alternative we have not excluded: a bug in `g_dread` or in its self term.  It passes
  the energy test, but the momentum test is weaker (net force 1.9e-4).

**C4. Decision.** Neither mode is recommended.  Both remain opt-in test flags, and the
default stays nested.

## 6. Options being considered (none tried)

**(a) TSC assignment and read (27 cells per particle).**
* The gradient of a TSC-read potential is continuous, so a gradient force would not jump
  at cell faces.
* Question: would TSC deposit + exact-gradient read give both energy consistency and
  momentum conservation?
* Cost: ~3.4× the deposit and read work.

**(b) Accept it.** ~2e-3 |Egrav| over the whole run, and the core temperature is at the
code's own adiabat.

**(c) A 4th-order difference stencil.** This makes the mismatch smaller but not zero.

## 7. Specific questions for the reviewer

1. Is C2 sound?
   * Is it standard that a PM code with a CIC deposit, a centred-difference force and a CIC
     read does not conserve the CIC-read energy?
   * Is ~1% of the gravity work per step the expected size, at a typical displacement of a
     few tenths of a cell per step?
2. For C3, is the force-noise heating explanation plausible?  Or does a 2.8× jump in
   gravity work from the very first step point more to a bug?  Which test would tell the
   two apart?  We were thinking of a uniform lattice, a single particle drifting through
   cells, or a Plummer sphere in equilibrium.
3. Is the "Booked energy" formula in section 2, with the φ_self subtraction, the right
   energy to compare the centred-difference force against?  Or is there a
   different-but-consistent definition of Egrav for that force, for which the scheme
   conserves energy?
4. For option (a), does TSC deposit plus TSC read with an exact-gradient force conserve
   both momentum and energy?  Or is there a known scheme that conserves both, for example a
   Hamiltonian PM where the force is defined as −∂E/∂x of the discrete energy?
5. Is anything in sections 3-4 (the tests, the ledger) measuring the wrong thing?

Constraints of the project, for context:
* Pressure must be emergent (from particle motions), with no imposed equation of state.
* New methods must be opt-in until validated on the GPU.
* The GPU has ~3 GB of memory.  It already holds 13 levels at N = 64 with ~550k particles,
  so a scheme much heavier in memory is not an option.
