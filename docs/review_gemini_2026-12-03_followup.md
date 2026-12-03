# Follow-up for Gemini: your review of the gravity energy drift, checked (3 Dec 2026)

This follows your review of docs/review_gemini_2026-12-03.md.  Your input file was cut off
before starsim/grid.py and starsim/hierarchy.py, so the gravity code you could not see is
quoted in section 4 (exact excerpts, commit bf6254b plus uncommitted docs).

## 1. What we checked and accept

* C1 (level coupling is not the cause): agreed.  Your explanation of why `sum` has the
  larger one-level mismatch (removing the child-box mass from phs_k adds short-wavelength
  power) is plausible; we have not tested it.
* C2: the sign, the O((k dx)^2) order and the independence of the time step are right.
* C3: we withdraw the "force-noise heating" explanation.  T_c follows the adiabat, as you
  showed (952 K predicted, 953 K observed).  Your first proposed test was already in our
  output.  On identical frozen straight paths (ckpt 33146, 0.4 yr, all 547,753 particles),
  the work of the gravity force is:

  | scheme | work [erg] |
  |---|---|
  | nested | +7.456e39 |
  | sum | +7.456e39 |
  | sum-gradient | +7.554e39 |

  So the sum-gradient force does +1.3% more work on the same paths: no gross bug.  Your
  claim that nested is 10-30% softer at the core peak is not supported by our data: the
  core-interior group of t_gravb B (200 targets) has a mean radial error, against a
  Plummer-softened direct sum, of −0.052 for nested and −0.063 for sum-gradient.  We have
  no radial bins near the centre yet; your suggestion to add them is noted.
* Q3 (no energy that a centred difference + CIC force conserves) and Q4 (no PM scheme
  conserves both energy and momentum exactly): agreed.
* The ledger caveat does not apply here.  kick_rung books the gravity work at the mean
  velocity over the whole kick, gravity plus pressure.

## 2. Where we disagree: the size of the mismatch and the "CIC-matched" stencil

Your formula W/(−Δφ_CIC) = cos²(u/2) (u = k dx) assumes the path runs from one grid node to
the next.  We tested this numerically (tools/t_stencil.py, below): a periodic 3-D field of
plane waves, with the work integrated along straight paths and compared with the change of
the CIC-read potential.

| path | CD2 (1/2) | CD4 (2/3, −1/12) | your (3/4, −1/8) |
|---|---|---|---|
| node to node, u = 0.196 / 0.589 / 0.982 | 0.99039 / 0.91573 / 0.77779 | 0.99674 / 0.96718 / 0.89301 | 0.99991 / 0.99290 / 0.95062 |
| start anywhere, along an axis | 0.99363 / 0.94301 / 0.84663 | 1.00000 / 0.99599 / 0.97206 | 1.00318 / 1.02247 / 1.03477 |
| start anywhere, random direction | 0.99364 / 0.96648 / 0.89609 | 1.00000 / 0.99825 / 0.98442 | 1.00318 / 1.01414 / 1.02858 |

For node-to-node paths your formulas cos²(u/2) and 1 − sin⁴(u/2) are reproduced to all
digits.  For paths that start anywhere (as particles do), the ratio is the stencil's own
symbol D(u)/k:

| stencil | D(u)/k |
|---|---|
| CD2 | sin(u)/u = 1 − u²/6 |
| CD4 | 1 − O(u⁴) |
| (3/4, −1/8) | 1 + u²/12 |

All three match the measurements to ~3e-4.

Our reading: the CIC interpolation factor sinc²(u/2) multiplies both the read force and the
read potential, and cancels in the average over starting positions.  The node-to-node
interval picks out one phase, where the aliased terms do not average out.  So (3/4, −1/8)
over-corrects: in the run it would give a gravity error of the opposite sign, about half the
size of CD2's.  The standard CD4 (2/3, −1/12) is the one that removes the u² term.  At the
inferred u ~ 0.19 (−u²/6 = −6e-3, the measured one-level mismatch), CD4 leaves ~1e-5.

## 3. Questions

1. Do you agree that for particles crossing cells at random phases the relevant ratio is
   D(u)/k and not cos²(u/2)?  If not, what is wrong in the test (section 5)?
2. Plan: `--grav-stencil 4`, the CD4 grid field on each level, with CD2 fallback within 2
   cells of a box face (nested), or a third ghost layer (sum).  Does the fallback band
   reintroduce a significant error?  Particles near box faces also see the level-boundary
   asymmetry.  Is there a better treatment of the band than CD2?
3. The single-particle self-force test of g_dread (section 4) is still to do.  Is the self
   term in g_dread correct?  It is meant to make the force exactly −∂Egrav/∂x with Egrav as
   in potential_energy_sum (½ m (phb − m φ_self) on the own level).
4. Given that the first core's compression rate responds strongly to ~1% force changes,
   which force accuracy measure should decide between schemes?  The candidates: energy
   consistency, error against direct summation, or something else.

## 4. Gravity code (excerpts)

### grid.py: default (nested) field, read and booked energy
```python
    @ti.kernel
    def grad(self):
        for I in ti.grouped(self.phi):
            a = ti.Vector([0.0, 0.0, 0.0])
            for k in ti.static(range(3)):
                ip = I; im = I
                ip[k] = ti.min(I[k] + 1, self.N - 1); im[k] = ti.max(I[k] - 1, 0)
                a[k] = -(self.phi[ip] - self.phi[im]) / ((ip[k] - im[k]) * self.dx)
            self.acc[I] = a
```
```python
    @ti.func
    def cic_vec(self, F: ti.template(), x):
        u = (x - self.lo_f[None]) / self.dx - 0.5
        b = ti.cast(ti.floor(u), ti.i32); fr = u - b
        a = ti.Vector([0.0, 0.0, 0.0])
        for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
            cc = ti.max(ti.min(b + o, self.N - 1), 0)
            wt = 1.0
            for k in ti.static(range(3)):
                wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
            a += wt * F[cc]
        return a
```
```python
    @ti.func
    def green_at(self, d):
        r = ti.sqrt(ti.cast(d.dot(d), ti.f32)) * self.dx
        if d.dot(d) == 0:
            r = 0.5 * self.dx
        return -CodeUnits.G / r
```
```python
    @ti.kernel
    def potential_energy(self) -> ti.f64:
        """sum of m (phi - phi_self)/2 over particles whose leaf is this level
        [M_sun (AU/yr)^2].  phi_self, the potential of a particle's own CIC cloud,
        exerts no force but would add noise as particles move between cells."""
        s = ti.cast(0.0, ti.f64)
        for p in range(self.gas.n[None]):
            if self.gas.lev_leaf[p] == self.level and self.gas.m[p] > 0:
                u = (self.gas.x[p] - self.lo_f[None]) / self.dx - 0.5
                b = ti.cast(ti.floor(u), ti.i32); fr = u - b
                ph = 0.0; ps = 0.0
                for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                    cc = ti.max(ti.min(b + o, self.N - 1), 0)
                    wt = 1.0
                    for k in ti.static(range(3)):
                        wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
                    ph += wt * self.phi[cc]
                    for o2 in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                        wt2 = 1.0
                        for k in ti.static(range(3)):
                            wt2 *= fr[k] if o2[k] == 1 else 1.0 - fr[k]
                        ps += wt * wt2 * self.green_at(o - o2)
                s += 0.5 * ti.cast(self.gas.m[p], ti.f64) * ti.cast(ph - ps * self.gas.m[p], ti.f64)
        return s
```
```python
    @ti.func
    def grav_acc(self, p):
        """gravitational acceleration of particle p [AU/yr^2]: default, this level's centred-
        difference field, CIC-read; --grav-levels sum: gas.ag, filled by Hierarchy.grav_gather"""
        a = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(getattr(self.gas, 'grav_sum', False)):
            a = self.gas.ag[p]
        else:
            a = self.cic_vec(self.acc, self.gas.x[p])
        return a
```

In kick_rung the gravity kick is `dvg = self.grav_acc(p) * h / AU_YR_PER_KMS; v += dvg`,
and the booked gravity work is a·v̄ at the mean velocity over the whole kick.

### grid.py: Green functions and the sum-mode FFT
```python
    def green(self):
        if self._green is None:
            N = self.N; n2 = 2 * N
            i = np.fft.fftfreq(n2, 1.0 / n2)
            X, Yy, Zz = np.meshgrid(i, i, i, indexing="ij")
            r = np.sqrt(X**2 + Yy**2 + Zz**2) * self.dx
            r[0, 0, 0] = 0.5 * self.dx            # softened self-cell
            self._green = fft_green(-CodeUnits.G / r * self.dx**3)
        return self._green
```
```python
    def green_g(self):
        """Green function for fft_conv_g (period 2N+8; self cell softened as in green())"""
        if getattr(self, '_green_g', None) is None:
            P = 2 * self.N + 8
            i = np.fft.fftfreq(P, 1.0 / P)
            X, Yy, Zz = np.meshgrid(i, i, i, indexing="ij")
            r = np.sqrt(X**2 + Yy**2 + Zz**2) * self.dx
            r[0, 0, 0] = 0.5 * self.dx
            self._green_g = fft_green(-CodeUnits.G / r * self.dx**3)
        return self._green_g
```
```python
def fft_conv_g(rhox, green, N):
    """--grav-levels sum: potential on (N+4)^3 cells -2..N+1 (index = cell + 2) of an (N+2)^3
    mass grid on cells -1..N (index = cell + 1), with a (2N+8)-periodic Green function
    (Mesh.green_g).  Separations reach N+2 < (2N+8)/2: isolated, and every cell a CIC read
    or a centred difference at a particle inside the box touches is a true potential value
    (ghost cells included), so reads are the exact transpose of deposits."""
    P = 2 * N + 8
    pad = np.zeros((P,) * 3, np.float32); pad[1:N + 3, 1:N + 3, 1:N + 3] = rhox
    if _cp is not None:
        pg = _cp.asarray(pad)
        return _cp.asnumpy(_cp.fft.irfftn(_cp.fft.rfftn(pg) * green, s=pad.shape)[:N + 4, :N + 4, :N + 4])
    if _sfft is not None:
        return _sfft.irfftn(_sfft.rfftn(pad, workers=-1) * green, s=pad.shape, workers=-1)[:N + 4, :N + 4, :N + 4]
    return np.fft.irfftn(np.fft.rfftn(pad) * green, s=pad.shape)[:N + 4, :N + 4, :N + 4]
```

### grid.py: sum / sum-gradient read, gather and energy
```python
    @ti.func
    def g_read(self, F: ti.template(), x):
        """--grav-levels sum: CIC read at x of the potential F (ghost-layer grid) and of its
        centred-difference acceleration [AU/yr^2]"""
        u = (x - self.lo_f[None]) / self.dx - 0.5
        b = ti.cast(ti.floor(u), ti.i32); fr = u - b
        a = ti.Vector([0.0, 0.0, 0.0]); ph = 0.0
        for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
            c = ti.max(ti.min(b + o + 2, self.N + 2), 1)
            wt = 1.0
            for k in ti.static(range(3)):
                wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
            ph += wt * F[c]
            for k in ti.static(range(3)):
                e = ti.Vector([0, 0, 0]); e[k] = 1
                a[k] += -wt * (F[c + e] - F[c - e]) / (2.0 * self.dx)
        return a, ph
```
```python
    @ti.func
    def g_dread(self, F: ti.template(), x, mself):
        """--grav-levels sum-gradient: acceleration as the exact gradient of the CIC-read
        potential, -sum_o grad(w_o) F[o], plus (own level, mself = the particle's mass) the
        gradient of its own cloud's term, + mself grad(phi_self) / 2, so that the force is
        exactly minus the gradient of the booked Egrav"""
        u = (x - self.lo_f[None]) / self.dx - 0.5
        b = ti.cast(ti.floor(u), ti.i32); fr = u - b
        a = ti.Vector([0.0, 0.0, 0.0])
        f0 = F[ti.max(ti.min(b + 2, self.N + 2), 1)]       # subtracted: the weight gradients sum to 0
        for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
            c = ti.max(ti.min(b + o + 2, self.N + 2), 1)
            dw = ti.Vector([0.0, 0.0, 0.0])
            for k in ti.static(range(3)):
                d = (1.0 if o[k] == 1 else -1.0) / self.dx
                for j in ti.static(range(3)):
                    if ti.static(j != k):
                        d *= fr[j] if o[j] == 1 else 1.0 - fr[j]
                dw[k] = d
            ws = 0.0
            for o2 in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                w2 = 1.0
                for k in ti.static(range(3)):
                    w2 *= fr[k] if o2[k] == 1 else 1.0 - fr[k]
                ws += w2 * self.green_at(o - o2)
            a += dw * (-(F[c] - f0) + mself * ws)
        return a
```
```python
    @ti.kernel
    def grav_gather(self, first: ti.i32):
        """--grav-levels sum: add this level's part of the acceleration to gas.ag: phs for
        particles whose leaf is finer, phb for this level's own (level 0 first zeroes it)"""
        for p in range(self.gas.n[None]):
            if first == 1:
                self.gas.ag[p] = ti.Vector([0.0, 0.0, 0.0])
            if self.gas.m[p] > 0:
                L = self.gas.lev_leaf[p]
                if ti.static(getattr(self.gas, 'grav_gread', False)):
                    if L > self.level:
                        self.gas.ag[p] += self.g_dread(self.phs, self.gas.x[p], 0.0)
                    elif L == self.level:
                        self.gas.ag[p] += self.g_dread(self.phb, self.gas.x[p], self.gas.m[p])
                else:
                    if L > self.level:
                        a, ph = self.g_read(self.phs, self.gas.x[p])
                        self.gas.ag[p] += a
                    elif L == self.level:
                        a, ph = self.g_read(self.phb, self.gas.x[p])
                        self.gas.ag[p] += a
```
```python
    @ti.kernel
    def potential_energy_sum(self) -> ti.f64:
        """--grav-levels sum: this level's part of Egrav [M_sun (AU/yr)^2]: 1/2 m phs for
        finer particles, 1/2 m (phb - m phi_self) for this level's own"""
        s = ti.cast(0.0, ti.f64)
        for p in range(self.gas.n[None]):
            if self.gas.m[p] > 0:
                L = self.gas.lev_leaf[p]
                if L > self.level:
                    a, ph = self.g_read(self.phs, self.gas.x[p])
                    s += 0.5 * ti.cast(self.gas.m[p], ti.f64) * ti.cast(ph, ti.f64)
                elif L == self.level:
                    a, ph = self.g_read(self.phb, self.gas.x[p])
                    u = (self.gas.x[p] - self.lo_f[None]) / self.dx - 0.5
                    fr = u - ti.floor(u)
                    ps = 0.0
                    for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                        for o2 in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                            wt = 1.0
                            for k in ti.static(range(3)):
                                wt *= (fr[k] if o[k] == 1 else 1.0 - fr[k]) * (fr[k] if o2[k] == 1 else 1.0 - fr[k])
                            ps += wt * self.green_at(o - o2)
                    s += 0.5 * ti.cast(self.gas.m[p], ti.f64) * ti.cast(ph - ps * self.gas.m[p], ti.f64)
        return s
```

### hierarchy.py: nested solve (gravity()), level interpolation, energy
```python
def _interp_child(phi_p, o, N):
    """trilinear interpolation of a parent field onto child cell centres"""
    j = (np.arange(N) + 0.5) / 2.0 - 0.5
    if _mapc is not None:
        g = np.meshgrid(o[0] + j, o[1] + j, o[2] + j, indexing="ij")
        return _mapc(phi_p, g, order=1, mode="nearest").astype(np.float32)
    # separable fallback
    out = phi_p
    for ax in range(3):
        x = np.clip(o[ax] + j, 0, phi_p.shape[ax] - 1)
        i0 = np.floor(x).astype(int); i1 = np.minimum(i0 + 1, phi_p.shape[ax] - 1); f = x - i0
        a = np.take(out, i0, axis=ax); b = np.take(out, i1, axis=ax)
        sh = [1, 1, 1]; sh[ax] = -1
        out = a * (1 - f.reshape(sh)) + b * f.reshape(sh)
    return out.astype(np.float32)
```
```python
    def gravity(self, step=None, due_levels=None):
        """Nested potential.  With `step` given, level k is recomputed only every
        min(2^(finest-k), grav_cap) steps (coarse levels change slowly; the step
        size is set by the finest level), reusing its cached outside potential
        in between; finer levels are always updated when a coarser one is.
        Without `step` (start, new level, restart) every level is recomputed."""
        N = self.N
        nl = len(self.levels)
        split = bool(getattr(self, "grav_split", False))
        gsum = self.grav_sum
        if not hasattr(self, "_phi_np"):
            self._phi_np, self._ext = {}, {}
        if not hasattr(self, "_outer"):
            self._outer = {}                     # split: (outside + shell potential, had a child)
        parent_updated = False
        for k, l in enumerate(self.levels):
            if due_levels is not None:          # hierarchical time steps: levels whose step ends now
                due = k in due_levels or k not in self._phi_np or parent_updated
            else:
                interval = 1 if step is None else min(2 ** (nl - 1 - k), self.grav_cap)
                due = step is None or k not in self._phi_np or parent_updated or step % interval == 0
            if not due:
                parent_updated = False
                continue
            if gsum:
                child = k + 1 < nl
                gg = l.green_g()
                sh = fft_conv_g(l.rho_set(k, k) if child else l.rho_set(k), gg, N)
                bx = sh + fft_conv_g(l.rho_set(k + 1), gg, N) if child else sh
                l.phs.from_numpy(sh.astype(np.float32)); l.phb.from_numpy(bx.astype(np.float32))
                l.phi.from_numpy(bx[2:N + 2, 2:N + 2, 2:N + 2].astype(np.float32))   # for other users of phi
                self._phi_np[k] = None
                parent_updated = True
                continue
            if split:
                # this level's own particles in two disjoint parts: the shell (leaf exactly
                # k) and those inside the child box (leaf > k).  The child is handed
                # outside + shell, so nothing is ever subtracted: no float32 cancellation
                # of the core's large potential (an earlier version subtracted a second
                # deposit of the inner particles; its round-off did not cancel: Egrav
                # scattered by 5e36 erg between identical evaluations)
                o = self.offsets[k] if k > 0 else None
                if k > 0 and (parent_updated or k not in self._ext):
                    oc = self._outer.get(k - 1)
                    if oc is not None and oc[1]:
                        self._ext[k] = _interp_child(oc[0], o, N)
                    else:   # parent last solved without a child (level just added): subtract
                        p = self.levels[k - 1]
                        self._ext[k] = _interp_child(self._phi_np[k - 1] - fft_conv_x(p.rho_set(k), p.green(), N), o, N)
                child = k + 1 < nl
                shell = fft_conv_x(l.rho_set(k, k) if child else l.rho_set(k), l.green(), N)
                outer = shell if k == 0 else self._ext[k] + shell
                self._outer[k] = (outer, child)
                phi = outer + fft_conv_x(l.rho_set(k + 1), l.green(), N) if child else outer
            else:
                rho = l.rhoc.to_numpy()
                phi_in = fft_conv(rho, l.green(), N)
                if k == 0:
                    phi = phi_in
                else:
                    if parent_updated or k not in self._ext:
                        p = self.levels[k - 1]; o = self.offsets[k]; n = N // 2
                        rp = p.rhoc.to_numpy(); mask = np.zeros_like(rp)
                        mask[o[0]:o[0] + n, o[1]:o[1] + n, o[2]:o[2] + n] = rp[o[0]:o[0] + n, o[1]:o[1] + n, o[2]:o[2] + n]
                        self._ext[k] = _interp_child(self._phi_np[k - 1] - fft_conv(mask, p.green(), N), o, N)
                    phi = self._ext[k] + phi_in
            self._phi_np[k] = phi
            l.phi.from_numpy(phi.astype(np.float32))
            if l.acc is not None:
                l.grad()
            parent_updated = True
```
```python
    def potential_energy(self):
        if self.grav_sum:
            return sum(l.potential_energy_sum() for l in self.levels) * M_sun * (AU / yr) ** 2
        return sum(l.potential_energy() for l in self.levels) * M_sun * (AU / yr) ** 2
```

## 5. The test: tools/t_stencil.py (CPU, ~1 min; `MODE=node|axis|random`)
```python
# Energy consistency of a CIC-read difference-stencil force (3 Dec, CPU, no starsim code):
# work of the force along straight paths vs change of the CIC-read potential, for a periodic
# 3-D field of plane waves of wavenumber u = k dx.  Ratio W / (-dphi) = 1 means the force
# conserves the CIC-read energy (what Egrav books).  Stencils: a_i = -sum_s c_s (phi_{i+s} - phi_{i-s}) / dx
#   CD2 (1/2), CD4 (2/3, -1/12), Gemini's "CIC-matched" (3/4, -1/8).
# Paths: MODE=random (default; start anywhere, 3 cells long, random direction: what particles do),
#        MODE=axis (waves and paths along x), MODE=node (along x, from one grid node to the next).
# Theory: random/axis -> D(u)/k (CD2 sin u/u = 1 - u^2/6; CD4 1 - O(u^4); (3/4,-1/8) 1 + u^2/12);
#         node        -> D(u)/k * cos(u/2) / sinc(u/2) (CD2 cos^2(u/2), (3/4,-1/8) 1 - sin^4(u/2)).
#   python tools\t_stencil.py        (~1 min)
import os, numpy as np
MODE = os.environ.get('MODE', 'random')
rng = np.random.default_rng(3); N = 32
ST = {'CD2': [(1, 0.5)], 'CD4 (2/3,-1/12)': [(1, 2/3), (2, -1/12)], '(3/4,-1/8)': [(1, 3/4), (2, -1/8)]}
def field(m0):
    i = np.arange(N); X = np.stack(np.meshgrid(i, i, i, indexing='ij'), -1).astype(float)
    f = np.zeros((N,) * 3)
    for _ in range(12):
        if MODE == 'random':
            while True:
                d = rng.normal(size=3); d /= np.linalg.norm(d); m = np.round(d * m0)
                if np.any(m): break
        else:
            m = np.array([m0, 0, 0])
        f += np.cos(2 * np.pi * (X @ m) / N + rng.random() * 6.3)
    return f
def acc(f, st):
    return np.stack([-sum(c * (np.roll(f, -s, k) - np.roll(f, s, k)) for s, c in st) for k in range(3)], -1)
def cic(F, x):
    b = np.floor(x).astype(int); fr = x - b; out = 0
    for o in np.ndindex(2, 2, 2):
        w = np.prod(np.where(np.array(o) == 1, fr, 1 - fr), -1); c = (b + np.array(o)) % N
        out = out + (w[:, None] if F.ndim == 4 else w) * F[c[:, 0], c[:, 1], c[:, 2]]
    return out
print(f"MODE={MODE}\n   u  " + "".join(f"{n:>17s} (theory)  " for n in ST))
for m0 in (1, 3, 5):
    u = 2 * np.pi * m0 / N; f = field(m0); P = 4000
    x0 = rng.random((P, 3)) * N
    if MODE == 'random':
        d = rng.normal(size=(P, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; L = 3.0
    else:
        d = np.tile([1.0, 0, 0], (P, 1)); L = 3.0
        if MODE == 'node':
            x0 = np.floor(x0); L = 1.0
    ns = 600; dphi = cic(f, (x0 + d * L) % N) - cic(f, x0 % N); line = f" {u:5.3f}"
    for st in ST.values():
        A = acc(f, st); W = 0
        for j in range(ns):
            W = W + np.sum(cic(A, (x0 + d * L * (j + 0.5) / ns) % N) * d, 1) * L / ns
        D = sum(2 * c * np.sin(s * u) for s, c in st) / u
        th = D * (np.cos(u / 2) / (np.sin(u / 2) / (u / 2)) if MODE == 'node' else 1.0)
        line += f"   {np.sum(W * -dphi) / np.sum(dphi ** 2):9.5f} ({th:8.5f})"
    print(line + ("   (random directions: per-axis u is smaller, no single theory value)" if MODE == 'random' else ""))
```
