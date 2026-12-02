"""EOS lab: measure the equation of state that *emerges* from the particle
model and compare it with textbook equilibrium curves.

Experiment: a well-mixed box of DSMC parcels is compressed slowly and
adiabatically (homologous compression, no radiation), at a rate set by the
free-fall time of the current density, as in a collapsing core.  We record the
measured pressure, temperatures and composition and derive the effective
adiabatic index Gamma = dlnP/dln rho.  Reference curves (Gamma_1 of the
equilibrium EOS, Saha / dissociation fractions) are drawn for comparison.

Run:  python -m starsim.eoslab  [--n 20000] [--arch cpu|cuda] [--out eos_lab.png]
"""
import argparse, json, time
import numpy as np


def run(n=20000, rho0=1e-13, T0=15.0, rho1=1e-1, dlnrho=0.005, steps_per_meas=10,
        speed=0.005, arch="cpu", seed=1, verbose=True, profile=False):
    import taichi as ti
    ti.init(arch=getattr(ti, arch), random_seed=seed, offline_cache=True, log_level=ti.ERROR)
    from .dsmc import Gas
    from .prof import Prof
    pr = Prof(profile)
    from .constants import G
    g = Gas(n)
    g.init_uniform(n, T0, 1.0, 0.0, e_frac=1.0)
    rho = rho0
    rows = []
    t0 = time.time(); step = 0
    lnfac = np.exp(dlnrho / 3.0)
    while rho < rho1:
        # time per step: a fraction `speed` of the free-fall time per e-fold in density
        t_ff = np.sqrt(3 * np.pi / (32 * G * rho))
        dt = dlnrho * t_ff          # one e-fold in density per free-fall time
        pr.start()
        g.scale_velocities(lnfac)
        rho *= np.exp(dlnrho)
        g.pair_mixed()
        pr.lap("pairing")
        g.collide_pairs(dt, 1, rho)
        pr.lap("collisions+chemistry")
        pr.step_done()
        step += 1
        if step % steps_per_meas == 0:
            m = g.measure()
            pr.lap("measure")
            rows.append(dict(rho=rho, P=rho * m["P_over_rho"], T=m["T"], T_int=m["T_int"],
                             f2=m["f2"], fi=m["fi"], u=m["u"]))
            if verbose and step % (steps_per_meas * 50) == 0:
                print(f"step {step:6d} rho={rho:.2e} T={m['T']:9.1f} Tint={m['T_int']:9.1f} "
                      f"f2={m['f2']:.3f} fi={m['fi']:.2e}  ({time.time()-t0:.0f}s)", flush=True)
                if profile:
                    print(pr.report(), flush=True)
    return rows


def analyse(rows, out="eos_lab.png"):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import microphysics as mp
    r = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    lr, lP = np.log(r["rho"]), np.log(r["P"])
    # measured Gamma: local linear fit over a sliding window
    w = 15; G = np.full(len(lr), np.nan)
    for i in range(w, len(lr) - w):
        G[i] = np.polyfit(lr[i - w:i + w], lP[i - w:i + w], 1)[0]
    Gth = mp.gamma1(r["rho"], r["T"])
    f2e, fie = mp.equilibrium_fractions(r["rho"], r["T"])
    # reference adiabat: integrate du = P/rho^2 drho with the equilibrium EOS
    Tref = [r["T"][0]]; rho_ref = r["rho"]
    _, u, _, _ = mp.eos_state(rho_ref[0], np.array([Tref[0]]))
    u = u[0]
    for k in range(1, len(rho_ref)):
        P, _, _, _ = mp.eos_state(rho_ref[k - 1], np.array([Tref[-1]]))
        u += P[0] / rho_ref[k - 1] ** 2 * (rho_ref[k] - rho_ref[k - 1])
        Tref.append(mp.T_from_u(rho_ref[k], np.array([u]))[0])
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    a = ax[0, 0]
    a.plot(r["T"], G, ".", ms=3, label="measured from particles")
    a.plot(r["T"], Gth, "-", lw=2, label="equilibrium EOS (theory)")
    a.set_xscale("log"); a.set_xlabel("temperature [K]"); a.set_ylabel("adiabatic index  dlnP / dln rho")
    a.axhline(5 / 3, color="0.7", ls=":"); a.axhline(7 / 5, color="0.7", ls=":")
    a.text(12, 5 / 3 + 0.01, "5/3", color="0.5"); a.text(12, 1.41, "7/5", color="0.5")
    a.set_ylim(0.95, 1.75); a.legend(); a.set_title("Emergent adiabatic index")
    a = ax[0, 1]
    a.loglog(r["rho"], r["T"], ".", ms=3, label="measured T (translational)")
    a.loglog(r["rho"], r["T_int"], ".", ms=2, alpha=.5, label="measured T (rotation/vibration)")
    a.loglog(rho_ref, Tref, "-", lw=2, label="equilibrium adiabat (theory)")
    a.set_xlabel("density [g/cm$^3$]"); a.set_ylabel("temperature [K]"); a.legend(); a.set_title("Adiabatic compression path")
    a = ax[1, 0]
    a.semilogx(r["T"], r["f2"], ".", ms=3, label="H$_2$ fraction (measured)")
    a.semilogx(r["T"], f2e, "-", lw=2, label="H$_2$ fraction (equilibrium at measured rho, T)")
    a.semilogx(r["T"], r["fi"], ".", ms=3, label="ionised fraction (measured)")
    a.semilogx(r["T"], fie, "-", lw=2, label="ionised fraction (Saha)")
    a.set_xlabel("temperature [K]"); a.set_ylabel("fraction of H nuclei"); a.legend(fontsize=8)
    a.set_title("Composition")
    a = ax[1, 1]
    du = (r["u"] - np.cumsum(np.r_[0, 0.5 * (r["P"][1:] / r["rho"][1:] ** 2 + r["P"][:-1] / r["rho"][:-1] ** 2)
                                    * np.diff(r["rho"])]) - r["u"][0]) / r["u"]
    a.semilogx(r["rho"], du * 100, "-")
    a.set_xlabel("density [g/cm$^3$]"); a.set_ylabel("energy error [% of u]")
    a.set_title("Energy check: u - (u0 + integral P/rho$^2$ d rho)")
    fig.suptitle("EOS lab: equation of state measured from the particle model vs theory")
    fig.tight_layout(); fig.savefig(out, dpi=110)
    return dict(out=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--arch", default="cpu", help="cpu, cuda or vulkan")
    ap.add_argument("--rho1", type=float, default=1e-1)
    ap.add_argument("--dlnrho", type=float, default=0.005)
    ap.add_argument("--out", default="eos_lab.png")
    ap.add_argument("--profile", action="store_true", help="print milliseconds per step for each part")
    a = ap.parse_args()
    rows = run(n=a.n, arch=a.arch, rho1=a.rho1, dlnrho=a.dlnrho, profile=a.profile)
    json.dump(rows, open(a.out.rsplit(".", 1)[0] + ".json", "w"))
    analyse(rows, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
