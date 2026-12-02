"""Summary plots of a run from its snapshot headers.

    python -m starsim.plot_run runs/be1 [--out run_summary.png]

Panel 1: central temperature vs central density, with the widely used
barotropic fit to radiation-hydrodynamic collapse calculations
(T = T0 [1 + (rho/1e-13)^0.4], Masunaga & Inutsuka 2000 style) for reference.
Panel 2: central density vs time before the end of the run.
Panel 3: energy budget drift relative to the starting gravitational energy.
Panel 4: number of refinement levels and finest cell size.
Panels 5-6 (when the run has them): the first core (gas denser than 1e-12
g/cm^3): mass and 90%-mass radius, and its infall speed relative to free fall
(well below 1 = held up by pressure) with its mass growth rate.
"""
import argparse, glob, json, os, struct
import numpy as np


def headers(run):
    hs = []
    for f in sorted(glob.glob(os.path.join(run, "snapshots", "*.ssnp"))):
        with open(f, "rb") as fh:
            b = fh.read(8); n = struct.unpack("<I", b[4:8])[0]
            hs.append(json.loads(fh.read(n)))
    hs.sort(key=lambda h: h["t_yr"])
    return hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = headers(a.run)
    d = {k: np.array([h["diag"][k] for h in hs]) for k in ("t", "rho_max", "T_c", "Etot", "Egrav", "levels", "dx_min_AU")}
    fc = {k: np.array([h["diag"].get(k, 0.0) for h in hs]) for k in ("fc_M", "fc_R", "fc_vr", "fc_Mdot")}
    has_fc = bool((fc["fc_M"] > 0).any())
    fig, ax = plt.subplots(3 if has_fc else 2, 2, figsize=(12, 12.5 if has_fc else 8.5))
    x = ax[0, 0]
    x.loglog(d["rho_max"], d["T_c"], "o-", ms=3, label="this run (centre, 2x2x2-cell blocks)")
    r = np.geomspace(1e-19, 1e-8, 200)
    T0 = 8.0                       # the same reference the run's log compares with
    x.loglog(r, T0 * (1 + (r / 1e-13) ** 0.4), "--", color="0.5",
             label=f"barotropic fit, T0={T0:.0f} K (reference)")
    x.set_xlabel("central density [g/cm$^3$]"); x.set_ylabel("central temperature [K]"); x.legend()
    x.set_title("Thermal history of the centre")
    x = ax[0, 1]
    tend = d["t"][-1]
    x.loglog(np.maximum(tend - d["t"], 1e-3), d["rho_max"], "o-", ms=3)
    x.invert_xaxis(); x.set_xlabel("time before last snapshot [yr]"); x.set_ylabel("central density [g/cm$^3$]")
    x.set_title("Collapse of the centre")
    x = ax[1, 0]
    x.plot(d["t"], (d["Etot"] - d["Etot"][0]) / abs(d["Egrav"][0]) * 100, "-")
    x.set_xlabel("time [yr]"); x.set_ylabel("energy drift [% of |E_grav,0|]")
    x.set_title("Energy budget (gas + gravity + radiation + losses - CR input)")
    x = ax[1, 1]
    x.plot(d["t"], d["levels"], "-", label="levels")
    x2 = x.twinx(); x2.semilogy(d["t"], d["dx_min_AU"], "-", color="C1", label="finest cell [AU]")
    x.set_xlabel("time [yr]"); x.set_ylabel("refinement levels"); x2.set_ylabel("finest cell [AU]", color="C1")
    x.set_title("Refinement")
    if has_fc:
        k = fc["fc_M"] > 0
        t0 = d["t"][k][0]
        x = ax[2, 0]
        x.semilogy(d["t"][k] - t0, fc["fc_M"][k], "o-", ms=3, label="mass [M$_\\odot$]")
        x2 = x.twinx(); x2.semilogy(d["t"][k] - t0, fc["fc_R"][k], "s-", ms=3, color="C1", label="R$_{90}$ [AU]")
        x.set_xlabel(f"time since the first core appeared [yr] (t = {t0:.0f} yr)")
        x.set_ylabel("first-core mass [M$_\\odot$]"); x2.set_ylabel("90%-mass radius [AU]", color="C1")
        x.set_title("First core (gas denser than 1e-12 g/cm$^3$)")
        x = ax[2, 1]
        x.plot(d["t"][k] - t0, fc["fc_vr"][k], "o-", ms=3)
        x.axhline(1, color="0.6", ls=":"); x.set_ylim(bottom=min(0, fc["fc_vr"][k].min()))
        x.set_xlabel("time since the first core appeared [yr]")
        x.set_ylabel("infall speed / free-fall speed")
        x2 = x.twinx(); x2.plot(d["t"][k] - t0, fc["fc_Mdot"][k] * 1e6, "-", color="C2")
        x2.set_ylabel("dM/dt [10$^{-6}$ M$_\\odot$/yr] (noisy)", color="C2")
        x.set_title("Is it held up by pressure?  (infall/free-fall << 1)")
    fig.suptitle(hs[-1]["info"]); fig.tight_layout()
    out = a.out or os.path.join(a.run, "run_summary.png")
    fig.savefig(out, dpi=110); print("wrote", out)


if __name__ == "__main__":
    main()
