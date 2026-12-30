"""
Model continua from MARCS atmospheres with Adora: log F_nu [erg/s/cm2/Hz] vs wavelength [Angstrom].

Every MARCS model found in --marcs-dir is computed (model by model) and plotted:
colour = Teff, line style = log g (solid: >= 4, dash-dot: 3-4, dashed: < 3),
dotted = Planck blackbody pi * B_nu(Teff) for reference.

    python continua_plot.py --recompute                       # all models in models_grid
    python continua_plot.py --recompute --logg 4.5 2.5        # only these gravities (and in the plot)
    python continua_plot.py                                   # replot from continua.npz, no recomputation

Flux F = 2 pi * Int I(mu) mu dmu, Gauss-Legendre nodes in mu. Adora has no mu argument, so the angle
is applied by scaling the layer thickness dz -> dz/mu (plane-parallel path length).
Only standard-mixture, [Fe/H] = 0 models are used (parsed from the file names).
"""

import os, sys, re, glob, argparse
ADORA = os.environ.get("ADORA_REPO", os.path.expanduser("~/Adora_exp_David"))
sys.path.insert(0, ADORA)
sys.path.insert(0, os.path.join(ADORA, "3dtesting"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import adora_precision                                  # float64 switch, must come before jax work
import numpy as np
import jax.numpy as jnp
import lightweaver as lw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from lineop import read_kurucz
from synth3d import synth_cube_map
from marcs_loader import load_marcs_cube

LINELIST = os.path.join(ADORA, "kurucz_6301_6302.linelist")   # only 2 Fe I lines at 6301-6303 A: irrelevant here
C_A = 2.99792458e18                                     # c in Angstrom/s
C_CGS = 2.99792458e10                                   # c in cm/s
H_CGS = 6.62607015e-27                                  # h in erg*s
KB_CGS = 1.380649e-16                                   # k_B in erg/K

# file name: p5750_g+4.5_m0.0_t02_st_z+0.00_a+0.00_...  -> geometry, Teff, log g, mass, xi, [Fe/H], [alpha/Fe]
_RX = re.compile(r"^([ps])(\d+)_g([+-]\d+\.\d+)_m(\d+\.\d+)_t(\d+)_st_z([+-]\d+\.\d+)_a([+-]\d+\.\d+)")


def planck_flux_nu(lam_A, T):
    """Blackbody emergent flux pi * B_nu(T) in erg / (s cm^2 Hz)."""
    nu = C_A / lam_A
    x = (H_CGS * nu) / (KB_CGS * T)
    return np.pi * (2.0 * H_CGS * nu**3 / C_CGS**2) / np.expm1(x)


def index_marcs(root, loggs=None):
    """Standard mixture, solar [Fe/H] and [alpha/Fe]; one file per (Teff, log g, geometry, mass), xi nearest to 2 km/s."""
    best = {}
    files = glob.glob(os.path.join(root, "**", "*.mod.gz"), recursive=True) + \
            glob.glob(os.path.join(root, "**", "*.mod"), recursive=True)
    for p in files:
        m = _RX.match(os.path.basename(p))
        if not m or abs(float(m.group(6))) > 1e-6 or abs(float(m.group(7))) > 1e-6:
            continue
        d = dict(path=p, teff=float(m.group(2)), logg=float(m.group(3)), geo=m.group(1),
                 mass=float(m.group(4)), xi=int(m.group(5)))
        if loggs and not any(abs(d["logg"] - g) < 0.01 for g in loggs):
            continue
        k = (d["teff"], d["logg"], d["geo"], d["mass"])
        if k not in best or abs(d["xi"] - 2) < abs(best[k]["xi"] - 2):
            best[k] = d
    return sorted(best.values(), key=lambda d: (d["teff"], -d["logg"]))


def with_model_abundances(adata, abund_rel_h):
    """Replace the line-list abundances (Lightweaver defaults) with the model's own."""
    import dataclasses
    new = jnp.asarray([abund_rel_h.get(int(z), float(a))
                       for z, a in zip(np.asarray(adata.elem), np.asarray(adata.abund))])
    return dataclasses.replace(adata, abund=new)


def make_waves(lo=3000.0, hi=10500.0, n=220):
    """Air wavelengths [A] with extra points on both sides of the Balmer and Paschen edges; Adora wants vacuum nm."""
    lam = np.linspace(lo, hi, n)
    edges = np.array([3646.0, 8204.0])
    lam = np.sort(np.concatenate([lam, edges - 2.0, edges + 2.0]))
    return lam, np.asarray(lw.air_to_vac(lam / 10.0))


def flux_nu(path, waves_vac_nm, lam_A, adata, mus, wts):
    """One model -> F_nu(lambda) [erg/s/cm2/Hz], emergent flux."""
    cube, dz, meta = load_marcs_cube(path)
    ad = with_model_abundances(adata, meta["abund_rel_h"])
    Inu = []
    for mu in mus:
        I = synth_cube_map(waves_vac_nm, dz / mu, cube, adata=ad, forward_only=True, progress=False)
        I = np.asarray(I)[0, 0, 0]                                   # Stokes I, kW/(m2 sr nm)
        Inu.append(I * 1e5 * lam_A**2 / C_A)                         # -> erg/(s cm2 Hz sr)
    F = 2 * np.pi * sum(w * mu * i for w, mu, i in zip(wts, mus, Inu))
    return F, meta


def style(logg):
    return "-" if logg >= 4.0 else ("-." if logg >= 3.0 else "--")


def spread(y, gap):
    """Move label heights apart so neighbours are at least `gap` from each other (keeps the order)."""
    y = np.asarray(y, float)
    out = y.copy()
    order = np.argsort(y)
    for a, b in zip(order[:-1], order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out - (out - y).mean()                       # re-centre so labels do not drift upward


SOLAR_TEFF = 5772.0   # S0 = Teff / 5772 K (reproduces all six S0 values in Gray's figure)


def plot(res, lam_A, out_png):
    curves = sorted(res.values(), key=lambda r: (r["teff"], -r["logg"]))
    teffs = sorted({r["teff"] for r in curves})
    norm = matplotlib.colors.Normalize(min(teffs), max(teffs))
    cmap = plt.get_cmap("turbo_r")                      # cool = red, hot = blue

    fig, ax = plt.subplots(figsize=(9, 6.5), layout="constrained")
    for r in curves:
        r["y"] = np.log10(r["F"])
        ax.plot(lam_A, r["y"], style(r["logg"]), color=cmap(norm(r["teff"])), lw=1.4)

    # Planck blackbody reference curves: one dotted curve per Teff
    for T in teffs:
        ax.plot(lam_A, np.log10(planck_flux_nu(lam_A, T)), ":", color=cmap(norm(T)), lw=1.0, alpha=0.8)

    ymin = min(r["y"].min() for r in curves)
    ymax = max(r["y"].max() for r in curves)

    # Legend 1
    teff_handles = [Line2D([], [], color=cmap(norm(T)), lw=2.0) for T in reversed(teffs)]
    teff_labels = [rf"$S_0$ = {T / SOLAR_TEFF:.2f},  {T:,.0f} K" for T in reversed(teffs)]
    leg_teff = ax.legend(teff_handles, teff_labels, loc="lower left", bbox_to_anchor=(0.80, 0.17), fontsize=8, frameon=True, framealpha=0.85, ncol=1)
    ax.add_artist(leg_teff)

    # Legend 2
    style_handles = [Line2D([], [], color="k", ls=s) for s in ("-", "-.", "--", ":")]
    style_labels = ["log g >= 4", "3 <= log g < 4", "log g < 3", r"Planck $\pi B_\nu(T_{\rm eff})$"]
    ax.legend(style_handles, style_labels, loc="lower left", bbox_to_anchor=(0.814, 0.03), fontsize=8, frameon=True, framealpha=0.85)

    ax.set(xlim=(lam_A[0], lam_A[-1]),
           ylim=(np.floor(ymin * 2) / 2, np.ceil(ymax * 2) / 2 + 0.1),
           xlabel=r"$\lambda$  [$\AA$]", ylabel=r"log $F_\nu$  [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]",
           title="MARCS model continua (Adora, 1D LTE)")
    ax.set_xticks(range(4000, 11000, 2000))
    fig.savefig(out_png, dpi=170)
    print("saved", out_png)



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--marcs-dir", default="models_grid")
    ap.add_argument("--logg", type=float, nargs="*", help="use only these log g values, e.g. --logg 4.5 2.5")
    ap.add_argument("--cache", default="continua.npz")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--n-mu", type=int, default=6)
    ap.add_argument("--out", default="gray_continua.png")
    a = ap.parse_args()

    lam_A, waves = make_waves()
    res = {}

    if os.path.exists(a.cache) and not a.recompute:
        z = np.load(a.cache, allow_pickle=True)
        lam_A, res = z["lam_A"], z["res"].item()
        if a.logg:
            res = {k: r for k, r in res.items() if any(abs(r["logg"] - g) < 0.01 for g in a.logg)}
        print("loaded", a.cache, "(use --recompute to redo)")
    else:
        idx = index_marcs(a.marcs_dir, a.logg)
        print(f"{len(idx)} MARCS models found in {a.marcs_dir}")
        if not idx:
            sys.exit("no matching .mod.gz files (standard mixture, solar [Fe/H]) - check --marcs-dir / --logg")
        mus, wts = np.polynomial.legendre.leggauss(a.n_mu)
        mus, wts = 0.5 * (mus + 1), 0.5 * wts                        # [-1, 1] -> [0, 1]
        adata = read_kurucz(LINELIST)

        for m in idx:
            name = os.path.basename(m["path"])
            try:
                F, meta = flux_nu(m["path"], waves, lam_A, adata, mus, wts)
            except Exception as e:
                print(f"FAILED   {name}: {type(e).__name__}: {e}")
                continue
            f = lambda lam: np.interp(lam, lam_A, F)
            bb5000 = np.interp(5000.0, lam_A, planck_flux_nu(lam_A, meta["teff"]))
            print(f"{meta['teff']:6.0f} K  g={meta['logg']:4.2f}  {meta['geometry'][:6]:6s} "
                  f"logF(5000)={np.log10(f(5000)):6.2f}  logF(8000)={np.log10(f(8000)):6.2f}  "
                  f"F/piB(5000)={f(5000) / bb5000:4.2f}  Balmer D={f(3648.0) / f(3644.0):5.2f}")
            res[name] = dict(F=F, teff=meta["teff"], logg=meta["logg"], geo=meta["geometry"])
        np.savez(a.cache, lam_A=lam_A, res=np.array(res, dtype=object))
        print("cached to", a.cache)

    if res:
        plot(res, lam_A, a.out)
    else:
        print("nothing to plot")
