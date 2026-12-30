# Load a 1D MARCS model (.mod or .mod.gz) into an Adora synth cube.
# Returns (cube, dz, meta): SI units, shape (1, 1, Nz), index 0 = DEEP boundary.
# usage: python marcs_loader.py model.mod.gz [out.npz]

import gzip, re, sys
import numpy as np

KB_CGS = 1.380649e-16       # erg/K
AMU_G = 1.6605390666e-24    # g
NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?")

# Atomic weights for Z = 1..30 (heavier elements are negligible for mean mass)
AW = [
    1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180,
    22.990, 24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078,
    44.956, 47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38,
]


def _floats(line):
    return [float(t.replace("D", "E").replace("d", "e")) for t in NUM.findall(line)]


def _row(line):
    try:
        return [float(t) for t in line.replace("D", "E").replace("d", "e").split()]
    except ValueError:
        return None


def _block(lines, i_header, n):
    """Read header line + n numeric rows into {column_name_lower: array}."""
    names = [s.lower() for s in lines[i_header].split()]
    rows = [_row(l) for l in lines[i_header + 1 : i_header + 1 + n]]
    data = np.array(rows, dtype=float)
    if data.shape != (n, len(names)):
        raise ValueError(f"Expected ({n}, {len(names)}) under {lines[i_header]!r}, got {data.shape}")
    return {name: data[:, i] for i, name in enumerate(names)}, i_header + 1 + n


def read_marcs(path):
    """Parse a MARCS .mod / .mod.gz file (CGS, top -> bottom)."""
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        L = f.read().splitlines()

    def hdr(key):
        return _floats(next(l for l in L[1:30] if key in l))

    # Abundances: log10(n_X / n_H) + 12 for Z = 1..92
    ia = next(i for i, l in enumerate(L) if "chemical number abundances" in l.lower())
    A = []
    for l in L[ia + 1 :]:
        r = _row(l)
        if r is None:
            break
        A += r
    abund = {z + 1: 10.0 ** (a - 12.0) for z, a in enumerate(A[:92])}

    n = int(_floats(next(l for l in L if "depth points" in l.lower()))[0])
    ims = next(i for i, l in enumerate(L) if "model structure" in l.lower())
    b1, j = _block(L, ims + 1, n)
    j = next(i for i in range(j, len(L)) if L[i].split()[:1] and L[i].split()[0].lower() == "k")
    b2, _ = _block(L, j, n)

    model_id = L[0].strip()
    feh, afe = hdr("Metallicity")[:2]
    return {
        "id": model_id,
        "geometry": "spherical" if model_id[:1].lower() == "s" else "plane-parallel",
        "teff": hdr("Teff")[0],
        "g": hdr("Surface gravity")[0],
        "xi_kms": hdr("Microturbulence")[0],
        "feh": feh,
        "afe": afe,
        "n": n,
        "abund_rel_h": abund,
        "T": b1["t"],
        "Pe": b1["pe"],
        "Pg": b1["pg"],
        "depth": b1["depth"],
        "lgtauR": b1["lgtaur"],
        "rho": b2["density"],
        "rhox": b2["rhox"],
    }


def load_marcs_cube(path, flip_vertical=True, dz_source="rhox"):
    """Convert MARCS model -> (cube, dz, meta) in SI units."""
    m = read_marcs(path)
    n = m["n"]
    T, Pe, Pg, rho = m["T"], m["Pe"], m["Pg"], m["rho"]

    # Mean nuclei/H ratio and mean atomic mass per nucleus (amu)
    sum_a = sum(m["abund_rel_h"].values())
    mu_nuc = sum(f * (AW[z - 1] if z <= len(AW) else 2.5 * z) for z, f in m["abund_rel_h"].items()) / sum_a

    ne = Pe / (KB_CGS * T)                          # cm^-3
    nH = rho / (mu_nuc * sum_a * AMU_G)             # cm^-3 (exact even with H2 molecules)
    nnuc_ideal = Pg / (KB_CGS * T) - ne
    rho_check = float(np.median(nnuc_ideal * mu_nuc * AMU_G / rho))

    if dz_source == "rhox":
        seg_cm = np.abs(0.5 * (1 / rho[1:] + 1 / rho[:-1]) * np.diff(m["rhox"]))
    elif dz_source == "depth":
        seg_cm = np.abs(np.diff(m["depth"]))
    else:
        raise ValueError("dz_source must be 'rhox' or 'depth'")

    tau = 10.0 ** m["lgtauR"]
    Pg_si, T_si, ne_si, nH_si = Pg * 0.1, T.copy(), ne * 1e6, nH * 1e6
    vturb = np.full(n, m["xi_kms"] * 1e3)

    if flip_vertical:                               # MARCS is top -> bottom; Adora wants deep first
        Pg_si, T_si, ne_si, nH_si, vturb, tau, seg_cm = (
            a[::-1] for a in (Pg_si, T_si, ne_si, nH_si, vturb, tau, seg_cm)
        )
    dz = np.concatenate([[seg_cm[0]], seg_cm]) * 1e-2   # cm -> m

    z = lambda a: np.ascontiguousarray(a, dtype=np.float64).reshape(1, 1, n)
    zero = np.zeros(n)
    cube = {
        "T": z(T_si), "Pg": z(Pg_si), "ne": z(ne_si), "nH": z(nH_si),
        "vz": z(zero), "vturb": z(vturb), "b": z(zero), "gb": z(zero), "cb": z(zero),
    }
    meta = {
        "id": m["id"], "geometry": m["geometry"],
        "teff": m["teff"], "logg": float(np.log10(m["g"])),
        "feh": m["feh"], "afe": m["afe"], "xi_kms": m["xi_kms"], "nz": n,
        "mu_nuc_amu": mu_nuc, "sum_a": sum_a, "abund_rel_h": m["abund_rel_h"],
        "tau_ross_deep": float(tau[0]), "tau_ross_top": float(tau[-1]),
        "height_km": float(seg_cm.sum() * 1e-5),
        "height_depthcol_km": float(abs(m["depth"][0] - m["depth"][-1]) * 1e-5),
        "rho_ideal_over_rho_file": rho_check,
    }
    if m["geometry"] == "spherical":
        meta["warning"] = "spherical MARCS model flattened to plane-parallel"
    return cube, dz, meta


if __name__ == "__main__":
    cube, dz, meta = load_marcs_cube(sys.argv[1])
    for k, v in meta.items():
        if k != "abund_rel_h":
            print(f"  {k:24s} {v}")
    print(f"  dz [km]: min={dz.min()*1e-3:.2f} max={dz.max()*1e-3:.2f}")
    for k, a in cube.items():
        print(f"  {k:5s} shape={a.shape} min={a.min():.3e} max={a.max():.3e}")
    if len(sys.argv) > 2:
        np.savez(sys.argv[2], dz=dz, **cube)
