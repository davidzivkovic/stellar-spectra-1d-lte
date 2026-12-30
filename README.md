# stellar-spectra-1d-lte

1D LTE stellar continua computed with **Adora** using **MARCS** model atmospheres (one atmosphere = one "pixel", looped model by model), built to replicate the model continuum plot ($\log F_\nu$ vs. wavelength) from David F. Gray's *The Observation and Analysis of Stellar Photospheres*.

## Result

<img src="./gray_continua.png" alt="MARCS model continua" width="750">

*Figure 1: Model stellar continua computed with Adora from different MARCS atmospheres. Solid lines correspond to log g = 4.5, dashed lines to log g = 2.5, and dotted lines show the Planck blackbody flux (π Bν(Teff)) for comparison.*


## What Adora Does

**Adora** ([Adora repository](<link-to-adora-repo>)) is an external 1D LTE radiative transfer and spectral synthesis code (not included in this repo) built on JAX and Lightweaver. Given a model atmosphere cube (`T`, `Pg`, `ne`, `nH`, `vturb`, etc.) and layer thicknesses `dz` in SI units, it computes emergent Stokes intensity spectra across a requested wavelength grid.

Because Adora has no explicit viewing-angle $\mu$ parameter, emergent flux ($F_\nu = 2\pi \int_0^1 I_\nu(\mu)\,\mu\,d\mu$) is computed using Gauss–Legendre quadrature with plane-parallel path-length scaling (`dz -> dz / mu`).

## MARCS Models & How We Use Them

**MARCS** (*Model Atmospheres with a Radiative and Convective Scheme*) is a grid of 1D, hydrostatic, plane-parallel and spherical LTE model atmospheres for F, G, K, and M stars (Gustafsson et al. 2008). Full grid: [marcs.astro.uu.se](https://marcs.astro.uu.se/) (also mirrored at [marcs.oreme.org](https://marcs.oreme.org/)).

In this repo:
- **`models_grid/`** holds a selection of standard-composition MARCS models (`[Fe/H] = 0`, `[alpha/Fe] = 0`, microturbulence `2 km/s`): plane-parallel (`p`) for $\log g \ge 3$ and spherical (`s`, $1\,M_\odot$) below.
- **`marcs_loader.py`** parses MARCS `.mod` / `.mod.gz` files (CGS, top-to-bottom), converts them to SI, computes `nH` from the model density `rho` and elemental abundances (so it stays accurate in cool layers where $\text{H}_2$ forms), reverses depth order (deep boundary at index `0`), and returns the `(1, 1, Nz)` cube expected by Adora.
- **`continua_plot.py`** runs Adora over the models in `models_grid/`, computes emergent $F_\nu(\lambda)$ from 3000–10500 Å (with extra points around the Balmer and Paschen edges), caches the results in `continua.npz`, and plots $\log F_\nu$ vs. $\lambda$ alongside dotted Planck reference curves ($\pi B_\nu(T_{\rm eff})$).

## Project Structure

```text
stellar-spectra-1d-lte/
├── continua_plot.py     # Computes fluxes and generates the continuum plot
├── marcs_loader.py      # Parses MARCS .mod/.mod.gz files into Adora cubes
├── models_grid/         # MARCS atmosphere models
├── results/             # Generated plots (e.g. gray_continua.png)
├── requirements.txt
└── README.md
