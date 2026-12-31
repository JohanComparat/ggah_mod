# ggah_mod

[![PyPI](https://img.shields.io/pypi/v/ggah_mod.svg)](https://pypi.org/project/ggah_mod/)
[![Python](https://img.shields.io/pypi/pyversions/ggah_mod.svg)](https://pypi.org/project/ggah_mod/)
[![Documentation](https://app.readthedocs.org/projects/ggah-mod/badge/?version=latest)](https://ggah-mod.readthedocs.io)
[![Tests](https://github.com/JohanComparat/ggah_mod/actions/workflows/ci.yml/badge.svg)](https://github.com/JohanComparat/ggah_mod/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24469941.svg)](https://doi.org/10.5281/zenodo.24469941)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/JohanComparat/ggah_mod/blob/main/LICENSE)

**G**alaxies, **g**as, **A**GN and **h**aloes: a layered, differentiable
halo-model forward model.

`ggah_mod` predicts the power spectrum of any pair of tracers, and its
projections, from one set of cosmological and astrophysical parameters.
It is written in JAX, so every prediction can be differentiated with respect to
every parameter, exactly.

![The six layers of ggah_mod](https://raw.githubusercontent.com/JohanComparat/ggah_mod/main/docs/_static/ggah_mod_layers.png)

*The six layers of `ggah_mod`, from top to bottom in the order the choices are
made (Figure 1 of the cosmology paper).*

**Documentation: <https://ggah-mod.readthedocs.io>**

## Installation

<!-- install-start -->
`ggah_mod` needs Python ≥ 3.11:

```bash
pip install ggah_mod
```

or, to work on it, from a clone:

```bash
git clone https://github.com/JohanComparat/ggah_mod.git
cd ggah_mod
pip install -e .
```

That is the differentiable path, and it needs no compiler: numpy, scipy, JAX, and
the emulator it reads, [`emu_pk`](https://github.com/JohanComparat/emu_pk),
for the linear power spectrum, also from PyPI.
The default mass function is `tinker08`.
Check it with

```bash
python -c "import ggah_mod; print(ggah_mod.__version__)"
```

Optional extras add the rest, e.g. `pip install "ggah_mod[reference]"`:

| extra | installs | for |
|---|---|---|
| `reference` | `classy` | CLASS, the linear spectrum of the `ACCURATE` flavour; pip compiles it, so a C compiler is needed |
| `backends` | `camb` | CAMB, the alternative Boltzmann backend |
| `cobaya` | `cobaya` | `ggah_mod.interfaces.cobaya`, a cobaya `Theory` |
| `hmf` | `emu_hmf` | the optional `tinker08_csst` recalibration of `tinker08` |
| `history` | `diffmah` | the AGN energy along the mean accretion history (`BudgetParams(timing="history")`) |
| `tables` | `soxs` | regenerating the shipped APEC cooling table |
| `tutorials` | `matplotlib`, `pooch`, `jupyterlab`, `scipy`, `colossus`, `pandas` | the Paper I tutorials in `tutorials/` |
| `dev` | `pytest`, `pytest-cov`, `pytest-xdist`, `astropy`, `colossus`, `camb`, `emu_hmf`, `diffmah` | the test suite |
| `docs` | `sphinx`, `furo`, `myst-nb`, `sphinx-copybutton`, `sphinxcontrib-bibtex` | building the documentation |

With conda or mamba,
[`environment.yml`](https://github.com/JohanComparat/ggah_mod/blob/main/environment.yml)
creates an environment with `ggah_mod`, the CPU build of `jaxlib`, and
`matplotlib` and a Jupyter kernel for the documentation notebooks:

```bash
mamba env create -f environment.yml
mamba activate ggah_mod
```

JAX installs its CPU build by default; for a GPU, install the matching `jax`
build first, following the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

To work on `ggah_mod` together with its sibling packages (`emu_pk`, `emu_hmf`,
...), [`dev_env`](https://github.com/JohanComparat/dev_env) defines the conda
environments they are all developed in, with every package installed editable
(Linux x86-64).
<!-- install-end -->

## Quickstart

<!-- quickstart-start -->
```python
import jax
jax.config.update("jax_enable_x64", True)   # before the first ggah_mod import

import numpy as np
from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18, comoving_distance, make_pk, sigma8
from ggah_mod.halos.field import make_field

# Layer 1: the linear power spectrum, and what is read off it.
pk = make_pk("emu_pk")                        # "class" needs the [reference] extra
k = np.logspace(-4, np.log10(200.0), 512)     # h/Mpc
print(sigma8(pk.pk(k, 0.0, PLANCK18), k))     # an output, never an input
print(comoving_distance(np.array([0.5, 1.0]), PLANCK18))   # h^-1 Mpc

# Layer 2: mass function, bias, concentration and profiles on one mass grid.
field = make_field(PLANCK18, DIFFERENTIABLE, pk, z=0.5)
print(field.m[::64])                          # h^-1 Msun
print(field.dndm[::64], field.bias[::64])     # dn/dM, b(M)

# Everything is differentiable: d sigma_8 / d Omega_m through the emulator.
d_sigma8 = jax.grad(lambda om: sigma8(pk.pk(k, 0.0, PLANCK18.replace(Omega_m=om)), k))
print(d_sigma8(0.31))
```
<!-- quickstart-end -->

## Notebooks and tutorials

<!-- notebooks-start -->
The repository holds two sets of Jupyter notebooks, for two purposes.
The usage notebooks, in `docs/notebooks/`, show how to call this package: one per layer page, plus worked analyses (a fit to $w_p(r_p)$ and a cobaya likelihood).
They follow the code, run on `pip install ggah_mod` with `matplotlib`, and are the place to start.
The Paper I tutorials, in `tutorials/`, reproduce the cosmology and halo sections of Paper I: each derives one section's equations, computes them and redraws its figure, with exercises.
They follow the paper's sections and equation numbers, and need the `tutorials` extra and a data archive on Zenodo.

| | usage notebooks | Paper I tutorials |
|---|---|---|
| purpose | learn the API, layer by layer | reproduce Paper I, section by section |
| follows | the code and the layer pages | the paper's sections and equations |
| covers | layers 1–6, fits, likelihoods | layers 1–2, cosmological constraints |
| needs | `ggah_mod`, `matplotlib` | `ggah_mod[tutorials]`, Zenodo archive |
| where | `docs/notebooks/` | `tutorials/` |
<!-- notebooks-end -->

### Running the tutorials

[`tutorials/`](https://github.com/JohanComparat/ggah_mod/tree/main/tutorials) holds fourteen notebooks, which derive the equations of Paper I, compute them and redraw its figures: twelve follow its sections and appendices, and two follow material that is no longer in it.
They are rendered, with their outputs, in the [documentation](https://ggah-mod.readthedocs.io/en/latest/tutorials/README.html).
The notebooks are not part of the PyPI package; clone the repository, install the extra and start Jupyter there:

```bash
git clone https://github.com/JohanComparat/ggah_mod.git
pip install "ggah_mod[tutorials]"
cd ggah_mod/tutorials
jupyter lab
```

Notebooks 07–11, A and B also read published posteriors and results computed on a cluster, archived on Zenodo ([doi:10.5281/zenodo.24469507](https://doi.org/10.5281/zenodo.24469507)).
All fourteen run in 5 minutes on reduced grids, the default, and in 7 minutes on the paper's grids (`GGAH_TUTORIALS_FAST=0`) on a 24-thread laptop CPU; the [tutorials page](https://ggah-mod.readthedocs.io/en/latest/tutorials/README.html) gives the time of each.
The first of them to run downloads the archive (1 MB) to `~/.cache/ggah_mod/tutorials` and checks every file against its SHA-256; `GGAH_TUTORIALS_DATA` points to a local copy instead.

## The six layers

Each layer depends only on the ones above it.

| layer | subpackage | computes | documentation |
|---|---|---|---|
| 1 | `ggah_mod.cosmology` | parameters and density budget, background and distances, linear `P(k)`, amplitude and growth | [layer 1](https://ggah-mod.readthedocs.io/en/latest/layer1_cosmology.html) |
| 2 | `ggah_mod.halos` | variance and peak height, mass function, bias, concentration, profiles, the halo field | [layer 2](https://ggah-mod.readthedocs.io/en/latest/layer2_halos.html) |
| 3 | `ggah_mod.sectors` | the tracers | [galaxies](https://ggah-mod.readthedocs.io/en/latest/layer3_galaxies.html), [AGN](https://ggah-mod.readthedocs.io/en/latest/layer3_agn.html), [multi-band AGN](https://ggah-mod.readthedocs.io/en/latest/layer3_agn_multiband.html), [hot gas](https://ggah-mod.readthedocs.io/en/latest/layer3_hot_gas.html) ⚠️ |
| 4 | `ggah_mod.spectra` | power spectra of pairs of tracers | [layer 4](https://ggah-mod.readthedocs.io/en/latest/layer4_spectra.html) ⚠️ |
| 5 | `ggah_mod.observables` | projected observables | [layer 5](https://ggah-mod.readthedocs.io/en/latest/layer5_observables.html) ⚠️ |
| 6 | `ggah_mod.covariance` | covariances of data vectors | [layer 6](https://ggah-mod.readthedocs.io/en/latest/layer6_covariance.html) ⚠️ |
| — | `ggah_mod.inference` | score compression, blinding and NUTS sampling of a likelihood | [layer 6](https://ggah-mod.readthedocs.io/en/latest/layer6_covariance.html) ⚠️ |
| — | `ggah_mod.interfaces` | adapters that let other packages drive this one | ⚠️ work in progress |

Beside them, `ggah_mod.backend` holds the flavours below, `ggah_mod.numerics` the
numerical helpers several layers share, and `ggah_mod/data` the distilled tables
the package ships.
**Layers 3 to 6 and the interfaces are work in progress**: released as tested
code ahead of their verification (⚠️ above), so their interface and
results may change. Importing any of them emits a `ggah_mod.WorkInProgressWarning`
once; `warnings.filterwarnings("ignore", category=ggah_mod.WorkInProgressWarning)`
silences it.

## Two flavours of one model

The same code runs in two flavours, selected by a `Backend`:

- **`ACCURATE`**: a Boltzmann solver (CLASS by default, CAMB as the
  alternative), fine grids, exact quadrature. For fitting.
- **`DIFFERENTIABLE`**: the `emu_pk` emulator, coarser grids. Differentiable end
  to end. For forecasting. `DIFFERENTIABLE_COARSE` is the same flavour on
  smaller grids.

Only the linear power spectrum forks between them.
The parity budget (`tests/test_parity_budget.py`) measures their disagreement, row by row.

## Decisions fixed once

- **One amplitude.** `ln10A_s`. `sigma8` and `S8` are outputs, computed from the
  spectrum. Passing either as an input raises.
- **`Omega_m` contains the neutrinos.** The budget
  `Omega_b + Omega_cdm + Omega_nu == Omega_m` closes exactly, with `Omega_nu`
  the neutrinos' rest mass.
- **One neutrino convention, CLASS's.** Three massive states at
  `T_ncdm = 0.71611 T_CMB` plus a massless remainder of `N_eff = 3.044`, on the
  exact energy integral over their relic spectrum: the rest mass is
  `Sigma m/(93.143 eV h^2)`, and at 0.06 eV in the degenerate ordering the
  neutrino density today exceeds it by 5.0e-4, which is their kinetic energy and
  the remainder. `CambPk` is handed the same neutrinos, spelt in CAMB's interface.
- **Cold and total densities are separately named.** Haloes form from
  `rho_cold`; lensing sees `rho_matter`. Neither ever stands in for the other.
- **One growth route**, with no silent fallback to an approximation.
- **Nothing is fixed by hard-coding.** A constant a user might want to vary is
  a parameter with a prior and a bound.

## Status

The current version is 1.8.1; version 1.0 was the first public release.
Layers 1 and 2 are verified and documented; layers 3 to 6 and the interfaces are work in progress.
Calibrated values of the astrophysical parameters are not yet released.

Contributing and the development environment are described in
[`CONTRIBUTING.md`](https://github.com/JohanComparat/ggah_mod/blob/main/CONTRIBUTING.md); changes are listed in
[`CHANGELOG.md`](https://github.com/JohanComparat/ggah_mod/blob/main/CHANGELOG.md).

## Citing

Please cite the technical paper (Comparat, in prep.) and the software, archived on Zenodo at [doi:10.5281/zenodo.24469941](https://doi.org/10.5281/zenodo.24469941) (all versions; each release has its own DOI there).
Its metadata is in [`CITATION.cff`](https://github.com/JohanComparat/ggah_mod/blob/main/CITATION.cff).

## Licence

MIT; see [`LICENSE`](https://github.com/JohanComparat/ggah_mod/blob/main/LICENSE).
