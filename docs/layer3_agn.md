# Layer 3: active galactic nuclei

The AGN sector populates the galaxies of {doc}`layer3_galaxies` with supermassive black holes and decides which of them shine.
Every galaxy, central or satellite, of stellar mass $M_\star \ge 10^{8}\,{\rm M}_\odot$ hosts one black hole, whose mass follows from the galaxy's stellar mass and, for a central galaxy, from its halo, and that black hole is active for a fraction of the time.
From one set of parameters the sector predicts the X-ray luminosity function, the occupation of haloes by AGNs above a luminosity or flux threshold, their weights as a tracer, the black-hole mass function and $\Omega_{\rm BH}$, and the mean black-hole mass the energy closure of {doc}`layer3_hot_gas` reads.
The technical paper (Comparat, in prep., Sec. 4.2) documents the default chain; this page follows it.
Stellar and black-hole masses are physical, in ${\rm M}_\odot$, and halo masses in $h^{-1}{\rm M}_\odot$.

:::{warning}
Layer 3 is **work in progress**: released as tested code ahead of its
verification, so its interface and results may change.
Importing `ggah_mod.sectors` emits a `ggah_mod.WorkInProgressWarning` once per
session, which the snippets below silence.
:::

| module | provides |
|---|---|
| {py:mod}`ggah_mod.sectors.agn` | {py:class}`~ggah_mod.sectors.agn.AgnSector`, {py:class}`~ggah_mod.sectors.agn.AgnParams`, {py:class}`~ggah_mod.sectors.agn.ObscurationParams`, {py:func}`~ggah_mod.sectors.agn.obscured_fraction`, the published luminosity functions `XLF` and {py:func}`~ggah_mod.sectors.agn.make_xlf`, and the black-hole relations `BH_CHAINS` |
| {py:mod}`ggah_mod.sectors.xrb` | the X-ray binaries of a galaxy, {py:func}`~ggah_mod.sectors.xrb.lx_xrb` and {py:func}`~ggah_mod.sectors.xrb.stacked_lx` |
| {py:mod}`ggah_mod.sectors.evolution` | {py:func}`~ggah_mod.sectors.evolution.evolve_in_redshift`, the redshift slopes shared with the galaxy sector |

Every snippet below runs on a `pip install`, in order, after

```python
import jax
jax.config.update("jax_enable_x64", True)   # before the first ggah_mod import; the emission view needs it

import warnings
import numpy as np
import ggah_mod
warnings.filterwarnings("ignore", category=ggah_mod.WorkInProgressWarning)

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18, make_pk
from ggah_mod.halos.field import make_field
from ggah_mod.sectors import (AgnParams, AgnSector, GalaxySector, ObscurationParams,
                              galaxy_defaults)
from ggah_mod.sectors import agn as A

field = make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=0.2)
gal = GalaxySector("zumandelbaum15", calibration="off")
gp = galaxy_defaults("zumandelbaum15")
agn = AgnSector(gal, calibration="off")
p = AgnParams()
```

The {doc}`notebook <notebooks/layer3_agn>` draws every relation below at the defaults.

## The chain

The sector needs the stellar masses of a galaxy sector whose occupation is a stellar-mass threshold (`zumandelbaum15` and its colour split, `leauthaud12`, `zacharegkas25`), and refuses any other.
From the halo mass to the X-ray luminosity, the chain is

$$
M_h \xrightarrow{\ \rm SHMR\ } M_\star \longrightarrow M_{\rm BH}
  \xrightarrow{\ \xi(\lambda)\ } L_{\rm bol} = \lambda\,L_{\rm Edd}
  \xrightarrow{\ K_X\ } L_X,
\qquad L_{\rm Edd} = 1.26\times10^{38}\,\frac{M_{\rm BH}}{{\rm M}_\odot}\ {\rm erg\,s^{-1}},
$$ (eq-agn-chain)

with $\lambda$ the Eddington ratio and $K_X$ the bolometric correction to the rest-frame $2$–$10$ keV band.
The bolometric luminosity function is then a sum over galaxies,

$$
\begin{aligned}
\Phi(L_{\rm bol}) &= \int{\rm d}\log_{10}M_h\,\frac{{\rm d}n}{{\rm d}\log_{10}M_h}\,
   F_{\rm c}(M_h)\,f_{\rm ERDF}\big(M_\star^{\rm c}(M_h)\big)\,D_{\rm c}(M_h)\,
   \frac{{\rm d}P}{{\rm d}\log L_{\rm bol}}(L_{\rm bol}|M_h) \\
 &\quad + f_{\rm duty}^{\rm sat}\int{\rm d}\log_{10}M_h\,\frac{{\rm d}n}{{\rm d}\log_{10}M_h}\,S(M_h)
   \int_{8}^{12.5}{\rm d}\lg M_\star\,\frac{{\rm d}N_{\rm s}}{{\rm d}\lg M_\star}(M_\star|M_h)\,
   D_{\rm s}\,f_{\rm ERDF}(M_\star)\,\frac{{\rm d}P}{{\rm d}\log L_{\rm bol}}(L_{\rm bol}|M_\star), \\
F_{\rm c}(M_h) &= \tfrac12\,{\rm erfc}\left[
   \frac{8 - \lg M_\star^{\rm c}(M_h)}{\sqrt2\,\sigma_{M_\star}(M_h)}\right],
\end{aligned}
$$ (eq-agn-lbolf)

in $h^3\,{\rm Mpc}^{-3}\,{\rm dex}^{-1}$, with ${\rm d}N_{\rm s}/{\rm d}\lg M_\star$ the conditional stellar-mass function of the satellites, $F_{\rm c}$ the fraction of central galaxies above $10^{8}\,{\rm M}_\odot$, $\sigma_{M_\star}(M_h)$ the scatter of the central's $\lg M_\star$ at fixed halo mass, $f_{\rm ERDF}$ the duty cycle and $f_{\rm duty}^{\rm sat}$ that of satellites relative to central galaxies of the same stellar mass.
$D_{\rm c}$, $D_{\rm s}$ and $S$ are the host terms of [the section on hosts](#hosts-quenching-and-halo-mass).
The galaxy sector's parameters are an input of every method, and the black-hole parameters are those of {py:class}`~ggah_mod.sectors.agn.AgnParams`:

```{include} _generated/params_agn.md
```

The defaults of {py:class}`~ggah_mod.sectors.agn.AgnParams` and {py:class}`~ggah_mod.sectors.agn.ObscurationParams` are the maximum a posteriori point of run 165a2, a joint fit of the AGN chain to public data, with the galaxy parameters at their defaults.
Its likelihood holds the hard and soft X-ray luminosity functions (Miyaji et al. 2015; Roster et al. 2026 at $z \le 1$), the obscured and Compton-thick fractions of Merloni et al. (2014) and Buchner et al. (2015), the optical, mid-infrared and radio luminosity functions, the X-ray, optical, mid-infrared and radio censuses of AGNs per host, AGN biases, the lensing satellite fraction of Leauthaud et al. (2015), and the black-hole mass function of Greene, Strader & Ho (2020) with a $0.3$ dex systematic in quadrature.
The fit holds `f_duty_sat` at one, the top of the box it was fitted in; `log10_mbh_mh_slope`, `log10_mbh_mh_dmax`, `f_bright_amp` and `l_blend_z_amp` end on a bound of theirs, and the black-hole scatter at fixed stellar mass, `sig_bh`, at 0.035 dex.
The previous defaults, those of run 137n_v51d, came from a fit that also held the clustering of X-ray-selected AGNs, whose data are not public, and the Eddington-ratio distributions at fixed stellar mass of {cite:t}`IgoMerloniGeorgakakis_2026A&A...713A.318I`.
The multi-band sectors take their defaults from the same fit ({doc}`layer3_agn_multiband`).

```python
lgm = np.log10(np.asarray(field.m))                            # log10 M_h [h^-1 Msun]
print(agn.log10_mstar(lgm, gp, h=PLANCK18.h)[::50])           # log10 M_*^c [Msun]
print(agn.mean_log10_mbh(lgm, p, gp, h=PLANCK18.h, z=field.z,
                         field=field)[::50])                   # <log10 M_BH> [Msun]
```

## Black-hole mass

The black-hole mass is log-normal about a linear relation in $\log M_\star$, after {cite:t}`PowellAllenCaglar_2022ApJ...938...77P` (their Model 1):

$$
\begin{aligned}
\langle\log M_{\rm BH}\rangle(M_\star) &= \mu_{\rm BH} + \alpha_{\rm BH}\left(\log M_\star - 11\right),\\
\sigma_{\rm lm}^2(M_h) &= \alpha_{\rm BH}^2\,\sigma_{M_\star}^2(M_h)\,(1-\rho) + \sigma_{\rm BH}^2,
\end{aligned}
$$ (eq-mbh)

with $\sigma_{\rm BH}$ the intrinsic scatter at fixed stellar mass, $\sigma_{\rm lm}$ the scatter at fixed halo mass, and $\rho$ the correlation of $M_{\rm BH}$ with halo mass at fixed $M_\star$; $\rho = 0$ is Model 1, and the default, $\rho = -0.406$, widens $\sigma_{\rm lm}$.
The Gaussian prior on $\mu_{\rm BH}$ is the relation of Greene, Strader & Ho (2020, sample "All") between dynamical black-hole masses and total stellar mass at $M_\star = 10^{11}\,{\rm M}_\odot$, $8.27 \pm 0.20$; that on $\sigma_{\rm BH}$ is Powell et al.'s posterior, and that on $\alpha_{\rm BH}$ the slope of {cite:t}`ReinesVolonteri_2015ApJ...813...82R` for AGN hosts and their total stellar mass.
The relation is extrapolated linearly below the stellar masses it was fitted on, $10^{10}$–$10^{12}\,{\rm M}_\odot$.

The black hole of a central galaxy also reads its halo.
At fixed stellar mass its mean mass gains a term in the halo's offset from the mean halo of the centrals of that stellar mass:

$$
\langle\log M_{\rm BH}\rangle_{\rm c}(M_h) = \langle\log M_{\rm BH}\rangle\big(M_\star^{\rm c}(M_h)\big)
  + s_{\rm BH}\,\Delta(M_h),
\qquad
\Delta(M_h) = \log M_h - \big\langle\log M_h\,\big|\,M_\star^{\rm c}(M_h)\big\rangle,
$$ (eq-mbh-halo)

with $s_{\rm BH}$ = `log10_mbh_mh_slope` and the mean over the field's mass function and the central's stellar-mass scatter ({py:meth}`~ggah_mod.sectors.agn.AgnSector.central_halo_offset`).
$\Delta$ is near zero where the stellar-to-halo relation is steep and grows above $10^{12}\,h^{-1}{\rm M}_\odot$, where it flattens: at $z = 0.1$ it is $0.07$, $0.50$ and $0.98$ dex at $10^{12}$, $10^{13}$ and $10^{14}\,h^{-1}{\rm M}_\odot$.
The default, $s_{\rm BH} = 3$, the top of its box, is that of run 165a2; $s_{\rm BH} = 0$ is the stellar-mass relation alone, bit for bit.
The term acts on the central's luminosity kernel, its mean black-hole mass, the black-hole mass functions and the energetics of {doc}`layer3_hot_gas`; satellites keep the stellar-mass relation.
Every method that forms a central's black-hole mass therefore needs the field whose mass grid it is evaluated on, `field=`.
`log10_lstar_mh_slope` is its luminosity twin: it moves the central's Eddington-ratio break by the same offset, so the luminosities move and the black-hole masses do not; it is zero by default.

`bh_chain="trinity"` selects the TRINITY relation, which has no published coefficients and raises until they are passed:

```{include} _generated/agn_registries.md
```

## The Eddington-ratio distribution

The Eddington ratios follow a broken power law {cite:p}`AnannaWeigelTrakhtenbrot_2022ApJS..261....9A`,

$$
\xi(\lambda) = \frac{{\rm d}P}{{\rm d}\log\lambda} \propto \frac{1}{x^{\delta_1} + x^{\delta_2(z)}},
\qquad x = \frac{\lambda}{\lambda_\star(M_\star, z)},
$$ (eq-erdf)

normalised to one over the grid $-3 \le \log\lambda \le 1.5$ (`loglam_min`, `loglam_max`), with the break

$$
\log\lambda_\star(M_\star, z) = \log\lambda_\star + \beta_\lambda\left(\lg M_\star - 10.5\right)
  - \log_{10}\frac{f(x)}{f(x_0)}, \qquad
f(u) = u^{\gamma_\lambda} + u^{-\gamma_\lambda^{\rm hi}},
$$ (eq-lstar)

$x = (1+z_\lambda)/(1+z)$ and $x_0 = 1+z_\lambda$.
The normalisation is at $z = 0$, so $\lambda_\star$ is the local break that Ananna et al. measure; $\gamma_\lambda = \gamma_\lambda^{\rm hi} = 0$ is no evolution.
The defaults, $\gamma_\lambda = 5.922$, $\gamma_\lambda^{\rm hi} = -4.616$ and $z_\lambda = 2.465$, brighten the break by $1.69$ dex at $z = 1$ and $2.64$ dex at $z = 2$.
The bright-end slope may also evolve, linearly in $\log_{10}(1+z)$:

$$
\delta_2(z) = \delta_2 + \delta_{2,z}\log_{10}(1+z),
$$ (eq-delta2-z)

with $\delta_{2,z}$ = `delta2_zslope`, kept inside the box of $\delta_2$ ({py:func}`~ggah_mod.sectors.evolution.evolve_in_redshift`); zero, the default, is no evolution, and $\delta_2$ stays the local slope.
Every luminosity reads $\alpha_{\rm BH}$ and $\beta_\lambda$ only through $\alpha_{\rm BH} + \beta_\lambda$, while $\Omega_{\rm BH}$ and the black-hole mass function read $\alpha_{\rm BH}$ alone, so the prior on $\alpha_{\rm BH}$ separates the two.

The distribution is normalised down to a lower cut-off, and the fraction of black holes that are active is a separate duty cycle, a power law in stellar mass capped smoothly at one:

$$
f_{\rm ERDF}(M_\star, z) = \mathcal S_{64}\!\left(10^{\log_{10}f_{\rm ERDF} + f_z\log_{10}(1+z) + \beta_f(\lg M_\star - 10.5)}\right),
\qquad
\mathcal S_k(f) = -\frac{1}{k}\ln\left(e^{-kf} + e^{-k}\right),
$$ (eq-agn-duty)

with $f_z$ = `log10_ferdf_zslope`, zero by default, and $\log_{10}f_{\rm ERDF} + f_z\log_{10}(1+z)$ kept inside the box of `log10_ferdf`.
The two redshift terms are motivated by the X-ray luminosity functions of {cite:t}`AirdCoilGeorgakakis_2015MNRAS.451.1892A` at $z$ = 0.1–3 fitted with the type-1 ultraviolet function of {cite:t}`KulkarniWorseckHennawi_2019MNRAS.488.1035K` and the WISE counts of {cite:t}`SternAssefBenford_2012ApJ...753...30S`: with the other twelve parameters of the black-hole relation, the distribution and the duty cycle free, they lower the $\chi^2$ of the 88 points by 13.1 ($\delta_{2,z}$ alone), 11.4 ($f_z$ alone) and 27.9 (both).
At the defaults ($\log_{10}f_{\rm ERDF} = -0.797$, $\beta_f = 1.896$) the duty cycle reaches $0.9$ at $M_\star = 10^{10.9}\,{\rm M}_\odot$.

Three further shapes of the distribution are off by default, and each is the broken power law bit for bit at zero.
`erdf_cut` multiplies $\xi$ by $\exp(-a\,\lambda/\lambda_\star)$, a cutoff that follows the break and the black-hole mass.
`delta2_mslope` tilts the bright-end slope with stellar mass, $\delta_2 + \delta_{2,M}(\lg M_\star - 10.5)$, floored at $\delta_1 + 0.3$; a central reads it at the mean stellar mass of its halo, a satellite at its own.
`lo_frac` mixes in a second population, with its break moved by `lo_dlstar` and its bright-end slope `lo_delta2`, whose weight rises to `lo_frac` in massive hosts: $w = f_{\rm lo}/\{1 + \exp[-(x - x_p)/0.25]\}$, with $x$ the halo mass of a central (pivot `lo_lg_mh_pivot`) or the stellar mass of a satellite (`lo_lg_ms_pivot`).
The methods that read one distribution for every host ({py:meth}`~ggah_mod.sectors.agn.AgnSector.joint_mbh_lx`, {py:meth}`~ggah_mod.sectors.agn.AgnSector.selected_mbh_moments`, {py:meth}`~ggah_mod.sectors.agn.AgnSector.active_bhmf`) refuse `delta2_mslope` and `lo_frac`.
Under `jax.jit` the two are applied only when the sector's attribute `host_erdf` is set to `True`, so a traced fit of the one-distribution model keeps its cost.

The sector drops the distribution above the top of its grid, $\log\tilde\lambda = 1.5$ in the units of the pivot stellar mass, so every luminosity function ends near the luminosity of a black hole of the mean mass accreting there ({py:meth}`~ggah_mod.sectors.agn.AgnSector.log10_lx_grid_top`), smoothed by the scatter of the kernel of Eq. {eq}`eq-agn-kernel`.
At the defaults this top is $L_X = 10^{44.81}$, $10^{44.56}$ and $10^{44.28}$ erg s$^{-1}$ at $M_\star = 10^{9.5}$, $10^{10.5}$ and $10^{11.5}\,{\rm M}_\odot$, and the scatter of $0.39$ dex carries the function above it.
The grid is part of the model the defaults were fitted with: at $z = 0.1$, extending it to `loglam_max=4.004` at the same spacing raises the luminosity function by $0.004$, $0.19$ and $1.3$ dex at $10^{44.5}$, $10^{45}$ and $10^{45.5}$ erg s$^{-1}$.
A fit with $\sigma_{\rm BH}$ at its floor of $0.02$ dex and $\alpha_{\rm BH} + \beta_\lambda$ near zero puts the top at $10^{45.0}$–$10^{45.1}$ erg s$^{-1}$ at every stellar mass, and its luminosity function falls by 26 dex between $10^{45.0}$ and $10^{45.5}$ erg s$^{-1}$; such a fit needs a wider grid at the same spacing, e.g. `AgnSector(gal, loglam_max=4.004, n_lam=373)`.

## The luminosity at fixed stellar mass

$\log L_{\rm bol} - \log(1.26\times10^{38})$ is the sum of $\log M_{\rm BH}$ and $\log\lambda$, two independent random variables, so its density is a convolution:

$$
\frac{{\rm d}P}{{\rm d}\log L_{\rm bol}}(L_{\rm bol}|M_\star) = K_{\sigma_{\rm BH}}\big(y - \langle\log M_{\rm BH}\rangle(M_\star)\big),
\qquad K_\sigma = \xi \ast \mathcal N(0, \sigma),
$$ (eq-agn-kernel)

with $y = \log L_{\rm bol} - \log(1.26\times10^{38})$.
The central galaxy of a halo of mass $M_h$ has the same shape with the wider kernel $K_{\sigma_{\rm lx}}$, $\sigma_{\rm lx}^2 = (\alpha_{\rm BH} + \beta_\lambda)^2\sigma_{M_\star}^2(1-\rho) + \sigma_{\rm BH}^2$, since the stellar-mass scatter at fixed halo mass moves the black-hole mass and the break together.
The kernel depends on mass only through a shift, so it is computed once per call and placed at each mass.

The bolometric correction to the rest-frame $2$–$10$ keV band is that of {cite:t}`DurasBongiornoRicci_2020A&A...636A..73D` (their Eq. 2 and Table 1), by default (`kbol="duras20"`):

$$
L_X = \frac{L_{\rm bol}}{K_X(L_{\rm bol})}, \qquad
K_X = a\left[1 + \left(\frac{\log_{10}(L_{\rm bol}/{\rm L}_\odot)}{b}\right)^{c}\right],
\qquad
\Phi_X(L_X) = \Phi\big(L_{\rm bol}(L_X)\big)\frac{{\rm d}\log L_{\rm bol}}{{\rm d}\log L_X},
$$ (eq-kx)

with $a = 10.96$, $b = 11.93$, $c = 17.79$ and ${\rm L}_\odot = 3.828\times10^{33}\,{\rm erg\,s^{-1}}$.
Outside the range they fitted, $7.5 < \log_{10}(L_{\rm bol}/{\rm L}_\odot) < 14.5$, $\log K_X$ continues linearly.
`kbol="constant"` takes $K_X = k_{\rm bol}$ instead.

## Obscuration and absorption

The AGNs are sorted into three classes of hydrogen column density, in ${\rm cm}^{-2}$: unobscured ($20 \le \log N_{\rm H} < 22$), Compton-thin ($22$–$24$) and Compton-thick ($24$–$26$), following {cite:t}`ComparatMerloniSalvato_2019MNRAS.487.2005C` (their Sect. 3.2).
The obscured fraction, of every AGN above $10^{22}\,{\rm cm}^{-2}$, blends a faint and a bright branch:

$$
\begin{aligned}
f_{\rm obs} &= \mathcal S_{100}\!\left[f_{\rm b} + (f_{\rm f} - f_{\rm b})\,
   \tfrac12\left(1 + {\rm erf}\frac{\ell - \log L_X}{w}\right)\right], \\
f_{\rm f} &= a_{\rm f}\sqrt{\ell_{\rm f}/\log L_X}, \qquad
f_{\rm b} = f_{\rm CT} + f_0 + a_{\rm b}\,{\rm erf}(z/z_{\rm b}), \\
\ell &= \ell_0 + \Delta\ell\,{\rm erf}(z) + a_M\log_{10}(M_h/10^{13}\,h^{-1}{\rm M}_\odot),
\end{aligned}
$$ (eq-agn-obsc)

with $f_{\rm CT}$ the Compton-thick fraction, `f_thick`.
This is Comparat et al.'s Eqs. 4–11 with a tilt $a_M$ in host halo mass added, which lets the obscured and unobscured AGNs differ in bias, and with $f_{\rm CT}$ free: they fix it at $0.3$ (the constant `agn.F_THICK`), and the run-165a2 fit, which holds the Compton-thick fraction of Buchner et al. (2015), puts it at $0.316$, the default.
The coefficients are {py:class}`~ggah_mod.sectors.agn.ObscurationParams`, read only by a sector built with `obscuration="split"`:

```{include} _generated/params_obscuration.md
```

One spectrum serves every band.
For a photon spectrum $N(E)\propto E^{-\Gamma}$ absorbed by a column $N_{\rm H}$, the energy a source at redshift $z$ emits into an observed band is

$$
B(E_1, E_2, N_{\rm H}, z) = \int_{E_1(1+z)}^{E_2(1+z)} E^{1-\Gamma}\,e^{-N_{\rm H}\sigma(E)}\,{\rm d}E,
$$ (eq-agn-band)

with $\sigma(E)$ the photoelectric cross-section of {cite:t}`MorrisonMcCammon_1983ApJ...270..119M`; the K-correction is in the limits.
The soft-band luminosity of a class is $10^{\Delta_b}L_X$, with $10^{\Delta_b} = [B(0.5, 2; N_{\rm H}) + f_{\rm sc}B(0.5, 2; 0)]/B(2, 10; 0)$ averaged over the class's column range, and $f_{\rm sc} = 0.02$ the scattered fraction of the obscured classes {cite:p}`AirdCoilGeorgakakis_2015MNRAS.451.1892A`.

```python
from ggah_mod.sectors import obscured_fraction

print(obscured_fraction(np.array([42.0, 44.0, 46.0]), 0.2, ObscurationParams(), log10m=13.0))
print(A.band_energy_ratio(0.5, 2.0, 2.0, 10.0, gamma=1.8))       # soft over hard, no column
```

## Selection, occupation and tracer weights

The probability that the central galaxy of a halo hosts an AGN above the survey threshold is its kernel integrated over a smooth selection in $L_X$:

$$
\langle N_{\rm c}^{\rm AGN}\rangle(M_h) = \tanh\left[f_{\rm ERDF}\big(M_\star^{\rm c}(M_h)\big)\,D_{\rm c}(M_h)
  \int{\rm d}\log L_X\,\frac{{\rm d}P}{{\rm d}\log L_X}\,
  \tfrac12\left(1 + {\rm erf}\frac{\log L_X - \log L_X^{\min}}{\Delta_{\rm sel}}\right)\right],
$$ (eq-agn-occ)

with ${\rm d}P/{\rm d}\log L_X$ the central's kernel times $F_{\rm c}$, and the $\tanh$ a smooth cap at one black hole per central galaxy.
The selection is chosen when the sector is built:

| `selection=` | threshold | reads |
|---|---|---|
| `"luminosity"` (default) | $\log L_X^{\min}$, rest-frame $2$–$10$ keV | `log10lx_min`, `lx_sel_width` |
| `"flux"` | $\log L_X^{\min}(z) = \log[4\pi(D_{\rm L}/h)^2F^{\min}] - \log[B(E_1, E_2)/B_0(E_1, E_2)]$, one column for the sample | `log10_flux_min`, `log10_nh`, `gamma_x` |
| `"none"` | every AGN, as for a photon map | |
| `"catalogue"` | the eRASS-like flux threshold, class by class; needs `obscuration="split"` | `log10_flux_min` and the catalogue arguments of `AgnSector` |

The AGNs of satellite galaxies follow the satellite profile of the galaxies, and a halo holds a Poisson number of them:

$$
\langle N_{\rm s}^{\rm AGN}\rangle = f_{\rm duty}^{\rm sat}\,S(M_h)\int_8^{12.5}{\rm d}\lg M_\star\,
   \frac{{\rm d}N_{\rm s}}{{\rm d}\lg M_\star}(M_\star|M_h)\,D_{\rm s}\,P(>L_X^{\min}|M_\star),
\qquad
w_{\rm point} = \langle N_{\rm c}^{\rm AGN}\rangle, \quad
w_{\rm extended} = \langle N_{\rm s}^{\rm AGN}\rangle\,u_{\rm sat}(k|M), \quad n = \bar n .
$$ (eq-agn-weights)

{py:meth}`~ggah_mod.sectors.agn.AgnSector.weights` returns these counts.
{py:meth}`~ggah_mod.sectors.agn.AgnSector.emission_weights` weights each AGN by its luminosity in a band instead, $w_{\rm point} = \langle N_{\rm c}L\rangle$, with $\langle NL^2\rangle$ for its shot noise, and is the AGN part of an X-ray map; it needs double precision, since $L^2$ reaches $10^{88}$.
With `obscuration="split"`, the obscured fraction of Eq. {eq}`eq-agn-obsc` enters inside the integral of Eq. {eq}`eq-agn-occ`, and `branch=` selects the obscured or unobscured AGNs.

```python
w = agn.weights(field, p, gp)                                  # counts, discrete
print(f"n = {float(w.norm):.3e} h^3 Mpc^-3, b = {float(agn.effective_bias(field, p, gp)):.3f}")

split = AgnSector(gal, calibration="off", obscuration="split")
o = ObscurationParams()
for branch in ("unobscured", "obscured"):
    print(branch, float(split.effective_bias(field, p, gp, branch=branch, obsc=o)))
w_x = split.emission_weights(field, p, gp, band=(0.5, 2.0), obsc=o)  # luminosity-weighted
```

## Hosts: quenching and halo mass

Two host terms let the duty cycle depend on more than the stellar mass.
The first is the star-formation state of the host.
A quenched host is active $A_q$ times as often as a star-forming one of the same stellar mass, and the duty cycle of a host whose quenched probability is $f_q$ is multiplied by

$$
D = \frac{1 + f_q\,(A_q - 1)}{1 + \bar f_q(M_\star)\,(A_q - 1)},
\qquad
\log A_q(M_\star) = \log A_q + s_q\left(\lg M_\star - 11\right),
$$ (eq-agn-host)

with $\bar f_q(M_\star)$ the quenched fraction of the sector's own hosts at that stellar mass, so that the number of AGNs at fixed $M_\star$ does not depend on $A_q$ ({py:func}`~ggah_mod.sectors.agn.host_duty_ratio`).
$D_{\rm c}(M_h)$ takes the central's quenched fraction at its halo mass and $D_{\rm s}$ the satellite's, both from the halo quenching of {cite:t}`ZuMandelbaum_2016MNRAS.457.4360Z` (their Eqs. 12–13, at $M_{200{\rm m}}$; {py:meth}`~ggah_mod.sectors.galaxies.GalaxySector.red_fraction`).
The galaxy parameters of `galaxy_defaults("zumandelbaum15")` carry no quenching parameters, and Zu & Mandelbaum's own fit is then used.
The prior on $\log A_q$, $-0.5 \pm 0.3$, is the 2–6 times lower duty cycle of quiescent galaxies at $z < 1$ of Aird et al. (2018, Sec. 3.3).
The second term suppresses the satellite AGNs of massive hosts above a pivot $M_p$:

$$
S(M_h) = \left(1 + M_h/M_p\right)^{-\gamma_{\rm sat}},
$$ (eq-agn-hms)

one well below $M_p$ and $(M_h/M_p)^{-\gamma_{\rm sat}}$ well above it ({py:func}`~ggah_mod.sectors.agn.halo_mass_suppression`), with $M_p$ in the field's mass definition.
The defaults are those of run 165a2: $\log A_q = -0.873$, $s_q = -0.775$, $\gamma_{\rm sat} = 0.084$ and $\log M_p = 12.485$.
At $z = 0.2$ the central's term $D_{\rm c}$ is $1.04$, $0.93$ and $0.45$ at $10^{12}$, $10^{13}$ and $10^{14}\,h^{-1}{\rm M}_\odot$, and $S$ is $0.76$ and $0.32$ at $10^{13}$ and $10^{14}\,h^{-1}{\rm M}_\odot$.
$\log A_q = s_q = \gamma_{\rm sat} = 0$ give $D = S = 1$ exactly.
The host terms need the field: {py:meth}`~ggah_mod.sectors.agn.AgnSector.p_active_loglx_given_m` takes `field=`, or `host=False` to leave them out.
The optical and mid-infrared AGNs of {doc}`layer3_agn_multiband` inherit both terms, and the radio jets have their own.

```python
dc = agn.central_host_factor(field, p, gp)                     # D_c(M_h), shape (NM,)
print(np.interp([12.0, 13.0, 14.0], lgm, dc))
print(A.halo_mass_suppression(np.array([13.0, 14.0]), p.gamma_sat, p.lg_mh_sat_pivot))
```

## The X-ray luminosity function

{py:meth}`~ggah_mod.sectors.agn.AgnSector.xlf` integrates Eq. {eq}`eq-agn-lbolf` with Eq. {eq}`eq-kx` into the intrinsic luminosity function in the hard band, or, with `obscuration="split"`, in the soft band class by class.
The X-ray luminosity function is a prediction here rather than an input.
The published fits of {cite:t}`AirdCoilGeorgakakis_2015MNRAS.451.1892A` and {cite:t}`UedaAkiyamaHasinger_2014ApJ...786..104U` are in the registry for comparison, at their $h = 0.7$; {py:func}`~ggah_mod.sectors.agn.xlf_in_h_units` converts them to $h^{-1}$ units.

```python
lx, phi = agn.xlf(field, p, gp)                                # log10 L_X [erg/s], h^3 Mpc^-3 dex^-1
lx_tab = np.array([42.0, 43.0, 44.0, 45.0])
print(np.interp(lx_tab, lx, phi))
print(A.xlf_in_h_units("aird15", lx_tab, 0.2, PLANCK18.h))
```

## Black holes

Every central and satellite galaxy above $10^{8}\,{\rm M}_\odot$ hosts a black hole, active or not.
The same chain, read as a mass rather than a rate, gives the mean black-hole mass of the central galaxy of a halo,

$$
\langle M_{\rm BH}\rangle(M_h) = F_{\rm c}(M_h)\,10^{\langle\log M_{\rm BH}\rangle(M_h)}
  \exp\left[\tfrac12\left(\ln 10\,\sigma_{\rm lm}\right)^2\right],
$$ (eq-mbh-mean)

with $\langle\log M_{\rm BH}\rangle(M_h)$ the central's of Eq. {eq}`eq-mbh-halo`, that of its satellites by the same integral as Eq. {eq}`eq-agn-weights` with $\sigma_{\rm BH}$ in place of $\sigma_{\rm lm}$, the black-hole mass function, and

$$
\Omega_{\rm BH} = \frac{h}{\rho_{\rm c,0}}\int{\rm d}M\,\frac{{\rm d}n}{{\rm d}M}
  \left[\langle M_{\rm BH}\rangle(M) + M_{\rm BH}^{\rm sat}(M)\right].
$$ (eq-omega-bh)

{py:meth}`~ggah_mod.sectors.agn.AgnSector.mean_mbh` and {py:meth}`~ggah_mod.sectors.agn.AgnSector.mean_mbh_satellites` feed the energy the black holes released into the closure of the hot gas.
{py:meth}`~ggah_mod.sectors.agn.AgnSector.active_bhmf` and {py:meth}`~ggah_mod.sectors.agn.AgnSector.joint_mbh_lx` give the mass function of the active black holes and their joint distribution with $L_X$, for a type-1 or flux-limited sample.
{py:meth}`~ggah_mod.sectors.agn.AgnSector.validity_cost` measures what the linear extrapolation of Eq. {eq}`eq-mbh` below $10^{10}\,{\rm M}_\odot$ is worth in $\Omega_{\rm BH}$, $\bar n$ or $L_X$; {cite:t}`FukugitaPeebles_2004ApJ...616..643F` is the budget to compare $\Omega_{\rm BH}$ with.

```python
print(f"Omega_BH = {float(agn.omega_bh(field, p, gp)):.2e}")
lg_mbh = np.linspace(6.0, 10.0, 5)                             # log10 M_BH [Msun]
print(agn.black_hole_mass_function(field, lg_mbh, p, gp))      # h^3 Mpc^-3 dex^-1
```

## X-ray binaries

The X-ray binaries of a galaxy add to its AGN in a stacked X-ray luminosity.
{py:mod}`ggah_mod.sectors.xrb` writes them after {cite:t}`LehmerBasu-ZychMineo_2016ApJ...825....7L` (their Eq. 15), in the $2$–$10$ keV band,

$$
L_X^{\rm XRB} = \left[10^{\log\alpha_0}(1+z)^{\gamma}M_\star + 10^{\log\beta_0}(1+z)^{\delta}\,{\rm SFR}\right]
  \frac{L_{\rm band}}{L_{2-10}},
$$ (eq-xrb)

with the star formation rate of the main sequence of {cite:t}`SpeagleSteinhardtCapak_2014ApJS..214...15S` (their Eq. 28), for a {cite:t}`Kroupa_2001MNRAS.322..231K` initial mass function, and a red fraction that lowers it.
{py:func}`~ggah_mod.sectors.xrb.stacked_lx` adds the mean AGN luminosity of the sector at the same stellar mass:

```{include} _generated/params_xrb.md
```

```python
from ggah_mod.sectors import XrbParams, stacked_lx

lg_ms = np.array([9.5, 10.0, 10.5, 11.0])                      # log10 M_* [Msun]
print(stacked_lx(lg_ms, 0.2, XrbParams(), agn=split, agn_params=p, red_fraction=0.5,
                 obsc=o))                                       # <L_X> [erg/s], 2-10 keV
```

## Refusals and units

- A galaxy sector without a stellar-mass threshold raises, and so does an unknown `bh_chain`, `obscuration`, `selection` or `kbol`.
- `selection="catalogue"`, a `branch=`, a luminosity carried into another band (`emission_weights(band=...)`, `band_factor`), the observed-band luminosity functions and `type1=True` need `obscuration="split"`.
- Stellar and black-hole masses are physical, and the methods that convert from halo masses take `h` explicitly.
- With `log10_mbh_mh_slope` or `log10_lstar_mh_slope` non-zero, as `log10_mbh_mh_slope` is by default, {py:meth}`~ggah_mod.sectors.agn.AgnSector.mean_log10_mbh`, {py:meth}`~ggah_mod.sectors.agn.AgnSector.mean_mbh`, {py:meth}`~ggah_mod.sectors.agn.AgnSector.p_loglx_given_m` and the other methods that form a central's black-hole mass from halo masses raise `ValueError` without `field=`, the field whose mass grid they are evaluated on; the methods that take the field as their first argument pass it themselves.
- With `log10_a_q` or `log10_a_q_mslope` non-zero, as both are by default, {py:meth}`~ggah_mod.sectors.agn.AgnSector.p_active_loglx_given_m` needs `field=`, or `host=False`.
- {py:meth}`~ggah_mod.sectors.agn.AgnSector.active_bhmf` refuses a non-zero `log10_lstar_mh_slope`, and the methods that read one Eddington-ratio distribution for every host refuse `delta2_mslope` and `lo_frac`.
- The calibration check compares the field with the range of Powell et al.'s fit, $z \le 0.1$ and $M_\star \ge 10^{10}\,{\rm M}_\odot$, and warns on almost every field; the snippets build the sector with `calibration="off"`.

## Related pages

- {doc}`notebooks/layer3_agn`: the relations above, executed, with figures.
- {doc}`layer3_galaxies`: the stellar masses the chain starts from.
- {doc}`layer3_hot_gas` and {doc}`closure_options`: the energy the black holes release.
- {doc}`layer4_spectra`: the AGN as a tracer, alone and in the X-ray composite.
- {doc}`api/sectors`: every function and its arguments.
