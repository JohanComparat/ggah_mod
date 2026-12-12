# Layer 3: AGN feedback budget and multi-band emission

These sectors take the black holes of the {doc}`AGN sector <layer3_agn>` and predict, from the same parameters, the energy those black holes deliver to the gas and the light they emit outside the X-ray band.
The budget splits the AGN energy of the closure of {doc}`layer3_hot_gas` into a radiative and a kinetic channel and keeps a share as heat; the heat enters the gas profiles through hydrostatic equilibrium, and the energy can be released along the mean accretion history of each halo rather than at the redshift of observation.
The radio, mid-infrared and optical sectors give the luminosity functions, the occupations and, through layer 4, the clustering of AGN selected in those bands.
Every piece is off by default: at the defaults every number of the package is that of 1.7.7.
Stellar and black-hole masses are physical, in ${\rm M}_\odot$; halo masses are in $h^{-1}{\rm M}_\odot$.

:::{warning}
Layer 3 is **work in progress**: released as tested code ahead of its
verification, so its interface and results may change.
The defaults of the radio jets, the torus SED and the host colours are provisional, and the validation at the end of this page shows where they fail.
:::

| module | provides |
|---|---|
| {py:mod}`ggah_mod.sectors.budget` | {py:class}`~ggah_mod.sectors.budget.BudgetParams`, {py:class}`~ggah_mod.sectors.budget.ChannelBudget`, {py:func}`~ggah_mod.sectors.budget.channel_budget`: the AGN energy by channel, heat split from ejection |
| {py:mod}`ggah_mod.sectors.hse` | {py:class}`~ggah_mod.sectors.hse.HydrostaticGas`, {py:func}`~ggah_mod.sectors.hse.solve_hse`, {py:func}`~ggah_mod.sectors.hse.hot_fraction`: heated gas in hydrostatic equilibrium |
| {py:mod}`ggah_mod.sectors.history` | {py:class}`~ggah_mod.sectors.history.AccretionHistory`, {py:class}`~ggah_mod.sectors.history.HistoryParams`: the AGN energy along the mean accretion history |
| {py:mod}`ggah_mod.sectors.radio` | {py:class}`~ggah_mod.sectors.radio.RadioSector`, {py:class}`~ggah_mod.sectors.radio.RadioParams`: 150 MHz emission of jets, cores and star formation |
| {py:mod}`ggah_mod.sectors.torus` | {py:class}`~ggah_mod.sectors.torus.TorusSector`, {py:class}`~ggah_mod.sectors.torus.TorusParams`: the 6 µm torus and the WISE selection |
| {py:mod}`ggah_mod.sectors.agn_optical` | {py:class}`~ggah_mod.sectors.agn_optical.OpticalAgnSector`, {py:class}`~ggah_mod.sectors.agn_optical.OpticalAgnParams`: ultraviolet, optical and [O III] emission |

Every snippet below runs in order after

```python
import jax
jax.config.update("jax_enable_x64", True)

import warnings
import numpy as np
import jax.numpy as jnp
import ggah_mod
warnings.filterwarnings("ignore", category=ggah_mod.WorkInProgressWarning)

from ggah_mod.cosmology import PLANCK18, cosmic_time
from ggah_mod.sectors import (AgnParams, AgnSector, GalaxySector, OpticalAgnParams,
                              OpticalAgnSector, RadioParams, RadioSector, TorusParams,
                              TorusSector, galaxy_defaults)
from ggah_mod.sectors import hse as H

gal = GalaxySector("zumandelbaum15", calibration="off")
gp = galaxy_defaults("zumandelbaum15")
agn = AgnSector(gal, calibration="off")
ap = AgnParams()
```

## The AGN energy by channel

The closure balances an AGN energy and a supernova energy against the binding energy of the baryons the halo expels.
{py:func}`~ggah_mod.sectors.budget.channel_budget` writes the AGN energy as the sum of the two channels that deliver it, and keeps a share $f_{\rm th}$ of the injected energy as heat before any gas is ejected:

$$
E_{\rm AGN} = \epsilon_{\rm qso}\,E_{\rm rad} + E_{\rm kin},\qquad
x = (1-f_{\rm th})\,\frac{E_{\rm AGN}+E_{\rm SN}}{M v_\Delta^2\,(1-\eta_{\rm ej}^{-1})},\qquad
E_{\rm th} = f_{\rm th}\,f_{\rm surv}\,(E_{\rm AGN}+E_{\rm SN}),
$$ (eq-budget)

with $E_{\rm rad} = \epsilon_r M_{\rm BH}c^2$ and $x$ the argument of the closure's soft saturation.
The radiative coupling is the closure's $\epsilon_{\rm AGN}(M)$ by default, or one constant, whose floor outflows set {cite:p}`FioreFeruglioShankar_2017A&A...601A.143F`.
The kinetic energy is either an efficiency of the black-hole mass {cite:p}`MerloniHeinz_2008MNRAS.388.1011M` or the mean jet power of the radio sector held for an effective time.
At fixed energy, more heat keeps more gas and raises its temperature, so $f_{\rm gas}(M)$ and $T(M)$ separate the two couplings.
`HotGasDPM(feedback="closure", budget=ChannelBudget(...))` reads it; at the default {py:class}`~ggah_mod.sectors.budget.BudgetParams` the gas sector is unchanged bit for bit.

## Heat in hydrostatic equilibrium

{py:func}`~ggah_mod.sectors.hse.solve_hse` solves the gas of each halo within $R_\Delta$ on the gravitational entropy baseline of {cite:t}`VoitKayBryan_2005MNRAS.364..909V` plus an excess that holds the heat:

$$
K(r) = 1.32\,K_{200}\left(\frac{r}{R_{200}}\right)^{1.1}\left(\frac{f_{\rm gas}}{f_b}\right)^{-a_K}
 + \Delta K_0\left(\frac{r}{R_\Delta}\right)^{a_{\rm dep}},\qquad
\frac{{\rm d}P_{\rm tot}}{{\rm d}r} = -\rho_g\frac{GM(<r)}{r^2},
$$ (eq-hse)

with the boundary pressure set by the closure's gas mass and $\Delta K_0$ by $E_{\rm th}$.
The baseline grows as the gas is depleted, $a_K = 2/3$ after {cite:t}`PrattArnaudPiffaretti_2010A&A...511A..85P`, which leaves the temperature of the unheated gas unchanged: at the undepleted entropy a $10^{13}\,h^{-1}{\rm M}_\odot$ halo cannot be as gas-poor as the closure leaves it.
Non-thermal support follows {cite:t}`ShawNagaiBhattacharya_2010ApJ...725.1452S`, off by default.

```python
s = H.solve_hse(jnp.array([1e13, 1e14]), 0.2, PLANCK18, jnp.array([7.4, 6.5]),
                jnp.array([0.07, 0.09]), 0.157, e_th=jnp.array([1e16, 3e17]),
                mdef="200m")
print(np.asarray(s.e_th / s.e_thermal))   # the heat over the thermal energy
```

`HotGasDPM(..., hse=HydrostaticGas())` multiplies the fitted density and pressure profiles by the heated solution over the unheated one, at fixed gas mass, so the fitted profiles keep their calibration and the heat moves them.
{py:func}`~ggah_mod.sectors.hse.hot_fraction` gives the share of accreting gas heated at a stable shock {cite:p}`BirnboimDekel_2003MNRAS.345..349B,DekelBirnboim_2006MNRAS.368....2D`; nothing reads it yet.

## The energy along the accretion history

With `BudgetParams(timing="history")` the AGN releases its energy as a rate along the mean central history of its halo, from the population model of {cite:t}`HearinChaves-MonteroBecker_2021OJAp....4E...7H` (the optional `diffmah` dependency, `pip install ggah_mod[history]`), and each increment is weighted by the binding energy of the progenitor:

$$
E_c = \int_{t_s}^{t_0}P_c(t)\,\frac{M_0v_0^2}{M(t)\,v^2(t)}\,{\rm d}t,
$$ (eq-history)

with $P_c$ the coupled power of channel $c$: the central's mean bolometric luminosity times the radiative coupling, and its mean jet power.
`timing="memory"` adds a return of the displaced gas after a retention time and the radiation of the heat after a cooling time.
`growth_stretch` stretches the logarithmic growth of the history, the freedom the cosmology dependence of the accretion rate {cite:p}`BeraDiemer_2026arXiv260609997B` asks for, and {py:func}`~ggah_mod.cosmology.cosmic_time` gives the time axis.

```python
print(np.asarray(cosmic_time(jnp.array([0.0, 1.0]), PLANCK18)))   # Gyr
```

## Radio emission

{py:class}`~ggah_mod.sectors.radio.RadioSector` predicts the 150 MHz emission of a galaxy in three parts.
Jets switch on with a radio-loud duty cycle that rises with stellar mass, carry a jet power drawn from a jet Eddington-ratio distribution, and convert it to radio luminosity through the inverted cavity relation of {cite:t}`CavagnoloMcNamaraNulsen_2010ApJ...720.1066C`, with the scatter in luminosity at fixed jet power that their orthogonal scatter implies.
Cores of radiative AGN follow the fundamental plane of {cite:t}`MerloniHeinzDiMatteo_2003MNRAS.345.1057M`, and star formation the LOFAR relation of {cite:t}`SmithHaskellGurkan_2021A&A...648A...6S`.
The mean jet power per halo is the input of the kinetic channel.

```python
radio = RadioSector(agn)
print(np.asarray(radio.jet_fraction_above(jnp.array([11.0, 11.5]), 23.7,
                                          RadioParams(), ap, z=0.1)))
```

## Mid-infrared emission and WISE selection

{py:class}`~ggah_mod.sectors.torus.TorusSector` gives each AGN a torus luminosity from its covering factor, which is the obscured fraction of the X-ray chain, through the anisotropy relations of {cite:t}`StalevskiRicciUeda_2016MNRAS.458.2288S`, and checks it against the X-ray to 6 µm relation of {cite:t}`Stern_2015ApJ...807..129S`.
The 6 µm luminosity function counts every obscuration class, Compton-thick included, so its comparison with the X-ray function constrains the free Compton-thick fraction.
`wise_selected_fraction` keeps the AGN whose total rest-frame colour, host stars and star-formation dust {cite:p}`KennicuttEvans_2012ARA&A..50..531K` included, passes $W1 - W2 \ge 0.8$ {cite:p}`SternAssefBenford_2012ApJ...753...30S`, on the WISE passbands of {cite:t}`WrightEisenhardtMainzer_2010AJ....140.1868W` and the zero points of {cite:t}`JarrettCohenMasci_2011ApJ...735..112J`.

```python
torus = TorusSector(agn)
print(float(torus.w1_w2(*torus.agn_lnu(44.0))))   # the colour of the AGN alone
```

## Ultraviolet, optical and [O III] emission

{py:class}`~ggah_mod.sectors.agn_optical.OpticalAgnSector` converts the bolometric luminosity to 1450 Å and B-band luminosities with the corrections of {cite:t}`ShenHopkinsFaucher-Giguere_2020MNRAS.495.3252S`, and to the other bands with the mean quasar SED of {cite:t}`RichardsLacyStorrie-Lombardi_2006ApJS..166..470R`.
Type 1 is the unobscured class; an obscured AGN is extinguished by $A_V \ge 4.5$ mag {cite:p}`GuverOzel_2009MNRAS.400.2050G`.
Every AGN has an [O III] luminosity, $L_{\rm bol} = 3500\,L_{\rm [O\,III]}$ {cite:p}`HeckmanKauffmannBrinchmann_2004ApJ...613..109H`, and its host dilutes it with an $r$-band light from the mass-to-light ratio of {cite:t}`BellMcIntoshKatz_2003ApJS..149..289B`.

```python
opt = OpticalAgnSector(agn)
print(np.asarray(opt.m1450(jnp.array([44.0, 45.0]), ap, OpticalAgnParams())))
```

## Tracers

Layer 4 registers the three samples as discrete tracers, with centrals at the halo centre and satellites on the galaxy sector's satellite profile:
`"agn_radio"` (jets above `RadioSector(log10_l150_min=23.0)`), `"agn_ir"` (`TorusSector(cut=0.8)`) and `"agn_optical"` (type 1 brighter than `OpticalAgnSector(m1450_max=-22.0)`).
Each sector is built on the same AGN sector instance as the spectrum's, and the spectrum needs the AGN and galaxy parameters beside its own; see {doc}`layer4_spectra`.

## Validation at the defaults

We compare every block, at its default parameters, with published luminosity functions, radio-loud fractions, surface densities and clustering amplitudes, at each measurement's own redshift and selection; the script is `scripts/98_agn_multiband_validation.py` of the calibration repository, and it writes the figures and the table below.
No parameter was adjusted.

```{include} _static/validation/validation_summary.md
```

```{image} _static/validation/agn_validation_radio.png
:alt: Radio-loud fractions and radio luminosity functions against LOFAR and NVSS/FIRST measurements.
```

```{image} _static/validation/agn_validation_midir.png
:alt: The 5-6 µm luminosity function and the WISE surface density against Lacy et al. (2015) and Stern et al. (2012).
```

```{image} _static/validation/agn_validation_optical.png
:alt: The type-1 ultraviolet luminosity function against Kulkarni et al. (2019).
```

```{image} _static/validation/agn_validation_clustering.png
:alt: Large-scale bias of mid-IR, optical and radio AGN against published measurements.
```

```{image} _static/validation/agn_validation_accretion.png
:alt: The accretion rate of the mean history against the fitting function of Bera and Diemer (2026), and the integrated luminosity over the black-hole mass.
```

The jet duty cycle, the evolution of the bright AGN and their host masses are the parameters these comparisons point at.
The radio defaults were placeholders and are the first to be fitted, to the radio-loud fractions of {cite:t}`SabaterBestHardcastle_2019A&A...622A..17S` and {cite:t}`BestKauffmannHeckman_2005MNRAS.362...25B` and to the luminosity functions of {cite:t}`KondapallyBestCochrane_2022MNRAS.513.3742K`; the clustering of mid-IR quasars {cite:p}`PetterHickoxAlexander_2023ApJ...946...27P` and the optical luminosity function {cite:p}`KulkarniWorseckHennawi_2019MNRAS.488.1035K` constrain the AGN chain beyond the redshifts of its calibration.

## Limits

The torus colours are rest-frame, valid at $z \lesssim 0.5$; observer-frame selections such as the R90 criterion of mid-IR quasar samples need a torus template with k-corrections.
The total radio luminosity function sums the components' functions, exact only where one component dominates a galaxy's luminosity.
The accretion history counts the central only, so black holes brought in by mergers are absent from the integrated energy.
The cooling time of `timing="memory"` is a parameter, not yet derived from the gas profiles.
