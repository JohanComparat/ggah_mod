# Layer 3: AGN feedback budget and multi-band emission

These sectors take the black holes of the {doc}`AGN sector <layer3_agn>` and predict, from the same parameters, the light they emit in the X-ray, ultraviolet and optical, mid-infrared and radio bands, the clustering of the AGN each band selects, and the energy they deliver to the gas.
One population of black holes, one stellar-mass to black-hole-mass relation and one Eddington-ratio distribution, feeds every band; a band differs from another only in how it converts that population into luminosity and in which AGN its selection keeps.
The budget splits the AGN energy of the closure of {doc}`layer3_hot_gas` into a radiative and a kinetic channel and keeps a share as heat; the heat enters the gas profiles through hydrostatic equilibrium, and the energy can be released along the mean accretion history of each halo.
The budget, the hydrostatic heat and the accretion history are off by default, and leave the gas sector as it is bit for bit; the AGN, obscuration, torus and radio parameters default to the maximum a posteriori point of run 165a2, the public joint fit described in {doc}`layer3_agn`.
Stellar and black-hole masses are physical, in ${\rm M}_\odot$; halo masses are in $h^{-1}{\rm M}_\odot$; luminosities are in erg/s, radio luminosity densities in W/Hz.

:::{warning}
Layer 3 is **work in progress**: released as tested code ahead of its
verification, so its interface and results may change.
The torus SED, the host colours and the redshift evolution of the Eddington-ratio break are provisional, and the validation figures below, drawn at the defaults before runs 137n and 165a2 (the earlier defaults), show where those fail.
:::

| module | provides |
|---|---|
| {py:mod}`ggah_mod.sectors.agn` | {py:class}`~ggah_mod.sectors.agn.AgnSector`, {py:class}`~ggah_mod.sectors.agn.AgnParams`: the black-hole chain and the X-ray emission |
| {py:mod}`ggah_mod.sectors.agn_optical` | {py:class}`~ggah_mod.sectors.agn_optical.OpticalAgnSector`, {py:class}`~ggah_mod.sectors.agn_optical.OpticalAgnParams`: ultraviolet, optical and [O III] emission |
| {py:mod}`ggah_mod.sectors.qso_sed` | {py:class}`~ggah_mod.sectors.qso_sed.QsoSed`, {py:class}`~ggah_mod.sectors.qso_sed.QsoSedParams`: the spectrum and magnitudes of a type-1 quasar (Temple et al. 2021) |
| {py:mod}`ggah_mod.sectors.torus` | {py:class}`~ggah_mod.sectors.torus.TorusSector`, {py:class}`~ggah_mod.sectors.torus.TorusParams`: the 6 µm torus and the WISE selection |
| {py:mod}`ggah_mod.sectors.radio` | {py:class}`~ggah_mod.sectors.radio.RadioSector`, {py:class}`~ggah_mod.sectors.radio.RadioParams`: 150 MHz emission of jets, cores and star formation |
| {py:mod}`ggah_mod.sectors.budget` | {py:class}`~ggah_mod.sectors.budget.BudgetParams`, {py:class}`~ggah_mod.sectors.budget.ChannelBudget`, {py:func}`~ggah_mod.sectors.budget.channel_budget`: the AGN energy by channel, heat split from ejection |
| {py:mod}`ggah_mod.sectors.hse` | {py:class}`~ggah_mod.sectors.hse.HydrostaticGas`, {py:func}`~ggah_mod.sectors.hse.solve_hse`, {py:func}`~ggah_mod.sectors.hse.hot_fraction`: heated gas in hydrostatic equilibrium |
| {py:mod}`ggah_mod.sectors.history` | {py:class}`~ggah_mod.sectors.history.AccretionHistory`, {py:class}`~ggah_mod.sectors.history.HistoryParams`: the AGN energy along the mean accretion history |

```{figure} _static/agn_multiband_diagram.svg
:alt: Box diagram of the multi-band AGN model: the halo field, the galaxy sector and one population of black holes feed a radiative mode (X-ray, ultraviolet and optical, mid-infrared, radio cores) and a jet mode (radio jets); every band's selection goes to the layer-4 spectra; the mean accretion history integrates the mean power of both modes into the energy budget of the hot gas.

The model as boxes.
One population of black holes feeds two accretion modes.
The radiative mode gives the X-ray, ultraviolet and optical, mid-infrared and radio-core emission, which share one covering factor; the jet mode gives the radio jets.
Each band's selection enters layer 4 as mean numbers of central and satellite AGN per halo (solid arrows, at the redshift of observation).
The accretion history follows the mean central history back in time and integrates the mean bolometric luminosity and jet power of the halo's black hole into the energy budget of the gas (dashed arrows); it does not change the emission of any band.
Terms marked stage 9 let each band select its own centrals and satellites through the star-formation state and the halo mass of the host ([the section on hosts](#hosts-quenching-and-halo-mass)).
The diagram is drawn by `docs/tools/agn_multiband_diagram.py`.
```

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

## From a selection to its clustering

Every band is predicted the same way: a selection keeps, in each halo of mass $M_h$, a mean number of active centrals $N_{\rm c}(M_h)$ and of active satellites $N_{\rm s}(M_h)$, and layer 4 turns them into a number density, a bias and a power spectrum,

$$
\bar n = \int {\rm d}M_h\,\frac{{\rm d}n}{{\rm d}M_h}\,(N_{\rm c}+N_{\rm s}),\qquad
b_{\rm eff} = \frac{1}{\bar n}\int {\rm d}M_h\,\frac{{\rm d}n}{{\rm d}M_h}\,b(M_h)\,(N_{\rm c}+N_{\rm s}),\qquad
f_{\rm sat} = \frac{1}{\bar n}\int {\rm d}M_h\,\frac{{\rm d}n}{{\rm d}M_h}\,N_{\rm s},
$$ (eq-mb-moments)

$$
P_{2h}(k) = \left[\frac{1}{\bar n}\int {\rm d}M_h\,\frac{{\rm d}n}{{\rm d}M_h}\,b(M_h)\,\big(N_{\rm c}+N_{\rm s}\,u_{\rm s}(k|M_h)\big)\right]^2 P_{\rm lin}(k),\qquad
P_{1h}(k) = \frac{1}{\bar n^2}\int {\rm d}M_h\,\frac{{\rm d}n}{{\rm d}M_h}\,\big(2N_{\rm c}N_{\rm s}u_{\rm s} + N_{\rm s}^2u_{\rm s}^2\big),
$$ (eq-mb-pk)

with centrals at the halo centre and satellites on the galaxy sector's satellite profile $u_{\rm s}$; {doc}`layer4_spectra` gives the exact form, with the consistency and non-linear options.
A central has the mean stellar mass of its halo, $M_*^{\rm c}(M_h)$, with the galaxy sector's scatter; a satellite has its own, drawn from the conditional stellar-mass function ${\rm d}N_{\rm sat}/{\rm d}\lg M_*(M_*|M_h)$.
Each band below therefore defines its selection by a probability at fixed stellar mass, and

$$
N_{\rm c}(M_h) = F_{\rm c}(M_h)\,P_{\rm sel}^{\rm c}(M_h),\qquad
N_{\rm s}(M_h) = f_{\rm sat}^{\rm duty}\int {\rm d}\lg M_*\,\frac{{\rm d}N_{\rm sat}}{{\rm d}\lg M_*}(M_*|M_h)\,P_{\rm sel}(M_*),
$$ (eq-mb-occupation)

with $F_{\rm c}$ the fraction of centrals above the sector's stellar-mass floor, $10^8\,{\rm M}_\odot$, and $f_{\rm sat}^{\rm duty}$ the duty cycle of a satellite's nucleus relative to a central's of the same stellar mass.
The host terms of [the section on hosts](#hosts-quenching-and-halo-mass) multiply $P_{\rm sel}^{\rm c}$ and the integrand of $N_{\rm s}$.

## X-ray: the black-hole chain

The AGN sector maps halo mass to X-ray luminosity in closed form {cite:p}`AnannaWeigelTrakhtenbrot_2022ApJS..261....9A,PowellAllenCaglar_2022ApJ...938...77P`:

$$
\langle\log M_{\rm BH}\rangle(M_*) = \mu_{\rm BH} + \alpha_{\rm BH}(\lg M_* - 11),\qquad
L_{\rm bol} = 1.26\times10^{38}\,\lambda\,\frac{M_{\rm BH}}{{\rm M}_\odot},\qquad
L_X = \frac{L_{\rm bol}}{K_X(L_{\rm bol})},
$$ (eq-mb-chain)

with a log-normal black-hole mass of width $\sigma_{\rm BH}$ at fixed $M_*$ and the bolometric correction of {cite:t}`DurasBongiornoRicci_2020A&A...636A..73D` (their Eq. 2, general sample).
A central's black-hole mass gains $s_{\rm BH}\,\Delta(M_h)$, with $\Delta$ the offset of its halo from the mean halo of the centrals of its stellar mass and $s_{\rm BH} = 1.365$ by default ({doc}`layer3_agn`, Eq. {eq}`eq-mbh-halo`).
The Eddington ratio follows a broken power law about a break that moves with stellar mass and redshift,

$$
\xi(\lambda) \propto \left[\left(\frac{\lambda}{\lambda_*}\right)^{\delta_1} + \left(\frac{\lambda}{\lambda_*}\right)^{\delta_2}\right]^{-1},\qquad
\log\lambda_*(M_*, z) = \log\lambda_* + s_\lambda(\lg M_* - 10.5) - \log\frac{f(x)}{f(x_0)},
$$ (eq-mb-erdf)

with $f(u) = u^{\gamma_\lambda} + u^{-\gamma_\lambda^{\rm hi}}$, $x = (1+z_\lambda)/(1+z)$ and $x_0 = 1+z_\lambda$, the luminosity-evolution shape of {cite:t}`AirdCoilGeorgakakis_2015MNRAS.451.1892A` applied to the break; at the defaults, $\gamma_\lambda = 5.922$, $\gamma_\lambda^{\rm hi} = -4.616$ and $z_\lambda = 2.465$, the break brightens by $1.69$ dex at $z = 1$ and $2.64$ dex at $z = 2$, and $\gamma_\lambda = \gamma_\lambda^{\rm hi} = 0$ is no evolution.
A fraction of black holes is active,

$$
f_{\rm ERDF}(M_*) = {\rm smin}\left(10^{\log f_{\rm ERDF} + s_f(\lg M_* - 10.5)},\ 1\right),
$$ (eq-mb-duty)

so that a galaxy of stellar mass $M_*$ hosts an AGN brighter than $L_{\min}$ with probability $P(>L_{\min}|M_*) = f_{\rm ERDF}(M_*)\int_{\log L_{\min}} P(\log L_X|M_*)\,{\rm d}\log L_X$, the Eddington-ratio distribution convolved with the black-hole scatter and shifted by the relation of Eq. {eq}`eq-mb-chain`.
The satellites' duty cycle is `f_duty_sat`, one by default, times the host terms.

The obscured fraction, everything above $N_{\rm H} = 10^{22}\,{\rm cm^{-2}}$ with the Compton-thick share inside it, is the blend of {cite:t}`ComparatMerloniSalvato_2019MNRAS.487.2005C` (their Eqs. 4–11),

$$
f_{\rm obs} = f_{\rm b} + (f_{\rm f}-f_{\rm b})\,\tfrac12\left[1+{\rm erf}\left(\frac{L_{\rm b}-\log L_X}{w}\right)\right],\qquad
L_{\rm b} = L_{{\rm b},0} + a_z\,{\rm erf}(z) + a_M\,(\log M_h - 13),
$$ (eq-mb-obscured)

between a faint branch $f_{\rm f} = A_{\rm f}\sqrt{41/\log L_X}$ and a bright one $f_{\rm b} = f_{\rm CT} + 0.01 + 0.4\,{\rm erf}(z/4)$, capped smoothly at one, with the Compton-thick fraction $f_{\rm CT}$ = `f_thick` free ($0.462$ by default); the halo-mass tilt $a_M$ applies to centrals.
The X-ray luminosity function and the occupations of an X-ray selection follow from Eq. {eq}`eq-mb-occupation` with $P_{\rm sel} = P(>L_{\min}|M_*)$, times the unobscured or obscured fraction where a sample asks for one.

```{figure} _static/validation/agn_validation_xray.png
:alt: Hard X-ray luminosity functions, the absorbed and Compton-thick fractions, the occupation of an X-ray selection and published X-ray AGN biases, against the model at its earlier defaults and at the joint-fit candidate.

X-ray AGN at the earlier defaults (solid) and at the provisional joint-fit candidate (dashed): the hard luminosity function against the binned measurements of Buchner et al. (2015, every AGN) and Miyaji et al. (2015, Compton-thin), the absorbed fraction of Compton-thin AGN (Merloni et al. 2014; Buchner et al. 2015), the Compton-thick fraction, the mean numbers of central and satellite AGN per halo of the `agn` tracer at $z = 0.3$, and the published large-scale biases, each model at the sample's redshift and luminosity range.
```

At the earlier defaults the luminosity function follows the measurements below $L_X \approx 10^{44.5}$ erg/s and falls below them at the bright end, the absorbed fraction is too high below $10^{43.5}$ erg/s, and most published biases lie above the model.
The candidate raises the biases to the measured ones by making satellites as active as centrals, which the occupation panel shows, at the price of the luminosity function at $z < 0.3$ and of its bright end.

## Ultraviolet and optical

{py:class}`~ggah_mod.sectors.agn_optical.OpticalAgnSector` adds no AGN: it converts the X-ray chain's luminosities, so its number densities integrate to the same population.
The ultraviolet and B-band luminosities follow from the bolometric corrections of {cite:t}`ShenHopkinsFaucher-Giguere_2020MNRAS.495.3252S` (their Eq. 5 and Table 1),

$$
\frac{L_{\rm bol}}{\nu L_\nu^{\rm band}} = c_1x^{k_1} + c_2x^{k_2},\qquad x = \frac{L_{\rm bol}}{10^{10}\,L_\odot},\qquad
M_{1450} = -2.5\log_{10}\frac{L_\nu(1450\,\text{Å})}{4\pi(10\,{\rm pc})^2} - 48.60,
$$ (eq-mb-uv)

with a log-normal scatter $\sigma_{\rm UV}$, and the other bands from the mean quasar SED of {cite:t}`RichardsLacyStorrie-Lombardi_2006ApJS..166..470R`, or, with `OpticalAgnParams(sed="temple21")`, r and K from the spectrum of the next subsection, which has no host light.
Type 1 is the unobscured class, with probability $1-f_{\rm obs}$ of Eq. {eq}`eq-mb-obscured`; an obscured AGN has $A_V \ge 4.5$ mag {cite:p}`GuverOzel_2009MNRAS.400.2050G` and drops out of the observed ultraviolet and optical functions.
Every AGN has an [O III] luminosity, $L_{\rm bol} = 3500\,L_{\rm [O\,III]}$ {cite:p}`HeckmanKauffmannBrinchmann_2004ApJ...613..109H`, with scatter $\sigma_{\rm [O\,III]}$.
The host dilutes the nucleus with its $r$-band light, from the mass-to-light ratio of {cite:t}`BellMcIntoshKatz_2003ApJS..149..289B`, and an AGN is kept with probability $\Phi[(\log L_r^{\rm AGN}-\log L_r^{\rm host})/\sigma_{\rm dil}]$.
A type-1 sample brighter than $M_{1450}^{\max}$ has

$$
P_{\rm sel}(M_*) = f_{\rm ERDF}(M_*)\int {\rm d}\log L_X\,P(\log L_X|M_*)\,\big[1-f_{\rm obs}\big]\,P\big(M_{1450}<M_{1450}^{\max}\,\big|\,L_X\big).
$$ (eq-mb-optical-sel)

```python
opt = OpticalAgnSector(agn)
print(np.asarray(opt.m1450(jnp.array([44.0, 45.0]), ap, OpticalAgnParams())))
```

```{figure} _static/validation/agn_validation_optical.png
:alt: The type-1 ultraviolet luminosity function in every redshift bin of Kulkarni et al. (2019), quasar biases and the occupation of a quasar selection, against the model at its earlier defaults and at the joint-fit candidate.

Type-1 AGN at the earlier defaults (solid) and at the provisional joint-fit candidate (dashed): the luminosity function at 1450 Å against every binned measurement of {cite:t}`KulkarniWorseckHennawi_2019MNRAS.488.1035K` (bins outside the joint fit are marked), the mean numbers of central and satellite AGN per halo of the `agn_optical` tracer at $z = 1.5$, and the quasar biases of {cite:t}`LaurentEftekharzadehLeGoff_2017JCAP...07..017L` and Retana-Montenegro & Röttgering (2017).
```

At the earlier defaults the luminosity function is too low above $z \approx 0.6$, increasingly so with redshift, and every quasar bias lies above the model: the break of the Eddington-ratio distribution did not evolve.
The candidate, whose break evolves, reproduces the fitted bins and stays within a few tenths of a dex of the bins above $z = 2.2$ it was not fitted to; the quasar biases at $z > 1.5$ remain above it.

### The spectrum of a type-1 quasar

{py:class}`~ggah_mod.sectors.qso_sed.QsoSed` gives the rest-frame spectrum of a type-1 quasar from 891 Å to 30 µm and its AB magnitude in any speclite band, apparent at a redshift (K-correction included) or absolute.
It is the model of {cite:t}`TempleHewettBanerji_2021MNRAS.508..737T`, ported to JAX from their `qsogen` (version of 2021 June 25, MIT licence) and equal to it to $10^{-15}$: a broken power law in $f_\nu$ with a break at 3880 Å and a steeper slope below 1200 Å, a 1244 K blackbody for the hot dust, four emission-line templates mixed by the Baldwin effect, the reddening curve of `qsogen`, and the absorption of the intergalactic medium below Ly $\alpha$, Ly $\beta$ and Ly $\gamma$ with the effective optical depth of {cite:t}`BeckerHewettWorseck_2013MNRAS.430.2067B`.
The parameters ({py:class}`~ggah_mod.sectors.qso_sed.QsoSedParams`) are the fit of Temple et al. to the median colours of the SDSS DR16Q quasars with UKIDSS and unWISE photometry.
The luminosity is that of the continuum at 3000 Å, or the bolometric luminosity through the correction at 1450 Å of Eq. {eq}`eq-mb-uv` ({py:meth}`~ggah_mod.sectors.qso_sed.QsoSed.log10_l3000_from_lbol`).
As in `qsogen`, the mix of the emission lines follows the median $M_i$ of DR16Q at each redshift unless $M_i$ is given, so at a given redshift the shape of the spectrum does not depend on the luminosity.
The host galaxy of `qsogen` is off by default, because the hosts of this package carry their own light ({py:mod}`~ggah_mod.sectors.photometry`); beyond 3 µm the dust is the torus of the next section.

```python
from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors.qso_sed import QsoSed

q = QsoSed()
print(np.asarray(q.magnitudes(["sdss2010-g", "sdss2010-r"], 1.0, 46.0, PLANCK18)))
```

```{include} _generated/params_qso_sed.md
```

## Mid-infrared and the WISE selection

{py:class}`~ggah_mod.sectors.torus.TorusSector` gives each AGN a torus whose covering factor is the obscured fraction of Eq. {eq}`eq-mb-obscured`, so the infrared and the X-ray absorption share one geometry.
The torus luminosity follows from the anisotropy-corrected relations of {cite:t}`StalevskiRicciUeda_2016MNRAS.458.2288S` (their Eq. 8 and Table 1), inverted, seen face-on for type 1 and edge-on for type 2,

$$
L_{\rm torus} = R_v(f_{\rm obs})\,L_{\rm bol},\qquad \nu L_\nu(6\,\mu{\rm m}) = f_6\,L_{\rm torus},
$$ (eq-mb-torus)

with a log-normal scatter $\sigma_6$, and is checked against the X-ray to 6 µm relation of {cite:t}`Stern_2015ApJ...807..129S`.
The 6 µm function counts every obscuration class, Compton-thick included, so its comparison with the X-ray function constrains the Compton-thick fraction.
A galaxy's rest-frame W1 and W2 light is that of its stars, its star-formation dust {cite:p}`KennicuttEvans_2012ARA&A..50..531K` and its AGN, the 6 µm luminosity moved to 3.4 and 4.6 µm with a power law of index $\alpha_{\rm mir}$; a sample with $W1-W2 \ge c$ {cite:p}`SternAssefBenford_2012ApJ...753...30S` keeps the AGN whose W2 luminosity exceeds

$$
A_2^{\rm crit} = \frac{H_1 - qH_2}{q-k},\qquad q = 10^{-0.4(c-c_0)},\qquad k = \left(\frac{\nu_1}{\nu_2}\right)^{-\alpha_{\rm mir}},\qquad
P_{\rm WISE} = \Phi\left[\frac{\log A_2 - \log A_2^{\rm crit}}{\sigma_6}\right],
$$ (eq-mb-wise)

with $H_{1,2}$ the host's luminosity densities and $c_0$ the colour of a source flat in $F_\nu$, on the passbands of {cite:t}`WrightEisenhardtMainzer_2010AJ....140.1868W` and the zero points of {cite:t}`JarrettCohenMasci_2011ApJ...735..112J`.
The host term is what makes the selection depend on stellar mass: at fixed AGN luminosity a massive host dilutes the colour below the cut.

```python
torus = TorusSector(agn)
print(float(torus.w1_w2(*torus.agn_lnu(44.0))))   # the colour of the AGN alone
```

```{figure} _static/validation/agn_validation_midir.png
:alt: The 5 µm luminosity function per redshift bin, the redshift distribution and count of WISE AGN, the occupation of a WISE selection and the biases of WISE AGN, against the model at its earlier defaults and at the joint-fit candidate.

Mid-infrared AGN at the earlier defaults (solid) and at the provisional joint-fit candidate (dashed): the 5 µm luminosity function against the binned measurements of {cite:t}`LacyRidgwaySajina_2015ApJ...802..102L`, the redshift distribution of the $W1-W2 \ge 0.8$, $W2 < 15.05$ selection with the count of {cite:t}`SternAssefBenford_2012ApJ...753...30S`, the mean numbers of central and satellite AGN per halo of the `agn_ir` tracer at $z = 1$, and the biases of obscured and unobscured WISE AGN ({cite:t}`PetterHickoxAlexander_2023ApJ...946...27P`; DiPompeo et al. 2017).
```

At the earlier defaults the WISE count agrees with Stern et al., but the luminosity function evolves too little, too high at $z < 0.4$ and too low above $z \approx 0.9$, and the biases are far below the measured ones.
The candidate follows the luminosity function in every bin and the biases of Petter et al.; it overshoots those of DiPompeo et al., which lie below Petter et al.'s for a similar selection.

## Radio

{py:class}`~ggah_mod.sectors.radio.RadioSector` predicts the 150 MHz luminosity density of a galaxy as the sum of a jet, a core and star formation, $L_\nu^{\rm R} = L_\nu^{\rm jet} + L_\nu^{\rm core} + L_\nu^{\rm SF}$ with $L_\nu \propto \nu^{\alpha}$, each at fixed stellar mass.
The jet has its own duty cycle, which rises steeply with stellar mass {cite:p}`BestKauffmannHeckman_2005MNRAS.362...25B,SabaterBestHardcastle_2019A&A...622A..17S`, and its own Eddington-ratio distribution on the same black holes,

$$
f_{\rm RL}(M_*, z) = {\rm smin}\left(10^{\log f_{\rm RL,0} + \beta_{\rm RL}(\lg M_*-11) + \gamma_{\rm RL}\log(1+z)},\ 1\right),\qquad
\xi_j(\lambda_j) \propto \left[\left(\frac{\lambda_j}{\lambda_j^*}\right)^{\delta_{1,j}} + \left(\frac{\lambda_j}{\lambda_j^*}\right)^{\delta_{2,j}}\right]^{-1},
$$ (eq-mb-jet)

with $P_{\rm jet} = \lambda_j L_{\rm Edd}$ on $10^{-8} \le \lambda_j \le 1$.
The jet power becomes radio luminosity through the cavity relation of {cite:t}`CavagnoloMcNamaraNulsen_2010ApJ...720.1066C`, inverted, with free normalisation and slope and a Gaussian scatter $\sigma_{\rm cav}$ in $\log L$,

$$
\log\frac{P_{\rm jet}}{10^{42}\,{\rm erg\,s^{-1}}} = a_{\rm cav}\log\frac{\nu L_\nu(1.4\,{\rm GHz})}{10^{40}\,{\rm erg\,s^{-1}}} + b_{\rm cav},\qquad
L_\nu(150\,{\rm MHz}) = L_\nu(1.4\,{\rm GHz})\left(\frac{150}{1400}\right)^{\alpha}.
$$ (eq-mb-cavity)

Cores of radiative AGN follow the fundamental plane of {cite:t}`MerloniHeinzDiMatteo_2003MNRAS.345.1057M`, $\log L_{5\,{\rm GHz}} = 0.60\log L_X + 0.78\log M_{\rm BH} + 7.33$, on the X-ray chain; star formation follows the LOFAR relation of {cite:t}`SmithHaskellGurkan_2021A&A...648A...6S`, $\log L_{150} = 0.90\log\psi + 0.33\log(M_*/10^{10}) + 22.22$, on the main sequence of the X-ray binary sector.
A radio-AGN sample above $L_{150}^{\min}$ counts the jets,

$$
P_{\rm sel}(M_*) = f_{\rm RL}(M_*)\,P\big(L_\nu^{\rm jet} > L_{150}^{\min}\,\big|\,M_*\big),
$$ (eq-mb-radio-sel)

and its satellites follow the galaxies, with the jet duty cycle at their own stellar mass and the host terms of the jet mode below.
The mean jet power per halo, $f_{\rm RL}\langle\lambda_j\rangle\,1.26\times10^{38}\,\langle M_{\rm BH}\rangle$ averaged over the halo's galaxies, is the input of the kinetic channel below.
The jet defaults are those of run 165a2, whose radio census holds the radio-loud fractions of {cite:t}`SabaterBestHardcastle_2019A&A...622A..17S` and {cite:t}`BestKauffmannHeckman_2005MNRAS.362...25B` and the radio-AGN and LERG luminosity functions, those of {cite:t}`KondapallyBestCochrane_2022MNRAS.513.3742K` at $0.5 < z < 2.5$ included.
The earlier defaults, drawn in the figure below, were a fit of the jets alone to the same data at the AGN sector's earlier defaults.

```python
radio = RadioSector(agn)
print(np.asarray(radio.jet_fraction_above(jnp.array([11.0, 11.5]), 23.7,
                                          RadioParams(), ap, z=0.1)))
```

```{figure} _static/validation/agn_validation_radio.png
:alt: Radio-loud fractions, the local and LERG radio luminosity functions with the jet, core and star-formation components, the occupation of a radio selection and the radio-AGN biases, against the model at its earlier defaults and at the joint-fit candidate.

Radio AGN at the earlier defaults (solid) and at the provisional joint-fit candidate (dashed): the radio-AGN fractions of {cite:t}`SabaterBestHardcastle_2019A&A...622A..17S` and {cite:t}`BestKauffmannHeckman_2005MNRAS.362...25B`, the local radio-AGN and LERG luminosity functions and those of {cite:t}`KondapallyBestCochrane_2022MNRAS.513.3742K` to $z = 2.5$ with the jet, core and star-formation components drawn separately, the mean numbers of central and satellite AGN per halo of the `agn_radio` tracer at $z = 0.7$, and the biases of radio AGN of Hale et al. (2018, 2025).
```

At the earlier defaults the jets reproduce the radio-loud fractions and the luminosity functions they were fitted to, from the local volume to $z = 2.5$.
The cores alone exceed the local radio-AGN function below $10^{24}$ W/Hz, and every radio bias lies above the model: the satellites of a radio selection followed the galaxies, so one radio AGN in eight was a satellite, where the measurements favour massive centrals.

## Hosts: quenching and halo mass

Each mode selects its own centrals and satellites through two properties of the host: its star-formation state and its halo mass.
The radiative mode, and with it the X-ray, optical, mid-infrared and radio-core emission, multiplies the duty cycle of a host with quenched probability $f_q$ by $D = [1 + f_q(A_q - 1)]/[1 + \bar f_q(M_*)(A_q - 1)]$, so that the number of AGNs at fixed stellar mass is unchanged, and suppresses its satellites above a pivot by $S(M_h) = (1 + M_h/M_p)^{-\gamma_{\rm sat}}$; {doc}`layer3_agn` gives both, with their defaults.
The jet mode weights the galaxies of a halo as

$$
\frac{{\rm d}N^{\rm jet}}{{\rm d}\lg M_*} = \frac{{\rm d}N_{\rm c}}{{\rm d}\lg M_*}\,c(B, f_{\rm RL})\,D_{\rm c}^{\rm RL}
  + \frac{{\rm d}N_{\rm s}}{{\rm d}\lg M_*}\,f_{\rm sat}^{\rm RL}\,S_{\rm RL}(M_h)\,D_{\rm s}^{\rm RL},
\qquad
B = \left(1 + M_h/M_p^{\rm RL}\right)^{\kappa_{\rm RL}},\quad
S_{\rm RL} = \left(1 + M_h/M_p^{\rm RL}\right)^{-\gamma_{\rm sat}^{\rm RL}},
$$ (eq-mb-jet-host)

with $c$ the boost $B$ capped smoothly so that $f_{\rm RL}c$ stays below one ({py:func}`~ggah_mod.sectors.agn.capped_boost`), and $D^{\rm RL}$ the host term with the roles swapped: $A_{\rm SF}$ = `log10_a_sf_rl` is the jet duty cycle of a star-forming host relative to a quiescent one.
Both $\log A_q$ and $\log A_{\rm SF}$ tilt in stellar mass about $10^{11}\,{\rm M}_\odot$ (`log10_a_q_mslope`, `log10_a_sf_rl_mslope`).
{py:meth}`~ggah_mod.sectors.radio.RadioSector.jet_distribution` gives the weights; the mean jet power, the occupation and the jet's luminosity function integrate them, and the cores and star formation do not.
The defaults are those of run 165a2: $f_{\rm sat}^{\rm RL} = 0.351$, $\gamma_{\rm sat}^{\rm RL} = -0.371$, $\kappa_{\rm RL} = -0.097$, $\log A_{\rm SF} = 0.233$ with a slope of $-1.044$ per dex, and $\log M_p^{\rm RL} = 13.0$; at $f_{\rm sat}^{\rm RL} = 1$ and the others zero the weights are the galaxies' own.
The priors are read from {cite:t}`KondapallyBestCochrane_2022MNRAS.513.3742K` (Fig. 10), Best et al. (2007), Croston et al. (2019) and Pan et al. (2026).

## Tracers

Layer 4 registers the selections as discrete tracers, with the weights of Eq. {eq}`eq-mb-occupation`: centrals at the halo centre, satellites on the galaxy sector's satellite profile.
`"agn"` is the X-ray selection of the AGN sector, `"agn_optical"` type-1 AGN brighter than `OpticalAgnSector(m1450_max=-22.0)`, `"agn_ir"` the selection of `TorusSector(cut=0.8)` and `"agn_radio"` jets above `RadioSector(log10_l150_min=23.0)`.
Each sector is built on the same AGN sector instance as the spectrum's, and the spectrum needs the AGN and galaxy parameters beside its own; see {doc}`layer4_spectra`.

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
`growth_stretch` stretches the logarithmic growth of the history, the freedom the cosmology dependence of the accretion rate {cite:p}`BeraDiemer_2026arXiv260609997B` asks for, and {py:func}`~ggah_mod.cosmology.background.cosmic_time` gives the time axis.

The history of DiffmahPop is calibrated in one cosmology, that of SMDPL.
With `AccretionHistory(..., pk=..., cosmology_scaling=True)` it follows the cosmology of the field: read as a function of redshift in SMDPL, each of its steps in $\log M$ is multiplied by the ratio of the mean accretion rates of the two cosmologies at that mass and redshift, from the fitting function of {cite:t}`BeraDiemer_2026arXiv260609997B` ({py:func}`~ggah_mod.halos.accretion.accretion_rate_bera26`), integrated back from the observation.
The rate depends on the cosmology through the peak height, the slope of the variance and the growth rate only,

$$
\Gamma_{\rm dyn} = A_0\,[\ln(1+\nu)]^{A_1}, \qquad
A_i = \frac{a_i}{3 + n_{\rm eff}} + b_i + c_i\,(1 - f),
$$ (eq-bera26)

with the six coefficients of the paper; with the peak height, slope and growth rate of Colossus 1.4.0 it equals Colossus's rate to rounding, and with the linear spectrum of `emu_pk` it lies within 2 per cent of Colossus's, whose Eisenstein & Hu spectrum differs from CLASS by that much.
The default is off, and at the cosmology of SMDPL the scaled history is the unscaled one bit for bit.
Raising $\Omega_{\rm m}$ from 0.26 to 0.36 at fixed amplitude moves the half-mass redshift of haloes observed at $z = 0.3$ earlier by 0.45 at $10^{11.5}\,h^{-1}M_\odot$ and 0.11 at $10^{14.5}\,h^{-1}M_\odot$, 1.3 to 1.5 times the shift of the formation redshift that Bera & Diemer fit separately; before $z = 4.9$, the top of the range of `emu_pk`, the history keeps the offset reached there.
`growth_stretch` then remains as a residual on top of the scaling.

```python
print(np.asarray(cosmic_time(jnp.array([0.0, 1.0]), PLANCK18)))   # Gyr
```

```{image} _static/validation/agn_validation_accretion.png
:alt: The accretion rate of the mean history against the fitting function of Bera and Diemer (2026), and the integrated luminosity over the black-hole mass.
```

## Validation at the earlier defaults

We compare every band, at the earlier defaults, with published luminosity functions, radio-loud fractions, surface densities and clustering amplitudes, at each measurement's own redshift and selection; the script is `scripts/98_agn_multiband_validation.py` of the calibration repository, and it writes the figures above and the table below.
The earlier defaults were not adjusted to these data, apart from the radio jets, fitted to the radio-loud fractions and luminosity functions shown.
The figures and the table have not been redrawn at the run-165a2 defaults, which were fitted to the multi-band censuses and the AGN biases.
The joint-fit candidate is a provisional fit of the AGN chain to the optical and mid-infrared luminosity functions and the published biases, together with the X-ray data the earlier defaults were fitted to; it is not a default, and it shows how far one population of black holes, with one satellite duty cycle, can go.

```{include} _static/validation/validation_summary.md
```

## Limits

The torus colours are rest-frame, valid at $z \lesssim 0.5$; observer-frame selections such as the R90 criterion of mid-IR quasar samples need a torus template with k-corrections.
The total radio luminosity function sums the components' functions, exact only where one component dominates a galaxy's luminosity.
One satellite duty cycle, with one suppression in halo mass, serves the X-ray, optical and mid-infrared selections; the jet mode has its own.
The obscured fraction of satellites does not carry the halo-mass tilt of the centrals', and the radio cores and the satellite share of the X-ray binaries carry no host term.
The accretion history counts the central only, so black holes brought in by mergers are absent from the integrated energy.
The cooling time of `timing="memory"` is a parameter, not yet derived from the gas profiles.
