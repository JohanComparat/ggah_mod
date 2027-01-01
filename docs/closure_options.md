# The energy closure: its AGN coupling and its options

The energy closure of `HotGasDPM.feedback_budget` turns the energy the supernovae and the active nuclei released in a halo into the fraction of its baryons it retains.
This page gives the default AGN coupling (since version 1.7.0) and the options of the closure: a single coupling, an AGN energy fitted to simulations, a gas shape tied to the energy released, the bound gas cut at $R_\Delta$, the intracluster light, and couplings that change with redshift.

| Option | Switch | Parameters | Default |
|---|---|---|---|
| AGN energy | `EnergeticsParams.agn_energy` | `"eps_dpl"`: `log10_eps_agn_p`, `log10_m_eps_p`, `a_eps_lo`, `a_eps_hi`; `"soltan"`: `log10_eps_agn`; `"dpl"`: `log10_e_agn_p`, `log10_m_agn_p`, `a_agn_lo`, `a_agn_hi` | `"eps_dpl"` |
| Supernova coupling | `EnergeticsParams.eps_sn` | | 0.0433 |
| Gas shape | `HotGasDPM.closure_shape` | `log10_q_shape` | not applied |
| Bound gas | `HotGasDPM.bound_uk` | none | not applied |
| Intracluster light | `HotGasDPM(icl=IclParams(...))` | `f_icl`, `f_icl_mslope`, `log10_c_icl_ratio` | none |
| Couplings in redshift | `EnergeticsParams` | `eps_sn_zslope`, `log10_eps_agn_p_zslope` | 0 |

## The AGN coupling as a double power law

By default the AGN energy is the energy the black holes released, $E_1 = \epsilon_{\rm r}[\langle M_{\rm BH}\rangle + M_{\rm BH}^{\rm sat}]c^2$, times a coupling that depends on halo mass (`eps_agn_dpl`):

$$
\epsilon_{\rm AGN}(M) = \frac{2\epsilon_{\rm p}}{(M/M_{\rm p})^{-a_{\rm lo}} + (M/M_{\rm p})^{-a_{\rm hi}}},
$$ (eq-eps-dpl)

with $M = M_{200{\rm m}}$ in $h^{-1}{\rm M}_\odot$, fixed in redshift by default (see [](#the-couplings-in-redshift)).

The parameters of `EnergeticsParams`, with their bounds:

```{include} _generated/params_energetics.md
```

The coupling is $1.3\times10^{-3}$, 0.010, 0.039 and 0.15 at $10^{12}$, $10^{13}$, $10^{14}$ and $10^{15}\,h^{-1}{\rm M}_\odot$, and a step at $10^{12}$: $a_{\rm lo}$ sits on the upper edge of its range, and below the break the black holes couple nothing.
The defaults are the joint fit of $\epsilon_{\rm SN}$ and $\epsilon_{\rm AGN}(M)$ to the energy that expels, through the closure's soft saturation and at $\eta_{\rm ej} = 2$, the baryons that the hot-gas profile within $R_\Delta$, the stars and the neutral gas do not hold, from $10^{11.5}$ to $10^{15}\,h^{-1}{\rm M}_\odot$ at $z = 0$, at the black holes of the AGN sector's defaults (run 165a2) and with the energy released at the observation (`CLOSURE_REFIT_165A2["snapshot"]`, `ggah_cal` scripts/142).
The fit gives $\chi^2 = 39.2$ for 15 masses, against 9.9 for the same fit at the black holes of run 137n (`CLOSURE_REFIT_137N["snapshot"]`, the defaults before run 165a2); along the history the two are 46.7 and 14.1, and with the displaced gas returning on the free-fall time 2.8 and 0.42 (`"history"` and `"memory"` sets).
At the defaults the closure gives back 0.94--1.06 of the hot gas of the DPM from $10^{13.5}$ to $10^{14.5}\,h^{-1}{\rm M}_\odot$ at $z = 0.1$, and 1.28 at $10^{13}$.
The coupling of version 1.7.0, fitted to the same data at the earlier black holes ($\chi^2 = 2.5$, `energy_budget.py` of the technical paper), gave 1627 at the black holes of run 137n.
At those black holes, against the gas fractions within $R_{500{\rm c}}$ of Lovisari et al. (2015, 2020) and Mantz et al. (2016), with the hydrostatic masses of Lovisari et al. corrected by $1 - b = 0.8$, the run-137n set gave $\chi^2 = 32.0$ for 10 points and the coupling of version 1.7.0 1190; without refitting, the run-137n set predicted the suppression of the matter power spectrum of 18 of 23 hydrodynamical simulations better than the coupling of version 1.7.0 and the sets fitted at the other timings (`ggah_cal` validation, family i7_r3).
These two comparisons have not been repeated at the defaults of run 165a2.

The closure of version 1.6.0, one coupling $\epsilon_{\rm AGN} = 0.010$ with $\epsilon_{\rm SN} = 0.1$, is `EnergeticsParams(agn_energy="soltan", eps_sn=0.1)`.
In the default mode `f_retained_energy` refuses a `log10_eps_agn` that is passed, set or traced.

## The AGN energy as a law in halo mass

With `agn_energy = "dpl"`, the energy the nuclei released in a halo is

$$
E_{\rm AGN}(M) = \frac{2E_{\rm p}}{(M/M_{\rm p})^{-a_{\rm lo}} + (M/M_{\rm p})^{-a_{\rm hi}}},
$$ (eq-eagn-dpl)

in erg, with $M = M_{200{\rm m}}$ in $h^{-1}{\rm M}_\odot$ and $E_{\rm p}$ the energy at the break mass $M_{\rm p}$ (`e_agn_dpl`).
It replaces $\epsilon_{\rm AGN}E_1$, so the closure needs no black hole.
The simulations inject several times the energy the census requires, so at these defaults the closure expels most of the gas of groups.
The law is held fixed in mass at every redshift.

The defaults are the law fitted to the mean energy per halo of four CAMELS models (TNG, SIMBA, Astrid and EAGLE on SWIFT) at their fiducial astrophysics, at $z = 0.21$, from $10^{11}$ to $10^{14.6}\,h^{-1}{\rm M}_\odot$:

Its four parameters are in the table above, `log10_e_agn_p` to `a_agn_hi`.

The box holds the fit to each model and the amplitudes of its 1P boxes.
Each model is fitted to 0.01–0.14 dex rms, against 0.17–0.79 dex for the `"soltan"` mode at its best constant $\epsilon_{\rm AGN}$.

## The gas shape tied to the energy released

`closure_shape(field, params, agn_params, galaxies_params)` returns the gas parameters with the density shape (the concentration ratio and the three slopes) moved towards those of an NFW profile cut at $R_\Delta$:

$$
x' = x_{\rm DM} + \frac{q}{q + q_0}\,(x - x_{\rm DM}),
\qquad
q = \frac{E_{\rm AGN} + E_{\rm SN}}{f_{\rm b}E_{\rm bind}},
$$ (eq-closure-shape)

with $q_0 = 10^{\texttt{log10\_q\_shape}}$.
A halo that released little energy against the binding energy of its baryons holds its gas on its dark matter; one that released much keeps the sector's shape.
The default $\log_{10}q_0 = -2.5$ (box $-5$ to $1$) is provisional.
`f_retained_energy(..., return_ratio=True)` returns $q$ with the retained fraction.

## The bound gas

`bound_uk` is `mass_uk` with the profile cut at $R_\Delta$ (`r_max_over_rdelta = 1`).
The profile of the hot-gas sector is fitted to X-ray and SZ data and extends to $2.54\,R_\Delta$, so it already holds part of the displaced gas.
A matter field that adds the ejected shell (`u_ej`) on top of the full profile counts that gas twice; with `bound_uk` the displaced gas is carried by the shell alone.

On the census's baryon split at $z = 0$ and the 1.7.0 defaults, with the shell at $\eta_{\rm ej} = 2$, $S(k) = P_{\rm mm}/P_{\rm mm}^{\rm DMO}$ is

| Hot gas | $k = 1$ | $k = 2$ | $k = 10\,h\,{\rm Mpc}^{-1}$ |
|---|---|---|---|
| full profile (`mass_uk`) | 0.863 | 0.798 | 0.749 |
| bound (`bound_uk`) | 0.911 | 0.872 | 0.780 |

A matter field takes the bound gas by passing `bound_uk` as its `u_gas`; the gas tracers (X-ray, SZ) keep `mass_uk`.

## The intracluster light

The closure's stars are those of the central galaxy and of the satellites (`closure_stars`).
The stars bound to a group or cluster but to none of its galaxies are added by building the sector with `icl=IclParams(...)` ({py:mod}`ggah_mod.sectors.icl`), as a fraction of the halo mass:

$$
f_{\rm ICL}(M) = f_{\rm icl}\left(\frac{M_{\rm 200m}}{10^{13}\,h^{-1}{\rm M}_\odot}\right)^{s}
\sigma\!\left(\frac{\log_{10}M_{\rm 200m} - 12}{0.25}\right),
$$ (eq-f-icl)

with $s$ = `f_icl_mslope` and $\sigma$ the logistic function, which turns the light off below $10^{12}\,h^{-1}{\rm M}_\odot$, where the diffuse light is the stellar halo of the one galaxy.
The light releases no energy in the closure, because most of it was stripped from galaxies that had formed their stars before they fell in.
It cannot be expelled, so it lowers the cap on the expelled fraction as the stars and the neutral gas do (`f_retained_energy(..., m_icl=)`), and it is taken out of the hot gas, in `feedback_budget` and in the split of `EjectaSector.split_from_gas` (`BaryonSplit.f_icl`).
In the matter field it sits on an NFW profile of concentration $10^{x}c(M)$, with $x$ = `log10_c_icl_ratio` (`icl_uk`, passed as `u_icl`).

```{include} _generated/params_icl.md
```

The light is off by default, and every output is then unchanged bit for bit.
In ggah_cal's hydrodynamical validation (scripts/147), the closure fitted at $z = 0$ to the matter suppression, the gas power spectra and the gas and stellar fractions of FLAMINGO L1_m9, Jet and fgas$-8\sigma$ asks for $f_{\rm icl} = 0.012$–$0.015$ with a slope of $-0.06$ to $-0.02$, and leaves the concentration unconstrained.
Fitted to the twelve groups and clusters of {cite:t}`GonzalezSivanandamZabludoff_2013ApJ...778...14G`, with 60 per cent of their BCG+ICL light taken as the light the closure's central does not count, the light asks for $f_{\rm icl} = 0.027$–$0.042$ and a slope of $-0.63$ to $-0.66$ (ggah_cal scripts/150), two to four times below what FLAMINGO asks for at $10^{14.5}\,h^{-1}{\rm M}_\odot$.
Those data start at $M_{500{\rm c}} = 0.95\times10^{14}\,{\rm M}_\odot$, and measurements of groups define the light by a surface-brightness cut, not as the light the photometry of the central misses, so they do not constrain it below $10^{14}$; the default stays zero.

## The couplings in redshift

The supernova coupling and the AGN coupling at its break may change with redshift at fixed halo mass (`coupling_at_redshift`):

$$
p(z) = p + s_p\log_{10}(1+z),
$$ (eq-coupling-z)

held inside the box of $p$, with $p$ = `eps_sn` or `log10_eps_agn_p` and $s_p$ = `eps_sn_zslope` or `log10_eps_agn_p_zslope`.
The closure reads them at the redshift of the field, and the history ({py:mod}`ggah_mod.sectors.history`) reads the AGN slope at each node's redshift.
Both slopes are 0 by default, and every output is then unchanged bit for bit.

In ggah_cal's hydrodynamical validation (scripts/147), the closure fitted from $z = 0$ to 2 to the matter suppression, the gas power spectra and the gas and stellar fractions of FLAMINGO L1_m9 gives $\chi^2 = 375$ for 283 points with these slopes and that of $\eta_{\rm ej}$, against 2157 without.
The slope of $\epsilon_{\rm SN}$ is negative in all seven simulations fitted, from $-0.09$ to $-3$.
That of $\log\epsilon_{\rm p}$ is $-0.57$ in L1_m9 and $-0.63$ in BAHAMAS $10^{7.8}$ K, and $+0.60$ to $+0.85$ in FLAMINGO Jet and fgas$-8\sigma$ and in cosmo-OWLS $10^{8.5}$ and $10^{8.7}$ K.
Fitted one at a time, with the other slopes zero, the slope of $\epsilon_{\rm SN}$ gives 96 to 99 per cent of the fall in $\chi^2$ of the three FLAMINGO runs and that of $\log\epsilon_{\rm p}$ 47 to 75 per cent.
Alone, the slope of $\log\epsilon_{\rm p}$ is negative in all seven simulations, from $-0.20$ to $-1.77$, so its positive values with the three slopes free trade against the other two.
The slopes are nuisances to marginalise, with no default other than zero.

## Related pages

- {doc}`layer3_galaxies`: the stellar masses that enter $E_{\rm SN}$.
- {doc}`layer3_hot_gas`: the gas profile and the closure it rescales.
- {doc}`api/sectors`: the API of `ggah_mod.sectors.energetics` and `ggah_mod.sectors.gas`.
