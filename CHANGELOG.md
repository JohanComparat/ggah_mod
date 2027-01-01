# Changelog

## Unreleased

**Documentation of the unreleased version.**
`docs/layer3_agn.md` gives the run-137n defaults and the fit they come from, the halo term of a central's black-hole mass (`log10_mbh_mh_slope`, Eq. `eq-mbh-halo`) and its luminosity twin, the host terms of the duty cycle (`log10_a_q`, `log10_a_q_mslope`, `gamma_sat`, `lg_mh_sat_pivot`) in a section of their own, the three shapes of the Eddington-ratio distribution that are off by default (`erdf_cut`, `delta2_mslope`, `lo_frac`), the free Compton-thick fraction `f_thick`, the evolution of the break at the defaults, the top of the Eddington-ratio grid at the run-137n defaults, and the methods that need `field=`.
At the run-137n defaults and $z = 0.1$, extending the grid to `loglam_max=4.004` raises the X-ray luminosity function by 0.19 dex at $10^{45}$ erg/s and 1.3 dex at $10^{45.5}$ erg/s, so the page states that the grid is part of the fitted model.
`docs/layer3_agn_multiband.md` gives the host terms of the jet mode (`RadioSector.jet_distribution`) and the run-137n jet defaults, and says that its validation figures and table were drawn at the defaults before run 137n; the box diagram no longer says that the stage-9 terms change nothing at their defaults.
`docs/layer3_galaxies.md` adds `delta_hi`, `eta_hi` and `eta_zslope` to the relation of Zu & Mandelbaum, and `GalaxySector.red_fraction` and `mean_red_fraction`.
The API pages document `sectors.evolution`, `sectors.history`, `spectra.redshift_space`, `observables.redshift_space`, `observables.nonlimber`, `cosmology.background.cosmic_time` and `dt_dz`.
The notebooks of the AGN, hot-gas and spectra pages are executed at the run-137n defaults; the AGN notebook passes `field=` to `mean_log10_mbh`.
The docstring of `obscured_fraction` names `f_thick` among the coefficients the run-137n fit moves, that of `GalaxyParams` names `eta_zslope`, and the reasons of `log10_mbh_mh_slope`, `gam_lam`, `log10_a_q`, `log10_a_q_mslope`, `gamma_sat`, `f_sat_rl`, `kappa_rl`, `log10_a_sf_rl` and `log10_a_sf_rl_mslope` give their run-137n defaults, where they called the neutral value the default.

### The Paper I tutorials answer the referees

**Tutorials 02, 03, 06, 07, 08 and 09 compute what the referees of Paper I asked for.**
Notebook 02 measures the derivatives of $\ln(P_{\rm cb}/P_{\rm m})$ at zero neutrino mass, which must vanish: through `emu_pk` they reach $1.9\times10^{-4}$ to $1.6\times10^{-3}$, against $9\times10^{-3}$ and $1.8\times10^{-2}$ for $\Omega_{\rm m}$ and $h$ at 0.06 eV.
Notebook 07 explains why the Gaussianity test of the BAO forecast is not monotonic in the precision (the direction the BBN prior holds), and forecasts with the errors and correlations of DESI DR2 (Table IV of Abdul Karim et al. 2025).
Notebook 08 adds two counterterms and two stochastic terms per sample, free or under DESI's priors, puts each sample at the precision of its DR1 effective volume, and measures the error of a scale-independent growth rate with massive neutrinos.
Exercise 2 of notebook 07 and exercise 3 of notebook 08, which these sections now answer, are replaced.
Notebook 03 compares the derivative of $\sigma_8$ with respect to $T_{\rm CMB}$ through `emu_pk` ($-0.010$) with a central difference of CAMB ($-2.39$), and gives the truncation of the top-hat series ($6.6\times10^{-11}$) where it said machine precision.
Notebook 06 checks the default halo set against independent implementations: `tinker08` against `colossus` at matched $\sigma$ ($7\times10^{-16}$), `tinker10` at matched $\nu$ ($1.4\times10^{-5}$), the NFW transform against a quadrature ($2\times10^{-12}$), and $\sigma(M)$ against an adaptive quadrature ($6\times10^{-8}$) and `colossus` ($6\times10^{-5}$).
Notebook 09 gives the error on $\sigma_8(\Omega_{\rm m}/0.3)^{0.25}$ and the factor by which the super-sample variance raises $\sigma(\sigma_8)$.
`tutorials/README.md` says that notebooks 10 and 11 follow material that is no longer in Paper I.

### AGN defaults from a public-data fit

**The defaults of `AgnParams`, `ObscurationParams`, `TorusParams` and `RadioParams` are the maximum a posteriori point of run 165a2 of ggah_cal (`scripts/165_agn_public_joint_fit.py`, `AGN165_OPT=a2`, variant `leauthaud`), a fit to public data only.**
It is run 137n_v51d without its clustering of X-ray-selected AGNs, whose data are not public, with the soft X-ray luminosity function of Roster et al. (2026) at $z \le 1$ and the Compton-thick fraction of Buchner et al. (2015) added, every obscuration coefficient but `l_faint_pivot` free, and the two slopes of the halo-mass tilt free.
$-\ln P = 631.1$; 96 of the 141 graded blocks of ggah_cal's benchmark pass, against 95 at the run-137n_v51d defaults: the soft X-ray function at $z = 0.1$ and 0.3, four quasar biases and the radio-loud fraction of Best et al. (2005) pass, the Buchner et al. (2015) hard function at $z = 0.40$ and 0.62, their Compton-thin fraction, the optical functions of Kulkarni et al. (2019) at $z = 0.31$ and 4.35 and one bias of Retana-Montenegro & Röttgering (2017) no longer do.
The obscuration changes most: the halo-mass tilt `l_blend_m_amp` is 0.787 and moves by $-2.962$ per dex of $1+z$ (`l_blend_m_zslope`) and $+1.490$ per dex of $L_X$ (`l_blend_m_lslope`), the changeover is at $10^{44.678}$ erg/s and 0.070 dex wide, and `f_thick` is 0.316.
`log10_mbh_mh_slope` (3), `log10_mbh_mh_dmax` (2), `f_bright_amp` (1) and `l_blend_z_amp` (0) end on a bound of the fit's box, and `sig_bh` is 0.035 dex, so the luminosity functions end at the top of the Eddington-ratio grid ($10^{45.08}$, $10^{44.50}$ and $10^{43.72}$ erg/s at $10^{9.5}$, $10^{10.5}$ and $10^{11.5}\,M_\odot$).
The docstrings, the reasons of the parameters and `docs/layer3_agn.md`, `docs/layer3_agn_multiband.md` give the new values; the reasons of the radio cavity terms compare them with their priors again.

### The closure's coupling at the run-165a2 black holes

**The defaults of `EnergeticsParams` and of `eps_agn_dpl` are `CLOSURE_REFIT_165A2["snapshot"]`: `eps_sn` 0.0433, `log10_eps_agn_p` $-2.886$, `log10_m_eps_p` 12.0, `a_eps_lo` 8.0 (the upper edge of its box) and `a_eps_hi` 0.587.**
`energetics.CLOSURE_REFIT_165A2` gives the coupling refitted at the black holes of the run-165a2 AGN defaults, one set per timing of the energy, on the data, masses and errors of `CLOSURE_REFIT_137N` (ggah_cal `scripts/142_closure_coupling_refit.py`, forms A and G with the wide box, and `scripts/144_coupling_tau_refit.py --box mp`, form FF).
$\chi^2$ = 39.2 at the snapshot, 46.7 along the history and 2.8 with the displaced gas returning on the free-fall time, for 15 masses; at the run-137n black holes the same fits gave 9.9, 14.1 and 0.42.
The coupling is 0.010, 0.039 and 0.15 at $10^{13}$, $10^{14}$ and $10^{15}\,h^{-1}M_\odot$, against 0.0095, 0.042 and 0.18 before.
Each set gives back 0.88--1.12 of the DPM's hot gas from $10^{13.5}$ to $10^{14.5}\,h^{-1}M_\odot$ at $z = 0.1$ at its own timing; with the run-137n snapshot set and the run-165a2 black holes the gas fractions of Popesso et al. (2024) within $R_{200c}$ failed the benchmark (rms 0.163 dex), and with this set they pass.
`CLOSURE_REFIT_137N` stays for the black holes of run 137n_v51d (`tests/agn_137n_v51d.py`).

### Every satellite star in the closure's budget

**`_every_star` sets the central completeness `fc` to 1, as it sets the stellar-mass threshold to its floor, so the closure's stellar budget no longer depends on how complete a sample is.**
The centrals of `budget_stellar_mass` never carried `fc`, but the satellites of zu15 are $\langle N_{\rm cen}\rangle\,(M/M_{\rm sat})^{\alpha_{\rm sat}}e^{-M_{\rm cut}/M}$ (Zu & Mandelbaum 2015, Eq. 22), so at the defaults (`fc` = 0.726) the budget held 0.73 of the satellite stars and of the satellite black holes.
At the defaults and $z = 0.1$ the satellite stars rise by 38 per cent, the stellar fraction by 15-27 per cent from $10^{13}$ to $10^{15}\,h^{-1}M_\odot$, and the hot-gas fraction of the closure falls by 1 to 3.5 per cent.
The stellar-mass function of `GalaxySector` and the occupations are unchanged: there `fc` belongs to the sample.

### Dust in the light of the centrals

**`CentralPhotometry.rest_seds`, `rest_magnitudes` and `log10_mass_to_light` take an optional `a_v`, the V-band attenuation of the stellar continuum [mag], scalar or one per central, and see the spectrum through a screen with the starburst curve of Calzetti et al. (2000, Eqs. 2, 4 and 5; `calzetti00_k`, `dust_transmission`); `None`, the default, is no dust, bit for bit.**
`a_v_garn_best10` gives the median attenuation of star-forming galaxies from their stellar mass: the H-alpha attenuation of Garn & Best (2010, Eq. 5, Table 4), carried to the stellar continuum with $E_s(B-V) = 0.44\,E(B-V)_{\rm gas}$ (Calzetti et al. 2000, Eq. 3), so $A_V = 0.535\,A_{\rm H\alpha}$: 0.18, 0.49 and 0.91 mag at $10^9$, $10^{10}$ and $10^{11}\,M_\odot$.
`FluxSelection` sees the star-forming population through `DUST_SCALE` = 0.4 times it by default (`dust_scale`; `dust=None` is no dust), and the quenched one without dust.
The factor is the one preferred by the 18 luminosity functions of Loveday et al. (2012, $ugriz$), Faber et al. (2007, $B$ at $z = 0.3$--$1.1$) and Driver et al. (2012, $u$ to $K$) against which ggah_cal compares the light of the mean star-formation histories (`scripts/157_lf_loveday_faber.py`, `scripts/164_lf_driver12_bands.py`): their mean rms log ratio is 0.141 dex without dust, 0.105 dex at 0.4 and 0.180 dex at 1, and 17 of them are within 0.15 dex at 0.4, against 15 without dust.
At the full attenuation the model's functions are 0.36--0.52 of those of Driver et al. (2012) at $M_*$ in $u$, $g$ and $r$; at 0.4, 0.66--0.74.
In the benchmark of ggah_cal, 99 of the 141 graded blocks pass, against 96 without dust: the bright end of the $r$-band function of Bernardi et al. (2013), the $^{0.1}u$ function of Loveday et al. (2012) and the $B$ function of Faber et al. (2007) at $z = 0.9$ pass, and no block fails that passed.
The dust lowers the galaxies with $r < 17.77$ from 91 to 81 per deg$^2$ and those with $r < 19.8$ from 978 to 842.
Tests: `tests/test_photometry.py` (the curve against DSPS, the attenuation of Garn & Best, zero attenuation equal to none, the dimming from $u$ to $K_s$), `tests/test_flux_selection.py`.

### The spectrum of a type-1 quasar

**The new module `sectors.qso_sed` gives the rest-frame spectrum of a type-1 quasar from 891 Å to 30 µm and its AB magnitudes in any speclite band (`QsoSed`, `QsoSedParams`), the model of Temple, Hewett & Banerji (2021).**
It is a JAX port of their `qsogen` (version of 2021 June 25, MIT licence, `ggah_mod/data/qsogen/`) and equals it to $10^{-15}$ on five reference spectra (with and without host, reddened, at $z$ from 0.3 to 4).
Magnitudes come from DSPS (`calc_obs_mag`, `calc_rest_mag`), the luminosity from the continuum at 3000 Å or from the bolometric luminosity through the correction at 1450 Å of Shen et al. (2020); the host of `qsogen` is off by default.
`OpticalAgnParams(sed="temple21")` scales the r and K bands of `OpticalAgnSector` from B with this spectrum (−0.249 and −0.060 dex, against −0.121 and −0.088 for the mean SED of Richards et al. 2006, which includes host light); `"richards06"` stays the default, bit for bit.
Tests: `tests/test_qso_sed.py`; documentation: `docs/layer3_agn_multiband.md`.

### Galaxies selected in flux and colour

**The new module `sectors.flux_selection` gives the occupation of the galaxies brighter than an apparent magnitude in an observed band, optionally within an observed colour window (`FluxSelection`).**
The apparent magnitudes come from DSPS on the mean star-formation histories of a star-forming and of a quenched population, with the K-correction at the redshift; the flux limit and the colour window become stellar-mass intervals of the red and blue occupations of `zumandelbaum16`.
The central completeness `fc` of the occupation is one (`params` can give it): the defaults carry that of the LS10 sample of the galaxy fit (0.726), which lowered every count by that factor.
At the defaults, with the dust of `DUST_SCALE`, $r < 17.77$ gives 81 galaxies per deg$^2$ (mean $z = 0.103$), against about 90 for the main galaxy sample of SDSS (Strauss et al. 2002), whose limit is on Petrosian magnitudes, and $r < 19.8$ gives 842 (mean $z = 0.20$).
Tests: `tests/test_flux_selection.py`; documentation: `docs/layer3_galaxies.md`.

**`sectors.satellite_alignment` no longer imports layer 4**: `SatelliteAlignment.cross` forms the normalised weight of the other tracer itself.

### The model side of a likelihood: score compression, blinding and NUTS

**The new subpackage `ggah_mod.inference` gives three pieces of a likelihood around any model of a data vector written in JAX.**
`ScoreCompressor` compresses the data to $t = \nabla\mu_*^T C^{-1}(d - \mu_*)$ (Alsing & Wandelt 2018), with the Jacobian of `jax.jacfwd`, its Fisher matrix, the estimator $\theta_* + F^{-1}t$ and the Gaussian likelihood of $t$; for a model linear in $\theta$ the estimator is the generalised least-squares solution and the compressed likelihood differs from the full one by a constant.
`Blinding` multiplies the data by $\mu(\theta_{\rm ref}+\Delta\theta)/\mu(\theta_{\rm ref})$, or adds the difference, with the shift uniform within given widths and drawn from the SHA-256 of a key (Muir et al. 2020); its `repr` shows a fingerprint of the key and not the shift.
`nuts` draws a posterior with NUTS through NumPyro (the default) or BlackJAX, in logit coordinates of the boxes, with the priors of the parameter declarations (`ParameterSpace.from_params`) and the Jacobian of the map.
Tests: `tests/test_inference.py`; documentation: the last section of `docs/layer6_covariance.md` and `docs/api/inference.md`.

### The one-halo alignment of satellites

**The new module `sectors.satellite_alignment` gives the one-halo spectra of the intrinsic shear of satellites aligned radially in their haloes, $P_{\delta I}^{1h}$, $P_{gI}^{1h}$ and $P_{II}^{1h}$ (`SatelliteAlignment.cross`, `.auto`), to add to the NLA spectra of `sectors.alignments`, the halo model of Fortuna et al. (2021).**
The alignment is $a_{1h}(L/L_0)^\zeta(\max(r, r_c)/r_{\rm vir})^b$, capped at 0.3, with $b = -2$, $r_c = 0.06\,h^{-1}{\rm Mpc}$ and the de-projection $\sin^b\theta$ of that paper, for the red and the blue satellites (`a_1h`, `a_1h_blue`, both 0 by default, so the term is off).
The angles of the Fourier transform are integrated exactly through $\int e^{iz\cos\phi}\cos2\phi\,{\rm d}\phi = -2\pi J_2(z)$, in place of the multipole sum to $\ell = 6$ of Fortuna et al., which `method="multipole"` keeps; with $b = -2$ that sum is 3 per cent low at $k = 10\,h\,{\rm Mpc^{-1}}$ for $10^{14}\,h^{-1}M_\odot$ and 11 per cent low for $10^{15}$.
The transform matches a direct quadrature to $10^{-3}$ (`tests/test_satellite_alignment.py`).
At the amplitudes of Fortuna et al. (Table 2) and $z = 0.3$, the satellite term is 5 per cent of the NLA $P_{\delta I}$ at $k = 1\,h\,{\rm Mpc^{-1}}$ and six times it at $k = 10$.
The docstring of `sectors.alignments` points to it; `docs/layer3_galaxies.md` documents it.

### Three fallbacks of the model: the error of the halo emulators, a free response of the matter field and a separate SZ pressure

**The new module `sectors.halo_error` multiplies the mass function, the linear bias and the concentration of a halo field by $e^{A_q + T_q\log_{10}(M/10^{13.5}\,h^{-1}M_\odot)}$ (`HaloErrorParams`, `perturb_field`), the fallback R1 of the ERC proposal; the scale radius follows the concentration.**
The priors are the stated accuracies of `tinker08` (5 per cent), `tinker10` (6 per cent) and the concentration (10 per cent), until the WP1 emulators measure theirs; with the six at 0, the default, the field is returned unchanged.

**The new module `sectors.response` adds a free response of the matter field, $\delta\ln S(k, z) = \sum_j[a_j + b_j(z - 0.35)]B_j(\ln k)$ on six hats from 0.3 to 10 $h\,{\rm Mpc}^{-1}$, zero below 0.15 (`MatterResponseParams`, `delta_ln_s`, `apply_response`); `MatterField.weights` applies $e^{\delta\ln S/2}$ when the matter parameters carry `response`, and nothing otherwise.**
$P_{\rm mm}$ takes $e^{\delta\ln S}$, a cross-spectrum with the matter $e^{\delta\ln S/2}$, and `matter_suppression` $S\,e^{\delta\ln S}$; the linear leg of the neutrinos takes the factor too.
The form is that of the WP2 feasibility study, the fallback R2 of the ERC proposal, with a Gaussian prior of 0.1 in $\ln S$ on each of the twelve coefficients.
**`DpmParams` gains `log10_y_ratio` and `y_ratio_mslope`, the pressure the SZ effect sees over the thermal pressure, $10^{a}(M_\Delta/10^{14}\,h^{-1}M_\odot)^{s}$ (`HotGasDPM.sz_pressure_ratio`), the fallback R3.**
It multiplies `y_amplitude` and so the pressure view; the density, the temperature and the X-ray emission keep the model's pressure.
The three fallbacks are off by default, where every output is unchanged bit for bit (`tests/test_halo_error.py`, `tests/test_matter_response.py`, `tests/test_sz_pressure_ratio.py`).

### The dispersion-measure window converts the electron mass of the tracer

**`observables.kernels.dispersion_measure` is $A(1+z)/a_{\rm pc}$, with $A$ of `electrons_per_mass_density`, in place of $\bar n_{e,0}(1+z)/a_{\rm pc}$, and no longer takes `f_e`; every spectrum with the DM window changes.**
The `electrons` tracer weights each halo by the mass of its hot and expelled gas, so the old window made every DM cross-spectrum $\bar\rho_e \sim 10^{10}$ times too large; its tests checked that the plan resolves and that $\int W\,d\chi = \langle{\rm DM}\rangle$, which held for the window alone.
Now $\int W\bar\rho_e\,d\chi = \langle{\rm DM}\rangle$, and at $k = 0.1\,h\,{\rm Mpc}^{-1}$, $W^2P_{ee} = f_e^2[\bar n_{e,0}/a_{\rm pc}]^2P_{mm}$ with $f_e^2$ between 0.8 and 1 (`tests/test_ksz_power.py`).
The electrons outside the resolved haloes enter through the two-halo counterterm, a component of bias one, the diffuse gas of Fedeli (2014); the filaments of the WHIM are not modelled.
`mean_dispersion_measure` is unchanged.

### Magnitudes of centrals from their star-formation history

**The new module `sectors.photometry` gives the rest-frame AB magnitudes and mass-to-light ratios of the mean central of each halo from its star-formation history (`CentralPhotometry` on an `SfhTrack`), through DSPS with the FSPS SSPs, the DSPS mass–metallicity relation and no dust, in any `speclite` filter, shifted to a redshift as $^{0.1}r$ (`band`); the SSP file is read from `$GGAH_DSPS_SSP` or `~/.cache/ggah_mod/dsps/` (`ssp_path`, `load_ssp`); DSPS and `speclite` are optional; no existing output changes.**
At $z = 0.1$ the mean central of a $10^{12}\,h^{-1}M_\odot$ halo has $M_{^{0.1}r} = -21.1$ and $\log_{10}(M_*/L_{^{0.1}r}) = 0.2$.
The mean histories keep forming stars, so their $g - r$ is 0.49; cut 3 Gyr before the observation it is 0.96.
With the stellar-mass function of the galaxy sector, its quenched fraction at fixed stellar mass and the two histories, the $^{0.1}r$ luminosity function follows Blanton et al. (2003) to 0.68–1.11 from $M - 5\log h = -17$ to $-21$, for a cut 2 to 5 Gyr before the observation, and exceeds it by 1.8–2.2 at $-22$ and about 50 at $-23$, the exponential cut-off of the Schechter fit against the most massive end of the stellar-mass function (ggah_cal scripts/154).
`tests/test_photometry.py` checks the shifted band, the luminosity, the linearity of the light in the rate, the colour and mass-to-light ratio of a quenched galaxy, and the message for a missing SSP file.

### The kinetic SZ power

**`observables.kernels.kinetic_sz` is the window of the late-time kSZ power against the `electrons` tracer, $W = \sigma_T A(1+z)^2e^{-\tau_{\rm reion}}v_{\rm rms}/(\sqrt3c)$, with `velocity_rms` the linear three-dimensional rms velocity, `electrons_per_mass_density` the factor $A$ from the electron mass density of the tracer to the electron number density, and `TAU_REION` = 0.0544; new functions, no existing output changes.**
Each line-of-sight component of the momentum carries a third of $v_{\rm rms}^2$ (Hu 2000); the kSZ of reionisation is not included.
$v_{\rm rms}$ is 534 km/s at $z = 0$ and 482 km/s at $z = 1$.
At the defaults (the DPM gas and the ejecta of `split_from_gas`, Planck 2018, redshift nodes to $z = 4.9$), $D_{3000} = 3.5\,\mu{\rm K}^2$, 42 per cent of it from $z > 3$, against $3.0 \pm 1.0$ for the total kSZ of SPT (Reichardt et al. 2021); with the DPM's redshift exponents self-similar ($\gamma_n = 2$, $\gamma_P = 8/3$) it is $2.7\,\mu{\rm K}^2$, and $D_{8000}$ falls from 8.2 to 2.7 (ggah_cal scripts/153).
`tests/test_ksz_power.py` checks the velocity integral, its value today, the conversion against `mean_electron_density`, the window and a gradient in $\Omega_m$.

### Count rates in an instrument's bands

**`sectors.cooling.ResponseCooling` (`make_cooling("apec_response", area=...)`) gives the APEC photon emissivity folded with an effective area in any observer-frame band, $\Lambda_c$ in photons cm$^5$ s$^{-1}$, with a differentiable cross-calibration factor `xcal`; `BAND_SETS` and `band_set` name the band sets of the surveys (`erass_soft_15`, fifteen bands of 100 eV over 0.5–2 keV, and `archive_hard_4`, four bands over 2–10 keV); no existing output changes.**
It reads the band table of `BandCooling`, which now forms its nodes through a `_nodes` hook, bit for bit as before.
At a concrete redshift the area-weighted cumulative spectrum is built once with numpy and kept, so fifteen bands for $10^4$ haloes take 2 ms on a CPU; at a traced redshift it is formed in JAX, and the two routes agree to $10^{-11}$.
With `HotGasDPM`, `x_ray_luminosity` then returns the photon luminosity $L_c$, and the count rate of a halo is $(1+z)L_c/(4\pi D_L^2)$.
Folded with the eROSITA survey ARF, its count rates follow `soxs` to $8.5\times10^{-4}$ (median) and $1.4\times10^{-2}$ at most over the fifteen bands, $z = 0.05$–1 and $kT = 0.5$–8 keV (ggah_cal scripts/152).
`tests/test_response_cooling.py` checks the band sets, the photon count of `soxs` with a flat area, the scaling with the area and `xcal`, the sum of the fifteen bands, the gradients, the two routes and `BandCooling` through the hook.

### The intracluster light

**The new module `sectors.icl` adds the stars bound to a group or cluster but to none of its galaxies: `IclParams` (`f_icl`, `f_icl_mslope`, `log10_c_icl_ratio`), the fraction $f_{\rm ICL}(M) = f_{\rm icl}(M_{\rm 200m}/10^{13}\,h^{-1}M_\odot)^{s}$ turned off below $10^{12}\,h^{-1}M_\odot$ (`icl_fraction`), and its NFW profile of concentration $10^{x}c(M)$ (`icl_uk`); it is off by default, where every output is unchanged bit for bit.**
`HotGasDPM(feedback="closure", icl=IclParams(...))` books the light: it releases no energy, it lowers the cap on the expelled fraction as the stars and the neutral gas do (`f_retained_energy(..., m_icl=)`, `channel_budget(..., m_icl=)`), and it comes out of the hot gas in `feedback_budget` and in `EjectaSector.split_from_gas`.
`BaryonSplit` gains a seventh fraction, `f_icl` (`None` by default), which `from_retained` takes out of the hot gas and `from_hot` adds to the retained baryons, and `matter_weights` (and `MatterField`, `IntrinsicAlignmentSector`) put it on `u_icl`, the satellites' profile unless given.
`icl=` without the closure is refused.
FLAMINGO's haloes of $10^{12.5}$ to $10^{14.5}\,h^{-1}M_\odot$ hold 0.032 to 0.017 of their mass in stars within $R_{\rm 200m}$ at $z = 0$ (L1_m9), against 0.020 to 0.007 for the closure fitted to it, which counts the central galaxy and the satellites only.
In ggah_cal's hydrodynamical validation (scripts/147) the closure fitted at $z = 0$ to the matter suppression, the gas power spectra and the gas and stellar fractions of FLAMINGO L1_m9, Jet and fgas$-8\sigma$ asks for $f_{\rm icl} = 0.012$–$0.015$ with a slope of $-0.06$ to $-0.02$, and leaves the concentration unconstrained; the $\chi^2$ falls from 217, 270 and 113 without the light to 46, 33 and 84 with it and the stellar fractions (L1_m9, Jet, fgas$-8\sigma$), and $S(k)$ is fitted to 0.9, 0.9 and 0.4 per cent rms.
Fitted to the twelve groups and clusters of Gonzalez et al. (2013), with 60 per cent of their BCG+ICL light taken as the light the closure's central does not count, the light asks for $f_{\rm icl} = 0.027$–$0.042$ and a slope of $-0.63$ to $-0.66$ (ggah_cal scripts/150, $\chi^2 = 42$ for 10 degrees of freedom), so at $10^{14.5}\,h^{-1}M_\odot$ it is two to four times below what FLAMINGO asks for.
The data start at $M_{500c} = 0.95\times10^{14}\,M_\odot$, and measurements of groups define the light by a surface-brightness cut (0.05–0.13 of the light within 300 kpc in HSC groups, Canepa et al. 2025), not as the light the photometry of the central misses, so they constrain neither the amplitude nor the slope below $10^{14}$.
The default stays $f_{\rm icl} = 0$.
At ggah_mod's default coupling the closure is near its cap at $10^{13}$–$10^{14}\,h^{-1}M_\odot$, so there the light lowers the expelled gas instead: with $f_{\rm icl} = 0.013$ the hot gas stays at 0.011–0.012 of the halo mass, above the floor `f_retained_min`.
`tests/test_icl.py` checks the form and its gradient, the profile, the arithmetic of the seventh fraction, the weights bit for bit without light and their mass conservation with it, and, on the closure, a zero amplitude bit for bit, the energy ratio unchanged, the retained fraction raised by at most the light, and the hot gas of the split equal to that of the budget and of the mass view.

### The couplings of the closure in redshift

**`EnergeticsParams` gains `eps_sn_zslope` and `log10_eps_agn_p_zslope`, the slopes in $\log_{10}(1+z)$ of the supernova coupling and of the AGN coupling at its break, $p(z) = p + s\log_{10}(1+z)$ held in the box of $p$ (`energetics.coupling_at_redshift`, through `sectors.evolution.evolve_in_redshift`); 0 by default, and every output is then unchanged, bit for bit.**
The closure reads them at the redshift of the field, and the history of `sectors.history` reads the AGN slope at each node's redshift.
The box of both is $(-3, 3)$.
In ggah_cal's hydrodynamical validation (scripts/147), the closure fitted from $z = 0$ to 2 to the matter suppression, the gas power spectra and the gas and stellar fractions of FLAMINGO L1_m9 lowers its $\chi^2$ from 2157 to 375 for 283 points with these two slopes and that of $\eta_{\rm ej}$, and FLAMINGO Jet and fgas$-8\sigma$ from 2060 to 521 and from 4032 to 905.
The slope of $\epsilon_{\rm SN}$ is negative in all seven simulations fitted ($-0.09$ to $-3$); that of $\log\epsilon_{\rm p}$ is $-0.57$ and $-0.63$ in L1_m9 and BAHAMAS $10^{7.8}$ K and $+0.60$ to $+0.85$ in Jet, fgas$-8\sigma$ and cosmo-OWLS $10^{8.5}$ and $10^{8.7}$ K.
Fitted one at a time, the slope of $\epsilon_{\rm SN}$ gives 96 to 99 per cent of the fall in $\chi^2$ of the three FLAMINGO runs and that of $\log\epsilon_{\rm p}$ 47 to 75 per cent; alone, the slope of $\log\epsilon_{\rm p}$ is negative in all seven ($-0.20$ to $-1.77$).
The slopes are nuisances to marginalise, with no default other than zero.
`tests/test_coupling_zslope.py` checks the defaults, the closure bit for bit at zero slope, no change at $z = 0$, the equivalence with the coupling moved by $s\log_{10}2$ at $z = 1$, the clip at the edge of the box and the gradients.

### The dark-matter-only reference of the suppression puts the central's stars on the dark matter

**`matter_suppression` divides by a reference in which every mass sits on $\tilde u_{\rm DM}$, the central's stars included (`BaryonSplit.dark_matter_only`); until now the reference kept those stars a point at every $k$, as `matter_weights` does without profiles, so their concentration cancelled in $S(k)$.**
The docstring promised every component on $\tilde u_{\rm DM}$; the code dropped the profiles but not the point.
$S$ rises on small scales: at the closure fitted to FLAMINGO L1_m9 (ggah_cal, FLAMINGO cosmology) by 0.2 per cent at $k = 3\,h\,{\rm Mpc}^{-1}$ and by 1.9, 2.7 and 2.4 per cent at $k = 10\,h\,{\rm Mpc}^{-1}$ at $z = 0$, 1 and 2.
Every suppression computed before, and every fit to one, carries the old reference.
Without profiles $S$ is no longer one: it rises above one by the concentration of the central's stars alone, and is one when they are moved to the satellites' share (`tests/test_baryon_observables.py`, `tests/test_fast_sectors_spectra.py`).

### The ejection radius as a function of halo mass

**`EnergeticsParams` gains `eta_ej_mslope`, the slope in halo mass of the ejection radius, $\eta_{\rm ej}(M) = 1 + (\eta_{\rm ej} - 1)(M_{\rm 200m}/10^{13}\,h^{-1}M_\odot)^{s}$ (`energetics.eta_ej_of_mass`, pivot `LOG10_M_ETA_EJ`); it is 0 by default, where every output is unchanged bit for bit.**
The closure reads the radius in the binding energy, and `energetics.eta_ej_field` gives it on the masses of a field for the profile of the ejected gas, so the gas is drawn where the closure paid to move it.
The radius stays above $R_\Delta$ at every mass and equals `eta_ej` at the pivot.
Box: $\pm 2$ per dex of $M_{\rm 200m}$.
`EjectaSector.split_from_gas` draws one radius, so it refuses a closure whose radius depends on mass.
`tests/test_eta_ej_mslope.py` checks that the zero slope returns the radius itself and the closure bit for bit, the form and its pivot, that a negative slope keeps more gas below the pivot only, a finite gradient, and the refusal.

### The halo-mass tilt of the obscured fraction in redshift and luminosity

**`ObscurationParams` gains `l_blend_m_zslope` and `l_blend_m_lslope`, the slopes of the halo-mass tilt `l_blend_m_amp` in $\log_{10}(1+z)$ and in $\log_{10}L_X$ about $10^{44}$ erg/s (`agn.L_BLEND_M_LX_PIVOT`); both are 0 by default, where every output is unchanged bit for bit.**
The tilt, 1.276 at the run-137n_v51d MAP, comes from the obscured/unobscured bias split of Petter et al. (2023), WISE quasars at $z \approx 1$, and lowers the bias of the unobscured AGN at $z \approx 0.25$: against Miyaji et al. (2011) the three luminosity samples give $\chi^2$ = 8.3, 7.4 and 1.2 at the default and 1.6, 2.6 and 0.04 with the tilt at 0.
The two samples differ in redshift and in luminosity, so a slope in either lets the tilt differ between them.
Boxes: $\pm 13.3$ per dex of $1+z$ and $\pm 2$ per dex of $L_X$, which move the tilt across its own box by $z = 1$ or over two dex.
`tests/test_obscuration_tilt_slopes.py` checks that the zero slopes give the constant tilt bit for bit, that the redshift slope does nothing at $z = 0$ and the luminosity slope nothing at the pivot, that neither acts without a host halo, and finite gradients.

### The memory time of the displaced gas

**`HistoryParams.log10_t_ret` defaults to the free-fall time, $\log_{10}(\pi/2\sqrt2) = 0.0456$ dynamical times (`history.LOG10_T_FF`), in place of 0.3; only the `"memory"` timing of the budget reads it, and the default timing is `"snapshot"`, so no default output changes.**
The free-fall time from rest at $R_\Delta$ to the centre of $M_\Delta$, $(\pi/2)[R_\Delta^3/2GM_\Delta]^{1/2}$, is 1.111 dynamical times, 2.88 Gyr at $z = 0$ in $M_{\rm 200m}$ for every halo mass.
Sound at the virial temperature crosses the halo in 1.095 dynamical times.
The closure's coupling refitted with the time free gives $\log_{10}(t_{\rm ret}/t_{\rm dyn}) = 0.035$, $\chi^2 = 0.35$ for 15 masses, and 0.42 at the free-fall time (ggah_cal `scripts/144_coupling_tau_refit.py`); the profile reaches $\chi^2 = 10$ near $-0.10$ and $+0.40$, and is 8.4 at the earlier default.
`CLOSURE_REFIT_137N["memory"]` is the fit at the free-fall time: $\epsilon_{\rm SN} = 0.0357$, $\log_{10}\epsilon_{\rm p} = -1.458$, $\log_{10}M_{\rm p} = 11.928$, $a_{\rm lo} = 6.995$, $a_{\rm hi} = 0.034$, against $\chi^2 = 8.2$ for the earlier set at two dynamical times.
The box of `log10_m_eps_p` starts at 10 instead of 12, where the refits put the break.
`tests/test_history.py` checks that the default time is the free-fall time at every mass, and `tests/test_closure_refit.py` that the memory set gives back the DPM's hot gas at it.

### The closure's coupling defaults are its refit at the run-137n black holes

**The defaults of `EnergeticsParams` (and of `eps_agn_dpl`) are `CLOSURE_REFIT_137N["snapshot"]`: `eps_sn` 0.0388, `log10_eps_agn_p` −2.967, `log10_m_eps_p` 12.0, `a_eps_lo` 8.0 and `a_eps_hi` 0.643, in place of the 1.7.0 set (0.0286, −1.104, 13.281, 1.405, 0.404); every output of a gas sector built with `feedback="closure"` changes, and nothing else.**
At the black holes of the run-137n AGN defaults the 1.7.0 set released 0.6–0.86 dex too much energy above $10^{13}\,h^{-1}M_\odot$: it fits the binding energy of the baryons the census does not hold with $\chi^2 = 1627$ for 15 masses, against 9.9 for the refit, and the closure kept 0.17 of the DPM's hot gas at $10^{14}$.
With the refit, `closure_profile_ratio` is 1.05, 0.97 and 2.15 at $z$ = 0, 0.2 and 1.
Against the gas fractions within $R_{500c}$ of Lovisari et al. (2015, 2020) and Mantz et al. (2016), with the hydrostatic masses corrected by $1-b = 0.8$, the closure gives $\chi^2 = 32.0$ for 10 points, and the 1.7.0 set at these black holes 1190.
Without refitting, the refit predicts the suppression of 18 of 23 hydrodynamical simulations better than the 1.7.0 set and the sets of the other timings (total $\chi^2$ 34318 against 126070 for the 1.7.0 set; ggah_cal `validation`, family i7_r3).
The coupling is a step at $10^{12}\,h^{-1}M_\odot$ (`a_eps_lo` on the upper edge of its range).
The tests of the soft saturation at $10^{11}$ and the 1.7.7 goldens of `tests/test_budget.py` pass the 1.7.0 set explicitly; the docstring of `closure_profile_ratio` and the closure-options page give the new numbers.

### The closure's coupling at the run-137n black holes

**`energetics.CLOSURE_REFIT_137N` gives the AGN coupling of the energy closure refitted at the black holes of the run-137n AGN defaults, one set per timing of the energy; the `"snapshot"` set is now the default (see the next section).**
At the run-137n defaults the black holes release 0.6–0.85 dex more energy from $10^{13}$ to $10^{14.5}\,h^{-1}M_\odot$ than the 1.7.0 coupling was fitted on, and the closure keeps 0.17 of the DPM's hot gas at $10^{14}$ and $z = 0.1$.
Each set fits the 1.7.0 data at today's black holes (ggah_cal `scripts/142_closure_coupling_refit.py`): $\chi^2$ = 9.9, 14.1 and 8.2 for 15 masses at the timings `"snapshot"`, `"history"` and `"memory"`.
At the snapshot the coupling switches on at $10^{12}\,h^{-1}M_\odot$; along the history it falls with mass, as $M^{-1}$ (`"history"`) or $M^{-2.6}$ above $10^{12}$ (`"memory"`).
A shift of every black-hole mass, a coupling in black-hole mass, and the black hole's halo term freed under the AGN fit's posterior do not fit better than the snapshot set ($\chi^2$ 9.9, 53 and 7.4).
With each set at its timing the closure holds 0.9–1.07 of the DPM's hot gas from $10^{13.5}$ to $10^{14.5}$ at $z \le 0.3$, and implies $\gamma_n$ = 2.1–2.4 and $\gamma_P$ = 2.8–3.1 to $z = 1$ (ggah_cal `scripts/141_gas_zexponents_closure.py`), against the DPM's free 4.9 and 6.0, so that at $z = 1$ the closure holds 0.40–0.49 of the DPM's hot gas.
`tests/test_closure_refit.py` checks each set against the DPM at $z = 0.1$ and that the `"snapshot"` set is the default.

### The quenching of centrals by the AGN energy

**`sectors/energy_quenching.py` gives the quenched fraction of centrals as a function of the AGN energy coupled to the gas along the mean accretion history, in units of the binding energy; a new module, which changes no existing output.**
`EnergyQuenching.energy_ratio` returns $\mathcal{R} = \int P_c/(Mv^2)\,{\rm d}t$ from `AccretionHistory.terms`, at the observation or along the history, and `red_fraction` the form of Zu & Mandelbaum (2016) in it, $1 - \exp[-(\mathcal{R}/\mathcal{R}_q)^{\mu_{\mathcal R}}]$.
`equivalent_zu16` gives the halo-mass threshold and index that match it to first order at the field's redshift, and `galaxy_params` the galaxy parameters of one shell with them, so that every reader of the red fraction takes the energy form.
`EnergyQuenchingParams` is fitted to the red fraction of centrals of Zu & Mandelbaum (2016) at $z = 0.1$ from $10^{11}$ to $10^{14}\,h^{-1}M_\odot$, with the AGN, energetics and budget at their defaults (ggah_cal `scripts/140_energy_quenching_zu16.py`): $\log_{10}\mathcal{R}_q = -1.994$ and $\mu_{\mathcal R} = 0.263$, 0.04 rms in the fraction.
Read at each shell, the equivalent threshold moves from $10^{12.09}$ at $z = 0.1$ to $10^{12.04}$ at $z = 1$ and $10^{12.01}\,h^{-1}M_\odot$ at $z = 2$.
`tests/test_energy_quenching.py` checks the form, the growth of the ratio along the history, the equivalent form at the threshold, the parameters it returns and the derivative in the threshold.

### The black hole grown along the history

**`sectors/bh_history.py` grows the central's black hole along its mean accretion history from the AGN luminosity, and compares it with the black-hole mass of the AGN sector's relation; a new module, which changes no existing output.**
`BlackHoleHistory.track` returns, at the nodes of `AccretionHistory`, the mean bolometric luminosity of the central's AGN (`mean_lbol`, active fraction included, without the host terms), the energy radiated since the first node, the relation's mean black-hole mass (`AgnSector.mean_mbh`) and the mass grown from it, $\langle M_{\rm BH}\rangle(t_1) + (1-\epsilon_r)/(\epsilon_r c^2)\int\langle L_{\rm bol}\rangle{\rm d}t$; `growth_ratio` divides the two.
`luminosity_density` gives $\rho_L$ of the centrals, and `accreted_density` the mass density accreted after each redshift (Soltan 1982).
`AgnSector.mean_log10_mbh` and `mean_mbh` take `halo_offset=` in place of `field=` for a halo off the field's mass grid, as `mean_lbol` does; `None` by default, which leaves every result unchanged.
At the defaults, Planck 2018 and the history carried to it, the centrals accrete $3.8\times10^5\,M_\odot\,{\rm Mpc^{-3}}$ between $z = 4.9$ and 0, within the $4.3^{+1.8}_{-1.3}\times10^5$ of Marconi et al. (2004) at this $h$, while the relation assigns $6.6\times10^5$; per halo, the grown mass at $z = 0.1$ is 0.26–0.81 times the relation's above $10^{11.5}\,h^{-1}M_\odot$; the luminosity density peaks at $z$ = 2–2.5.
`tests/test_bh_history.py` checks the start and growth of the mass, the halo offset by hand against the field's, and the accreted density of a constant luminosity density.

### The star-formation history of centrals

**`sectors/sfh.py` gives the mean in-situ star formation of the central of each halo along its mean accretion history, the stellar mass it forms and the energy its supernovae release over time; a new module, which changes no existing output.**
`StarFormationHistory.track` returns the rate, the mass formed and the surviving mass, $(1 - R)$ times it with `RETURN_FRACTION`, on a grid uniform in cosmic time from $z = 8$; `e_supernova` gives the cumulative energy of `energetics.e_supernova` of that mass, `sfrd` the rate density of the centrals at the observation, and `mstar_ratio` the surviving mass over the mean stellar mass of the galaxy sector.
By default the rate is the baryon accretion rate times the efficiency of Emerge (Moster et al. 2018, Eqs. 1–3 and 5–8): $f_{\rm b}\,\dot M_{\rm h}\,\epsilon(M_{\rm h}, z)$, with $f_{\rm b}$ the baryon fraction of the field's cosmology, and the growth averaged over one dynamical time.
`form="diffstar"` takes the main-sequence kernel of Diffstar 1.0, $f_{\rm b}M_{\rm h}10^{\epsilon_{\rm D}(M_{\rm h})}$ per year, with the zu16 red fraction of the galaxy sector forming stars at $10^{\rm lg\_drop}$ times the main sequence.
`madau_dickinson14` gives their Eq. (15), converted to a Chabrier or Kroupa IMF and to $h$.
The seven parameters of the efficiency are fitted, on the mean histories at Planck 2018, to the rate density of Madau & Dickinson at $z$ = 0 to 2 (seven redshifts, 0.1 dex each) and to the stellar mass of the galaxy sector at $z = 0.1$ from $10^{11}$ to $10^{12.5}\,h^{-1}M_\odot$ (four masses, 0.15 dex each), from the best fit of Moster et al. (2018, Table 6): $\chi^2 = 5.7$ for 11 points (ggah_cal `scripts/139_sfh_md14_fit.py`, Powell).
At these defaults the centrals form 1.07, 1.04, 0.96, 0.98 and 1.17 times the rate density of Madau & Dickinson at $z$ = 0, 0.5, 1, 1.5 and 2, within the 30 per cent of the test at $z \le 2$, and a surviving mass of 0.63–1.77 times the stellar mass of the galaxy sector at $z = 0.1$; Moster et al.'s own values give 0.008 times at $z = 0$ and 1.23 at $z = 2$, and the Diffstar form, at its defaults, 3.0 and 0.26.
A second minimum, $\chi^2 = 0.7$, puts `beta_z` on its bound and the slope below the peak negative above $z = 4.7$; it is not the default.
Centrals of distinct haloes and in-situ stars only.
`tests/test_sfh.py` checks the two efficiencies against their papers' forms and Diffstar's code, the integral, the supernova energy, the scaling with $f_{\rm b}$ and the derivative of the rate density.

### The accretion history in any cosmology

**`halos/accretion.py` gives the mean accretion rate of haloes in any cosmology, from the fitting function of Bera & Diemer (2026), and `AccretionHistory` can carry DiffmahPop's history to the field's cosmology with it; off by default, every output unchanged bit for bit.**
`accretion_rate_bera26(m, z, cosmo, pk)` returns $\Gamma_{\rm dyn} = A_0[\ln(1+\nu)]^{A_1}$ from the peak height, the slope of the cold variance and the growth rate, and `accretion_rate_on_track` the same along mass tracks, one mass per redshift.
Given Colossus's peak height, slope and growth rate, it equals Colossus 1.4.0 (`marModelBera26`) to rounding; with `emu_pk` it lies within 2 per cent of Colossus, the difference between CLASS and the Eisenstein & Hu spectrum.
`AccretionHistory(..., pk=..., cosmology_scaling=True)` reads DiffmahPop's history in redshift in its own cosmology, SMDPL (`DIFFMAH_REFERENCE`, $\sigma_8 = 0.8228$), multiplies each of its steps in $\log M$ by the ratio of the rates of the field's cosmology and of SMDPL, and integrates back from the observation on 48 points in $\ln a$ down to $z = 4.9$ (`Z_MAX_SCALING`, inside the range of `emu_pk`); earlier, the history keeps the offset reached there.
At SMDPL the scaled history equals the unscaled one exactly, and `growth_stretch` stays as a residual on top of the scaling.
From $\Omega_{\rm m} = 0.26$ to 0.36 at fixed amplitude, the half-mass redshift of haloes observed at $z = 0.3$ moves earlier by 0.45, 0.30, 0.19 and 0.11 at $10^{11.5}$, $10^{12.5}$, $10^{13.5}$ and $10^{14.5}\,h^{-1}M_\odot$, 1.3–1.5 times the shift of the formation redshift of Bera & Diemer in Colossus; from $\ln 10^{10}A_s = 2.9$ to 3.2, by 0.18 to 0.07, 1.1–1.25 times.
Without the scaling, the same change of $\Omega_{\rm m}$ moved it later, by 0.12 to 0.25, through the cosmic time alone.
`tests/test_accretion_rate.py` and `tests/test_history_cosmology.py` check these, and that the rate and the history have finite derivatives in the cosmology.

### Redshift slopes of the galaxy parameters and the stellar history

**Every parameter of the zu15 relation, its two high-mass terms and the four of halo quenching evolve in redshift, each through a `<name>_zslope` at 0 by default; every output is unchanged bit for bit.**
`GalaxyParams` gains eighteen slopes beside `eta_zslope`, listed in `galaxies.GALAXY_ZSLOPE_PARAMS`: $p(z) = p + s\log_{10}(1+z)$, kept inside the box of $p$ (`evolution.evolve_in_redshift`), so $p$ keeps meaning its value at $z = 0$.
The box of each slope lets its parameter cross its own box by $z = 1$, $|s| \le (p_{\rm hi} - p_{\rm lo})/\log_{10}2$; that of `eta_zslope` stays at 8.
`GalaxySector._as_dict` resolves them all at the redshift it is given, and `red_fraction` now passes the field's redshift, so the quenching parameters evolve in the red fraction and, through it, in the host terms of the AGN, radio and mid-infrared sectors.
Every other reader of the galaxy parameters already passed its field's redshift, or its node's along an accretion history.
`tests/test_galaxy_zslopes.py` checks the null bit for bit at $z$ = 0 and 0.5, that a slope at $z = 0$ changes nothing, that at $z = 0.5$ it is the parameter evolved by hand, and that a slope of `lg_mh_qc` moves the AGN occupation at $z = 0.5$ only.

**`sectors/stellar_history.py` reads the galaxy model along the mean accretion history of each halo.**
`StellarHistory.track` follows the mean stellar mass of a central, $10^{\mu}e^{(\ln 10\,\sigma)^2/2}$, along the DiffmahPop history of `AccretionHistory`, with the redshift slopes resolved at each node, and its growth rate by a backward difference (0.05 Gyr).
`implied_sfr` converts the growth into the mass formed in situ, $(1-f_{\rm ex})\dot M_*/(1-R)$, with `RETURN_FRACTION` and the accreted share `StellarHistoryParams.f_ex` (0 by default, which makes the rate an upper bound).
`sfr_ratio` divides it by the mean rate of galaxies of that stellar mass and red fraction (`xrb.mean_sfr`, the main sequence of Speagle et al. 2014); `quench_redshift` gives where the central red fraction reaches one half, `sfrd` the star-formation rate density of the centrals.
`quench_energy_ratio` gives the AGN energy coupled to the gas by the time a central quenches, each increment in units of the binding energy of the progenitor that received it.
`AccretionHistory.terms` takes `cumulative=True` for the running sums, whose last column is the totals bit for bit, and `AccretionHistory.log10_m_at` gives the mass history at any time before the observation.
At the defaults and $z = 0.1$, the implied in-situ rate is 0.94 times the main sequence at $10^{11.5}\,h^{-1}M_\odot$ and 0.41 times at $z \approx 1$; above $10^{12}\,h^{-1}M_\odot$ it is 3–14 times the mean rate unless most of the growth is accreted; centrals quench at $z$ = 1.0, 3.1 and 4.9 at $10^{12}$, $10^{13}$ and $10^{14}\,h^{-1}M_\odot$, having coupled 0.4–1.6 per cent of their binding energy; the centrals form 0.0076 $M_\odot$ yr$^{-1}$ Mpc$^{-3}$, against 0.019 in Madau & Dickinson (2014).
The history needs JAX in double precision: in single precision the AGN energy along it is NaN at every node.

### Run-137n_v51d AGN defaults

**The AGN, obscuration, torus and radio defaults are the maximum a posteriori point of run 137n_v51d.**
Run 137n_v51d is run 137n of ggah_cal (`scripts/137n_agn_final_joint_fit.py`, variant `leauthaud`) with the two changes below: the halo term of a central's black hole bounded, its bound `log10_mbh_mh_dmax` free, and the smooth radio-luminosity distributions.
Its $-\ln P$ is 679.9, against 709.3 for run 137n; started from two points with $-\ln P$ = 711.0 and 689.7, it reaches the same minimum to 0.01.
Forty of the 46 fitted values change, rounded to three decimals as before; `f_duty_sat`, `f_faint_norm`, `l_blend_z_amp`, `lg_mh_rl_pivot`, `sig_l6` and `sig_uv` stay where the fit holds them.
The bound is $D$ = 1.393 dex, so the default is no longer the unbounded term.
The parameters of the joint model move by less than 1.2 of their run-137n errors; the jet mode moves most (`delta1_j` from −1.484 to −2.669, `cav_norm` from 2.31 to 1.551, `sig_cav` from 0.705 to 0.407), because its distribution changed.
At the new defaults the X-ray luminosity at the top of the Eddington-ratio grid is $10^{44.76}$, $10^{44.56}$ and $10^{44.35}$ erg/s at $10^{9.5}$, $10^{10.5}$ and $10^{11.5}\,M_\odot$.
The docstrings and the reasons of the parameters quote the new values.
The tests that check a number at the defaults are recomputed or, where they test a mechanism, keep the earlier defaults.

### Smooth radio-luminosity distributions

**The jet and core luminosity distributions of `RadioSector` integrate their scatter over fixed Eddington-ratio grids, so they are smooth in every parameter.**
Each distribution is the Eddington-ratio distribution, truncated at the ends of its grid, convolved with a Gaussian scatter.
The jet mode ($\log\lambda_j \in [-8, 0]$) and the core ($\log\lambda \in [-3, 1.5]$, the AGN sector's grid) evaluated it at 32 Gauss–Hermite nodes placed by the parameters.
A node that crossed a truncation made the distribution jump, so `cav_norm`, `cav_slope`, `sig_cav`, `mu_bh`, `al_bh` and `sig_bh` had automatic gradients that disagreed with finite differences by factors of up to ten, and the fits of the AGN sector stopped on their line searches.
The scatter is now integrated over the fixed grid, with the Gaussian weight carrying the parameters: the jet mode through a table in the median Eddington ratio with cubic Hermite interpolation (`_jet_table`, `_jet_lookup`), the core directly.
`jet_fraction_above` uses the same table; `_jet_lamj` remains for callers outside the package.
The results change: at the defaults and $z = 0.1$ the jet distribution moves by a median of 0.05% and at most 17% where it exceeds $10^{-3}$ of its peak, the fraction above $10^{23}$ W/Hz by at most 0.04%, and the core distribution loses the lumps of its 32 nodes (its mean $\log L$ moves by at most 0.02 dex, its integral is now the duty cycle to $10^{-4}$, against 0.3% before).
`tests/test_radio.py` checks the gradients of the jet and core distributions against central differences in these six parameters; the radio outputs of the stage-9 goldens (`tests/goldens/stage9_null.npz`) are recomputed, and the luminosity function of jet and core together moves by at most 2.3% there.

### A bound on the halo term of a central's black hole

**The shift of a central's black-hole mass by its halo may be bounded, `log10_mbh_mh_dmax`. Zero is no bound, which leaves every number unchanged bit for bit; the default is the run-137n_v51d value, 1.393 dex.**
`AgnParams.log10_mbh_mh_dmax` $= D$ turns the term $t = s\,\Delta$ of `log10_mbh_mh_slope` into $D\tanh(t/D)$, equal to $t$ where it is small and never above $D$; the box is 0–3 dex and the prior flat.
`AgnSector._mbh_central`, through which every method reads the central's black hole, applies it.
The halo offset $\Delta$ grows without bound above $10^{14}\,h^{-1}M_\odot$, where the stellar-to-halo relation flattens.
At the run-137n defaults and $z = 0$ the mean $\log_{10}M_{\rm BH}$ of central galaxies is 10.89 at $10^{15}$ and 12.40 at $10^{16}\,h^{-1}M_\odot$, and haloes above $10^{14}\,h^{-1}M_\odot$ hold 34% of the black-hole mass density, $\Omega_{\rm BH} = 5.7\times10^{-6}$.
With $D$ = 1 dex these become 9.71, 10.10, 14% and $3.2\times10^{-6}$, and the black-hole mass function falls 0.27 dex below that of Greene, Strader & Ho (2020) at $10^{10}\,M_\odot$, so the bound is to be fitted with the other AGN parameters rather than set alone (ggah_cal `scripts/138_bh_halo_diagnostic.py`).
`tests/test_mbh_halo_cap.py` checks the default bit for bit, the bound at every halo mass, small terms unchanged, and a finite gradient under `jit`, also at a traced bound of zero.

### Redshift evolution of the iHOD scatter

**The slope of the iHOD scatter may evolve with redshift, `eta_zslope`. Off by default; every number is unchanged bit for bit.**
`GalaxyParams.eta_zslope` makes $\eta(z) = \eta + \eta_z\log_{10}(1+z)$, kept inside the box of `eta` (−0.4, 0.4) at every redshift by `evolve_in_redshift`; `eta` keeps meaning its $z = 0$ value.
The box is ±8 per dex of $1+z$, and the prior is flat.
`GalaxySector` resolves it at the field's redshift in `occupation`, `satellite_uk`, `stellar_fraction`, `weights` and the conditional stellar-mass functions, and at the caller's in `log10_mstar_scatter` (new keyword `z`) and the mean relations.
`AgnSector.sigma_mstar` takes `z` too, and every AGN, radio and gas method that reads the galaxies' scatter passes its own.
A fit of the LS10 × DESI-BGS stellar-mass bins in four redshift slices between $z$ = 0.05 and 0.35 prefers a positive slope, a scatter that falls less steeply with halo mass at higher redshift; the value is not yet a default.
`evolve_in_redshift` moves to `sectors/evolution.py`, shared by the AGN and galaxy sectors; `sectors.agn` still exports it.
`tests/test_eta_zslope.py` checks the neutral value bit for bit, $z = 0$ unchanged under a slope, the box, and the scatter read by the AGN sector.

### Redshift evolution of the AGN duty cycle and Eddington-ratio distribution

**The bright end of the Eddington-ratio distribution and the AGN duty cycle may evolve with redshift.**
Two new parameters of `AgnParams`, `delta2_zslope` and `log10_ferdf_zslope`, make the bright-end slope $\delta_2(z) = \delta_2 + \delta_{2,z}\log_{10}(1+z)$ and the active fraction at the pivot $\log_{10}f_{\rm ERDF}(z) = \log_{10}f_{\rm ERDF} + f_z\log_{10}(1+z)$, each kept inside the box of the parameter it moves by the new `evolve_in_redshift`.
Both default to zero, which leaves every output unchanged bit for bit.
`duty`, `log10_duty` and `AgnSector._duty_above_cut` take the redshift as a new argument, `z=0.0` by default, and every method of `AgnSector` passes its own, the absolute window of `erdf_window="absolute"`, the node kernels of `delta2_mslope` and the radio sector's ERDF included; `erdf_agn` and the new `delta2_at` take `z`.
With the twelve other parameters of the black-hole relation, the Eddington-ratio distribution and the duty cycle free, a fit to the X-ray luminosity functions of Aird et al. (2015) at $z$ = 0.1–3, the type-1 ultraviolet function of Kulkarni et al. (2019) and the WISE counts of Stern et al. (2012) gains $\Delta\chi^2$ = 13.1, 11.4 and 27.9 for 88 points with $\delta_{2,z}$, $f_z$ and both (WP2 feasibility study).

**The luminosity at the top of the Eddington-ratio grid.**
`AgnSector.log10_lx_grid_top` gives the 2–10 keV luminosity of a black hole of the mean mass accreting at `loglam_max`, the top of the grid on which the sector normalises the Eddington-ratio distribution and above which it drops it.
At the run-137n defaults it is $10^{44.56}$ erg/s at $10^{10.5}\,M_\odot$ ($10^{44.99}$ at the 1.8.1 defaults), and the black-hole scatter of 0.39 dex carries the luminosity function above it.
At `sig_bh` = 0.02 dex, the floor of its box, a fit of the X-ray, optical and mid-infrared luminosity functions puts it at $10^{45.0}$–$10^{45.1}$ erg/s at every stellar mass, and its luminosity function falls by 26 dex between $10^{45.0}$ and $10^{45.5}$ erg/s; `AgnSector(loglam_max=4.004, n_lam=373)`, the same spacing, removes the cut.
The defaults of the grid are unchanged.

### Run-137n AGN defaults and the high-mass terms of the galaxy relation

**The AGN, obscuration, torus and radio defaults are the maximum a posteriori point of run 137n.**
Run 137n is the multi-band joint fit of the calibration repository (`scripts/137n_agn_final_joint_fit.py`, `leauthaud` variant): the X-ray, optical, mid-infrared and radio censuses, the AGN biases, the lensing satellite fraction of Leauthaud et al. (2015), and the black-hole mass function of Greene, Strader & Ho (2020) with a 0.3 dex systematic in quadrature; it has −ln P = 709.3.
41 defaults change; among them `mu_bh` = 7.479, `al_bh` = 1.866, `sig_bh` = 0.386, `log10_lstar` = −1.801, `delta1` = 0.072, `delta2` = 1.588, `f_duty_sat` = 1.0, `gam_lam` = 5.922, `gam_lam_hi` = −4.616, `rho` = −0.406, `ObscurationParams.f_thick` = 0.462 and `log10_mbh_mh_slope` = 1.365.
The fit holds `f_faint_norm`, `l_blend_z_amp`, `lg_mh_rl_pivot`, `sig_l6` and `sig_uv` on a bound of its box, and `f_duty_sat` at 1.
The constant `agn.F_THICK` stays 0.3 (Comparat et al. 2019).
Each value is stated once in the dataclass and once in its `_PARAMS` entry, and both carry the new number.

**The black-hole mass of a central reads its halo by default, so it needs the field.**
With `log10_mbh_mh_slope` ≠ 0, `AgnSector.mean_mbh`, `p_loglx_given_m` and every method that forms a central's black-hole mass need `field=`, the field whose mass grid is `log10m`; without it they raise `ValueError`.
Every caller inside this package passes it.

**Four boxes widen to those of the run-137n fit.**
`gam_lam_hi` (−10, 8), `al_bh` (0, 3) and `delta2` (1, 6) in `AgnParams`, and `delta1_j` (−3, 2) in `RadioParams`; the defaults of `gam_lam_hi` and `delta1_j` lie outside the earlier boxes.

**Tests written for the earlier defaults keep them.**
`tests/agn_pre137n.py` holds the AGN, obscuration, radio and torus defaults before this change; tests of a mechanism (null settings, goldens, reference implementations) build their parameters from it, and tests of the shipped values read the classes.

**A high-mass slope change of the Zu & Mandelbaum SHMR, `delta_hi`. Off by default; every number is unchanged bit for bit.**
`sham.mh_from_mstar_zu15` adds $\delta_{\rm hi}\max[0, \log_{10}M_* - 11.0]$ ($h^{-2}M_\odot$, `sham.LG_MSTAR_HI`) to Eq. 19, so that centrals above $10^{11.34}\,M_\odot$ can sit in more massive haloes than Eq. 19 allows.
`mstar_from_mh_zu15`, `n_cen_zu15`, `n_sat_zu15` and the four `zumandelbaum16` occupations take it as a keyword, default 0; `GalaxyParams.delta_hi` declares it, with the box (−0.5, 3) and a flat prior.
`tests/test_shmr_delta_hi.py` checks that 0 is the published relation bit for bit and that a non-zero value moves only the haloes whose central lies above the pivot.

**A second slope of the iHOD scatter above 10^13.5 h⁻¹ Msun, `eta_hi`. Off by default; every number is unchanged bit for bit.**
`sham.scatter_zu15` adds $\eta_{\rm hi}\max[0, \log_{10}M_h - 13.5]$ (`sham.LG_MH_ETA_HI`) to Eq. 20 inside the floor.
`n_cen_zu15`, `n_sat_zu15`, the four `zumandelbaum16` occupations and `GalaxySector.log10_mstar_scatter` take it, default 0; `GalaxyParams.eta_hi` declares it with the box (−1, 1.5), wider than that of `eta` because the Planck 2013 Y–M* stacks ask for +0.5.
`tests/test_shmr_eta_hi.py` checks the neutral value bit for bit, that only the scatter above the pivot moves, and the gradient.

### Multi-band AGN, feedback budget and host terms

**The AGN feedback budget split by channel, with heat split off before ejection. Off by default; every 1.7.7 number is unchanged bit for bit.**
`sectors/budget.py` writes the closure as $E_{\rm AGN} = \epsilon_{\rm qso}E_{\rm rad} + E_{\rm kin}$ and keeps a share $f_{\rm th}$ of the injected energy as heat before any gas is ejected: $x = (1-f_{\rm th})(E_{\rm AGN}+E_{\rm SN})/E_{\rm bind}$, $E_{\rm th} = f_{\rm th}f_{\rm surv}(E_{\rm AGN}+E_{\rm SN})$.
`BudgetParams` holds `f_th`, `f_surv`, `log10_eps_qso`, `log10_eps_kin`, `log10_t_kin` and `f_kin`, with the static modes `qso_coupling` (`"eps_dpl"`, the shipped coupling, or `"constant"`) and `kinetic` (`"none"`, `"efficiency"` or `"radio"`).
`channel_budget` returns the energies injected, spent on ejection and kept as heat (`BudgetTerms`).
`HotGasDPM(feedback="closure", budget=ChannelBudget(...))` uses it, and `HotGasDPM.feedback_terms` reports it; at the default `BudgetParams` the gas sector is the 1.7.7 one bit for bit (`tests/test_budget.py`, against goldens from the 1.7.7 tag).
`energetics._closure_terms` is the closure up to its saturation, extracted from `f_retained_energy` without changing an operation, so both closures share one arithmetic.

**A radio sector.**
`sectors/radio.py` predicts the 150 MHz emission of galaxies from the AGN sector's black holes: jets (a radio-loud duty cycle, a jet Eddington-ratio distribution and the inverted cavity calibration of Cavagnolo et al. 2010), cores (the fundamental plane of Merloni et al. 2003) and star formation (Smith et al. 2021 on the `xrb` main sequence).
`RadioSector.mean_jet_power` gives the time-averaged jet power per halo, the input of the `"radio"` kinetic channel; `occupation`, `luminosity_function` and `jet_fraction_above` give the observables.
The jet-mode defaults (R1–R3) are the maximum a posteriori point of a fit to binned measurements at the AGN sector's defaults, each sample compared with the jet alone (the calibration repository's `scripts/99_radio_jet_fit.py`).
The data are the radio-loud fractions of Sabater et al. (2019, Fig. 5) and Best et al. (2005, Fig. 4), the local radio-AGN function of Sabater et al. (2019, Table 3), the local LERG function of Best & Heckman (2012, Table 2) and the LERG functions of Kondapally et al. (2022, Table 3) at 0.5 < z < 2.5; the fit has χ²/ν = 432/178 = 2.43 with a 0.1 dex systematic floor per point, and the median residual of every data set is within 0.16 dex.
The defaults are `log10_f_rl0` = −1.003, `beta_rl` = 1.33, `gamma_rl` = 3.95, `log10_lamj_star` = −3.74, `delta1_j` = −1.0 (the lower bound of its box), `delta2_j` = 1.26, `cav_norm` = 1.80, `cav_slope` = 0.61 and `sig_cav` = 0.54; the priors of the cavity calibration are unchanged, and `sig_cav` lies 3.0σ below its prior.

**A mid-IR torus sector, and a free Compton-thick fraction.**
`sectors/torus.py` gives the 6 micron torus luminosity of an AGN from its covering factor, which is the obscured fraction: $L_{\rm torus} = R_v(f_{\rm obs})L_{\rm bol}$, with $R_v$ the inverse of Stalevski et al. (2016) Eq. 8 (Table 1, $\tau_{9.7}$ = 3, 5 or 10, type-1 or type-2 view).
It provides `TorusSector.luminosity_function_6um` (every obscuration class, with a scatter `sig_l6`) and `stern15_residual` (the check against Stern 2015).
`ObscurationParams.f_thick` (default 0.3, `F_THICK`) frees the Compton-thick fraction of Comparat et al. (2019), and `compton_thick_fraction` takes it as an argument; at the default every output is unchanged.
`TorusSector.wise_selected_fraction` and `wise_occupation` model the WISE $W1 - W2 \ge 0.8$ selection (Stern et al. 2012) against the host's starlight and star-formation dust: the number weight of a volume-limited mid-IR AGN sample.

**An optical AGN sector.**
`sectors/agn_optical.py` gives the rest-frame 1450 Å and B-band $\nu L_\nu$ of the AGN of the X-ray chain from the sector's own $L_{\rm bol}(L_X)$ and the bolometric corrections of Shen et al. (2020, Table 1); the r, K, 3.4 and 4.6 µm bands scale from B with the mean quasar SED of Richards et al. (2006, Table 3, "All").
Type 1 is the unobscured class of `obscured_fraction`; type 2 ($N_{\rm H} \ge 10^{22}$ cm$^{-2}$, $A_V \ge 4.5$ mag by Güver & Özel 2009) is removed from the ultraviolet and optical.
Every AGN carries [O III] 5007 Å with $L_{\rm bol} = 3500\,L_{\rm [O\,III]}$ (Heckman et al. 2004), its normalisation and log-normal scatter free.
The host's r-band light, from the stellar mass and the $M/L_r$ of Bell et al. (2003, Table 7), decides which AGN outshine their host.
`OpticalAgnSector` provides `luminosity_function_1450`, `luminosity_function_oiii` and `occupation` (central and satellite numbers above an $M_{1450}$ or [O III] cut), with `OpticalAgnParams`.
Nothing else in the package reads it, so every other number is unchanged.
At the defaults the type-1 function is 0.90 dex above Kulkarni et al. (2019) Model 3 at $M_{1450} = -26$ and $z = 0.5$, and 0.87 and 0.33 dex below it at $-24$ and $-26$ at $z = 1$.

**The heat of the budget reaches the gas profiles.**
`sectors/hse.py` solves the hot gas of each halo in hydrostatic equilibrium within $R_\Delta$, on the gravitational entropy baseline of Voit et al. (2005) plus an excess $\Delta K$ that holds $E_{\rm th}$, at the gas mass the closure leaves.
`HotGasDPM(feedback="closure", budget=ChannelBudget(...), hse=HydrostaticGas())` multiplies the fitted density and pressure by the heated solution over the unheated one, at fixed gas mass; without `hse=`, or at `f_th = 0`, every number is unchanged bit for bit.
The baseline scales as $(f_{\rm gas}/f_b)^{-2/3}$ (Pratt et al. 2010): at the undepleted entropy a $10^{13}\,h^{-1}M_\odot$ halo cannot be as gas-poor as the closure leaves it.
`solve_hse` returns the profiles themselves, and `hot_fraction` the shock-heated share of the accreting gas.

**The AGN energy along the mean accretion history.**
`sectors/history.py` follows each halo back along the mean central history of DiffmahPop (Hearin et al. 2021), anchored at its observed mass, and integrates the central AGN's mean bolometric luminosity and jet power along it.
`BudgetParams.timing` chooses when the budget's AGN energy is released: `"snapshot"` (the default, unchanged), `"history"` (each increment weighted by the binding energy then, Part 5.3 of the review), or `"memory"` (displaced gas returns on `log10_t_ret` dynamical times and heat is radiated on `log10_t_cool`, Part 8.1).
`cosmology.cosmic_time` and `dt_dz` give the age of the Universe and its derivative.
`diffmah` is the optional extra `ggah_mod[history]`.
`AccretionHistory` imports `diffmah` when it is built, so that a first call inside a jitted function no longer turns `diffmah`'s module-level arrays into leaked tracers.

**Radio and mid-IR AGN as layer-4 tracers.**
`"agn_radio"` (jet-mode radio AGN above `RadioSector(log10_l150_min=23.0)`) and `"agn_ir"` (AGN with W1 − W2 ≥ `TorusSector(cut=0.8)`) are discrete tracers: centrals at the halo centre, satellites on the galaxy sector's satellite profile, each sector built on the AGN sector's black holes.
**Documentation.**
`docs/layer3_agn_multiband.md` documents the budget, the hydrostatic heat, the accretion history and the radio, mid-IR and optical sectors and tracers, and shows their validation at the defaults against published luminosity functions, radio-loud fractions, surface densities and clustering, from the calibration repository's script.

**Each wavelength selects its own centrals and satellites (stage 9). Off by default; every output is unchanged bit for bit.**
`GalaxySector.red_fraction(field, params, role)` gives the quenched fraction of centrals or satellites from the halo quenching of Zu & Mandelbaum (2016, Eqs. 12–13), with the stellar-mass term of the separable forms; their masses are $M_{200m}$ (Zu & Mandelbaum 2015, Sec. 1), and every halo is translated to that definition (`ZU16_MASS_DEFINITION`).
`GalaxySector.mean_red_fraction` gives $\bar f_q(M_*)$, the quenched fraction of all galaxies of one stellar mass, centrals and satellites weighted by their stellar-mass functions at the field's redshift.
A quenching parameter the galaxy parameters do not carry, as `galaxy_defaults("zumandelbaum15")` does not, is taken at Zu & Mandelbaum's own SDSS fit, `ZU16_PUBLISHED`; the LS10 colour fit (`GalaxyParams`) is used only when passed.
`AgnParams.log10_a_q` (default 0) is the duty cycle of a quenched host relative to a star-forming one at fixed $M_*$, applied as $D = [1 + f_q(A_q - 1)]/[1 + \bar f_q(M_*)(A_q - 1)]$ (`host_duty_ratio`) to centrals at their halo mass (`AgnSector.central_host_factor`) and to satellites inside the satellite integrals (`satellite_host_factor`), with $\bar f_q$ over the AGN sector's own hosts (`AgnSector.host_population`: each central at its mean stellar mass, as the duty cycle counts it, and the satellites' stellar-mass function), so that the number of AGN hosts at fixed $M_*$ is unchanged; its prior, $-0.5 \pm 0.3$, is the 2–6-fold lower duty cycle of quiescent galaxies at $z < 1$ in Aird et al. (2018, Sec. 3.3).
`AgnParams.gamma_sat` (default 0) suppresses the satellite duty cycle in massive hosts only, $f_{\rm duty}^{\rm sat}(1 + M_h/M_p)^{-\gamma_{\rm sat}}$ (`halo_mass_suppression`): one well below the pivot $M_p$ = `lg_mh_sat_pivot` (default $10^{13}\,h^{-1}M_\odot$ in the field's mass definition, box 12–14.5, flat) and $(M_h/M_p)^{-\gamma_{\rm sat}}$ well above it.
`RadioParams.f_sat_rl` (default 1), `gamma_sat_rl` (0), `kappa_rl` (0) and `log10_a_sf_rl` (0) do the same for the jet mode: a satellite jet duty relative to a central's, its suppression above a pivot, a central jet duty boosted by $(1 + M_h/M_p)^{\kappa_{\rm RL}}$ under the cap of the radio-loud fraction (`capped_boost`), both one-sided about `RadioParams.lg_mh_rl_pivot` (default 13.0, box 12–14.5), and the jet duty of a star-forming host relative to a quiescent one (`RadioSector.jet_distribution`, read by `mean_jet_power`, `occupation` and the jet's `luminosity_function`); the priors are read from Kondapally et al. (2022, Fig. 10), Best et al. (2007), Croston et al. (2019) and Pan et al. (2026).
`AgnParams.log10_a_q_mslope` and `RadioParams.log10_a_sf_rl_mslope` (default 0, box −3 to 3, prior $0 \pm 1.5$ per dex) tilt the two host terms in stellar mass about $M_* = 10^{11}\,M_\odot$ (`HOST_MSLOPE_PIVOT`): $\log A(M_*) = \log A + s\,(\log M_* - 11)$, read wherever the term is.
`AgnParams.log10_mbh_mh_slope` (default 0, box −1 to 3, prior $0 \pm 1$) ties a central's black hole to its halo at fixed stellar mass: $\langle\log M_{\rm BH}\rangle$ gains the slope times $\log M_h - \langle\log M_h|M_*\rangle$, the halo's offset from the mean halo of centrals of its stellar mass (`AgnSector.central_halo_offset`, over the field's mass function and the central's stellar-mass scatter).
It acts on the central's luminosity kernel, its mean black-hole mass, the black-hole mass functions and the energetics, which now take `field=`; a non-zero slope without the field is refused.
Satellites keep the stellar-mass relation.
At zero every output is unchanged bit for bit (`tests/test_mbh_mh.py`, and the stage-9 goldens).
`AgnParams.log10_lstar_mh_slope` (same box and prior) is its luminosity twin: it shifts a central's Eddington-ratio break by the slope times the same halo offset, so every central luminosity moves as with `log10_mbh_mh_slope` while the black-hole masses do not; the selected black-hole mass function refuses it.
The ratios of AGN fractions in star-forming and quiescent hosts change with stellar mass: Aird et al. (2018) for the X-ray duty cycle, Kondapally et al. (2025, `fig:lerg_frac_sfr_ms`) for LERGs, which are more frequent in star-forming hosts below $10^{11}\,M_\odot$ and less frequent above.
The normalisation stays per stellar mass, so the tilt moves AGN between host types without changing their number at any $M_*$.
The optical and mid-IR AGN inherit the radiative terms through the AGN sector's satellite kernel and central distribution.
`AgnSector.p_active_loglx_given_m` takes `field=` (required when `log10_a_q` is non-zero) and `host=`; the accretion history (`sectors/history.py`) calls it with `host=False`.
Not done: the halo-mass tilt of the obscured fraction for satellites (the cores of the radio sector and `xrb.py`'s satellite share do not carry the host terms either).
At every default the X-ray, mid-IR, optical and radio outputs equal those of the previous commit bit for bit, evaluated or skipped (`tests/test_host_duty.py`, against goldens from 33459cc).

**Corrections from a reference audit.**
`RadioParams.sig_cav` is 1.30 dex, the scatter of log L at fixed jet power that the 0.78 dex orthogonal scatter of Cavagnolo et al. (2010) implies at their slope of 0.75.
The WISE wavelengths of `sectors/torus.py` are the isophotal 3.3526 and 4.6028 µm of Wright et al. (2010), those of the Jarrett et al. (2011) zero points.
Several parameter reasons now quote what their papers state: Shaw et al. (2010) for `alpha_nt` and `n_nt`, Stern (2015) for `sig_l6`, and Hearin et al. (2021) and Bera & Diemer (2026) for `growth_stretch`.

`"agn_optical"` counts type-1 AGN brighter than `OpticalAgnSector(m1450_max=-22.0)`.
`RadioSector.weights`, `TorusSector.weights` and `OpticalAgnSector.weights` give their weights, and `TorusSector.wise_occupation(satellites=False)` counts the centrals alone; its result now has the shape of the mass grid.
The cooling time is a parameter of `HistoryParams`; deriving it from the gas profiles is open.

## 1.8.1 (2026-12-15)

**The AGN laws of halo mass read $M_{200{\rm m}}$ in every mass definition.**
`eps_agn_dpl` and `e_agn_dpl` were fitted in $M_{200{\rm m}}$, and `f_retained_energy` applied them to the mass of the field's own definition.
It now translates that mass to $M_{200{\rm m}}$ (NFW, `halos.mass_definitions.translate_mass`, at the field's concentration) before reading either law, and refuses another definition without `conc`; `HotGasDPM` always passes the field's concentration.
At the default 200m nothing changes, bit for bit; for a 200c field the AGN coupling is read at a mass larger by at least 1.1.
The constant `energetics.AGN_LAW_MDEF` names the definition.

**The closure numbers of the docstrings, recomputed at the 1.7.0 defaults.**
The closure's retained fraction is 7.6 times the sigmoid's gas fraction at $10^{12}\,h^{-1}{\rm M}_\odot$ and z = 0.202 (3.6 was quoted), and its hot gas 5.0 and 2.3 times the sigmoid's at $10^{12}$ and $10^{13}$ (0.93 and 1.7).
With `catinella18` the neutral gas is 1.4% and 0.4% of the hot phase at $10^{13}$ and $10^{14}$ (2% and 0.3%).
Adding the stars to the retained fraction no longer puts any halo above $f_{\rm b}$ at the defaults (56 of 256 nodes were quoted), and the neutral gas counted as expellable no longer makes the hot gas negative; the docstrings state the double count without those numbers.

**The defaults of the intrinsic alignments.**
`IaParams()` now gives $A_{\rm IA} = 3.319$ and $\beta_M = 0.599$, the best fit adopted in Paper II, in place of the early-type fit of Fortuna et al. (2025), $5.74$ and $0.44$, which Wright et al. (2025) adopt as their prior.
Every prediction with an `IntrinsicAlignmentSector` at its default parameters changes accordingly; passing `IaParams(a_ia=5.74, beta_m=0.44)` restores the earlier one.

**The baryon split of the energy closure is the closure's own.**
With `HotGasDPM(feedback="closure")`, `EjectaSector.split_from_gas` returns `BaryonSplit.from_retained` of the closure's retained fraction, with the closure's stars and neutral gas.
It used to build the split from the DPM's gas mass at the pivot-normalised amplitude, whose level is that of the X-ray anchors: at the default parameters the profile held 0.99, 0.90 and 1.93 times the closure's hot gas at z = 0, 0.2 and 1, and the ejected fraction reached −0.14 of the halo mass at z = 1.
It now stays positive (0.002 at the lowest, at z = 1), and the six fractions sum to $f_{\rm b}$ to $2\times10^{-8}$.
- The mass and density views of a closure-coupled `HotGasDPM` hold the closure's hot gas at every mass (`amplitude_from_budget(..., normalise=False)`), so `gas:density` plus `ejecta:mass` closes on the split; the pressure and X-ray views are unchanged.
- `HotGasDPM.closure_profile_ratio` returns the ratio of the two levels at the pivot mass.
- `HotGasDPM.closure_stars` returns the stellar fractions the closure counts, those of `budget_stellar_mass`; the split books these, and refuses `f_star_cen`, `f_star_sat` or `f_cold` passed in closure mode.
  `GalaxySector.stellar_fraction(satellites=True)` holds 0.41, 0.57, 0.71, 0.89 and 0.97 of them at $10^{11}$ to $10^{15}\,h^{-1}{\rm M}_\odot$.
- `split_from_gas` takes `coldgas_params`, so a gas sector built with a cold-gas peer can be split.
- `BaryonSplit.eta_ej` carries the ejection radius the closure charged for (`HotGasDPM.energetics.eta_ej`), and `EjectaSector.weights` refuses a split whose radius differs from its own `eta_ej`, so the gas sits where the closure paid to move it.
- The closure itself, `feedback_budget` and every view with `feedback="none"` are unchanged.

## 1.8.0 (2026-12-14)

Three options put the clustering in redshift space; all are off by default, and with every one off each statistic is that of 1.7.7 bit for bit (`tests/test_options_off_is_177.py`, against arrays 1.7.7 wrote).

**Redshift-space distortions of $w_p$ and of the correlation-function multipoles.**
`wp(..., rsd=terms)` projects the redshift-space correlation function to $\pi_{\max}$ (`observables/redshift_space.py`), and `xi_multipoles(s, pk, terms, ells=...)` returns $\xi_0$, $\xi_2$ and $\xi_4$.
`spectra.redshift_space_terms(field, a, b, sectors, params, f=..., model=...)` builds the terms; `f` and `model` have no default.
`model="vdb13"` applies the Kaiser factors to the full one-halo plus two-halo $\xi_{ab}$, as van den Bosch et al. (2013, Eqs. 51--56) do, with $\beta_i = f/\bar b_i$ and $\bar b_i = \mathcal I_i(k_{\min})$; `model="halo"` applies them to the two-halo term only, with the scale-dependent $\mathcal I(k)$.
Every multipole comes from the order-zero transform and its volume averages (Hamilton 1992), integrated to sixth order on the $\xi$ table: $4\times10^{-8}$ ($\bar\xi$) and $3\times10^{-7}$ ($\bar{\bar\xi}$) against a power law between 0.01 and 100 Mpc/h.
With `model="halo"`, `fog=True` adds the fingers of God: one-halo pairs with a satellite move along the line of sight by a Gaussian of dispersion $\sigma_v(M)(1+z)/100E(z)$, or $\sqrt2$ times that for two satellites, with $\sigma_v$ from `sectors.kinematics.halo_velocity_dispersion`.

- Against a direct integral over $k$ and $\mu$ of the Kaiser spectrum, $w_p^s/w_p^r$ agrees to $10^{-6}$ on both flavours.
- Against CCL's `correlation_pi_sigma` at $z = 0.5$, $\beta = 0.4$ and $\pi_{\max} = 40$ Mpc/h, $w_p^s/w_p^r$ agrees to $8\times10^{-6}$ on CCL's spectrum and $6\times10^{-5}$ on each code's own; the multipoles agree with `correlation_multipole` to $10^{-4}$ between 2 and 80 Mpc/h.
- For a `zheng07` sample at $z = 0.25$ ($\bar b = 1.16$, $f = 0.66$) and $\pi_{\max} = 40$ Mpc/h, `vdb13` puts $w_p$ above the real-space projection by $3.5\%$ at $r_p = 1.3$, $28\%$ at 11 and $77\%$ at 31 Mpc/h; `halo` agrees with it to two per cent of that excess, and the fingers of God lower $w_p$ by $0.03\%$ at $r_p = 0.1$ Mpc/h.
- A Monte Carlo of pairs in an NFW halo agrees with the fingers-of-God term within its Poisson noise, for both kinds of pair.

**A non-Limber and Kaiser correction to the $C_\ell$ of number counts.**
`Cl(..., non_limber=True)` and `WTheta(..., non_limber=True)` add $C_\ell^{\rm NL} - C_\ell^{\rm L}$ of the linear two-halo term (Fang et al. 2020), and `rsd="kaiser"` its Kaiser term (`observables/nonlimber.py`), for number-counts kernels, below `non_limber_ell_max` (1000 by default).
The transfer functions are FFTLog with the kernels $j_\ell$ and, new in `observables/transforms.py`, $j_\ell''$, on a logarithmic grid in $\chi$ of spacing $3\times10^{-4}$; they agree with direct quadrature to $9\times10^{-7}$ of their peak up to $\ell = 300$, top hats included, and the full $C_\ell$ agrees with a direct double integral to $10^{-4}$.

- On smooth (photometric) shells the correction agrees with CCL's FKEM to $10^{-4}$ of $C_\ell$, and with CAMB's exact line of sight once CAMB's $0.2\%$ normalisation is removed.
- On top-hat (spectroscopic) shells it agrees with CCL's FKEM at `fkem_Nchi = 30000` to $4\times10^{-4}$ of $C_\ell$; at CCL's default grid FKEM is off by up to $1.2\%$ at $\ell = 130$--300.
- For the 2031 shells of Paper II Sec. 10, the exact linear $C_\ell$ with the Kaiser term differs from Limber by $+13.9$, $+3.0$, $-1.2$ and $-2.0\%$ at $\ell = 20$, 30, 50 and 130 in the 0.5--0.6 spectroscopic shell, and by $+15.0$, $+6.1$, $+1.7$ and $+0.1\%$ in the 0.5--0.6 photometric shell.

**In the specification.**
`Wp(..., rsd=, fog=)`, `XiMultipole(name, a, b, s, z=, ell=, rsd=)`, and `Cl`/`WTheta(..., non_limber=, rsd="kaiser", non_limber_ell_max=)`; `make_model(..., growth_rate=)` takes $f(z)$ as a callable, required when a statistic has `rsd` and refused otherwise, and reads `params["kinematics"]` for $b_v$ when it is there.
`Statistic` gains five fields after its existing ones, `RadialKernel` a static `kind` after `name` (`number_counts` sets `"number_counts"`), and `spectra.pair` the split `pair_1h_by_velocity`; positional construction is unchanged.

**Validation and timing** (`docs/validation_rsd.md`, `tools/validation/rsd/`).
On Uchuu--UniverseMachine at $z = 0.25$, the measured $w_p^s/w_p^r$ of two stellar-mass thresholds agrees with both Kaiser models to $1.5\%$ at $\pi_{\max} = 100$ Mpc/h; at 40 (20) Mpc/h the models are 1--4 (3--8) per cent high beyond 10 Mpc/h, and below 1 Mpc/h at 20 Mpc/h only `halo` with the fingers of God follows the mock.
`vdb13` reproduces the model curve of van den Bosch et al. (2013, Fig. 5) to 0.01.
On `DIFFERENTIABLE`, through `make_model`, `vdb13` costs $\times0.94$ of the real-space $w_p$, `halo` $\times1.00$, `halo` with the fingers of God $\times2.16$, and the non-Limber correction $\times1.13$ of a 15-band Limber $C_\ell$ (on `ACCURATE` $\times0.98$, $\times1.00$, $\times1.34$ and $\times1.00$); the correction adds 15 s of compilation.
`tests/test_timing_budgets.py` enforces these budgets with `GGAH_TIMING=1`.

## 1.7.7 (2026-12-04)

**The Eddington-ratio distribution can be normalised at every stellar mass, as Paper II, Eq. (17) states.**
`AgnSector(erdf_window="absolute")` normalises $\xi(\lambda\,|\,M_\star)$ over the absolute range $-3 \le \log\lambda \le 1.5$ at every $M_\star$, with the break at `lstar_of_mstar`.
The default, `erdf_window="shifted"`, keeps the 1.7.6 sector bit for bit: the distribution is normalised at the pivot $10^{10.5}\,M_\odot$ and moved whole with the break, so the window at $M_\star$ is shifted by `log10_lstar_mslope` $(\log M_\star - 10.5)$.
At a slope of $-2.32$ that window is $[0.48, 4.98]$ at $10^{9}\,M_\odot$, and 0.49 of the active black holes at $10^{9.5}\,M_\odot$ lie above $\lambda = 1$; with the absolute window 0.055 do.
The option reaches the central and satellite luminosity distributions (`p_loglx_given_m`, `p_loglx_given_mstar`) and everything built on them, at the cost of one convolution per mass row (`_kernel_absolute`).
`joint_mbh_lx`, `selected_mbh_moments`, `type1_erdf` and `active_bhmf` raise `NotImplementedError` with it.

**Boxes and priors of four hot-gas parameters and of the black-hole mass.**
No default changes, and no box or prior enters a prediction, so every model output is that of 1.7.6.
The changes reach the bounds and priors that `SectorParams.bounds`, `within_bounds` and the cobaya interface read.

- `log10_pe_anchor`: the box is $(-0.7, 5.0)$, was $(-0.7, 3.3)$, and its kind is `physical`.
  The parameter is $P/k_B$ at $0.3R_\Delta$ for $M_\Delta = 10^{12}\,M_\odot$ at $z = 0$, scaled by $(M_\Delta/10^{12}\,M_\odot)^{\beta_p}$.
  With $\beta_p$ at its floor 0 it is the pressure of every halo, which cannot exceed that of the most massive clusters: $10^{4.7}\,{\rm K\,cm^{-3}}$ at $0.5R_{500\rm c}$ (about $0.3R_{200\rm m}$) for $M_{500\rm c} = 10^{15}\,M_\odot$ on the universal pressure profile of Arnaud et al. (2010).
  The ceiling holds that value with 0.3 dex to spare.
  In a fit of the WP3 feasibility study, 28 per cent of the Laplace draws lay above 3.3; the anchor and $\beta_p$ correlate at $-0.998$, and none of the draws with $\beta_p$ inside its box lay above 5.0.
- `gamma_n` and `gamma_p`, the redshift exponents of the density and the pressure, $E(z)^{\gamma}$: Gaussian priors centred on self-similar evolution, $\mathcal N(2, 1)$ and $\mathcal N(8/3, 1)$ (both flat before), and the box $(-3, 8)$ for both (was $(-3, 7)$ and $(0, 8)$), which admits a density or a pressure falling with redshift.
- `sigma_scatter`, the log-normal scatter of $n_e$ in dex: the prior $\log_{10}\sigma \sim \mathcal N(-0.62, 0.11)$ (`LogGaussian`, flat before).
  The clumping factor is $C = \langle n_e^2\rangle/\langle n_e\rangle^2 = \exp[(\sigma\ln 10)^2]$.
  The prior spans $\sigma = 0.19$--$0.31$ dex at $1\sigma$, $\sqrt C = 1.10$--$1.29$, centred on $\sqrt C = 1.17$: the $\sqrt C = 1.1$--$1.25$ that Eckert et al. (2015) measure beyond $R_{500}$ and that Nagai & Lau (2011) simulate.
  The default stays 0.
- `mu_bh`, the $M_{\rm BH}$--$M_\star$ normalisation at $\log_{10}M_\star = 11$: the prior is $\mathcal N(8.27, 0.20)$, was $\mathcal N(7.76, 0.30)$.
  This is the dynamical black-hole masses against the total stellar mass of Greene et al. (2020), their sample "All", $7.43 + 1.61\log_{10}(M_\star/3\times10^{10}\,M_\odot)$, at $10^{11}\,M_\odot$.

**Separable quenching of the galaxy colours, off by default.**
`GalaxySector("zumandelbaum16_red" | "zumandelbaum16_blue", quenching=...)` takes the red fraction $f_{\rm red} = 1 - (1 - f_{\rm env})[1 - a_{mq} f_m(M_*)]$ of Peng et al. (2010, Eq. 9), with the mass quenching $f_m = 1 - \exp[-(M_*/M_*^q)^{\mu_*}]$.
The default, `quenching="halo"`, is the halo quenching of Zu & Mandelbaum (2016) through the registry's occupation, unchanged.
`"hybrid"` keeps both halo terms and multiplies them by the mass term, so that it reduces to `"halo"` at $a_{mq} = 0$.
`"separable"` gives the satellites a constant environmental efficiency `eps_s` in place of `lg_mh_qs` and `mu_s`.
`"mstar"` quenches the centrals on stellar mass alone.
The new parameters are `lg_ms_q`, `mu_ms`, `eps_s` and `a_mq` (`SEPARABLE_QUENCHING_DEFAULTS`: 11.57, 1.42, 0.7, 1).
A stellar-mass bin is summed over sub-bins of at most 0.05 dex (`colour_bin_occupation`), since the red fraction no longer factors out of the difference of two thresholds.
Bins of a calling code use `separable_env_fractions` and `colour_bin_occupation` directly.

**The closure's binding energy can be that of an NFW halo.**
`EnergeticsParams.binding` (default `"point"`, the binding energy of earlier releases) takes `"nfw_shell"`, the gas moved from $R_\Delta$ to $\eta_{\rm ej}R_\Delta$ in the potential of the untruncated NFW halo, or `"nfw"`, the gas removed from the NFW density within $R_\Delta$ (Oppenheimer et al. 2020); `binding_bracket` gives the closed forms.
At $c = 7.7$ and $\eta_{\rm ej} = 2.59$ the binding energy is 1.26 (`"nfw_shell"`) and 3.39 (`"nfw"`) times that of the point mass.

## 1.7.6 (not released separately)

Version 1.7.6 was never tagged or published; its changes reach users with 1.7.7.

**The metallicity of the hot gas depends on halo mass, and its priors are measurements.**
The metallicity amplitude of `HotGasDPM` is now $Z_{0.3}/[1 + (M_Z/M_{12})^{\beta_Z}]$, with two new parameters of `DpmParams`, `log10_m_z` ($\log_{10}M_Z$, in units of $10^{12}\,M_\odot$) and `beta_z`.
At the shipped `log10_m_z = -3` and `beta_z = 1` the drop changes $Z$ by less than 1 per cent above $10^{11}\,M_\odot$, so the defaults give the profiles of 1.7.5.
The metallicity parameters carry Gaussian priors from measurements, in Anders & Grevesse (1989) units, those of the cooling tables: `z_anchor` $\mathcal{N}(0.22, 0.05)$ (was $\mathcal{N}(0.2508, 0.084)$), the Fe at $0.6R_{500\rm c}$ of X-COP, the CHEERS clusters and groups and Lovisari & Reiprich (2019); `alpha_in_z` $\mathcal{N}(0.30, 0.15)$ and `alpha_out_z` $\mathcal{N}(0.10, 0.20)$ (both flat before), the slopes of the same profiles; `log10_m_z` $\mathcal{N}(0.65, 0.4)$ and `beta_z` $\mathcal{N}(1.0, 0.5)$, which put the Milky Way's hot halo at $Z_{0.3} = 0.04$ (Ponti et al. 2023: 0.052–0.072 in Lodders 2003 units, 0.03–0.06 in Anders & Grevesse units).
The prior centres give $Z_{0.3} = 0.04$, 0.15 and 0.21 at $10^{12}$, $10^{13}$ and $10^{14}\,M_\odot$.
A fit of the WP3 feasibility study had driven $Z_{0.3}$ to 0.05 and the inner metallicity profile to rise outwards, against every measured Fe profile.

## 1.7.5 (2026-12-02)

**The mass-dependent slopes of the hot-gas profiles stay inside their boxes.**
Each density and pressure slope of `HotGasDPM` is $\alpha + \alpha_{\rm var}\lg M_{12}$, which can leave the box of $\alpha$ at the ends of the mass grid.
A transition sharpness at zero makes the gNFW shape 0/0: one mass node gives NaN, and every derivative of the observables through it is non-finite while the observables themselves may stay finite.
A fit of the WP3 feasibility study met this at $\alpha_{\rm tr,n} = 0.792 + 0.449\lg M_{12}$, zero at $M = 1.7\times10^{10}\,M_\odot/h$.
The slopes are now clipped to the box of their parameter, so the profiles and their derivatives are finite at every mass.
At the shipped defaults the clip acts only on $\alpha_{\rm tr,n}$ below $M = 1.5\times10^{10}\,M_\odot/h$, where it raises the slope from as little as 0.08 to 0.1.

## 1.7.4 (2026-11-23)

**The documentation, verified page by page.**
The API reference has pages for `ggah_mod.numerics` and `ggah_mod.interfaces.cobaya`, whose cross-references now resolve.
The layer 2 notebook runs without `emu_hmf`, draws `tinker08` as the default and adds the `tinker08_csst` curves when the `[hmf]` extra is installed.
The overview states what the notebooks need beyond the pip install, and gives the software DOI.
`CONTRIBUTING.md` lists the notebooks and tutorials, and its release steps re-execute the tutorials and keep the concept DOI.
Every notebook and tutorial is re-executed at this version.

## 1.7.3 (2026-11-23)

**The `tutorials` extra installs `pandas`**, which notebook B reads its tables with; without it the notebook stopped at its first import.
The README and the tutorials page say the notebooks come from a clone of the repository, not from the PyPI package, and give the commands.
The tutorials no longer compare their results with the numbers quoted in Paper I.

## 1.7.2 (2026-11-23)

**The tutorial data is on Zenodo.**
`tutorials/_helpers.py` downloads the data bundle from [doi:10.5281/zenodo.24469507](https://doi.org/10.5281/zenodo.24469507) and checks its SHA-256, so notebooks 10, 11, A and B run without `GGAH_TUTORIALS_DATA`.
The README has a Tutorials section.

## 1.7.1 (2026-11-23)

**Paper I tutorials.**
`tutorials/` holds fourteen notebooks, one per section of Paper I and one per appendix, for students: each derives its section's equations, computes them step by step, redraws the paper's figure and checks its numbers against the text.
Notebooks 00–09 compute everything from a `pip install`; 10, 11, A and B also read cluster-time results from a data bundle on Zenodo, which `tutorials/_helpers.py` downloads with `pooch` and checks against `tutorials/data_registry.txt`.
New extra `tutorials` (`matplotlib`, `pooch`, `jupyterlab`, `scipy`, `colossus`), new target `make tutorials` (`FAST=0` for the paper's grids), a Paper I tutorials section in the documentation, and `tests/test_tutorials.py`.
`tools/build_tutorials_bundle.py` stages the bundle and rewrites the registry.
Each notebook saves its figures to `tutorials/figures/`; on the paper's grids all fourteen render identically to the paper's, which `tools/tutorials/compare_figures.py` checks pixel by pixel.

**A cobaya notebook, and two fixes to the cobaya theory.**
`docs/notebooks/cobaya_bao` samples flat ΛCDM against the DESI DR2 BAO likelihood with a BBN prior, with `GgahMod` as the theory, and reproduces DESI's $\Omega_m$ and $H_0$; it then writes the same likelihood in JAX as an external cobaya `Likelihood`, whose Fisher matrix matches the chain's errors to a few per cent.
`GgahMod.get_Hubble`, `get_comoving_radial_distance` and `get_angular_diameter_distance` return a float64 array of one value per redshift for a scalar too, as cobaya's own theories do; a scalar from one and a length-1 array from another had made every cobaya BAO likelihood return $-\infty$.
`GgahMod` declares `Omega_m` and `sigma8` as derived parameters, so a chain can record them, and computes $\sigma_8$ only when one does; importing `ggah_mod.interfaces.cobaya` enables JAX's double precision.

**The default mass function is `tinker08`.**
`Backend`, `ACCURATE` and `DIFFERENTIABLE` take `hmf_model="tinker08"` (200m, with `tinker10` as its bias partner) instead of `tinker08_csst`, whose recalibration is accurate to 0.52 per cent rms in its fitted range (10^12–10^14 M☉/h) and departs from CsstHMF by 10–20 per cent at 10^15 M☉/h.
`emu_hmf` moves from the required dependencies to the extra `hmf` (`pip install "ggah_mod[hmf]"`), and to `dev`; `tinker08_csst` and `tinker08_csst_vir` stay selectable by name, and raise an `ImportError` naming the extra when it is absent.
`domain_margins` and `in_domain` check the `emu_hmf` box only when asked (`hmf=True`).
At PLANCK18 and z = 0 the bias-weighted mass integral of the shipped grid is 0.706 (was 0.715), and the mass fraction above 10^10 M☉/h is 0.524 (was 0.525).
The AGN satellite numbers of `sectors.agn` are re-measured: satellites are 1.54 per cent of the AGN and b_eff is 0.998 (was 1.55 per cent and 1.000).

**The fiducial is Planck 2018's $\Omega_m = 0.3153$.**
`PLANCK18`, and the `Cosmology` default, take $\Omega_m = 0.3153$ (TT,TE,EE+lowE+lensing) instead of the rounded 0.31, so $\Omega_{\rm cdm}$ moves from 0.2593 to 0.2646 and every number computed at the fiducial moves with it.
The fiducial stays inside the `emu_pk`, `emu_hmf` and drag-fit boxes.
`R200M_OVER_RVIR_Z0` is 1.1785 (was 1.1825), so the default `c_hi_0` moves by $-0.3$ per cent.
The drag-fit validation record carries CLASS 3.3.4's fiducial $z_d = 1059.889$ and $r_d = 147.099$ Mpc.
Tests and docstrings that pinned numbers at 0.31 are re-pinned; the colossus comparisons now run at this package's fiducial rather than colossus's `planck18`.

**Paper I referee round.**
`ggah_mod.cosmology.domain`: `domain_margins` and `in_domain` give the boxes of `emu_pk`, `emu_hmf` and the drag-redshift fit as traced values, for use as a prior boundary; under `jax.jit` the three fits extrapolate (finite value and gradient, no `nan`, no clamp), and the layer 1 page says so.
`halos.linear_bias.pbs_budget` and `PbsBudget`: the peak-background-split integrals over all peak heights and over the resolved range, with the bias the unresolved mass must carry.
CLASS and CAMB raise `NotDifferentiableError` (a `TypeError`) when handed a JAX tracer, instead of `ConcretizationTypeError`.
`tophat_window`'s docstring gives the series' truncation error, 6.6e-11 at the switch, and its float32 behaviour.
New tests: `test_precision.py` (float32 behaviour of $s(x)$, $W(x)$, Si, Ci and the NFW transform), `test_domain.py`, `test_pbs_budget.py`.
The notebook test skips a notebook whose own imports are absent, and the full-suite workflow installs `blackjax` and `corner` for `fit_wp`.
The layer pages state the float64 policy, the growth-rate step, the $\sigma_8$ helper, and the convergence of the $\chi(z)$ quadrature and of the 512-point grid of $\sigma(M)$.
The maintainer set-up note moved from the README to `CONTRIBUTING.md`, which also gains the Zenodo step of a release.

**Layers 3 to 6 are documented.**
New pages `layer3_agn`, `layer3_hot_gas`, `layer4_spectra`, `layer5_observables` and `layer6_covariance`, each with an executed notebook, and API pages for `ggah_mod.sectors`, `spectra`, `observables` and `covariance`.
`layer3_galaxies` (now "Layer 3: galaxies") adds the galaxies as a tracer, the satellite profile, mis-centring, the stellar-mass functions, satellite kinematics, richness-selected clusters, intrinsic alignments and the parameter containers, and its notebook a section on each.
The build generates the parameter tables of eleven parameter containers, the AGN and cooling registries, the named tracers, the `PkOptions` of each flavour, the projection grids and the covariance terms; `closure_options` reads its parameter table from the code.
The work-in-progress notice no longer says layers 3 to 6 are undocumented.

**Docstrings.**
The unit of `DpmParams.log10_pe_anchor` is `log10 K cm^-3`.
`HotGasDPM._m12` is described with the field's mass definition rather than M200.
`e_agn_soltan` attributes its energy ratios to the single coupling of version 1.6.0.
`AgnSector.satellite_occupation` no longer calls the default obscuration tilt zero, and the `selection` argument lists `"catalogue"`.
The host-weighted dispersion of `ggah_mod.sectors.kinematics` carries its normalisation.
`TauKsz` is in `ggah_mod.observables.spec.__all__`.
Docstrings that broke the API pages under `-W` (`BaryonSplit`, `MatterField`, `OVERLAPS`, the `pk` arguments of `wp` and `tau_ksz`, a duplicate heading in `sectors.protocol`) are fixed.
The Girelli et al. (2020) citation uses the paper's key, `GirelliPozzettiBolzonella_2020A&A...634A.135G`.
The pages cite More et al. (2011), Łokas & Mamon (2001), Wu et al. (2013), Costanzi et al. (2019), Speagle et al. (2014), Kroupa (2001) and Reischke et al. (2025), added to the paper's bibliography.
The richness scatter of `ClusterParams` is attributed to the estimate McClintock et al. (2019, MNRAS 482, 1352, Sect. 3.2.4) adopt, not to a fit of theirs, and the galaxy page cites that paper rather than the Aemulus mass-function paper of the same first author and year.
Bibliography labels decode LaTeX accents and take a letter when two entries share an author and year (McClintock et al. 2019a, 2019b).

**`make_model` compiles under `jax.jit` with the cosmology traced.**
The returned model takes `model(params, cosmo=None)`; with `cosmo` given, `fields_at` is called as `fields_at(z_nodes, cosmo)`, and a kernel may be a callable `cosmo -> RadialKernel`, so that chi(z) follows the cosmology.
The new `k=` argument gives the transforms concrete wavenumbers, and each statistic's abscissae and multipoles stay NumPy, since a jnp constant is a tracer under `jit`.
The data vector and its Jacobian in Omega_m match a central difference with the beyond-linear halo bias on and off.
Calls without `cosmo` behave as before.

**The layer-3 notebook goes on to the projections.**
`docs/notebooks/layer3_galaxies.ipynb` builds a redshift distribution from a tabulated probability density or from a mean redshift and its uncertainty, projects `zheng07` onto xi(r), w_p(r_p), C_ell and w(theta) through one `ObservableSpec`, and compares every statistic with and without the beyond-linear halo bias (`PkOptions(bnl=...)`).

**The w_p fit notebook predicts the other statistics from the fit.**
`docs/notebooks/fit_wp.ipynb` adds `make_predictor(nz, bnl=...)`, built on `make_model` and compiled for both settings of the beyond-linear halo bias, one function of the fitted parameter vector returning xi(r), w_p(r_p), C_ell and w(theta), for an n(z) given as a mean redshift and its uncertainty or as a tabulated density.
It propagates 100 posterior draws to every statistic, and refits the mock without the beyond-linear halo bias to give the shift of the best fit in units of the Fisher errors.

## 1.7.0

**The default AGN coupling is a double power law in halo mass (`agn_energy = "eps_dpl"`).**
`f_retained_energy` takes the AGN energy as `eps_agn_dpl(M)` times the energy the
black holes released (`e_agn_soltan` at a coupling of one), with four new
parameters of `EnergeticsParams`: `log10_eps_agn_p` (-1.104), `log10_m_eps_p`
(13.281), `a_eps_lo` (1.405) and `a_eps_hi` (0.404); `eps_sn` is 0.0286.
The coupling is 0.0024, 0.042, 0.26 and 0.76 at 1e12, 1e13, 1e14 and
1e15 h^-1 Msun.
The defaults are the joint fit of the two couplings to the energy that expels,
through the closure's soft saturation and at eta_ej = 2, the baryons that the
hot-gas profile within R_Delta, the stars and the neutral gas do not hold, from
1e11.5 to 1e15 h^-1 Msun at z = 0 (the technical paper's `energy_budget.py`,
chi2 2.5 for 15 masses); the closure at the defaults gives that census back.
Against the gas fractions within R500c of Lovisari et al. (2015, 2020) and
Mantz et al. (2016), chi2 is 32.2 for 10 points, against 94.3 for 1.6.0.
The closure of 1.6.0 is `EnergeticsParams(agn_energy="soltan", eps_sn=0.1)`.
In the default mode `f_retained_energy` refuses a `log10_eps_agn` passed as a
keyword, set in the container or traced, so a fit of the single coupling fails
by name instead of reading a coupling that nothing uses.

**The AGN energy as a law in halo mass (`agn_energy = "dpl"`).**
`EnergeticsParams` has a static `agn_energy`, `"soltan"` (the 1.6.0 closure
bit for bit) or `"dpl"`, and four parameters read only in the
second mode: `log10_e_agn_p`, `log10_m_agn_p`, `a_agn_lo` and `a_agn_hi`.
In that mode `f_retained_energy` takes the AGN energy from the new
`e_agn_dpl`, a double power law in halo mass, and needs no `m_bh`, and
`HotGasDPM.feedback_budget` reads no black hole.
The law follows the mean AGN energy per halo of the CAMELS CV sets of TNG,
SIMBA, Astrid and EAGLE at z ~ 0.21 to 0.01-0.14 dex rms over
1e11-1e14.6 h^-1 Msun (M_200m), where the Soltan form misses by 0.17-0.79 dex
at each simulation's best coupling.
The defaults are its fit to the mean of the four models (cog-prop-wp2-feasibilty
`results/21_agn_energy_dpl.json`); the law is held fixed in redshift.

**The bound hot gas, cut at R_Delta (`HotGasDPM.bound_uk`).**
The density shape of `mass_uk` cut at R_Delta, for the gas a halo kept in a
matter budget whose expelled baryons are their own component
(`BaryonSplit.from_retained` with `ejected_uk`).
The X-ray and SZ profiles show the gas after feedback moved it, so carried to
`r_max_over_rdelta` (2.54) they hold displaced gas beyond R_Delta that the
ejected component holds too: the closure's matter field built that way counts
the displacement twice.
At the defaults, z = 0, on the field of the shells-2031 runs, S(k) is 0.984 at
k = 1 h/Mpc and 0.811 at 10 with the bound gas, against 0.900 and 0.769 with
`mass_uk`.
Callers choose: `mass_uk` and the defaults are unchanged.

**The shape of the hot gas set by the energy released (`HotGasDPM.closure_shape`).**
With q(M) the AGN and supernova energy against the binding energy of the halo's
baryons (`f_retained_energy(..., return_ratio=True)`) and q_0 = 10^`log10_q_shape`
(a new parameter of `EnergeticsParams`, -2.5 by default, box -5 to 1), each
density-shape parameter of the gas (the concentration ratio, the three slopes,
their mass terms and the truncation radius) goes from the sector's own value
where q >> q_0 to the dark matter's (NFW on its scale radius, cut at R_Delta)
where q << q_0, with weight q/(q + q_0).
The method returns the parameters for `bound_uk`; nothing calls it by default, so
every existing result is unchanged.
At z = 0 on the field of the shells-2031 runs, with the AGN energy and the
supernovae off, the matter suppression S(k) is 0.998 at k = 1 h/Mpc and 1.007 at
10 with this shape, against 0.926 and 0.904 with the sector's own: the default
gas shape (scale radius 6.6 times the halo's, outer slope 1.8, cut at 2.54
R_Delta) suppresses the matter power without any feedback.

**`wp` compiles under `jax.jit`.**
Its correlation-function table was built with `jnp.logspace`, and a NumPy `k`
was converted with `jnp.asarray`; under `jax.jit` both are tracers, and the
FFTLog rule needs a concrete grid, so a jitted likelihood of `wp` failed.
Both now stay NumPy, and the values are unchanged.
The caller passes `k` as a NumPy array (the backend's grid), not the `k` of a
field built inside the jitted function.

**Documentation: a notebook fitting w_p alone, and the notebooks at 1.7.0.**
`docs/notebooks/fit_wp.ipynb` fits the `zheng07` occupation, `Omega_m` and
`ln10A_s` to a mock w_p(r_p) with a Gaussian covariance: the best fit, the Fisher
matrix and its degenerate direction, and a NUTS chain with `blackjax`.
The three layer notebooks are re-executed on 1.7.0 and print
`ggah_mod.__version__`, since the editable install's metadata can lag.

**Documentation: the posterior of the hot-gas fit.**
The `HotGasDPM` docstring quotes the hydrostatic bias and `log10_ferdf` from
the emcee chain of ggah_cal's round-6 P3 fit (four ensembles of 64 walkers,
about 3500 steps each): 1-b = 0.637 +- 0.020 and -1.48 +- 0.07, against the
Laplace 0.640 +- 0.018 and -1.48 +- 0.06. The defaults are unchanged.

## 1.6.0 (2026-10-21)

**Changed: the hot-gas defaults are the MAP of the round-6 hot-gas fit.**
The 26 `DpmParams` defaults other than `aperture` and `r_max_over_rdelta` are
the maximum a posteriori of ggah_cal's `build_gas_final_fit(r6=True,
fit_sz=False, variant="P3")`: the eRASS:4 0.5-2 keV cross-correlation of the
LS10 galaxies above 10^10.5 Msun and its band shares (44 points) and 99
measured gas profiles, fractions, temperatures and scaling relations, from
the Milky Way's hot halo to clusters; 32 free parameters, among them the
hydrostatic bias, `log10_ferdf`, the eROSITA-to-XMM temperature scale and
three X-ray template amplitudes.
The measurements add, to those of 1.5.0, the Y500-M500 relation of Hilton et
al. (2021) at weak-lensing masses, the temperatures of eRASS1 clusters, of
stacked groups (Toptun et al. 2025), of XXL clusters and of the Milky Way, and
put Mantz et al. (2016) at their lensing masses.
The ACT tSZ profile, a measurement not yet compared with a published one, is
predicted and not fitted.
The fit holds the profiles physical from 10^11.5 Msun/h up: the pressure falls
outward, the temperature rises inward by at most r^-0.1 and falls inward by at
most r^0.5, the outer density slope is at least 1.5, kT_X rises with mass,
Z >= 0.1 Z_sun out to 2 R500c, and the hot gas within r_max holds at most the
cosmic baryon share of the NFW mass enclosed there; these limits are the
fit's and are not enforced by the package.
chi2 = 320.7 for 143 fitted points (X-ray 116.1, measurements 204.6); the tSZ
profile gives 919.2 for 19 points.
The largest moves: `log10_pe_anchor` 0.920 -> 1.996, `alpha_in_p` 1.669 -> 0
(the MAP is -3e-5, on the fit's limit, and is shipped as 0), `alpha_out_n`
6.81 -> 1.82, `alpha_in_n` 1.17 -> 0.46, `log10_conc_ratio` -2.50 -> -0.82,
`beta_p` 0.94 -> 0.59, `gamma_p` 4.58 -> 6.05, and the metallicity profile
(`alpha_in_z` -1.00 -> 0.23, `alpha_tr_z` 0.12 -> 10.0, `alpha_out_z`
2.23 -> 0.57).
On a bound: `alpha_tr_z` (10) and `sigma_scatter` (0).
The hydrostatic bias is 1-b = 0.640 +- 0.018, and the X-ray block wants
`log10_ferdf` = -1.48 +- 0.06, 4.8 sigma below the 1.5.0 AGN fit's
-0.94 +- 0.11; the AGN defaults are not changed.
Within R500c at z = 0.1, Y is 0.54-0.61 of Arnaud et al. (2010) at true mass
from 1e14 to 1e15 Msun and 1.06-1.10 of it at the hydrostatic mass (1-b)M of
its sample; kT_X within R500c rises from 0.33 keV at 1e12 to 6.7 keV at
1e15 Msun.
Within r_max the hot gas holds 1.4-1.7 times the cosmic share of M_Delta,
the gas between R_Delta and r_max that the profiles carry.

**Changed: three `DpmParams` boxes are widened.**
`gamma_p` (0, 8) (was (0, 5)), `alpha_tr_z` (0.1, 10) (was (0.1, 5)) and
`alpha_out_z` (0, 5) (was (0, 3)).
The round-6 fit without its physical limits railed on all three; the new
`gamma_p` and `alpha_tr_z` defaults lie outside the old boxes.

**Changed: `EnergeticsParams.log10_eps_agn` is -2.0 (epsilon_AGN = 0.010).**
The joint closure fit to the X-ray gas fractions and the ACT kSZ profiles of
DESI LRGs and BOSS CMASS, rerun on the 1.6.0 hot gas, puts epsilon_AGN on the
floor of its box: 0.010, at most 0.014 at 1 sigma (joint chi2 227.5, against
239.9 at 1.5.0's 0.040), with eta_ej on its ceiling of 8.
The gas fractions alone want the floor, and the kSZ profiles alone 0.040
(0.020-0.056); on the new gas the two disagree by more than on the 1.5.0 one,
and the floor is a bound, not a measurement.
E_AGN/E_SN at the default couplings is 0.88, 1.1 and 1.07 at 1e11, 1e13 and
1e15 Msun/h (3.5, 4.4 and 4.3 at 0.040).

**Tests.** `test_gas_x_ray_temperature.py::test_temperature_rises_with_mass`
passes and is no longer an expected failure.
`test_ejecta.py::TestTheElectronComposite::test_the_electron_spectrum_exceeds_the_hot_gas_alone`
is an expected failure again: within r_max the hot gas holds 1.4-1.7 times the
cosmic share of M_Delta, so `EjectaSector.split_from_gas` leaves a negative
ejected fraction.
The 13 failures of `test_parity_budget.py` predate this release.

## 1.5.1 (2026-10-16)

**Fixed: the energy closure is traced in the cosmology.**
`HotGasDPM.feedback_budget` took the cosmic baryon fraction through `float`,
so under a traced cosmology the closure either refused or dropped that
dependence; it is now an array, and the closure differentiates in the
cosmology and in `EnergeticsParams` (`tests/test_traced_closure.py`, against
central differences in Omega_b and log10_eps_agn).

**Fixed: an empty emission profile has a finite derivative.**
`halos.profiles.profile_uk_gl` normalises by the profile's integral, which is
zero, or subnormal, where a band is empty: the 2-10 keV emission of a cool
plasma at z = 3 is 8-40 keV in the rest frame.
The quotient's derivative was then nan in every halo sum, whatever the
halo's weight.
The integrals are now scaled by the largest halo's (outside the gradient), and
a profile below 1e-100 of it has u = 1.
Values elsewhere are unchanged to rounding.

## 1.5.0 (2026-10-15)

**Changed: the hot-gas defaults are the MAP of the final hot-gas fit.**
The 26 `DpmParams` defaults other than `aperture` and `r_max_over_rdelta` are
the maximum a posteriori of ggah_cal's `build_gas_final_fit` (round 5a): the
LS10 galaxies above 10^10.5 Msun at the 1.2.0 galaxy and 1.5.0 AGN defaults,
with the ACT DR6 tSZ profile and compensated aperture (19 points), the eRASS:4
0.5-2 keV cross-correlation and its band shares (44 points) and 80 measured
gas profiles, fractions and scaling relations; 31 free parameters, among them
the hydrostatic bias, `log10_ferdf` and three X-ray template amplitudes.
chi2 = 590.7 for 143 points (tSZ 209.1, X-ray 100.8, measurements 280.8).
They were the posterior mean of a fit to the 83 measurements alone
(chi2 = 178).
The largest moves: `log10_pe_anchor` 1.814 -> 0.920, `alpha_in_p` -0.284 ->
1.669, `alpha_out_n` 3.32 -> 6.81, `alpha_in_n` 0.41 -> 1.17, `gamma_n`
3.36 -> 4.84, `log10_conc_ratio` -1.23 -> -2.50, and the metallicity profile
(`alpha_tr_z` 4.03 -> 0.12, `alpha_in_z` 0.25 -> -1.00).
On a bound: `alpha_in_z` (-1), `log10_conc_ratio` (-2.5) and `sigma_scatter` (0).
The model's tSZ compensated aperture stays 30-80% above the measured one, and
the X-ray block wants `log10_ferdf` = -1.29 +- 0.06, 3.0 sigma below the 1.5.0
AGN fit's -0.94 +- 0.11; the AGN defaults are not changed.
Below 1e13 Msun/h, outside the haloes the fit constrains, the inner pressure
slope (1.67 at 1e12) exceeds the density's (1.17), so the emission-weighted
temperature rises toward low mass: kT_X within R_Delta is 1.55, 0.70 and
0.59 keV at 1e12, 3e12 and 1e13 Msun/h (`tests/test_gas_x_ray_temperature.py`,
a strict expected failure).
At the new defaults the hot gas stays within the cosmic baryon share at every
mass of the grid, so `EjectaSector.split_from_gas` no longer makes a negative
ejected fraction above 10^15.95 Msun/h, and the electron composite exceeds the
hot gas at every k (`tests/test_ejecta.py`, an expected failure until now).
The stacked kSZ optical depth at 0.05 Mpc/h of an L* galaxy is 9.8e-5
(1.42e-4).

**Changed: three `DpmParams` boxes are widened to the final fit's.**
`alpha_out_n` (0.3, 8) (was (0.3, 4)), `gamma_n` (-3, 7) (was (0, 4)) and
`log10_conc_ratio` (-2.5, 0.5) (was (-1.5, 0.5)).
None was set by a measurement, and the new defaults of the first two lie
outside the old boxes.

**Changed: only red galaxies align by default.**
`IntrinsicAlignmentSector(population="red")` is the default: the NLA-M model of
Wright et al. (2025, KiDS-Legacy, Eq. 11), in which the red fraction of the shape
sample aligns with an amplitude scaled by the mean host halo mass of its red
galaxies, and the blue galaxies do not align.
The red fraction is the number density of `zumandelbaum16_red` over that of
`zumandelbaum15` at the shape sample's galaxy parameters (`params["sample"]`,
`GalaxyParams()` by default), and the host mass is the mean of log10 M over the red
occupation (`IntrinsicAlignmentSector.red_sample`); `params["f_red"]` and
`params["log10_mh"]` override them.
`IaParams` gains `beta_m` (0.44) and `log10_mh_pivot` (13.5, in log10 Msun/h), and
`a_ia` is 5.74 by default (1.0 in 1.4.0) in the box [-15, 15] ([-6, 6] in 1.4.0):
the fit of Fortuna et al. (2025) to early-type alignments, which Wright et al.
adopt as their prior.
`alignment_bias` takes `f_red` and `log10_mh`; without them it is the plain NLA
of 1.4.0.
`population="all"` is the plain NLA, with `a_ia` the whole sample's amplitude.
At z = 0.36 and the default galaxy parameters, f_red is 0.83 and log10 <M_h> of the
red galaxies is 12.65, so A_IA,total = 2.01.

**Changed: the AGN feedback coupling is 0.040 by default.**
`EnergeticsParams.log10_eps_agn` is -1.40, epsilon_AGN = 0.040 (-2.0 and
0.01 in 1.4.0), and `e_agn_soltan`'s default follows.
The value is the joint fit of the closure to X-ray gas fractions and to the ACT
kSZ profiles of DESI LRGs and BOSS CMASS, on the hot-gas defaults of this
release, with a 1 sigma range of 0.029-0.051 (ggah_cal
`docs/closure_calibration.rst`); on the hot-gas defaults of 1.4.0 the same fit
gives 0.056 (0.045-0.071).
The gas fractions alone want the bottom of the box.
The CAMELS simulations bound it from above, as they inject gross energy: EAGLE
implies 0.15 (ggah_cal `docs/agn_energy_simulations.rst`).
Its box is log10 epsilon_AGN in [-2, 0] ([-4, 0] in 1.4.0).
At z = 0.202 and the default parameters, counting every black hole and every
star of a halo, E_AGN/E_SN is 3.5, 4.4 and 4.3 at 10^11, 10^13 and
10^15 h^-1 Msun (0.88, 1.10 and 1.07 in 1.4.0).
The retained baryon fraction of the closure, as a share of the cosmic one, is
0.240, 0.515 and 0.916 at 10^12, 10^13 and 10^14 h^-1 Msun (0.259, 0.762 and
0.966 in 1.4.0); at 10^12 the budget saturates, and the halo keeps its stars and
the floor `f_retained_min`.
The default hot gas, `HotGasDPM(feedback="none")`, does not read the coupling;
only `feedback="closure"` and direct calls of `f_retained_energy` change.

**Changed: the AGN defaults are refitted with the bolometric correction of
Duras et al. (2020), which is now the default.**
`AgnSector(kbol="duras20")` is the default, and the sixteen fitted defaults of
`AgnParams` and `ObscurationParams` are the MAP of ggah_cal's option-B Fit 2
with it: spectroscopic X-ray AGN samples in three bins of
2-10 keV luminosity (n_bar, w_p and the lensing Delta Sigma), their
cross-correlations with LS10 galaxies, the XLF of Aird et al. (2015) and
Igo et al. (2026), chi2 = 127.8 for 108 degrees of freedom (p = 0.09).
`mu_bh` 7.893, `al_bh` 1.055, `sig_bh` 0.314, `log10_lstar` -0.967,
`log10_lstar_mslope` -2.219, `delta1` 0.319, `delta2` 2.365, `log10_ferdf`
-0.937, `log10_ferdf_mslope` 2.120, `gamma_x` 1.837, `f_duty_sat` 0.046;
`f_faint_norm` 1.000 (its upper bound), `l_blend_0` 43.084, `l_blend_z_amp`
0.000 (its lower bound), `l_blend_width` 0.050 (its lower bound) and
`l_blend_m_amp` -0.873.
Fit 1, the same fit to the photometric samples (n_bar, w(theta) and their
cross-correlations, with the XLF and Igo et al.), agrees with these values
within 1.4 sigma on every shared parameter, `f_duty_sat` the farthest
(0.158 +- 0.066 against 0.046 +- 0.047), but falls 0.25 and 0.47 dex below the
densities of its two brightest samples (log L_X = 43-44 and > 44):
chi2 = 156.0 for 120 (p = 0.015).
ggah_cal's forward model of Igo et al. (2026) carries the black-hole scatter
at fixed M_* beyond the 0.3 dex they deconvolve, sqrt(sig_bh^2 - 0.3^2), and
takes their masses at h = 0.7.
`kbol="constant"` with the 1.4.0 parameters reproduces 1.4.0 bit for bit.

**Changed: 16 Gauss-Legendre column nodes per obscuration class by default.**
`AgnSector(catalogue_nh_nodes=16)`, it was 8: at the 1.5.0 defaults the
obscuration changeover is 0.05 dex wide, and 8 nodes put the selected
satellite counts 2e-3 off the converged average (16: 3e-6; centrals 5e-7).

**Added: a luminosity-dependent bolometric correction for the AGN sector.**
`AgnSector(kbol="duras20")` converts the bolometric luminosity to the
2-10 keV band with the general K_X(L_bol) of Duras et al. (2020, Eq. 2 and
Table 1), `log10_kx_duras20`: 11.1 at L_X = 10^42 erg/s, 18.5 at 10^44 and
99 at 10^45.
The kernel is placed at log L_bol(L_X) (`log10_lbol_of_lx_duras20`, bisection
and one Newton step) times the Jacobian d log L_bol / d log L_X, 1 to 2.09.
Outside log(L_bol/L_sun) = 7.5-14.5 log K_X continues linearly at its slope at
the nearer edge; the 0.27 dex spread of the relation is not added.
`k_bol` is not read in that mode.
`kbol="constant"` is `k_bol` at every luminosity.
At the 1.4.0 defaults, which were fitted with k_bol = 20, `duras20` multiplies
the intrinsic hard XLF by 1.18, 1.54, 1.53 and 0.04 at log L_X = 42, 43, 44
and 45.
New: `constants.L_SUN_ERG_S` (3.828e33 erg/s, IAU 2015), `KBOL_MODES`,
`DURAS20_KX`, `dlog10_kx_duras20`, `AgnSector.log10_kbol`.

**Changed: the 0.5-2 keV XLF of a sector that resolves obscuration.**
At `obscuration="split"`, `AgnSector.xlf(band="soft")` sums the three column
classes of Comparat et al. (2019), each moved by its own absorbed band ratio
averaged over its column range (`AgnSector.band_shift`, rest frame by default,
`frame="observer"` for the observed band), with the 2% scattered light
on the Compton-thin and Compton-thick classes.
It was the hard XLF on a grid moved by the unabsorbed ratio, which is still
what `obscuration="none"` returns.
At the 1.4.0 defaults and z = 0.135 the soft XLF is 0.09, 0.27, 0.39 and 0.33 times
the unabsorbed one at log L = 42, 43, 44 and 45.
No other output changes.

**Added: the joint distribution of black-hole mass and X-ray luminosity.**
`AgnSector.joint_mbh_lx` is p(log M_BH, log L_X | M_*, z) of the active black
holes, per dex per dex, on the sector's luminosity grid: log M_BH normal about
the M_BH-M_* relation with width `sig_bh`, the Eddington-ratio distribution
with the stellar-mass tilt of its break, the bolometric correction of either
`kbol` mode with its Jacobian, and the duty cycle.
Its integral over log M_BH is the sector's luminosity distribution at fixed
stellar mass (new: `p_loglx_given_mstar`, `p_active_loglx_given_mstar`, which
`_satellite_kernel` now calls) to 1e-14.
A sample is a type-1 selection, the unobscured fraction of the obscuration
model (`type1=True`, needs `obscuration="split"`), a threshold in L_X, and a
flux limit converted with the unabsorbed spectrum
(`unabsorbed_flux_luminosity`).
`selected_mbh_moments` is the mean and standard deviation of log M_BH of a
sample in a bin of L_X, `type1_erdf` the Eddington-ratio distribution of a
sample, both with an optional measurement error on log M_BH, and
`active_bhmf` the mass function of the active black holes of a sample, centrals
at fixed halo mass and satellites at fixed stellar mass as in
`black_hole_mass_function`, which it is to 6e-16 without a sample or a duty
cycle (`with_duty=False`).
The outputs per galaxy at fixed stellar mass are zero below `lg_mstar_min`.
Every existing output is unchanged bit for bit.

**Added: galaxy X-ray binaries and the stacked X-ray luminosity of galaxies.**
The new module `sectors.xrb` gives the 2-10 keV luminosity of a galaxy's
X-ray binaries, Lehmer et al. (2016, Eq. 15 and Table 3, local plus CDF-S
fit): log alpha0 = 29.37 +- 0.15, gamma = 2.03 +- 0.60, log beta0 = 39.28 +-
0.05 and delta = 1.31 +- 0.13, the errors as Gaussian priors (`XrbParams`,
`lx_xrb`), with a 0.3 dex log-normal scatter of one galaxy about that mean
(`p_log10_lx_xrb`).
The star-formation rate at fixed stellar mass is the main sequence of Speagle
et al. (2014, Eq. 28), with its 0.2 dex scatter, and 1 dex below it for the
quenched fraction, which the caller supplies (`mean_sfr`).
`stacked_lx` is the mean L_X of the galaxies of one stellar mass: the binaries,
plus the AGN sector's mean at fixed stellar mass with its duty cycle; other
bands convert the binaries with a Gamma = 2 power law and the AGN with
`AgnSector.band_factor`.
At the 1.4.0 AGN defaults and z = 0.135 the nuclei equal the binaries at
log(M_*/M_sun) = 8.15 and are 18 times them at 10^10 M_sun.
`XrbParams`, `lx_xrb`, `mean_sfr` and `stacked_lx` are exported from
`ggah_mod.sectors`.

**Added: satellite kinematics.**
The new module `sectors.kinematics` gives the velocity dispersion of
satellites in an NFW halo with isotropic orbits (the Jeans equation;
`dispersion_factor` agrees with Lokas & Mamon 2001, Eq. 14, to 1e-5), and the
satellite- and host-weighted dispersions of the satellites around centrals in
bins of central stellar mass (More et al. 2011), times a velocity bias `b_v`
(`KinematicsParams`, Flat in 0.5-1.5).

**Added: richness-selected clusters.**
The new module `sectors.clusters` takes a cluster's mean richness from a red
threshold galaxy sector, one plus `lambda_amp` times the red satellites above a
stellar-mass limit (10^10.2 M_sun by default), log-normal with the intrinsic
scatter `sigma_lnlambda` and the Poisson scatter of the count
(`ClusterParams`).
`ClusterSector` gives the abundance of a richness bin and its `TracerWeights`,
so the spectra give the stacked Delta Sigma of a bin and its cross-correlation
with galaxies.
Both modules are exported from `ggah_mod.sectors`.

**Changed: the stellar budget counts the stars as it counts the black holes.**
`gas.budget_stellar_mass` gives the central and satellite stellar mass per
halo on the AGN sector's grid: centrals weighted by the sector's fraction
above 10^8 M_sun (`AgnSector.central_fraction`), with their log-normal mean,
and satellites on the sector's stellar-mass grid.
`gas.feedback_budget` takes the stars from it, so the stellar and black-hole
terms of the closure count the same galaxies.

**Changed: the conditional stellar-mass function is differentiated in forward
mode.**
`GalaxySector._csmf` takes the derivative of the cumulative occupation with
`jax.jacfwd` instead of `jax.jacrev`: the same numbers to 1e-15, with a quarter
of the memory inside an outer `jax.jacfwd`.

**Fixed: an observer-frame band follows the redshift of each halo field.**
`HotGasDPM` passes the redshift of the field it evaluates as `z_obs` to a
cooling function with `observer_frame = True` (`BandCooling`,
`make_cooling("apec_band")`), so the rest-frame band is
[E_1(1+z), E_2(1+z)] at the field's redshift.
It used the `z_obs` given when the `BandCooling` was built for every field: for
a field at z = 2 and a band built at z_obs = 0.7, L_X was 1.29, 0.82 and 0.70
times the value at z = 2 for haloes of 10^13, 10^14 and 10^15 M_sun/h (default
`DpmParams`, concentrations 6, 5 and 4).
`BandCooling` differences its cumulative table at the limits of each call, so
one instance serves every redshift, and the `z_obs` given at construction is
the default of a direct call that passes none.
`BandCooling.__call__` takes `z_obs` before `band`, and refuses a non-scalar
`z_obs` or band edge.
The rest-frame tables `apec` and `apec_wide` are called as before, and the
sector's outputs with them are unchanged bit for bit.
A cooling callable without `observer_frame`, such as ggah_cal's `EcfCooling`,
is called without `z_obs`.

**Fixed: the gas sector runs with the power-law cooling.**
`HotGasDPM(cooling=make_cooling("powerlaw"))` raised a `TypeError`, because
`lambda_powerlaw` did not take `nh_over_ne`.
It now takes `nh_over_ne` and `z_obs` and reads neither: Lambda_0 is per
n_e^2, so it already holds n_H/n_e, and a bolometric Lambda has no band to
move with redshift.
Its shape parameters `lambda_0`, `alpha_t`, `alpha_z` and `z_ref` are
keyword-only.
Every cooling function of `sectors.cooling` is called as
`cooling(kt_kev, z_metal, nh_over_ne=None, z_obs=None)`; `ApecCooling` and
`ApecCoolingWide` take `z_obs` and do not read it.

**Fixed: a hard band of a cool plasma in `apec_band`.**
The band table stored the cumulative fraction C(<E)/C in float32, which cannot
resolve a band holding less than about 6e-8 of the flux.
At the coolest temperature nodes the 0.5-2 keV band observed from z >= 2, and
the 2-10 keV band at every z, were zero and floored at 1e-300, and the cubic in
log T next to such a node rose to 1e15-1e18 times the band's value at 0.5 keV.
At z = 2 the isobaric L_X of a 10^13 M_sun/h halo was 197 times that of a
fixed-band table built for rest-frame 1.5-6 keV (concentration 7, default
`DpmParams`); it now agrees to 1.3e-4.
The table holds the upper tail S(>E)/S, summed from the hard end in float64,
and `BandCooling` interpolates log Lambda in log T with the monotone slopes of
Fritsch & Butland (1984), so it stays within its four surrounding node values,
also next to a node where soxs returns no flux.
The cache is 57 MB (was 23 MB) and has to be rebuilt with
`python -m ggah_mod.sectors.cooling --band`; `BandCooling` refuses a table in
the float32 format.
Over the rest-frame 0.5-2 keV band `apec_band` agrees with `apec` to 6.9e-4 on
the nodes and 9.0e-4 between them, and at 3 keV and 0.3 Z_sun with a band
integrated directly by soxs to 6.0e-4 at z = 0 and 1, 5.4e-4 at z = 2 and
1.4e-3 at z = 3 and 4.
In the coolest cells of a hard band, where Lambda changes by a factor of about
ten per node, it is within 5% of soxs between the nodes.
Seven comparisons in `tests/test_cooling.py` used `pytest.approx` with its
default absolute tolerance of 1e-12, which passes for any cooling rate; they
compare relatively now.

**Fixed: a black-hole mass grid on the kernel's nodes keeps its outermost
node.**
`AgnSector.joint_mbh_lx` with `log10_mbh_grid` set the Gaussian to zero where
the offset from the mean black-hole mass, computed as (mean + x_k) - mean,
came out one ulp beyond the last node at 2.26 dex: at the defaults and
log(M_*/M_sun) = 11.5 the outermost row was zero.
The truncation test allows a relative 1e-12.

## 1.4.0 (2026-10-13)

**Changed: the AGN sector takes the central's stellar-mass scatter from the
galaxy sector.**  `AgnParams.sigma_ms`, the scatter of a central's
log10 M_* at fixed halo mass held at 0.20 dex, is removed.  The AGN sector
already read the galaxy sector's mean relation M_*^c(M_h); it now reads the
scatter about it too, `GalaxySector.log10_mstar_scatter` (new): for
`zumandelbaum15` and `zumandelbaum16_*`, sigma_lnM*(M_h)/ln 10 of Zu &
Mandelbaum (2015, Eq. 20), 0.32 dex up to M_1 and 0.20 dex at 10^14 Msun/h at
the 1.2.0 galaxy defaults; `sigma_logmstar` for `leauthaud12`; and
`width_logmstar`/sqrt(2) for `zacharegkas25`.  `AgnSector.sigma_mstar` returns
it, and it sets the central fraction above the stellar-mass cut and the widths
of log M_BH (`_sigma_lm`) and of the luminosity kernel (`_sigma_lx`) at each
halo mass, so the central's kernel is one per halo mass (`_kernel` takes a width
per halo mass; one matrix product convolves the Eddington-ratio distribution
with all of them).

At the option-B MAPs of the AGN calibration fits chi2 changes by -0.006
(Fit 1) and +0.004 (Fit 2): every luminosity observable reads the scatter
through (al_bh + log10_lstar_mslope)^2 = 0.004.  The quantities read from M_BH
move: the lognormal mean of a central's black hole is up to 1.20 times the
1.3 one, and the satellites' share of Omega_BH falls from 29.6 to 25.6 per cent.

## 1.3.1 (2026-10-13)

**Fixed: the AGN luminosity kernel runs on every GPU.**
`AgnSector._kernel` convolved the Eddington-ratio distribution with its
Gaussian through `jnp.convolve`, which lowers to a cuDNN convolution; in
float64, cuDNN 9.24 fails to execute it on a V100 (status 5003, with or without
autotuning).  The convolution is now a matrix product (`_convolve_full`), which
agrees with `numpy.convolve` to 6e-16; the log posterior of the AGN
calibration fit at its MAP changes by 1e-8.

## 1.3.0 (2026-10-13)

**Changed: the AGN defaults are the MAP of the option-B AGN calibration fit.**
The fit (ggah_cal, option B of `docs/agn_compare.rst`) uses photometric
X-ray AGN samples in three bins of 2-10 keV luminosity (the Aird et al. 2015
XLF in their observed luminosity, n_bar and w(theta)), their cross-correlations
with Legacy Survey galaxies of M_* > 10^10 Msun at 0.05 < z < 0.18, and
p(lambda_SAR | M_*, z) of Igo et al. (2026) with a 0.30 dex floor, on the 1.2.0
galaxy defaults: 135 points, chi2 = 115.5 for 120 degrees of freedom, fifteen
free parameters, with the duty cycle capped at one (below) and both stellar-mass
slopes free. They replace the MAP of 1.1.0.dev2 (unobscured AGN only,
chi2 = 103.2 for 62 dof).

| parameter | 1.1.0.dev2-1.2.0 | 1.3.0.dev0 |
|---|---|---|
| `mu_bh` | 7.954 | 7.601 |
| `al_bh` | 0.842 | 1.061 |
| `sig_bh` | 0.280 | 0.597 |
| `log10_lstar` | -0.798 | -0.999 |
| `log10_lstar_mslope` | 0 | -1.123 |
| `delta1` | 0.232 | 0.370 |
| `delta2` | 3.749 | 2.581 |
| `log10_ferdf` | -1.640 | -0.700 |
| `log10_ferdf_mslope` | 0 | 1.401 |
| `gamma_x` | 1.8 | 1.723 |
| `f_duty_sat` | 0.296 | 0.321 |
| `ObscurationParams.f_faint_norm` | 0.9 | 1.0 |
| `ObscurationParams.l_blend_0` | 43.2 | 43.184 |
| `ObscurationParams.l_blend_width` | 0.6 | 0.691 |
| `ObscurationParams.l_blend_m_amp` | 0 | 0.119 |

- **The prior of `al_bh` is now Reines & Volonteri (2015)'s, N(1.05, 0.11)**,
  for AGN hosts and their total stellar mass, in place of Powell et al. (2022)
  Model 1's N(0.67, 0.24); `mu_bh` and `sig_bh` keep Powell's. Every luminosity
  observable reads `al_bh` and `log10_lstar_mslope` only through their sum, so
  the prior sets the black-hole relation's slope and the data the break's.
  Holding `log10_lstar_mslope` at zero instead (option C) gives al_bh = 0.37,
  flatter than every measured relation, and fits worse (-2 ln P 132.1 against
  121.6).
- The same fit to the spectroscopic samples (delta2 free) has chi2 = 98.6 for
  108 dof and agrees with it within 1.1 sigma on each of the fourteen shared
  parameters (D^2 = 6.5, p = 0.95).
- `GAMMA_X` stays 1.8: it is the catalogue's flux-to-luminosity convention
  (`catalogue_gamma`), not the AGN spectrum.
- `OBSCURATION_PUBLISHED` (new) holds Comparat et al. (2019)'s nine
  coefficients; `ObscurationParams(**OBSCURATION_PUBLISHED)` is their Fig. 6.
- At the new defaults and the `zumandelbaum15` galaxy defaults (z = 0.135,
  L_X > 10^42), satellites are 9.96% of the AGN (7.2% before) and b_eff is
  1.109 (0.895), 1.015 (0.822) for centrals alone; Omega_BH at z = 0 is
  1.87e-6 on a 10^10-10^16 Msun/h halo field (2.63e-6 at the old defaults).
  The duty cycle reaches one at M* = 10^11.0 Msun, and the central AGN
  occupation peaks, at 0.28 near 10^13 Msun/h: the luminosity at fixed
  Eddington ratio falls slowly with stellar mass (al_bh + log10_lstar_mslope =
  -0.06).
- Earlier defaults: the MAP of a fit to a synthetic vector
  (`agn_mock_z0p202_g086`) in 0.8.7-1.1.0.dev1, the published values up to 0.8.6.

**Changed: the AGN duty cycle is capped at one.** `agn.duty` is now the smooth
minimum -ln(exp(-k f) + exp(-k))/k of the uncapped fraction f and one, with
k = `DUTY_CEILING_SHARPNESS` = 64 (new, exported); `agn.log10_duty` is its
logarithm. With a slope the uncapped fraction exceeds one away from the pivot:
at the option-B MAP of the uncapped model (log10_ferdf = -0.779,
slope 0.934) above log M* = 11.33, reaching 3.2 at the top of the central grid;
at the defaults above 11.00.
k is a power of two, so the products by k are exact and the capped fraction is
the uncapped one to the last bit wherever that is below 0.469: at slope zero and
log10_ferdf < -0.33 every output is unchanged bit for bit. At f = 1 the cap gives
0.989, and one to double precision above f = 2. `log10_ferdf` is now read by
`duty` alone (a test walks the syntax tree to keep it so).

**Added: a stellar-mass-dependent Eddington-ratio break, `AgnParams.log10_lstar_mslope`.**
The break of the ERDF was one number at each redshift, `lstar_of_z`; it is now

    log10 lambda*(M*, z) = log10_lstar(z) + log10_lstar_mslope * (log10 M* - 10.5)

(`agn.lstar_of_mstar`, also `AgnSector.lstar_of_mstar`), with M* physical in
Msun and the duty cycle's pivot (`LG_MSTAR_LSTAR_PIVOT` = `LG_MSTAR_DUTY_PIVOT`
= 10.5): a central's at its halo's mean stellar mass M*_c(M_h), the one
`mean_log10_mbh` reads, and a satellite's at its own stellar mass. Neutral at 0,
bounds (-3, 3), Flat, kind "physical". The fits to the X-ray AGN samples and to Igo et al.
(2026) constrain mu_bh + log10_lstar + al_bh (log10 M* - 11), and al_bh was
carrying the mass dependence of the break (0.37 at the option-B MAPs, flatter than
every measured M_BH-M* relation); the slope lets the break move with stellar
mass while al_bh follows its prior.

The ERDF is a function of lambda / lambda*, normalised on the log-lambda grid at
the pivot, so the slope is a shift of the luminosity kernel by
`log10_lstar_mslope * (log10 M* - 10.5)` at each stellar mass:
`AgnSector._shift(t_grid, k, p, mean_log10_mbh, log10_mstar)` now takes the
stellar mass, and a caller that places the kernel itself must pass it (ggah_cal's
`igo26_p` and scripts 37 and 47 do). The central's luminosity kernel has a width
of its own, `AgnSector._sigma_lx`, with variance (al_bh + log10_lstar_mslope)^2
sigma_ms^2 (1 - rho) + sig_bh^2, because the stellar-mass scatter at fixed halo
mass moves the black-hole mass and the break together; `_sigma_lm`, the width of
log10 M_BH, stays that of `mean_mbh` and the black-hole mass function. The shift
reaches every luminosity output: the occupation, satellite occupation, effective
bias, weights, emission weights, the XLF (intrinsic, `observed=True` and
`observed="aird15"`) and `validity_cost` of `n_agn` and `l_x`. `mean_mbh`,
`mean_mbh_satellites`, the black-hole mass function, `omega_bh` and the
energetics' Soltan E_AGN read M_BH itself and not the slope. One helper,
`_lstar_tilt`, reads the slope and its pivot; a test walks the syntax tree to
keep it so.

**`al_bh` and `log10_lstar_mslope` are exactly degenerate in every luminosity
observable**: the luminosity reads them only through al_bh +
log10_lstar_mslope and mu_bh - 11 al_bh - 10.5 log10_lstar_mslope, so al_bh +
d, log10_lstar_mslope - d and mu_bh + d/2 leave every luminosity output
unchanged (to 4e-14 relative at d = 0.3, z = 0.135, 0.4 and 0.8, sigma_ms =
0.3, rho = 0.2), while the black-hole quantities move. A fit that frees both
leaves al_bh to its prior and the M_BH-based quantities to al_bh. **At zero
slope every output is bit for bit the mass-independent one**: the shift
subtracts an exact zero and the two widths are one expression, checked against
1.3.0.dev0 before the change on 33 outputs at four parameter points and two
redshifts, eager and jitted (528 arrays).

**Added: a stellar-mass-dependent AGN duty cycle, `AgnParams.log10_ferdf_mslope`.**
The active fraction was one constant, `10**log10_ferdf`; it is now

    log10 f_ERDF(M*) = log10_ferdf + log10_ferdf_mslope * (log10 M* - 10.5)

with M* physical in Msun (pivot `LG_MSTAR_DUTY_PIVOT` = 10.5): a central's at
its halo's mean stellar mass M*_c(M_h), the one `mean_log10_mbh` reads, and a
satellite's at its own stellar mass on the satellite grid. Neutral at 0, bounds
(-3, 3), Flat, kind "physical". Motivated by Igo et al. (2026), whose
p(lambda_SAR|M*) the constant duty cycle over-predicts by 0.3-0.6 dex at
10^11-10^12 Msun. Every duty cycle the sector applies now goes through one
helper, `agn.duty` / `agn.log10_duty` (also `AgnSector.duty`,
`AgnSector.log10_duty`), through `AgnSector.central_duty` and the new
`AgnSector.p_active_loglx_given_m` for centrals and `_satellite_kernel` for
satellites: the occupation, satellite occupation, effective bias, weights,
emission weights, the XLF (intrinsic, `observed=True` and `observed="aird15"`)
and `validity_cost`; a test asserts no other function of the module reads
`log10_ferdf`. `p_loglx_given_m` is unchanged (the distribution of a shining
black hole, without the duty cycle). The black-hole masses, `omega_bh` and the
energetics' E_AGN (the Soltan channel, from `mean_mbh`) read no duty cycle and
are unaffected. **At zero slope every output is bit for bit the
constant-duty one** (the helper multiplies `10**log10_ferdf` by an exact
`10**0`), checked against 1.3.0.dev0 before the change on 27 outputs, eager and
jitted.

**Changed: the four `zumandelbaum16_red` / `_blue` quenching defaults are fitted to
LS10.** They were Zu & Mandelbaum (2016, Paper II) Table 2's SDSS values, now
`ZU16_PUBLISHED`. The new ones are the maximum of ggah_cal's
`massbins_zu15_gt10.0_sys0.05_redblue_free-lg_mh_qc-mu_c-lg_mh_qs-mu_s_pin_nbar-wp`:
n_bar and w_p of the red and blue galaxies of the eight LS10 stellar-mass bins
(sum_stat 0.6.0, two classes cut 0.185 mag below the red sequence), the thirteen
iHOD parameters held at the 1.2.0 defaults, joint red-blue jackknife covariance
plus 5 per cent per point; chi2 = 765.07 for 335 dof, against 14312 at Paper II's
values. Rounded to three decimals (`_ZU16_LS10`, `GalaxyParams`):

| parameter | Paper II | LS10 | Laplace sigma (conditional on the thirteen) |
|---|---|---|---|
| lg_mh_qc | 12.20 | 11.845 | 0.006 |
| mu_c | 0.38 | 1.531 | 0.067 |
| lg_mh_qs | 12.17 | 12.844 | 0.032 |
| mu_s | 0.15 | 0.621 | 0.056 |

The thirteen iHOD defaults do not change, so `zumandelbaum15` and everything
built on it are unchanged. A fit with all seventeen free fits the colours better
(chi2 = 475.1) but moves the thirteen by up to 3.8 sigma and raises the
eight-bin fit's chi2 from 195.6 to 625.8; it was not adopted (ggah_cal
`docs/galaxy_quenching.rst`). The colour model leaves the lowest bin too red
(0.477 against a measured 0.316 at 10^10.0-10.2 Msun).

**Fixed: Zu & Mandelbaum's published values, and the citations of the galaxy
registries.**

- `ZU15_PUBLISHED["fc"]` is 1.0, was 0.86. Paper I's central occupation (their
  Eq. 21) has no amplitude; their f_c = 0.86 is the satellite-to-matter
  concentration ratio, now `ZU15_PUBLISHED_B_SAT_CONC` (`b_sat_conc` of
  `SatelliteProfileParams`). Everything evaluated at Paper I's iHOD has 1/0.86 =
  1.16 times the centrals and satellites it had.
- Zu & Mandelbaum (2016) is their Paper II, not Paper III (comments,
  docstrings, the `zumandelbaum16_*` calibration notes).
- `leauthaud12`: the relation and occupations are Leauthaud et al. (2011)
  Eqs. 2, 8 and 12, the model Leauthaud et al. (2012) fitted (their Eqs. 13-15
  in arXiv:1104.0928v1); the docstrings cited "Leauthaud et al. (2012) Eq. 3,
  8, 12".
- `zacharegkas25`: Zacharegkas et al. (2025, DES Y3), not "Zacharegkas &
  Chang"; its calibration range is 0.20 < z < 0.85 (was 1.0), and its note says
  that the Table 3 relation is a fit to the centrals' mean halo mass at fixed
  stellar mass, in M_200c.

**Added: `AgnSector(selection="catalogue")`, the AGN a soft-band X-ray
catalogue selects -- unobscured, Compton-thin and Compton-thick together.**
A catalogue such as eROSITA's converts the observed 0.2-2.3 keV flux to rest
2-10 keV with an *unabsorbed* Gamma = 1.8 power law, so an absorbed source is
catalogued below its intrinsic luminosity, at
log L_cat = log L_X + Delta_b(z), Delta_b = log10[K(z; gamma_x, N_H,b) /
K(z; 1.8, 0)], K the energy arriving in the observed band per unit intrinsic
2-10 keV luminosity (`absorbed_band_energy` over `band_energy`, the
K-correction in the limits). The selection is
S(L_X) = sum_b f_b(L_X, z) * sigmoid((log L_X + Delta_b - l_min) / lx_sel_width),
inside the L_X integral, with `l_min` a threshold on the catalogue luminosity.
It needs `obscuration="split"`. Every other mode is unchanged bit for bit
except through the obscured-fraction fix below, which moves every number that
reads the split.

- **Three branches, Comparat et al. (2019)'s columns** (`obscuration_branches`,
  `CATALOGUE_BRANCHES`, `CATALOGUE_NH_CLASSES`): `catalogue_nh="comparat19"`,
  the default, gives every AGN a log N_H uniform in its class -- unobscured
  [20, 22), Compton-thin [22, 24), Compton-thick [24, 26), their Sec. 3.2 --
  and averages each branch's selection over its class by Gauss-Legendre in
  log N_H (`catalogue_nh_nodes`, 8: within 3e-5 of 32 nodes on the selected
  counts); `log10_nh` is not read. `catalogue_nh="single"` puts the branches
  at one column each -- zero (Delta = 0 exactly at gamma_x = 1.8), `log10_nh`,
  and the new constant `LOG10_NH_CT` = 24.5 -- and is kept for
  reproducibility: with its thin column free, the first option-B MAPs pushed it to
  10^23.7-10^24.2 and removed every obscured AGN from the samples, an edge
  the uniform classes do not admit. `catalogue_columns` gives the nodes,
  `catalogue_nh_classes` replaces the intervals.
  f_CT = softmin(`compton_thick_fraction` = 0.3, f_obs), f_thin = f_obs - f_CT,
  f_unobs = 1 - f_obs -- their Eqs. 4-15: the obscured fraction is of every
  column above 1e22 and its bright branch already carries the Compton-thick
  population, so the thick share is taken out of it, not added. The soft
  minimum (`_smooth_min`, sharpness `CT_SOFTMIN_SHARPNESS` = 1000) is a guard:
  at the published coefficients f_obs >= 0.31 and the thick share is 0.3 to
  4.5e-8.
- **Scattered light** (`catalogue_scatter`, default `F_SCATTER` = 0.02 at
  `catalogue_nh="comparat19"`, 0 at `"single"`): the thin and thick classes
  send 2 per cent of their intrinsic power law into the band unabsorbed
  (log-add-exp), the spectrum the Aird et al. (2015) observed XLF below uses,
  so a Compton-thick AGN is catalogued 1.7 dex below its intrinsic luminosity
  rather than never; the band factors of `emission_weights` carry it too.
- **What it gives at the defaults** (0.2-2.3 keV, z = 0.3, L_cat > 1e42), on
  the fixed Comparat et al. (2019) fraction. The unobscured class is
  catalogued 0.03-0.54 dex low across 10^20-10^22, the thin one 0.55 dex low at
  10^22 down to the scattered-light floor, 1.70 dex, and the thick one at that
  floor: 33 per cent of the selected central AGN are obscured, Compton-thick
  ones 3.8 per cent of the selected counts (26 per cent obscured without the
  scattered light). At `catalogue_nh="single"` the thin branch is 0.94 dex low
  (1.04 at z = 0.2, 0.80 at z = 0.5) and the thick one 23.
- **Constructor options**: `catalogue_band=(0.2, 2.3)` and
  `catalogue_gamma=1.8`, the catalogue's own conversion (not `gamma_x`), and
  `catalogue_flux_limit=False`; with it on, `log10_flux_min` in that band is a
  second threshold on the same catalogue luminosity and the larger applies
  (`catalogue_threshold`, `catalogue_flux_luminosity`).
- **Where it reaches**: `occupation` (inside the `tanh`), `satellite_occupation`,
  `effective_bias`, `weights`, `emission_weights` (each branch with its own
  band factor and column, the fraction applied once) and `xlf(observed=True)`,
  the luminosity function of the catalogue's luminosities. The intrinsic XLF
  stays the default. `branch=None` is the observed mixed sample;
  `"unobscured"` and `"obscured"` (thin plus thick) add to it.
- `log10_absorbed_band_energy`: the band integral as a log-sum-exp, finite at
  a Compton-thick column in any precision, where the linear one is 1e-30 or
  less and its logarithm's gradient in Gamma would be nan.

**Added: the XLF in Aird et al. (2015)'s observed hard-band luminosity**,
`AgnSector.xlf_observed_hard` (and `xlf(..., observed="aird15")`, which needs
`obscuration="split"`). Their LADE fit neglects absorption -- the hard-band
XLF "can be described as tracing the 'observed' luminosity, corrected to
2-10 keV rest-frame values" (their Sec. 4) -- so comparing it with the
intrinsic XLF compares two quantities. Each Comparat et al. (2019) class's
intrinsic XLF is moved by the shift of each of its columns,
Delta = log10[(K(2-7 keV obs; gamma_x, N_H) + f_sc K(gamma_x, 0)) /
<K(2-7 keV obs; 1.9, N_H')>_{log N_H' in [20, 21)}] (`observed_hard_shift`),
with `F_SCATTER` = 0.02 scattered light on the thin and thick classes (Aird
et al.'s spectral model; reflection is not modelled), the conventions
`AIRD15_BAND`, `AIRD15_GAMMA`, `AIRD15_LOG_NH`. At z = 0.3 and the defaults
the unobscured class moves by +0.004 to -0.019 dex, the thin one by -0.01 to
-0.94, the Compton-thick one by -1.05 to -1.70 (the scattered light), and the
observed XLF is 0.52, 0.50 and 0.64 of the intrinsic one in 42-43, 43-44 and
above 44. The soft-band catalogue selection carries the same scattered light
(`catalogue_scatter`). `TestTheObservedHardBandXlf`.

**Fixed: `obscured_fraction` is Comparat et al. (2019) Eqs. 4-11 as
published.** Three changes, each moving every number that reads the split
(branch and band views of the AGN emission, the catalogue selection, the
observed XLF; not the luminosity-mode counts, which read no fraction):

- **Its ceiling no longer compresses it.** It ended in `soft_saturate(f, 1)`
  = 1 - exp(-f), which is f only for f << 1, so their faint-end 0.889 came out
  as 0.589 and 0.5 as 0.39 (`obscured_fraction(42, 0.19)` was 0.589); the
  docstring called it exact. It is now a smooth minimum with one,
  -ln(e^{-kf} + e^{-k})/k at k = `F_OBS_CEILING_SHARPNESS` = 100: within 7e-5
  of f for f <= 0.95, C-infinity, increasing. `soft_saturate` itself and its
  other callers (`energetics.f_gas` and the expelled fraction) are unchanged.
- **f_thick = 0.3, constant** (`F_THICK`, their Eq. 4), in place of this
  package's luminosity- and redshift-dependent `compton_thick_fraction`, which
  now returns the constant.
- **`ObscurationParams.f_bright_amp` = 0.4**, their Eq. 8 (was 0.3); the other
  seven defaults were theirs already.

The curve is their Fig. 6: 0.935 at log L 38, falling at the bright end to
0.31 at z = 0 and 0.70 at z = 6; it matches a transcription of their
equations to 1.5e-5 (`TestTheObscuredFractionIsComparat19`). 0.89 of AGN at
1e42 erg/s and z = 0.2 are obscured (0.59 before). Re-measured at the 1.2.0
defaults: the obscured-to-unobscured bias ratio at z = 0.135, L_X > 1e42 is
0.95 (0.98); with the halo-mass tilt at 1.5, 1.20 at Petter et al.'s z = 1,
L_X > 1e44 (1.33), biases 1.96 and 1.63 (2.46, 1.85), and 1.10 locally (1.13);
the rest-frame 0.5-2 keV emission is 0.15-0.65 of the unabsorbed hard-band
ratio, median 0.55 (0.83). The tests pinning the old values are re-measured.

**Fixed: the obscuration coefficients reach the spectra.**
`spectra.tracers` called the AGN sector without `obsc`, so every band and
branch view of the AGN emission was built at the default `ObscurationParams`
whatever a fit set them to. A spectrum now passes `params["obscuration"]`
(`SECTOR_EXTRAS`) to the counts and emission adapters, and
`AgnSector.weights` takes `obsc`. Absent, it is the defaults, as before.

- **Tests:** `TestTheCatalogueSelection` and
  `TestTheObscurationReachesTheSpectrum` in `test_agn.py`: with f_obs = 0 the
  catalogue counts are the luminosity- and flux-threshold counts to 1e-10;
  Delta_unobs = 0 exactly at Gamma = 1.8 and Delta_thin < 0, falling with the
  column; the branches add to the mixed sample; the gradient reaches all nine
  `ObscurationParams`, `gamma_x` and `log10_nh` (zero for the satellites'
  halo-mass tilt, which they do not carry); the Compton-thick branch is below
  1e-3 of the soft-band counts. `TestComparat19Columns`: every class at a
  negligible column is the luminosity threshold to 1e-10, every class at
  10^20 a threshold shifted by that column's dimming; more column selects
  fewer; the shifts fall across each class; `log10_nh` is not read; 8
  Gauss-Legendre nodes match 32 to 1e-4; branches add; the gradient reaches
  all nine coefficients and `gamma_x`.

**Fixed: every multiplicity function evaluates through `make_hmf`.**
`FittingFunctionHMF.dndm` passed `delta=` to every fit, so all of them but
`tinker08` raised through `make_hmf` (`TypeError` on `delta`; the two
`tinker08_csst` fits on the missing `cosmo`). The mass definition now reaches
the fit through `mass_function.multiplicity_kwargs`: `delta` for `tinker08`,
`delta_ratio` for `despali16`, `cosmo` for the cosmology-dependent fits, nothing
for the others. It is the dispatch `make_field` uses (`field._delta_kw` now
calls it), so the two paths cannot diverge. `FittingFunctionHMF` takes
`calibration` (default `"strict"`) and runs `check_cosmology_support` and
`check_calibration` as `make_field` does: `make_hmf("watson13", pk)` at the
default 200m is now refused as a definition mismatch, as in `make_field`, and
`calibration="warn"` or `"off"` takes it knowingly.

- **Tests:** `test_make_hmf.py`: all eighteen fits are finite and positive
  through `make_hmf`; `tinker08` and `despali16` at 200m, 200c and vir equal
  `make_field`'s `dndm` to 1e-6; the mismatch is refused by default; an
  unknown policy is refused.

## 1.2.0 (2026-10-08)

The galaxy defaults the next model layers build on.  1.1.0 was never
released: this release carries its three development steps, the entries
headed 1.1.0.dev3, dev2 and dev1 below (the first is 1.2.0's own).

- **Tests:** three cold-gas predictions are marked expected failures with
  their 1.2.0 numbers (`test_coldgas_galaxies.py`, strict): Omega_HI is 0.52
  of the measured budget and the HI mass function 0.54 of ALFALFA at 10^9
  Msun/h, because the 1.1.0.dev1 galaxies' agreement came from a stellar-mass
  function 1.5-4.5 times GAMA below 10^10 Msun.  The AGN numbers on the new
  galaxies are re-measured: satellites 7.2% of the AGN, b_eff 0.895 (0.822
  for centrals), satellites 28% of Omega_BH.

## 1.1.0.dev3

**Changed: the thirteen fitted `zumandelbaum` iHOD defaults are the MAP of all
eight LS10 stellar-mass bins, 10^10-10^12 Msun, with a 5 per cent systematic
error** (ggah_cal `massbins_zu15_gt10.0_sys0.05_nbar-wp`, `--sys-frac 0.05`):
n_bar and w_p of each bin on sum_stat 0.6.0, the jackknife covariance plus 5
per cent of every point in quadrature, for the photometric-redshift and
stellar-mass errors that move galaxies between bins; chi2 = 195.61 for 192 dof
(195.68 at the rounded values). They replace the fit of the five bins above
10^10.6 Msun with the jackknife alone (chi2 = 152.91 for 105 dof), which
extrapolated to 1.62 times the abundance of the 10^10-10^10.2 bin.

| | `lg_m1h` | `lg_m0star` | `beta` | `delta` | `gamma` | `sigma_lnmstar` | `eta` | `fc` | `bsat` | `beta_sat` | `bcut` | `beta_cut` | `alpha_sat` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.1.0.dev3 | 12.131 | 10.238 | 0.605 | 0.684 | 2.177 | 0.734 | -0.143 | 0.726 | 11.28 | 0.658 | 0.716 | 0.161 | 1.057 |
| 1.1.0.dev1-dev2 | 12.289 | 10.331 | 0.765 | 0.781 | 0.496 | 0.538 | -0.125 | 0.874 | 12.53 | 0.856 | 0.750 | 0.669 | 1.083 |

- The data now reach below the knee of the relation: gamma = 2.18 +- 0.17
  (0.50 +- 0.63) and lg_m0star to +-0.03 (+-0.17) in the Laplace
  approximation; no parameter is prior-dominated.
- The previous values are kept as `occupation.ZU15_LS10_110`; the calibration
  record says eight bins and `mstar_range=(10.0, 12.0)`.
- The threshold default is unchanged, 10^10.5 Msun at h = 0.6736.
- Every number computed at the galaxy defaults moves: the AGN sector's hosts,
  the energy closure, the census. The AGN and gas defaults were fitted on the
  previous galaxies and are not refitted here.

## 1.1.0.dev2 (unreleased)

**Changed: the eight fitted `AgnParams` defaults are the MAP of a fit to
data** -- X-ray AGN in Legacy Survey hosts at 0.2 < z < 0.5 (ggah_cal's
first AGN fit: six flux-limited samples, F(0.2-2.3 keV) > 2.5e-14, in three
bins of intrinsic 2-10 keV luminosity, their n_bar, w(theta), w_p and Delta
Sigma, and the luminosity function of all AGN in the same bins; 70 points),
fitted on 1.1.0.dev1's galaxies: chi2 103.2 for 62 dof. They replace the MAP
of a fit to a synthetic vector (0.8.7-1.1.0.dev1).

| | `mu_bh` | `al_bh` | `sig_bh` | `log10_lstar` | `delta1` | `delta2` | `log10_ferdf` | `f_duty_sat` |
|---|---|---|---|---|---|---|---|---|
| 1.1.0.dev2 | 7.954 | 0.842 | 0.280 | -0.798 | 0.232 | 3.749 | -1.640 | 0.296 |
| 0.8.7-1.1.0.dev1 | 7.561 | 0.974 | 0.086 | -0.981 | 0.198 | 2.376 | -1.000 | 0.052 |

- The data constrain `al_bh` (0.82 +- 0.07 in the posterior), `log10_ferdf`
  (-1.64 +- 0.19) and `f_duty_sat` (0.33 +- 0.16); the other five stay within
  one standard deviation of their Gaussian priors, the published values.
- What it moves, on the 1.1.0 galaxies at z = 0.135 and L_X > 1e42:
  satellites are 13.4% of the AGN (2.2%), b_eff 0.918 against 0.789 for
  centrals alone (0.925, 0.904). Omega_BH at z = 0 is 3.57e-6, 0.80 of
  Fukugita & Peebles (2004) as a share of Omega_b, against 9.22e-7 (0.21);
  the satellites add 50% of it.
- Through the feedback budget (Soltan channel, E_AGN of every black hole):
  E_AGN/E_SN is 2.42 at 1e11 Msun/h and 0.99 at 1e15 (0.49, 0.42), and the
  two channels reach 3.59 times the binding energy (1.30). On the census's
  chain at z = 0 the hot gas falls from 26.6% to 23.2% of Omega_b and the
  ejected gas rises from 20.6% to 24.0%; S(k) with the ejected shell is 0.964
  at k = 1 h/Mpc and 0.781 at k = 10 (0.969, 0.784). The joint gas fits run
  with feedback off and do not see it.
- Tests that pinned numbers at the old defaults are re-measured.

**Changed: `GalaxyParams.fc` is bounded by one, (0.1, 3) -> (0.1, 1), and its
kind is definitional.** `fc` is the high-mass limit of the zumandelbaum
central occupation, a completeness, and a mean number of centrals cannot
exceed one; the (0.1, 3) box was Zu & Mandelbaum's prior on their own `f_c`,
a satellite concentration ratio. Every other central amplitude in the
registry was already at most one. The default, 0.874, is inside the new box,
so the 1.1.0.dev1 MAP is unchanged and no default moves; ggah_cal's
`PARAM_BOX` follows.

**Added: the galaxy registries of layer 3 are documented** on a docs page,
`layer3_galaxies`, and its notebook: the occupation models besides
`zumandelbaum15`, the two conditional luminosity functions, the stellar-mass
relations written forwards and the calibration tables. It replaces Appendix A
of the technical paper. The supernova constants of `energetics` (`e_SN`, `R`,
`eps_sn`) now cite their sources; no value changes.

## 1.1.0.dev1 (unreleased)

For the joint tSZ + X-ray fit of the hot gas: two bugs fixed, the published DPM
parameter sets removed, and the gas defaults calibrated on observations.
**Breaking:** `dpm_model_params` and `DPM_MODELS` are gone, and `DpmParams()`
no longer returns the same numbers; nor does `GalaxyParams()`, refitted on
sum_stat 0.6.0. Every other addition defaults to the shipped behaviour.

- **Removed: the three published DPM parameter sets** (`dpm_model_params`,
  `DPM_MODELS`). The DPM *form* (Oppenheimer et al. 2025) stays; its paper's
  Models 1-3 are tuned to one sample of low-mass systems and are no longer a
  default, a base or a benchmark anywhere. A caller that used them passes a
  `DpmParams` of its own.
- **Changed: `DpmParams()` defaults are an observational calibration**, the
  posterior mean of every parameter but `aperture` fitted to X-COP density,
  pressure, temperature, Fe and gas-fraction measurements, Arnaud et al.
  (2010), the Planck Y-M relation, group and cluster gas fractions and
  temperatures, and L_X from galaxy haloes to clusters (ggah_cal
  `scripts/47_gas_prior_from_observations.py`), with every effective Eq. 5
  slope inside its physical limits and the gas within the cosmic baryon share
  over 1e10-1e16 Msun/h as one-sided walls, and one hydrostatic mass bias on
  the hydrostatic-mass targets (1-b = 0.70 +- 0.02). chi2 178 over 83
  measurements at the mean, against 73 with neither constraint nor bias; the
  budget is exceeded only at 10^16 Msun/h (1.03 of the cosmic share). At the
  defaults kT(0.3 R_Delta) is 4.1 keV at 10^15 Msun/h and the gas fraction
  within R_Delta rises from 0.33 to 0.67 of the cosmic share over 10^12-10^15;
  in groups and clusters the pressure peaks at 0.03-0.04 R500c and falls
  inward.
- **Changed (1.1.0.dev1): the `zumandelbaum` iHOD defaults are refitted on sum_stat 0.6.0**
  (`GalaxyParams`, `DEFAULTS["zumandelbaum15"]` and both `zumandelbaum16`
  colours, through `occupation._ZU15_LS10`). sum_stat 0.6.0 re-measured the
  LS10 products: its survey area raises every n_bar by 11-12 per cent and its
  jackknife makes the w_p errors 0.2-0.7 times smaller. Against them the 0.8.5
  defaults give chi2 = 445 for 105 dof (17.98 on the old products with this
  code, so the code is not what moved). The new values are the MAP of ggah_cal
  `massbins_zu15_gt10.5_nbar-wp`, n_bar + w_p of five bins, 10.6-12.0 log10
  Msun, 0.05 < z < 0.18, from the old MAP: chi2 = 152.91 for 105 dof, n_bar of
  every bin to 1.3 per cent. Rounded to three decimals: lg_m1h 12.289,
  lg_m0star 10.331, beta 0.765, delta 0.781, gamma 0.496, sigma_lnmstar
  0.538, eta -0.125, fc 0.874, bsat 12.53, beta_sat 0.856, bcut 0.750,
  beta_cut 0.669, alpha_sat 1.083; threshold 10.157 as before. In units of the
  new Laplace errors the largest moves are bcut (-3.8 sigma) and bsat and
  alpha_sat (+1.9). The 0.8.5 values are `occupation.ZU15_LS10_085`; the
  quenching defaults stay Paper III's.

- **Fixed: `hankel` on a spectrum that changes sign.** The log-cubic
  interpolation floored non-positive nodes at `peak * 1e-300` and overshot the
  690-e-fold step: on a pressure profile with a central depression
  (`alpha_in_p < 0`), whose `P_gy` goes negative at high k, `w(1.9')` came out
  as -6.0e3 in float64 against a brute-force 4.1e-7 (float32 survived on its
  smaller floor). Queries whose cubic stencil touches a non-positive node now
  take the cubic of the value (`transforms._signed_fallback`), good to 6e-4
  against a closed-form sign-changing pair on `DEFAULT_WTHETA_ELL`. A positive
  spectrum is unchanged bit for bit.
- **Added: the five other DPM Eq. 5 mass slopes**, `alpha_{in,tr,out}_n_var`
  and `alpha_{in,tr}_p_var`, beside `alpha_out_var`: each shape parameter of
  the density and pressure profiles may now run linearly in lg M12.
- **Fixed: `limber.c_ell` on a spectrum that changes sign**, the same defect
  as `hankel`'s one step earlier: `log P` interpolated through the floor. An
  X-ray emissivity whose temperature rises outward through the steep low-T
  part of Lambda(T) is hollow, its cross power spectrum goes negative at high
  k, and ggah_cal's galaxy x X-ray `w(theta)` came out at +-1e14. It now takes
  `_signed_fallback` too; a closed-form test with a sign change past one
  multipole fails on 1.0.0 and passes here.
- **Added: `DpmParams.log10_conc_ratio` and `log10_conc_ratio_var`** (default
  0): the gas scale radius against the halo's, `c_gas = c(M,z)
  10^(r + r_var lg M12)`. Observed cluster pressure profiles have
  `c500 ~ 1.2`, about a quarter of the halo's; with the gas pinned to the
  dark matter's scale radius a calibration on observations railed nine
  parameters faking it. The six slope-variation boxes are widened to +-2 per
  dex for the same calibration.
- **Added: `make_cooling("apec_wide")`** (`ApecCoolingWide`, built by
  `python -m ggah_mod.sectors.cooling --wide`): the shipped 0.5-2 keV table's
  nodes plus 22 below 0.08 keV, so identical above 0.088 keV and following APEC
  below instead of clamping. The clamp overstated Lambda by 8, 480 and 1e8
  times at 0.06, 0.04 and 0.02 keV.
- **Added: `HotGasDPM(scatter="isobaric")`**, the published DPM's log-normal of
  density at the local pressure, summed by Gauss-Hermite in the X-ray
  emissivity and its emission-weighted temperature. Pressure, density and so
  y and the gas mass are untouched; with Lambda constant it is the shipped
  `"constant"` boost, at sigma = 0 the unscattered emissivity.


- **The BAO sound horizon.**
  - `sound_horizon(z, cosmo)` integrates $r_s(z)$ exactly over the package's own
    $E(z)$; given CLASS's $z_d$ it is CLASS's `rs_d` to $1\times10^{-7}$.
  - `z_drag(cosmo)` is a cubic fit to CLASS 3.3.4's drag redshift, accurate to 0.017
    on held-out points and 0.029 at the box's corners; it is calibrated by
    `tools/calibrate_zdrag.py` over the `emu_pk` box with $T_{\rm CMB}\pm1\%$.
  - `r_drag(cosmo)` combines the two, in $h^{-1}$Mpc, and is differentiable in every
    parameter. In flat cosmologies it is CLASS's `rs_d` to $4.5\times10^{-6}$.
  - All three are in `ggah_mod.cosmology` (new module `ggah_mod.cosmology.drag`).
  - `r_drag` refuses cosmologies outside the calibration box, and those where dark
    energy is more than $10^{-3}$ of the density at the drag epoch.
  - The BBN assumptions behind the helium fraction are recorded with the
    coefficients (`_zdrag_coefficients.BBN`) and guarded by a slow test.
- The cobaya theory provides `rdrag`, in Mpc, which is what cobaya's BAO
  likelihoods (`bao.desi_dr2` and the rest) request.
- The `ClassPk.SBBN_FILE` comment now gives the measured agreement of the 2017 and
  2025 BBN tables, $1.2\times10^{-4}$ in $Y_{\rm He}$; it said $4\times10^{-4}$.

- **Fixed: wrong arctangents on jaxlib 0.10.** jaxlib 0.10.2, the newest that
  supports Python 3.11, miscompiles `jnp.arctan` on a CPU with vector
  instructions: from 64 elements on, half the outputs come back zero and most of
  the rest are wrong, and inside a fused kernel it fails on a dozen. The
  Hernquist $\Sigma$ and $\Delta\Sigma$ came out negative, off by up to $10^3$;
  the NFW and BMO lensing kernels (`_nfw_f_of_x`, `_bmo_ff`, `_m_bmo_dl`), the
  CLF faint-end slope (`alpha_faint_cacciato09`) and the AGN
  `compton_thick_fraction` call the same primitive. All seven call sites now use
  `numerics.arctan`, built from `arcsin` and `arccos` and equal to numpy's to
  round-off in value and gradient; `tests/test_numerics.py` refuses `jnp.arctan`
  anywhere in the package. On jaxlib 0.11 nothing changes beyond round-off.

## 1.0.0 (2026-09-29)

The first public release.

- **Six layers**: the cosmology (`ggah_mod.cosmology`), the haloes
  (`ggah_mod.halos`), the tracers (`ggah_mod.sectors`), the power spectra of
  pairs of tracers (`ggah_mod.spectra`), the projected observables
  (`ggah_mod.observables`) and their covariances (`ggah_mod.covariance`), with
  adapters in `ggah_mod.interfaces`.
- **Two flavours** of one model, `ACCURATE` (CLASS or CAMB) and
  `DIFFERENTIABLE` (the `emu_pk` emulator, differentiable end to end), with
  `DIFFERENTIABLE_COARSE`.
- **Documentation** at <https://ggah-mod.readthedocs.io> for layers 1 and 2: an
  overview, one page and one executed notebook per layer, and their API.
  Layers 3 to 6 and the interfaces are released as code and are work in
  progress: importing them emits a `ggah_mod.WorkInProgressWarning` once.
- Requires `emu_pk >= 2.0.1`, which restates this package's neutrino
  convention. The `reference` extra installs CLASS 3.3 (`classy >=3.3.4,<3.4`),
  the version every accurate-path measurement was made with.
- **Installation from PyPI**, `pip install ggah_mod`, with the extras
  `reference`, `backends`, `cobaya`, `tables`, `dev` and `docs`.
- Docstring corrections in layers 1 and 2: the enclosed-mass formula of
  `profiles.ejected_mass_within` restored, and statements that had gone stale
  about the `emu_pk` curvature axis and the number of multiplicity functions
  corrected.

Known limitations:

- `emu_pk` is scored for $k \ge 10^{-3}\,h\,{\rm Mpc}^{-1}$ while the
  `DIFFERENTIABLE` grid starts at $10^{-4}$; in that decade the transfer function
  recovered from its $P_{\rm cb}$ is not monotone, at the $2\times10^{-3}$ level.
  The test that checks it is marked as an expected failure until the emulator's
  range covers it.
- 0.9.8 raised the `ACCURATE` flavour's CLASS precision while `emu_pk` reproduces
  CLASS at its defaults, so the flavours differ by that precision's error. Twelve
  rows of the parity budget between them, measured before, are marked as
  expected failures until they are re-measured.
