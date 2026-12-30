# Comparison with other halo codes

This page compares `ggah_mod` 1.8.1 with the codes that compute the same halo quantities, feature by feature and, for halox, number by number.
The first section compares it with halox 2.1.1, the JAX halo library closest to its layer 2.
The second lists what we found reading the halox source.
The third gives the accuracy and timing we measured for both codes against Colossus.
The fourth places `ggah_mod` among twenty-five other codes.

## `ggah_mod` and halox

halox ({cite:t}`Keruzore_2025arXiv250922478K`, [repository](https://github.com/fkeruzore/halox)) computes halo properties and the halo mass function in JAX, on top of jax-cosmo.
Its paper describes version 1.0 (September 2025); the comparison is to version 2.1.1 (6 May 2026), read from its source.
The two codes overlap in `ggah_mod`'s layer 2.
halox covers no part of layers 3 to 6.

| | `ggah_mod` 1.8.1 | halox 2.1.1 |
|---|---|---|
| Language, differentiation | JAX; `jit`, `grad`, `vmap` end to end in the `DIFFERENTIABLE` flavour | JAX; `jit`, `grad`, `vmap` on every function |
| Linear spectrum | CLASS or CAMB (`ACCURATE`), the `emu_pk` emulator (`DIFFERENTIABLE`) | jax-cosmo's {cite:t}`EisensteinHu_1998ApJ...496..605E` fit with wiggles, multiplied by $1/1.003$ to match Colossus |
| Amplitude | $\ln 10^{10}A_s$ in; $\sigma_8$ and $S_8$ out | $\sigma_8$ in |
| Neutrinos, radiation | three massive states in CLASS's convention; cold and total matter kept apart | none; none |
| Dark energy, curvature | $w_0w_a$, $\Omega_k$ | $w_0w_a$, $\Omega_k$ (jax-cosmo) |
| $\sigma(M)$ | top-hat variance of the cold spectrum, with $\rho_{\rm cold}$ | top-hat variance of the total spectrum, trapezoid on $5\,000$ $k$ from $10^{-5}$ to $10^2\,h\,{\rm Mpc}^{-1}$; or an MLP emulator (three hidden layers of 64) trained on $\log_{10}M \in [11, 16]$, $z \in [0, 5]$, $\Omega_b \in [0.01, 0.08]$, $\Omega_c \in [0.085, 0.5]$, $\sigma_8 \in [0.6, 1]$, $h \in [0.4, 1]$, $n_s \in [0.8, 1.1]$ |
| Mass function | eighteen multiplicity functions (`press74` to `yung25`) and the `tinker08_csst` recalibration | `tinker08` |
| Linear bias | six fits, paired with their mass functions | `tinker10` |
| Beyond-linear bias | the $\beta_{\rm NL}$ table | none |
| Concentration | `duffy08`, `dutton14`, `klypin16`, `bhattacharya13`, `diemer19`, `seppi21`, and the scatter distribution of {cite:t}`SeppiComparatNandra_2021A&A...652A.155S` | `duffy08` (200c), `prada12`, `klypin11` ({cite:t}`KlypinTrujillo-GomezPrimack_2011ApJ...740..102K`; virial, $z=0$ only), `child18all`, `child18relaxed` |
| Mass definitions | any $\Delta_c$, $\Delta_m$, virial; NFW conversion between them | any $\Delta_c$, $\Delta_m$ through a conversion of the overdensity; no virial; NFW conversion by an L-BFGS-B fit per halo |
| Profiles | NFW, Einasto, gNFW, truncated NFW ([Baltz, Marshall & Oguri 2009](https://arxiv.org/abs/0705.0682), and a sharp truncation), satellite and ejected-gas profiles | NFW, Einasto |
| Profile quantities | $\rho$, $M(<r)$, $\Sigma$, $\Delta\Sigma$, $u(k\vert M)$ | $\rho$, $M(<r)$, $\Phi$, $v_c$, $\sigma_r$ (NFW only), $\Sigma$ (NFW only) |
| Accretion | the accretion rate of {cite:t}`BeraDiemer_2026arXiv260609997B`; Diffmah histories | none |
| Tracers | galaxies, AGN, hot and cold gas, intracluster light, intrinsic alignments | none |
| Power spectra, projections, covariance | layers 4 to 6 | none |
| Inference | score compression, blinding, NUTS; a cobaya `Theory` | none |
| Validation | the parity budget against CLASS and CAMB, the `ggah_mod_benchmark` comparison with CCL, cobaya and cloelib | tests against Colossus, gala and astropy at seven $(M,z)$ points and two cosmologies, to $2\%$ ($dn/d\ln M$), $1\%$ ($\sigma$, profiles) and $0.5\%$ (bias); $100\%$ line coverage |
| Licence | MIT | MIT |

halox has three profile quantities `ggah_mod` lacks: the potential, the circular velocity and the radial velocity dispersion as functions of radius.
`ggah_mod` has the velocity dispersion only averaged within $r_\Delta$, $K(c) = \langle\sigma_r^2\rangle/V_\Delta^2$ (`sectors.kinematics.dispersion_factor`).

## Findings from the halox source

We read the source of halox 2.1.1.
Five findings bear on its use.

- **The NFW velocity dispersion is not the Jeans solution.**
  `NFWHalo.velocity_dispersion` returns $\sigma_r^2/V_\Delta^2 = m(c)\,m(x)/[x^3(1+x)^2]$, with $m(y) = \ln(1+y) - y/(1+y)$ and $x = r/r_s$.
  The isotropic Jeans solution for an NFW halo is $\sigma_r^2/V_\Delta^2 = [c/m(c)]\,x(1+x)^2\int_x^\infty m(y)\,y^{-3}(1+y)^{-2}\,dy$, given in closed form by {cite:t}`LokasMamon_2001MNRAS.321..155L` (Eq. 14).
  For $c = 4$ the ratio of the two $\sigma_r$ runs from $3.2$ at $x = 0.1$ to $0.29$ at $x = 1$ and $0.007$ at $x = 10$; for $c = 10$, from $3.7$ to $0.34$ and $0.008$.
  Its test compares the function with the same expression typed again, so it passes.
- **Tinker08 is interpolated linearly in $\Delta$.**
  `_tinker08_parameters` interpolates Table 2 of {cite:t}`TinkerKravtsovKlypin_2008ApJ...688..709T` with `jnp.interp` in $\Delta_m$, although its comment says "log space", and holds the end values outside $200 \le \Delta_m \le 3\,200$.
- **Duffy08 takes masses in $M_\odot$.**
  Every other function takes $h^{-1}M_\odot$; `cm.duffy08` takes $M_\odot$, as its docstring warns.
- **Two collapse thresholds.**
  `tinker10_bias` computes the peak height with $\delta_c = 1.68647$ and evaluates the fit with $\delta_c = 1.686$.
- **The cosmology lacks neutrinos and radiation.**
  jax-cosmo has neither, and halox takes $\sigma_8$ as an input.
  A cosmology with massive neutrinos therefore enters with them in the cold dark matter.

## Accuracy and timing

We measured both codes against Colossus 1.4.2, halox's own validation reference, with `ggah_mod_benchmark` (`scripts/64_halox_accuracy.py` and `scripts/65_halox_timing.py`), in small CPU jobs on the Dahu cluster.
Each code runs at its defaults, with $\sigma_8$ for halox and Colossus taken from CLASS at the case's $\ln 10^{10}A_s$.
Three comparisons separate the spectrum from the fitting functions.
In the *native* one, each code uses its own spectrum.
In the *shared-spectrum* one, Colossus runs on `ggah_mod`'s CLASS spectrum.
In the *shared-$\sigma$* one, halox's fitting functions run on `ggah_mod`'s $\sigma(M)$, through halox's `emu=` argument.
The timings use halox's own benchmark grid ($256$ masses from $10^{13}$ to $10^{15}\,h^{-1}M_\odot$ by $256$ redshifts from 0 to 1, Tinker08 at 200c, FP64), on one pinned core with one thread.

<!-- halox-results-start -->
*Pending: the Dahu jobs 1199368 to 1199375 (December 2026). `scripts/91_halox_page.py` in `ggah_mod_benchmark` writes this block from `results/halox_*.json`.*
<!-- halox-results-end -->

## Other codes

The table places `ggah_mod` among the halo-model, halo-property and emulator codes, including those halox cites.
"AD" means automatic differentiation.
Versions are those installed in the development environment where one is given.

| Code | Language, AD | Spectrum | Mass function, bias, concentration | Profiles, tracers | Spectra, projections, covariance |
|---|---|---|---|---|---|
| `ggah_mod` 1.8.1 | JAX, AD | CLASS, CAMB, `emu_pk` | 18 + 1, 6, 6 | NFW, Einasto, gNFW, truncated; galaxies, AGN, hot and cold gas, ICL, IA | any pair, RSD; Limber, non-Limber, $w_p$, $\xi$; Gaussian, SSC, trispectrum |
| [halox](https://github.com/fkeruzore/halox) 2.1.1 | JAX, AD | jax-cosmo EH | 1, 1, 5 | NFW, Einasto | none |
| [hmfast](https://github.com/hmfast/hmfast) 0.2.0 | JAX, AD | neural emulators | not documented | NFW; HOD galaxies, tSZ, kSZ, CIB, lensing | $P(k)$, $C_\ell$, bispectra, trispectra, covariances |
| [class_sz](https://github.com/CLASS-SZ/class_sz) ([Bolliet et al. 2025](https://arxiv.org/abs/2507.07346)) | C, Python; JAX through classy_szfast | CLASS, CosmoPower | several | pressure, density, HOD, CIB | tSZ, kSZ, lensing, galaxies; bispectra, covariances |
| [classy_szlite](https://github.com/CLASS-SZ/classy_szlite) | JAX, AD | CosmoPower | not documented | Arnaud et al. (2010) pressure | tSZ $C_\ell^{yy}$ |
| [Colossus](https://bdiemer.bitbucket.io/colossus/) 1.4.2 ({cite:t}`Diemer_2018ApJS..239...35D`) | Python | EH98, or a table | 22, 8, 14 | NFW, Einasto, DK14, Diemer 2022 and others; splashback | none |
| [CCL](https://github.com/LSSTDESC/CCL) 3.3.6 ({cite:t}`ChisariAlonsoKrause_2019ApJS..242....2C`) | C, Python | CAMB, CLASS, EH, emulators | 11, 4, 7 | NFW, Einasto, Hernquist, GNFW pressure, HOD, CIB | halo-model $P(k)$, $C_\ell$; trispectra, SSC, cNG |
| [hmf](https://github.com/halomod/hmf) 3.7.2 and [halomod](https://github.com/halomod/halomod) 2.2.3 ({cite:t}`MurrayDiemerChen_2021A&C....3600487M`) | Python | CAMB, EH, BBKS | 28, 13, 9 | 13 profiles, 13 HODs, halo exclusion, WDM | $\xi$, $w_p$, angular correlation, cross-correlations |
| [halotools](https://github.com/astropy/halotools) 0.9.5 ([Hearin et al. 2017](https://arxiv.org/abs/1606.04106)) | Python, Cython | from a simulation | from a simulation | HOD, CLF, SHAM, assembly bias, IA on halo catalogues | mock $\xi$, $w_p$, $\Delta\Sigma$ |
| [pyhalomodel](https://github.com/alexander-mead/pyhalomodel) 1.0.2 ({cite:t}`AsgariMeadHeymans_2023OJAp....6E..39A`) | Python | input | a few | NFW, HOD | halo-model $P(k)$ |
| [HMcode](https://github.com/alexander-mead/HMcode) ({cite:t}`MeadBriedenTroster_2021MNRAS.502.1401M`) | Fortran, in CAMB | CAMB | fixed | baryonic feedback | non-linear matter $P(k)$ |
| [hmvec](https://github.com/simonsobs/hmvec) | Python | CAMB | a few | NFW, Battaglia et al. electron density, HOD | 3-D $P(k)$; tSZ, shear, galaxy-galaxy and CMB lensing $C_\ell$ |
| [jax-cosmo](https://github.com/DifferentiableUniverseInitiative/jax_cosmo) 0.1.0 ({cite:t}`CampagneLanusseZuntz_2023OJAp....6E..15C`) | JAX, AD | EH, halofit | none | none | Limber $C_\ell$, Gaussian covariance |
| [CosmoPower-JAX](https://github.com/dpiras/cosmopower-jax) ({cite:t}`PirasSpurioMancini_2023OJAp....6E..20P`) | JAX, AD | neural emulators | none | none | linear and non-linear $P(k)$, CMB $C_\ell$ |
| DISCO-DJ: [DISCO-EB](https://github.com/ohahn/DISCO-EB) ({cite:t}`HahnListPorqueres_2024JCAP...06..063H`) and its particle-mesh code ([List et al. 2025](https://arxiv.org/abs/2510.05206)) | JAX, AD | Einstein–Boltzmann solver | none | none | linear spectra; LPT and PM fields |
| [baccoemu](https://bitbucket.org/rangulo/baccoemu) 2.3.0 ({cite:t}`AricoAnguloZennaro_2021arXiv210414568A`) | Python, neural | emulated | none | baryonic boost, Lagrangian bias | linear, non-linear and biased-tracer $P(k)$ |
| [aemulusnu_hmf](https://github.com/DelonShen/aemulusnu_hmf) 1.0 ([Shen et al. 2025](https://arxiv.org/abs/2410.00913)) | Python | from $A_s$ | Gaussian-process emulator of the fit's parameters in $w\nu$CDM, at $M_{\rm 200cb}$, $z \le 2$ | none | none |
| Dark Emulator ({cite:t}`NishimichiTakadaTakahashi_2019ApJ...884...29N`) | Python | emulated | emulated mass function and halo clustering | none | halo-matter, halo-halo correlations |
| {cite:t}`BuismanListHahn_2026OJAp....9E....B` | neural network on fields | initial fields | field-level mass function | none | none |
| [Diffmah](https://github.com/ArgonneCPAC/diffmah) ({cite:t}`HearinChaves-MonteroBecker_2021OJAp....4E...7H`), [Diffprof](https://github.com/BaryonPasters/diffprof), [Diffstar](https://github.com/ArgonneCPAC/diffstar), DiffstarPop, [DSPS](https://github.com/ArgonneCPAC/dsps), Diffsky ([Beltz-Mohrmann et al. 2026](https://arxiv.org/abs/2612.09353)) | JAX, AD | none | concentration histories (Diffprof) | accretion histories, star-formation histories, SEDs, mock catalogues | none |
| SHAMNet ([Hearin et al. 2022](https://arxiv.org/abs/2112.08423)) | JAX, AD | none | none | abundance matching | none |
| [picasso](https://github.com/fkeruzore/picasso) ({cite:t}`KeruzoreBleemFrontiere_2024OJAp....7E.116K`) | JAX, Flax, AD | none | none | intracluster gas painted on gravity-only haloes | none |
| BCemu ({cite:t}`GiriSchneider_2021JCAP...12..046G`), [BaryonForge](https://github.com/DhayaaAnbajagane/BaryonForge) ({cite:t}`AnbajaganePandeyChang_2024OJAp....7E.108A`) | Python | input | none | baryonification | baryonic suppression of $P(k)$; maps |
| DiffHOD ([Horowitz et al. 2022](https://arxiv.org/abs/2211.03852)), [diffHOD-IA](https://github.com/snehjp2/diffHOD-IA) | TensorFlow; JAX | none | none | HOD on halo catalogues, IA | catalogue $P(k)$ |
| bihalofit-JAX ([Roskill & Zennaro 2026](https://arxiv.org/abs/2611.18281)) | JAX, AD | input | none | none | non-linear matter bispectrum, projections |

Three codes besides `ggah_mod` compute a halo model differentiably: hmfast, classy_szlite (tSZ only) and, through classy_szfast, class_sz.
None of them documents its mass function, bias and concentration choices, nor a spectrum with massive neutrinos on the differentiable path.
CCL and halomod carry the widest choice of halo models, without differentiation.
