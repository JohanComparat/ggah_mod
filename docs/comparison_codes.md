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
- **The docstring of Duffy08 asks for $M_\odot$; its pivot is in $h^{-1}M_\odot$.**
  Every other function takes $h^{-1}M_\odot$; the docstring of `cm.duffy08` asks for $M_\odot$, and the code divides by $M_0 = 2\times10^{12}$.
  The pivot of {cite:t}`DuffySchayeKay_2008MNRAS.390L..64D` is $2\times10^{12}\,h^{-1}M_\odot$ (their Eq. 4 and Table 1).
  Called as documented, the function therefore returns $h^{0.084}$ times the published concentration, $3.3\%$ below it at $h = 0.6736$, at every mass and redshift (the `duffy08` row of the concentration table below).
  Called with masses in $h^{-1}M_\odot$, it returns the published relation; this is how halox's own test calls it, and it agrees there with Colossus.
  This comparison followed the docstring, and the point is reported on halox's issue tracker.
- **Two collapse thresholds.**
  `tinker10_bias` computes the peak height with $\delta_c = 1.68647$ and evaluates the fit with $\delta_c = 1.686$.
- **The cosmology lacks neutrinos and radiation.**
  jax-cosmo has neither, and halox takes $\sigma_8$ as an input.
  A cosmology with massive neutrinos therefore enters with them in the cold dark matter.

## Accuracy and timing

We measured both codes against Colossus 1.4.0, halox's own validation reference, with `ggah_mod_benchmark` (`scripts/64_halox_accuracy.py` and `scripts/65_halox_timing.py`), in small CPU jobs on the Dahu cluster.
Each code runs at its defaults, with $\sigma_8$ for halox and Colossus taken from CLASS at the case's $\ln 10^{10}A_s$.
Three comparisons separate the spectrum from the fitting functions.
In the *native* one, each code uses its own spectrum.
In the *shared-spectrum* one, Colossus runs on `ggah_mod`'s CLASS spectrum.
In the *shared-$\sigma$* one, halox's fitting functions run on `ggah_mod`'s $\sigma(M)$, through halox's `emu=` argument.
The timings use halox's own benchmark grid ($256$ masses from $10^{13}$ to $10^{15}\,h^{-1}M_\odot$ by $256$ redshifts from 0 to 1, Tinker08 at 200c, FP64), on one pinned core with one thread.

<!-- halox-results-start -->
### $\sigma(M)$, mass function and bias

Table A gives the largest fractional difference at the massless fiducial, at 200c, over $z = 0$, $0.5$, $1$ and $2$, in three mass ranges [$h^{-1}M_\odot$].
The last two columns give the largest over the eight massless cosmologies, and at the fiducial with $\Sigma m_\nu = 0.06$ eV, over all masses.

| Quantity | Pair | $10^{11}$–$10^{13}$ | $10^{13}$–$10^{14.5}$ | $10^{14.5}$–$10^{15.5}$ | 8 cosmologies | with $\nu$ |
|---|---|---|---|---|---|---|
| $dn/dM$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | $5.0\times10^{-4}$ | $4.0\times10^{-3}$ | $1.5\times10^{-2}$ | $2.8\times10^{-2}$ | $4.1\times10^{-3}$ |
| $dn/dM$ | halox / Colossus (both EH) | $1.5\times10^{-3}$ | $9.0\times10^{-3}$ | $1.0\times10^{-1}$ | $2.0\times10^{-1}$ | $1.1\times10^{-1}$ |
| $dn/dM$ | halox / `ggah_mod` CLASS | $2.2\times10^{-2}$ | $4.4\times10^{-2}$ | $4.2\times10^{-1}$ | $1.1\times10^{0}$ | $2.1\times10^{-1}$ |
| $dn/dM$ | halox emulated / halox | $1.3\times10^{-2}$ | $1.5\times10^{-2}$ | $2.1\times10^{-1}$ | $9.6\times10^{-1}$ | $2.2\times10^{-1}$ |
| $dn/dM$ | halox on `ggah_mod`'s $\sigma$ / `ggah_mod` | $1.5\times10^{-2}$ | $3.2\times10^{-2}$ | $8.7\times10^{-2}$ | $1.3\times10^{-1}$ | $9.1\times10^{-2}$ |
| $b(M)$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | $3.0\times10^{-4}$ | $5.9\times10^{-4}$ | $6.8\times10^{-4}$ | $8.1\times10^{-4}$ | $3.1\times10^{-4}$ |
| $b(M)$ | halox / Colossus (both EH) | $3.5\times10^{-4}$ | $8.9\times10^{-4}$ | $3.0\times10^{-3}$ | $4.0\times10^{-3}$ | $3.0\times10^{-3}$ |
| $b(M)$ | halox / `ggah_mod` CLASS | $1.1\times10^{-2}$ | $1.0\times10^{-2}$ | $6.9\times10^{-3}$ | $1.5\times10^{-2}$ | $2.0\times10^{-2}$ |
| $b(M)$ | halox emulated / halox | $2.8\times10^{-3}$ | $3.3\times10^{-3}$ | $6.4\times10^{-3}$ | $8.3\times10^{-2}$ | $6.3\times10^{-3}$ |
| $b(M)$ | halox on `ggah_mod`'s $\sigma$ / `ggah_mod` | $4.5\times10^{-4}$ | $5.4\times10^{-4}$ | $6.1\times10^{-4}$ | $6.3\times10^{-4}$ | $6.1\times10^{-4}$ |
| $\sigma(M)$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | $2.8\times10^{-4}$ | $3.1\times10^{-4}$ | $3.1\times10^{-4}$ | $4.0\times10^{-4}$ | $1.6\times10^{-4}$ |
| $\sigma(M)$ | halox / Colossus (both EH) | $2.3\times10^{-4}$ | $4.7\times10^{-4}$ | $1.3\times10^{-3}$ | $1.8\times10^{-3}$ | $1.3\times10^{-3}$ |
| $\sigma(M)$ | halox / `ggah_mod` CLASS | $5.7\times10^{-3}$ | $4.9\times10^{-3}$ | $3.5\times10^{-3}$ | $9.1\times10^{-3}$ | $1.0\times10^{-2}$ |
| $\sigma(M)$ | halox emulated / halox | $2.2\times10^{-3}$ | $1.8\times10^{-3}$ | $2.7\times10^{-3}$ | $3.4\times10^{-2}$ | $2.7\times10^{-3}$ |

Table B gives the largest fractional difference over all masses at the fiducial, by mass definition and redshift.

| Quantity | Pair | Definition | $z=0$ | $0.5$ | $1$ | $2$ |
|---|---|---|---|---|---|---|
| $dn/dM$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | 200c | $5.5\times10^{-3}$ | $5.5\times10^{-3}$ | $7.9\times10^{-3}$ | $1.5\times10^{-2}$ |
| $dn/dM$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | 200m | $4.4\times10^{-3}$ | $5.1\times10^{-3}$ | $7.6\times10^{-3}$ | $1.5\times10^{-2}$ |
| $dn/dM$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | 500c | $7.3\times10^{-3}$ | $6.8\times10^{-3}$ | $9.5\times10^{-3}$ | $1.8\times10^{-2}$ |
| $dn/dM$ | halox / Colossus (both EH) | 200c | $2.3\times10^{-2}$ | $3.0\times10^{-2}$ | $5.6\times10^{-2}$ | $1.0\times10^{-1}$ |
| $dn/dM$ | halox / Colossus (both EH) | 200m | $1.9\times10^{-2}$ | $2.7\times10^{-2}$ | $4.9\times10^{-2}$ | $1.2\times10^{-1}$ |
| $dn/dM$ | halox / Colossus (both EH) | 500c | $3.2\times10^{-2}$ | $3.7\times10^{-2}$ | $6.0\times10^{-2}$ | $1.4\times10^{-1}$ |
| $dn/dM$ | halox / `ggah_mod` CLASS | 200c | $8.4\times10^{-2}$ | $1.1\times10^{-1}$ | $2.2\times10^{-1}$ | $4.2\times10^{-1}$ |
| $dn/dM$ | halox / `ggah_mod` CLASS | 200m | $5.0\times10^{-2}$ | $8.1\times10^{-2}$ | $1.4\times10^{-1}$ | $3.1\times10^{-1}$ |
| $dn/dM$ | halox / `ggah_mod` CLASS | 500c | $8.8\times10^{-2}$ | $1.4\times10^{-1}$ | $2.3\times10^{-1}$ | $5.9\times10^{-1}$ |
| $dn/dM$ | halox emulated / halox | 200c | $3.3\times10^{-2}$ | $2.5\times10^{-2}$ | $4.9\times10^{-2}$ | $2.1\times10^{-1}$ |
| $dn/dM$ | halox emulated / halox | 200m | $2.7\times10^{-2}$ | $2.3\times10^{-2}$ | $4.8\times10^{-2}$ | $2.1\times10^{-1}$ |
| $dn/dM$ | halox emulated / halox | 500c | $4.4\times10^{-2}$ | $3.0\times10^{-2}$ | $5.9\times10^{-2}$ | $2.5\times10^{-1}$ |
| $dn/dM$ | halox on `ggah_mod`'s $\sigma$ / `ggah_mod` | 200c | $2.4\times10^{-2}$ | $2.7\times10^{-2}$ | $6.8\times10^{-2}$ | $8.7\times10^{-2}$ |
| $dn/dM$ | halox on `ggah_mod`'s $\sigma$ / `ggah_mod` | 200m | $5.4\times10^{-3}$ | $5.4\times10^{-3}$ | $5.4\times10^{-3}$ | $5.4\times10^{-3}$ |
| $dn/dM$ | halox on `ggah_mod`'s $\sigma$ / `ggah_mod` | 500c | $8.6\times10^{-3}$ | $2.7\times10^{-2}$ | $4.7\times10^{-2}$ | $1.5\times10^{-1}$ |
| $b(M)$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | 200c | $6.8\times10^{-4}$ | $4.6\times10^{-4}$ | $4.3\times10^{-4}$ | $3.9\times10^{-4}$ |
| $b(M)$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | 200m | $6.7\times10^{-4}$ | $4.6\times10^{-4}$ | $4.3\times10^{-4}$ | $3.9\times10^{-4}$ |
| $b(M)$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | 500c | $7.0\times10^{-4}$ | $4.7\times10^{-4}$ | $4.3\times10^{-4}$ | $4.0\times10^{-4}$ |
| $b(M)$ | halox / Colossus (both EH) | 200c | $2.9\times10^{-3}$ | $2.4\times10^{-3}$ | $2.7\times10^{-3}$ | $3.0\times10^{-3}$ |
| $b(M)$ | halox / Colossus (both EH) | 200m | $2.9\times10^{-3}$ | $2.4\times10^{-3}$ | $2.7\times10^{-3}$ | $3.0\times10^{-3}$ |
| $b(M)$ | halox / Colossus (both EH) | 500c | $3.0\times10^{-3}$ | $2.4\times10^{-3}$ | $2.7\times10^{-3}$ | $3.0\times10^{-3}$ |
| $b(M)$ | halox / `ggah_mod` CLASS | 200c | $6.9\times10^{-3}$ | $7.4\times10^{-3}$ | $8.7\times10^{-3}$ | $1.1\times10^{-2}$ |
| $b(M)$ | halox / `ggah_mod` CLASS | 200m | $6.8\times10^{-3}$ | $7.3\times10^{-3}$ | $8.7\times10^{-3}$ | $1.1\times10^{-2}$ |
| $b(M)$ | halox / `ggah_mod` CLASS | 500c | $7.0\times10^{-3}$ | $7.7\times10^{-3}$ | $9.0\times10^{-3}$ | $1.1\times10^{-2}$ |
| $b(M)$ | halox emulated / halox | 200c | $4.3\times10^{-3}$ | $2.5\times10^{-3}$ | $3.3\times10^{-3}$ | $6.4\times10^{-3}$ |
| $b(M)$ | halox emulated / halox | 200m | $4.2\times10^{-3}$ | $2.4\times10^{-3}$ | $3.3\times10^{-3}$ | $6.4\times10^{-3}$ |
| $b(M)$ | halox emulated / halox | 500c | $4.4\times10^{-3}$ | $2.6\times10^{-3}$ | $3.4\times10^{-3}$ | $6.4\times10^{-3}$ |
| $b(M)$ | halox on `ggah_mod`'s $\sigma$ / `ggah_mod` | 200c | $6.1\times10^{-4}$ | $6.0\times10^{-4}$ | $5.7\times10^{-4}$ | $5.2\times10^{-4}$ |
| $b(M)$ | halox on `ggah_mod`'s $\sigma$ / `ggah_mod` | 200m | $6.0\times10^{-4}$ | $6.2\times10^{-4}$ | $6.3\times10^{-4}$ | $6.5\times10^{-4}$ |
| $b(M)$ | halox on `ggah_mod`'s $\sigma$ / `ggah_mod` | 500c | $6.2\times10^{-4}$ | $6.0\times10^{-4}$ | $5.7\times10^{-4}$ | $5.2\times10^{-4}$ |

### Concentration

The table gives the largest fractional difference from Colossus over $10^{11}$–$10^{15.5}\,h^{-1}M_\odot$ at the fiducial; a dash marks a relation the code does not have at that redshift.

| Relation | Code | $z=0$ | $0.5$ | $1$ | $2$ |
|---|---|---|---|---|---|
| `child18all` | halox | $1.5\times10^{-5}$ | $1.1\times10^{-4}$ | $6.5\times10^{-5}$ | $4.8\times10^{-5}$ |
| `child18relaxed` | halox | $1.2\times10^{-5}$ | $8.5\times10^{-5}$ | $5.0\times10^{-5}$ | $3.7\times10^{-5}$ |
| `duffy08` | `ggah_mod` | $2.2\times10^{-16}$ | $3.3\times10^{-16}$ | $4.4\times10^{-16}$ | $2.2\times10^{-16}$ |
| `duffy08` | halox | $3.3\times10^{-2}$ | $3.3\times10^{-2}$ | $3.3\times10^{-2}$ | $3.3\times10^{-2}$ |
| `klypin11` | halox | $0$ | – | – | – |
| `prada12` | halox | $8.7\times10^{-4}$ | $1.6\times10^{-3}$ | $3.4\times10^{-3}$ | $1.2\times10^{-2}$ |

### Profiles

The table gives the largest fractional difference from Colossus over $0.01$–$3\,r_\Delta$, three haloes ($10^{12}$, $c=8$, $z=0$; $10^{14}$, $c=5$, $z=0$; $10^{15}$, $c=4$, $z=1$) and two definitions (200c, 500c).
Colossus's $\Phi$ and $\sigma_r$ are quadratures of its density.
`ggah_mod` normalises its Einasto profile to the NFW $\rho_s$, so its row compares the shape.

| Quantity | halox | `ggah_mod` |
|---|---|---|
| NFW $\rho$ | $5.7\times10^{-12}$ | $2.8\times10^{-4}$ |
| NFW $M(<r)$ | $5.9\times10^{-12}$ | $2.8\times10^{-4}$ |
| NFW $\Sigma$ | $4.9\times10^{-12}$ | $2.4\times10^{-4}$ |
| NFW $\Delta\Sigma$ | – | $2.9\times10^{-4}$ |
| NFW $v_c$ | $3.8\times10^{-12}$ | – |
| NFW $\Phi$ | $2.9\times10^{-12}$ | – |
| NFW $\sigma_r$ | $6.0\times10^{0}$ | – |
| Einasto $\rho$ | $5.6\times10^{-12}$ | $1.0\times10^{0}$ |
| Einasto $\rho$, shape | $4.6\times10^{-12}$ | $1.6\times10^{-4}$ |
| Einasto $M(<r)$ | $5.8\times10^{-12}$ | – |

`ggah_mod`'s $K(c)$ agrees with the quadrature of Colossus's $\sigma_r$ to $7.1\times10^{-7}$.

### Mass definitions

The table gives the largest fractional difference from Colossus in the converted mass and concentration, over $10^{12}$–$10^{15}\,h^{-1}M_\odot$, $c = 4$ and $8$, $z = 0$ and $1$.

| Conversion | halox $M$ | halox $c$ | `ggah_mod` $M$ | `ggah_mod` $c$ |
|---|---|---|---|---|
| 200c → 200m | $1.3\times10^{-7}$ | $4.3\times10^{-8}$ | $1.5\times10^{-4}$ | $1.9\times10^{-4}$ |
| 200c → 500c | $9.0\times10^{-8}$ | $3.0\times10^{-8}$ | $9.0\times10^{-8}$ | $3.0\times10^{-8}$ |
| 200m → 200c | $9.4\times10^{-8}$ | $3.1\times10^{-8}$ | $1.7\times10^{-4}$ | $2.0\times10^{-4}$ |
| 500c → 200c | $1.2\times10^{-7}$ | $3.9\times10^{-8}$ | $1.2\times10^{-7}$ | $3.9\times10^{-8}$ |

### Gradients

The table gives the largest fractional difference between derivatives of $\ln(dn/d\ln M)$ at $10^{12}$, $10^{13}$, $10^{14}$ and $10^{15}\,h^{-1}M_\odot$, $z = 0.5$, 200c, at the massless fiducial.
`ggah_mod`'s derivatives in $(\Omega_m, \ln 10^{10}A_s)$ are carried to $(\Omega_m, \ln\sigma_8)$ with its own $\partial\ln\sigma_8$.

| Comparison | Largest difference |
|---|---|
| halox, `grad` / own differences, $\Omega_m$ | $5.5\times10^{-8}$ |
| halox, `grad` / own differences, $\ln\sigma_8$ | $8.4\times10^{-8}$ |
| halox emulated, `grad` / own differences, $\Omega_m$ | $5.8\times10^{-8}$ |
| halox emulated, `grad` / own differences, $\ln\sigma_8$ | $7.7\times10^{-8}$ |
| halox `grad` / Colossus differences, $\Omega_m$ | $5.3\times10^{-2}$ |
| halox `grad` / Colossus differences, $\ln\sigma_8$ | $1.8\times10^{-3}$ |
| `ggah_mod`, `grad` / own differences, $\Omega_m$ at fixed $A_s$ | $2.4\times10^{-7}$ |
| `ggah_mod`, `grad` / own differences, $\ln 10^{10}A_s$ | $2.3\times10^{-8}$ |
| `ggah_mod` `grad` / Colossus differences, $\Omega_m$ at fixed $\sigma_8$ | $1.2\times10^{-1}$ |
| `ggah_mod` `grad` / Colossus differences, $\ln\sigma_8$ | $6.3\times10^{-2}$ |
| `ggah_mod` / halox, both `grad`, $\Omega_m$ at fixed $\sigma_8$ | $6.1\times10^{-2}$ |
| `ggah_mod` / halox, both `grad`, $\ln\sigma_8$ | $6.5\times10^{-2}$ |

### Emulators

The table gives the largest fractional difference between each code's emulated and computed spectrum path, over 32 cosmologies of a Latin hypercube ($\Omega_m \in [0.26, 0.36]$, $\Omega_b \in [0.045, 0.055]$, $h \in [0.62, 0.78]$, $n_s \in [0.93, 1]$, $\ln 10^{10}A_s \in [2.9, 3.2]$, massless) and $10^{11}$–$10^{15.5}\,h^{-1}M_\odot$, at 200c.

| Quantity | Pair | $z=0$ | $1$ | $2$ | $3$ |
|---|---|---|---|---|---|
| $dn/dM$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | $8.7\times10^{-3}$ | $1.6\times10^{-2}$ | $2.9\times10^{-2}$ | – |
| $dn/dM$ | halox emulated / halox | $6.8\times10^{-2}$ | $1.0\times10^{-1}$ | $2.8\times10^{-1}$ | $3.9\times10^{-1}$ |
| $b(M)$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | $7.8\times10^{-4}$ | $6.5\times10^{-4}$ | $6.1\times10^{-4}$ | – |
| $b(M)$ | halox emulated / halox | $7.6\times10^{-3}$ | $5.6\times10^{-3}$ | $8.4\times10^{-3}$ | $7.7\times10^{-3}$ |
| $\sigma(M)$ | `ggah_mod` `emu_pk` / `ggah_mod` CLASS | $3.8\times10^{-4}$ | $2.9\times10^{-4}$ | $2.7\times10^{-4}$ | – |
| $\sigma(M)$ | halox emulated / halox | $4.5\times10^{-3}$ | $2.5\times10^{-3}$ | $3.6\times10^{-3}$ | $3.3\times10^{-3}$ |

### Timing

We ran every row in its own process on Intel(R) Xeon(R) Gold 5318Y CPU @ 2.10GHz (host load 0.48 before the run), one pinned core, one thread.
*Cold* is the first call, compilation (and any Boltzmann solve) included; *warm* is the minimum and the median of the calls after the warm-up.
Every JAX row except the first takes $\Omega_m$ as a traced argument, as an inference does, so XLA cannot fold the cosmology into constants.

| Row | Cold [s] | Warm min [s] | Warm median [s] | Peak memory [GB] |
|---|---|---|---|---|
| halox, analytic, 500 $k$, cosmology fixed (its paper's protocol) | 4.35 | 1.08 | 1.08 | 1.3 |
| halox, analytic, 500 $k$ | 5.29 | 1.07 | 1.08 | 1.4 |
| halox, analytic, $5\,000$ $k$ (its default) | 15.0 | 10.6 | 10.7 | 8.4 |
| halox, emulated $\sigma(M)$ | 1.18 | 0.212 | 0.213 | 0.66 |
| `ggah_mod` `DIFFERENTIABLE`, $\sigma(M)$ and $dn/dM$ alone | 3.00 | 1.37 | 1.38 | 1.7 |
| `ggah_mod` `DIFFERENTIABLE`, whole `HaloField` | 3.45 | 1.38 | 1.39 | 1.7 |
| `ggah_mod` `ACCURATE` (CLASS solve included) | 55.1 | 47.7 | 47.8 | 0.66 |
| Colossus, EH98 | 0.913 | 0.0410 | 0.0410 | 0.21 |
| CCL, EH | 0.174 | 0.167 | 0.167 | 0.21 |
| CCL, CAMB (solve included) | 2.01 | 1.38 | 1.38 | 0.19 |
| gradient in $\Omega_m$: halox, analytic | 27.7 | 7.58 | 7.75 | 7.7 |
| gradient in $\Omega_m$: halox, emulated | 4.89 | 0.509 | 0.513 | 1.2 |
| gradient in $\Omega_m$: `ggah_mod` `DIFFERENTIABLE` | 14.2 | 9.45 | 9.61 | 8.5 |
| NFW $\rho$ and $\Sigma$, $256$ haloes × $10^4$ radii: halox | 1.74 | 0.0508 | 0.0510 | 0.36 |
| NFW $\rho$ and $\Sigma$, $256$ haloes × $10^4$ radii: `ggah_mod` | 0.582 | 0.121 | 0.121 | 0.28 |
| NFW $\rho$ and $\Sigma$, $256$ haloes × $10^4$ radii: Colossus | 0.884 | 0.0854 | 0.0858 | 0.22 |

Versions: halox 2.1.1, jax_cosmo 0.1.0, colossus 1.4.0, ggah_mod 1.8.1, emu_pk 2.1.2, classy 3.3.4, jax 0.10.2.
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
