# Validation of the redshift-space and non-Limber options

This page reports how we validated the options of version 1.8.0: the redshift-space $w_p$ and multipoles $\xi_\ell$ of {py:mod}`~ggah_mod.observables.redshift_space`, and the non-Limber, Kaiser correction to the $C_\ell$ of number counts of {py:mod}`~ggah_mod.observables.nonlimber`.
We compare them with closed forms and direct integrals, with CCL and CAMB, with mocks, and with published results, and we time them.
The scripts are in `tools/validation/rsd/` and write `tools/validation/rsd/results/`; the comparisons with other codes are in the companion benchmark repository (`ggah_bench/redshift_space.py`).
With every option off, each statistic is that of version 1.7.7 bit for bit (`tests/test_options_off_is_177.py`).

## Closed forms and direct integrals

| quantity | reference | agreement |
|---|---|---|
| $\bar\xi$, $\bar{\bar\xi}$ | power law, 0.01--100 Mpc/h | $4\times10^{-8}$, $3\times10^{-7}$ |
| $\bar\xi$, $\bar{\bar\xi}$ | Gaussian $\xi$, error functions | $8\times10^{-8}$, $8\times10^{-7}$ |
| ${\rm FT}_2$, ${\rm FT}_4$ from $\xi$, $\bar\xi$, $\bar{\bar\xi}$ | FFTLog of orders 2 and 4 | $10^{-6}$, $1.3\times10^{-5}$ of the peak |
| $w_p^s/w_p^r$, Kaiser | direct integral over $k$ and $\mu$, linear spectrum | $10^{-6}$ |
| $D_\ell(x)$ | quadrature in $\mu$ | $5\times10^{-12}$ |
| fingers of God | Monte Carlo pairs in an NFW halo | within $4\sigma$ of the Poisson noise |
| transfer functions $j_\ell$, $j_\ell''$, $\ell \le 300$ | direct quadrature, Gaussian and top-hat kernels | $9\times10^{-7}$ of the peak |
| $C_\ell^{\rm NL}$ | direct double integral in $k$ and $\chi$ | $10^{-4}$, and $5\times10^{-6}$ for an LSST Y1 bin |

## Other codes

We compare with CCL 3.3.6 and CAMB 1.6.6 at the benchmark's fiducial cosmology with massless neutrinos, once with CCL's linear spectrum and growth fed to this package, which isolates the algorithm, and once with each code's own.

- $w_p^s/w_p^r$ at $z = 0.5$, $\beta = 0.4$ and $\pi_{\max} = 40$ Mpc/h, against CCL's `correlation_pi_sigma` integrated along $\pi$: $8\times10^{-6}$ (same spectrum), $6\times10^{-5}$ (own spectrum).
- $\xi_0$, $\xi_2$, $\xi_4$ against CCL's `correlation_multipole`: $10^{-4}$ between 2 and 80 Mpc/h.
- $C_\ell^{\rm NL+RSD}/C_\ell^{\rm L} - 1$ for the five shells of Paper II Sec. 10 (table): this package agrees with CCL's FKEM at `fkem_Nchi = 30000` to $4\times10^{-4}$ of $C_\ell$ on every shell.
  At CCL's default grid, FKEM does not resolve the edges of a top hat and is off by up to $1.2\%$.
  CAMB's exact line of sight agrees on the photometric shells once its $0.2\%$ normalisation is removed, and diverges on the top hats, which its spline of a discontinuous window does not represent.

| shell (in $\%$, $\ell = 20$, 50, 130, 300) | this package | CCL, converged | CCL, default |
|---|---|---|---|
| spectroscopic 0.1--0.2, $b = 1.8$ | $-1.76$, $-1.40$, $-0.55$, $-0.26$ | $-1.80$, $-1.44$, $-0.58$, $-0.29$ | $-1.62$, $-1.22$, $-0.33$, $+0.02$ |
| spectroscopic 0.3--0.4, $b = 1.8$ | $+2.81$, $-0.66$, $-1.06$, $-0.66$ | $+2.77$, $-0.70$, $-1.10$, $-0.70$ | $+3.40$, $-0.04$, $-0.39$, $+0.12$ |
| spectroscopic 0.5--0.6, $b = 2.0$ | $+13.93$, $-1.21$, $-2.04$, $-1.05$ | $+13.90$, $-1.23$, $-2.07$, $-1.07$ | $+15.17$, $-0.07$, $-0.89$, $+0.17$ |
| photometric 0.3--0.4, $b = 1.2$ | $+5.71$, $+0.85$, $+0.07$, $+0.01$ | $+5.71$, $+0.85$, $+0.07$, $+0.00$ | $+5.71$, $+0.85$, $+0.07$, $+0.00$ |
| photometric 0.5--0.6, $b = 1.3$ | $+15.00$, $+1.70$, $+0.09$, $+0.01$ | $+15.00$, $+1.69$, $+0.09$, $+0.01$ | $+15.00$, $+1.70$, $+0.09$, $+0.01$ |

## Mocks

**Uchuu--UniverseMachine.**
We selected galaxies above $M_* = 10^{10.5}$ and $10^{11}\,M_\odot$ in the $z = 0.25$ snapshot of the 2 Gpc/h box (Planck 2015 cosmology), measured $w_p$ in real and in redshift space along the three axes with Corrfunc on four million galaxies, and fitted `zheng07` in the virial mass definition to each sample's measured occupation ($\bar b = 1.33$ and 1.55).
At $\pi_{\max} = 100$ Mpc/h the measured $w_p^s/w_p^r$ agrees with `vdb13` and `halo` to $1.5\%$ out to 42 Mpc/h (1.114 measured against 1.110 at 22 Mpc/h for $M_* > 10^{10.5}$).
At $\pi_{\max} = 40$ (20) Mpc/h both models sit 1--4 (3--8) per cent above the mock beyond 10 Mpc/h, `halo` one per cent closer than `vdb13`, as van den Bosch et al. (2013) found for their recipe.
Below 1 Mpc/h at $\pi_{\max} = 20$ the mock falls below one (0.994 at 0.3 Mpc/h), and only `halo` with the fingers of God follows it (0.995).
The model monopole $\xi_0$ is within 3--5 per cent of the mock above 7 Mpc/h, while the quadrupole is about 25 per cent stronger than the mock's at 20--30 Mpc/h and, below 10 Mpc/h, does not turn positive as the mock's does: the two-halo term carries no fingers of God and no damping of the linear velocities.

**Lognormal mocks.**
Four realisations of a lognormal galaxy field ($b = 1.5$, $z = 0.5$, one million galaxies in 1 Gpc/h, linear velocities) give $w_p^s/w_p^r$ within 1--2 per cent of the Kaiser model between 5 and 45 Mpc/h at $\pi_{\max} = 40$, 60 and 100 Mpc/h.

## Literature

- {cite:t}`vandenBoschMoreCacciato_2013MNRAS.430..725V` (Fig. 5, middle panel), $r_{\max} = 40$ Mpc/h, at their cosmology and halo-mass range: `vdb13` follows their model curve to 0.01 between 3 and 22 Mpc/h (1.038, 1.096, 1.166 and 1.207 against 1.029, 1.100, 1.155 and 1.21 at $\log r_p = 0.5$, 1.0, 1.24 and 1.33), and, like it, sits 0.02--0.04 above their mock beyond 10 Mpc/h.
- {cite:t}`FangKrauseEifler_2020JCAP...05..010F` (Fig. 1), Limber against the exact density-density $C_\ell$ of the LSST Y1 lens bins: bins 2--4 change sign at $\ell \approx 27$, 32 and 34 in both, with 2--6 per cent at $\ell = 20$ and 0.8--0.9 per cent at $\ell = 50$.
  In bin 0 we find 1.0 per cent at $\ell = 10$ and a sign change at $\ell \approx 14$, where the figure shows 3 per cent and none; a direct double integral confirms our value to $5\times10^{-6}$.

## Timing

We time the jitted chain from the galaxy parameters to the statistic through `make_model` (20 values of $r_p$, or the 15 bands below $\ell = 1000$ of 24 logarithmic bands between 20 and $10^4$), the median of 20 warm evaluations on one 24-core laptop; `tests/test_timing_budgets.py` enforces the budgets with `GGAH_TIMING=1`.

| case | `DIFFERENTIABLE` | `ACCURATE` | budget |
|---|---|---|---|
| $w_p$, real space | 20.9 ms | 186 ms | |
| $w_p$, `vdb13` | $\times0.94$ | $\times0.98$ | $\times1.3$ |
| $w_p$, `halo` | $\times1.00$ | $\times1.00$ | $\times3$ |
| $w_p$, `halo` with fingers of God | $\times2.16$ | $\times1.34$ | $\times5$ |
| $C_\ell$, Limber | 138 ms | 2.07 s | |
| $C_\ell$, non-Limber with Kaiser | $\times1.13$ | $\times1.00$ | $\times1.25$ |

The non-Limber correction adds to the compile time, 43 s against 28 s (`DIFFERENTIABLE`) and 130 s against 80 s (`ACCURATE`).
With the options off, the evaluation times are those of 1.7.7 to the noise of the machine (within 7 per cent, either side).
