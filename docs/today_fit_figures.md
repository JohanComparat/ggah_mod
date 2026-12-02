# Figures of the fit of today's data

This page collects the figures of `ggah_mod` drawn for the talk on multi-wavelength cosmology (2026-11-25) and for Paper II, Secs. 4 and 5.
They show what a precision of 0.1 per cent on $S_8$ asks of the model, and what the fit of the public data of today in the shell $0.1 < z < 0.2$ (chain `_igo`, iterate 28, cosmology fixed) implies for the matter power suppression and the gas profiles.
The scripts are in `ggah_mod_technical_paper/slides/multi_lambda_cosmo/`; the galaxy, AGN and gas sectors at the same fit are in the `ggah_cal` documentation, and the data vector in the `ggah_sens_study` documentation.

## A change of 0.1 per cent in $S_8$

![](_static/today_fit/s8_precision.png)

Relative change of the matter power spectrum at $z = 0.15$ between $S_8(1 - r/2)$ and $S_8(1 + r/2)$ around Planck 2018 at fixed $\Omega_{\rm m}$, for $r = 0.1$ per cent (solid) and $0.2$ per cent (dashed): the linear spectrum (grey), the halo model with the matter as dark matter only (blue) and with the default baryons (red).
For $r = 0.1$ per cent the change is $0.20$ per cent on large scales and $0.33$ per cent at $k = 1\,h\,{\rm Mpc}^{-1}$, the change of $\sigma_8(z)$ over $\Delta z = 0.0019$ (22 Myr).

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python make_s8_precision.py

## The matter power suppression

![](_static/today_fit/ml_sk_band.png)

The suppression $S(k) = P(k)/P_{\rm DMO}(k)$ at $z = 0.15$ at the best fit, with the Laplace covariance of the 79 free parameters propagated to first order (Paper II, Fig. sk-today, without the defaults), against the hydrodynamical simulations of Paper II, Sec. 5.

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONPATH=~/software/ggah_cal python make_today_slides.py sk

## The gas profiles

![](_static/today_fit/post_gas.png)

Electron density, electron pressure and metallicity of the DPM at $M = 10^{13}$, $10^{14}$ and $10^{15}\,h^{-1}{\rm M}_\odot$ at the best fit, with the 16--84 and 2.5--97.5 percentile bands of 200 draws of the Laplace posterior, against the X-COP profiles and the pressure of Arnaud et al. (2010).

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONPATH=~/software/ggah_cal python make_posterior_panels.py
