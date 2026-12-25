r"""The mean accretion rate of haloes in any cosmology (Bera & Diemer 2026).

This module takes halo masses, redshifts, a cosmology and a linear power
spectrum and returns the mean dimensionless accretion rate of the haloes,
averaged over one dynamical time, from the universal fitting function of
Bera & Diemer (2026, arXiv:2606.09997).
The rate depends on the cosmology through three numbers only, the peak height,
the local slope of the linear power spectrum and the growth rate, so it carries
the cosmology into the accretion histories of
:mod:`~ggah_mod.sectors.history` without a merger tree.

**The rate.**  With :math:`\Gamma_{\rm dyn} = \Delta\ln M/\Delta\ln a` over one
crossing time,

.. math::

    \Gamma_{\rm dyn} = A_0\,[\ln(1+\nu)]^{A_1}, \qquad
    A_i = \frac{a_i}{3 + n_{\rm eff}} + b_i + c_i\,(1 - \alpha),

with the peak height :math:`\nu = \delta_c/\sigma(M, z)`, the slope of the
variance :math:`n_{\rm eff} = -3 - 2\,{\rm d}\ln\sigma/{\rm d}\ln R = -3 -
6\,{\rm d}\ln\sigma/{\rm d}\ln M`, and the growth exponent
:math:`\alpha = {\rm d}\ln D/{\rm d}\ln a`, the growth rate :math:`f(z)`.
The six coefficients are those of Bera & Diemer (2026), as Colossus 1.4.0
implements them (model ``bera26`` of ``colossus.halo.accretion_history``,
calibrated for the crossing time and the mass :math:`M_{\rm 200m}`).

The variance is that of the cold matter (:mod:`~ggah_mod.halos.variance`), as
for the mass function; without massive neutrinos it equals that of all the
matter, which Colossus uses.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..cosmology.growth import growth_rate
from .variance import DELTA_C, dln_sigma_dln_mass, sigma_of_mass

__all__ = ["BERA26_COEFFS", "gamma_dyn_bera26", "accretion_rate_bera26",
           "accretion_rate_on_track"]

#: :math:`(a_0, b_0, c_0, a_1, b_1, c_1)` of Bera & Diemer (2026), as in
#: Colossus 1.4.0 (``marModelBera26``).
BERA26_COEFFS = (1.1427, 1.2116, -1.4389, -0.0016, 1.8303, -0.5056)

#: Default wavenumbers of the variance integral [h/Mpc].
_K_DEFAULT = jnp.logspace(-4.0, 2.0, 512)


def gamma_dyn_bera26(nu, neff, alpha, coeffs=BERA26_COEFFS):
    r"""Return :math:`\Gamma_{\rm dyn}` from the peak height, the slope and the growth exponent.

    Parameters
    ----------
    nu : array
        Peak height :math:`\delta_c/\sigma(M, z)`.
    neff : array
        Slope of the variance, :math:`-3 - 2\,{\rm d}\ln\sigma/{\rm d}\ln R`.
    alpha : array
        Growth exponent :math:`{\rm d}\ln D/{\rm d}\ln a`.
    coeffs : tuple of six floats
        :data:`BERA26_COEFFS` by default.

    Returns
    -------
    array
        The broadcast of the three inputs; dimensionless.
    """
    a0, b0, c0, a1, b1, c1 = coeffs
    neff = jnp.asarray(neff)
    one_minus_alpha = 1.0 - jnp.asarray(alpha)
    amp = a0 / (3.0 + neff) + b0 + c0 * one_minus_alpha
    expo = a1 / (3.0 + neff) + b1 + c1 * one_minus_alpha
    return amp * jnp.log1p(jnp.asarray(nu)) ** expo


def accretion_rate_bera26(m, z, cosmo, pk, k=None, delta_c=DELTA_C,
                          coeffs=BERA26_COEFFS):
    r"""Return the mean accretion rate :math:`\Gamma_{\rm dyn}(M, z)` of haloes of mass ``m``.

    Parameters
    ----------
    m : array, shape (NM,)
        Halo masses [Msun/h], :math:`M_{\rm 200m}` (the calibration of the fit);
        the variance is evaluated at their Lagrangian radius.
    z : float or array, shape (Nz,)
        Redshifts.
    cosmo : :class:`~ggah_mod.cosmology.parameters.Cosmology`
    pk : LinearPowerSpectrum
        A backend with its own redshift dependence (``has_native_z``), which
        supplies the cold spectrum and the growth rate.
    k : array, optional
        Wavenumbers of the variance integral [h/Mpc]; 512 points log-spaced
        from :math:`10^{-4}` to :math:`10^{2}` by default.
    delta_c : float
        Critical overdensity of the peak height;
        :data:`~ggah_mod.halos.variance.DELTA_C` by default (Colossus uses the
        Einstein-de Sitter value, :math:`(3/20)(12\pi)^{2/3}`).
    coeffs : tuple of six floats
        :data:`BERA26_COEFFS` by default.

    Returns
    -------
    array, shape (Nz, NM), or (NM,) for a scalar ``z``
        :math:`\Gamma_{\rm dyn}`, dimensionless.
    """
    scalar = jnp.ndim(z) == 0
    z_arr = jnp.atleast_1d(jnp.asarray(z, dtype=float))
    m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
    k = _K_DEFAULT if k is None else jnp.asarray(k)
    pk_cb = jnp.atleast_2d(jnp.asarray(pk.pk_cb(k, z_arr, cosmo)))
    rho = cosmo.rho_cold
    sigma = jax.vmap(lambda p: sigma_of_mass(m, k, p, rho))(pk_cb)
    dlns = jax.vmap(lambda p: dln_sigma_dln_mass(m, k, p, rho))(pk_cb)
    alpha = jnp.atleast_1d(growth_rate(z_arr, cosmo, pk, variant="cold", k=k))
    out = gamma_dyn_bera26(delta_c / sigma, -3.0 - 6.0 * dlns, alpha[:, None],
                           coeffs)
    return out[0] if scalar else out


def accretion_rate_on_track(m_track, z, cosmo, pk, k=None, delta_c=DELTA_C,
                            coeffs=BERA26_COEFFS):
    r"""Return :math:`\Gamma_{\rm dyn}` along mass tracks, one mass per redshift.

    Parameters
    ----------
    m_track : array, shape (NM, Nz)
        Halo masses [Msun/h], :math:`M_{\rm 200m}`; column ``j`` is at ``z[j]``.
    z : array, shape (Nz,)
        Redshifts.
    cosmo, pk, k, delta_c, coeffs
        As for :func:`accretion_rate_bera26`; the spectrum and the growth rate
        are requested once for all the redshifts.

    Returns
    -------
    array, shape (NM, Nz)
        :math:`\Gamma_{\rm dyn}`, dimensionless.
    """
    z_arr = jnp.atleast_1d(jnp.asarray(z, dtype=float))
    m_track = jnp.asarray(m_track, dtype=float)
    k = _K_DEFAULT if k is None else jnp.asarray(k)
    pk_cb = jnp.atleast_2d(jnp.asarray(pk.pk_cb(k, z_arr, cosmo)))
    rho = cosmo.rho_cold
    sigma = jax.vmap(lambda mm, p: sigma_of_mass(mm, k, p, rho),
                     in_axes=(1, 0), out_axes=1)(m_track, pk_cb)
    dlns = jax.vmap(lambda mm, p: dln_sigma_dln_mass(mm, k, p, rho),
                    in_axes=(1, 0), out_axes=1)(m_track, pk_cb)
    alpha = jnp.atleast_1d(growth_rate(z_arr, cosmo, pk, variant="cold", k=k))
    return gamma_dyn_bera26(delta_c / sigma, -3.0 - 6.0 * dlns, alpha[None, :],
                            coeffs)
