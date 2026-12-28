r"""The intracluster light: stars bound to a group or cluster but to none of its galaxies.

This module takes a halo field and three parameters, and returns the fraction of
each halo's mass in intracluster stars (:func:`icl_fraction`) and the normalised
transform of their profile (:func:`icl_uk`).
The energy closure (:class:`~ggah_mod.sectors.gas.HotGasDPM` built with
``icl=``) takes these stars out of its hot gas, and the matter split books them
as a seventh fraction,
:attr:`~ggah_mod.sectors.matter.BaryonSplit.f_icl`, on their own profile.

Stars the closure does not count
--------------------------------

The closure's stars are the central galaxy's and the satellites'
(:meth:`~ggah_mod.sectors.gas.HotGasDPM.closure_stars`): every star in a galaxy,
and no other.
In FLAMINGO (L1_m9, z = 0), haloes of :math:`10^{12.5}` to
:math:`10^{14.5}\,h^{-1}M_\odot` hold 0.032 to 0.017 of their mass in stars
within :math:`R_{\rm 200m}`, against 0.020 to 0.007 for the closure fitted to the
same simulation.
A closure that books the difference as hot gas puts it on the gas profile, which
is more extended than the stars', and lowers the matter power at
:math:`k \gtrsim 1\,h\,{\rm Mpc}^{-1}`.

The fraction is a power law in the halo mass:

.. math::

    f_{\rm ICL}(M) = f_{\rm icl}
        \left(\frac{M_{\rm 200m}}{10^{13}\,h^{-1}M_\odot}\right)^{s}
        \sigma\!\left(\frac{\log_{10}M_{\rm 200m} - 12}{0.25}\right),

with :math:`\sigma` the logistic function, which turns the light off below
:math:`10^{12}\,h^{-1}M_\odot` (:data:`LOG10_M_ICL_OFF`, :data:`ICL_OFF_WIDTH`).
A halo of that mass holds one galaxy, and the diffuse light around it is the
galaxy's stellar halo, which its stellar mass already counts.
The fraction does not evolve with redshift.

The profile is an NFW of concentration :math:`10^{x}c(M)`, with
:math:`x` = ``log10_c_icl_ratio``, truncated at the halo's radius.
Zero is the dark matter's own profile; a large ratio approaches a point mass.

The light in the closure
------------------------

The closure balances the energy of the supernovae and black holes against the
work to expel gas (:func:`~ggah_mod.sectors.energetics.f_retained_energy`).
The light releases no energy there: we choose this because most of it was
stripped from galaxies that formed their stars, and released their supernova
energy, before they fell in.
Adding the light to the stars of the energy budget would instead raise the
supernova energy and expel more gas.
The light is stars, so it cannot be expelled: like the stars and the neutral
gas it lowers the cap on the expelled fraction, and it is taken out of the hot
gas.
The hot gas then stays above the closure's floor
(:attr:`~ggah_mod.sectors.energetics.EnergeticsParams.f_retained_min`).
Where the closure is far from its cap, the retained fraction is nearly the one
without the light, and the light comes out of the hot gas alone.

By default :attr:`IclParams.f_icl` is 0, and every output is bit for bit the one
without this module.
The default awaits a fit to published stellar fractions of groups and clusters
that include the intracluster light.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .params import Flat, Param, SectorParams, sector_params

__all__ = ["IclParams", "icl_fraction", "icl_uk", "icl_is_off",
           "LOG10_M_ICL_PIVOT", "LOG10_M_ICL_OFF", "ICL_OFF_WIDTH"]

#: The pivot of the power law of :func:`icl_fraction`,
#: :math:`\log_{10}M_{\rm 200m}` [:math:`h^{-1}M_\odot`].
LOG10_M_ICL_PIVOT = 13.0

#: The mass below which :func:`icl_fraction` turns off,
#: :math:`\log_{10}M_{\rm 200m}` [:math:`h^{-1}M_\odot`], and the width of the
#: turn-off in dex.
LOG10_M_ICL_OFF = 12.0
ICL_OFF_WIDTH = 0.25


@sector_params
class IclParams(SectorParams):
    r"""The amplitude, mass slope and concentration of the intracluster light, with bounds and reasons."""

    f_icl: float = 0.0
    f_icl_mslope: float = 0.0
    log10_c_icl_ratio: float = 0.0

    _PARAMS = {
        "f_icl": Param(
            0.0, (0.0, 0.05), Flat(), "",
            "the fraction of the halo mass in intracluster light at "
            "M_200m = 1e13 h^-1 Msun. Zero is no light. The upper bound is a "
            "third of the cosmic baryon fraction. The closure fitted to the "
            "matter suppression, gas power and stellar fractions of FLAMINGO "
            "(L1_m9, Jet and fgas-8sigma at z = 0) asks for 0.012-0.015 (ggah_cal "
            "scripts/147, family i7x5); that motivates the box and is not a prior",
            "physical"),
        "f_icl_mslope": Param(
            0.0, (-1.0, 1.0), Flat(), "per dex of M_200m",
            "the slope in halo mass of the fraction. Zero is the same fraction at "
            "every mass above the turn-off. The three FLAMINGO fits find -0.06 to "
            "-0.02", "physical"),
        "log10_c_icl_ratio": Param(
            0.0, (-0.5, 2.0), Flat(), "dex",
            "the concentration of the light's NFW profile over the halo's. Zero "
            "is the dark matter's profile; 2 is a hundred times as concentrated, "
            "close to a point mass on the scales of the halo model. The FLAMINGO "
            "fits do not constrain it", "physical"),
    }
    _STATIC = ()


def icl_is_off(params: IclParams | None) -> bool:
    """True when ``params`` is ``None`` or its amplitude is a plain zero.

    A traced amplitude is never off, so its gradient exists at zero.
    """
    if params is None:
        return True
    a = params.f_icl
    return not isinstance(a, jax.core.Tracer) and float(a) == 0.0


def icl_fraction(field, params: IclParams):
    r""":math:`f_{\rm ICL}(M)`, the fraction of each halo's mass in intracluster light, shape ``(NM,)``.

    The form is the module's equation; the mass is translated to
    :math:`M_{\rm 200m}`, the definition of the pivot, when the field uses
    another.

    Parameters
    ----------
    field : HaloField
        The masses [:math:`h^{-1}M_\odot`], in ``field.mdef``.
    params : IclParams
    """
    from .energetics import _m_200m
    m = _m_200m(field.m, field.z, field.cosmo, field.mdef, field.conc)
    lg = jnp.log10(m)
    x = jnp.power(10.0, lg - LOG10_M_ICL_PIVOT)
    off = jax.nn.sigmoid((lg - LOG10_M_ICL_OFF) / ICL_OFF_WIDTH)
    return params.f_icl * jnp.power(x, params.f_icl_mslope) * off


def icl_uk(field, params: IclParams, k=None):
    r""":math:`\tilde u_{\rm ICL}(k|M)`, the light's normalised NFW transform, shape ``(Nk, NM)``.

    The field's NFW at concentration :math:`10^{x}c(M)` and scale radius
    :math:`r_s/10^{x}`, so the profile ends at the halo's radius whatever
    :math:`x` is; :math:`x = 0` is :meth:`~ggah_mod.halos.field.HaloField.u_nfw`.

    Parameters
    ----------
    field : HaloField
    params : IclParams
    k : array (Nk,), optional
        Wavenumbers [:math:`h\,{\rm Mpc}^{-1}`]; the field's grid by default.
    """
    from ..halos.profiles import nfw_uk
    k = field.k if k is None else jnp.asarray(k)
    ratio = jnp.power(10.0, params.log10_c_icl_ratio)
    return nfw_uk(k, field.r_s / ratio, field.conc * ratio)
