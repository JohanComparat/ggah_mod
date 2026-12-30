r"""The error of the halo emulators: an amplitude and a tilt in halo mass for each emulated quantity.

This module takes a halo field and six parameters, and returns the same field
with its mass function, linear bias and concentration multiplied by
:math:`e^{A_q + T_q\,\log_{10}(M/M_{\rm p})}` (:func:`perturb_field`), with
:math:`M_{\rm p}` = :data:`LOG10_M_PIVOT` in the field's mass definition.
It is the fallback R1 of the ERC proposal: the measured error of an emulator
of :math:`{\rm d}n/{\rm d}M`, :math:`b(M)` or :math:`c(M)` enters the fit as
these nuisance parameters, with that error as their prior.

Until the WP1 emulators deliver their errors, the priors are the stated
accuracies of the default fits of the differentiable backend: 5 per cent for
the mass function of Tinker et al. (2008), 6 per cent for the bias of Tinker
et al. (2010), and 10 per cent for the concentration, the spread of published
relations at fixed mass.
The tilts take the same widths per dex of mass.

What follows the perturbation
-----------------------------

The scale radius follows the concentration, :math:`r_s = r_\Delta/c`.
The field's radius, its :math:`\sigma(M)` and its peak height stay those of
the mass, which the emulators do not change.
Every layer downstream reads the perturbed field: the occupations and profiles
of the sectors, and the two halo terms of the spectra.
The two-halo counterterm (:mod:`~ggah_mod.spectra.counterterm`) books the
bias-weighted mass that the perturbed mass function and bias move below or above
the grid, so the two-halo matter term keeps its limit, the linear spectrum.
The one-halo term on large scales follows the perturbed mass function.

All six parameters are 0 by default, and :func:`perturb_field` then returns the
field it was given.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp

from .params import Gaussian, Param, SectorParams, sector_params

__all__ = ["HaloErrorParams", "perturb_field", "halo_error_is_off", "LOG10_M_PIVOT"]

#: The pivot of the tilts, :math:`\log_{10}M` [:math:`h^{-1}M_\odot`], in the
#: field's mass definition.
LOG10_M_PIVOT = 13.5

#: Quantity -> the stated accuracy of the default fit, the width of its prior.
_WIDTH = {"dndm": 0.05, "bias": 0.06, "conc": 0.10}
_SOURCE = {"dndm": "the mass function of Tinker et al. (2008)",
           "bias": "the linear bias of Tinker et al. (2010)",
           "conc": "the concentration, the spread of published c(M) relations at fixed mass"}


def _amp(q):
    return Param(
        0.0, (-0.3, 0.3), Gaussian(0.0, _WIDTH[q]), "",
        f"the natural log of the factor on {q} at M = 10^{LOG10_M_PIVOT} h^-1 Msun, "
        "the amplitude of the emulator error of the fallback R1. Zero is the "
        f"field's own {q}. The prior is the stated accuracy of {_SOURCE[q]}, "
        f"{_WIDTH[q]:.2f}, until the WP1 emulators measure theirs; the box is "
        "several times that", "prior")


def _tilt(q):
    return Param(
        0.0, (-0.3, 0.3), Gaussian(0.0, _WIDTH[q]), "per dex of M",
        f"the change of the natural log of the factor on {q} per dex of halo "
        "mass, the tilt of the emulator error. Zero is the same factor at every "
        "mass. Prior and box as for the amplitude, per dex", "prior")


@sector_params
class HaloErrorParams(SectorParams):
    r"""Amplitudes ``ln_*_amp`` and tilts ``ln_*_tilt`` of the error on :math:`{\rm d}n/{\rm d}M`, :math:`b` and :math:`c`."""

    ln_dndm_amp: float = 0.0
    ln_dndm_tilt: float = 0.0
    ln_bias_amp: float = 0.0
    ln_bias_tilt: float = 0.0
    ln_conc_amp: float = 0.0
    ln_conc_tilt: float = 0.0

    _PARAMS = {"ln_dndm_amp": _amp("dndm"), "ln_dndm_tilt": _tilt("dndm"),
               "ln_bias_amp": _amp("bias"), "ln_bias_tilt": _tilt("bias"),
               "ln_conc_amp": _amp("conc"), "ln_conc_tilt": _tilt("conc")}
    _STATIC = ()


def halo_error_is_off(params: HaloErrorParams | None) -> bool:
    """True when ``params`` is ``None`` or every parameter is a plain zero.

    A traced value is never off, so the gradient exists at zero.
    """
    if params is None:
        return True
    for n in HaloErrorParams._PARAMS:
        v = getattr(params, n)
        if isinstance(v, jax.core.Tracer) or float(v) != 0.0:
            return False
    return True


def perturb_field(field, params: HaloErrorParams | None):
    r"""The field with :math:`{\rm d}n/{\rm d}M`, :math:`b` and :math:`c` multiplied by their error factors.

    Parameters
    ----------
    field : HaloField
        One redshift, as :func:`~ggah_mod.halos.field.make_field` returns.
    params : HaloErrorParams or None
        The amplitudes and tilts; ``None`` or all zero returns ``field``.

    Returns
    -------
    HaloField
        ``dndm``, ``bias`` and ``conc`` times
        :math:`e^{A_q + T_q\log_{10}(M/M_{\rm p})}`, and ``r_s`` = ``r_delta / conc``.
        Built without the validation of :meth:`HaloField.replace`, so it runs
        inside a trace.
    """
    if halo_error_is_off(params):
        return field
    x = jnp.log10(field.m) - LOG10_M_PIVOT

    def factor(q):
        return jnp.exp(getattr(params, f"ln_{q}_amp") + getattr(params, f"ln_{q}_tilt") * x)

    conc = field.conc * factor("conc")
    return replace(field, dndm=field.dndm * factor("dndm"), bias=field.bias * factor("bias"),
                   conc=conc, r_s=field.r_delta / conc)
