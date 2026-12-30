r"""A free response of the matter field to the baryons: the fallback for a feedback model of the wrong form.

This module takes twelve coefficients and returns a factor
:math:`e^{\delta\ln S(k, z)}` on the matter power spectrum of any model
(:func:`delta_ln_s`), and the matter weights that carry it
(:func:`apply_response`).
The matter sector (:class:`~ggah_mod.sectors.matter.MatterField`) applies it
when its parameters carry ``response``, a :class:`MatterResponseParams`.

The form
--------

.. math::

    \delta\ln S(k, z) = \sum_{j=0}^{5}\left[a_j + b_j\,(z - z_{\rm p})\right]B_j(\ln k),

with :math:`B_j` the piecewise-linear hats in :math:`\ln k` on the knots
:data:`KNOTS`, 0.3 to 10 :math:`h\,{\rm Mpc^{-1}}`, and :math:`z_{\rm p}` =
:data:`Z_PIVOT`.
The first hat rises from zero at :data:`K_ZERO`, so the response vanishes on the
scales of the linear analyses, :math:`k \le 0.15\,h\,{\rm Mpc^{-1}}`, and the
mass on large scales is the model's; the last hat stays at one beyond the last
knot.
The matter weights are multiplied by :math:`e^{\delta\ln S/2}`, so the matter
auto-spectrum takes :math:`e^{\delta\ln S}`, every cross-spectrum with the
matter :math:`e^{\delta\ln S/2}`, and the projections (shear, convergence)
carry it.
The other tracers keep their weights.
A suppression :math:`S = P_{\rm mm}/P_{\rm mm}^{\rm DMO}`
(:func:`~ggah_mod.spectra.tracers.matter_suppression`) becomes
:math:`S\,e^{\delta\ln S}`, because the reference without baryons carries no
response.

The form is that of the feasibility study of WP2 of the ERC proposal
(``cog-prop-wp2-feasibilty``, ``wp2feas/templates.py``), with the same knots,
zero point and pivot.
The fallback is fitted when fewer than half of the hydrodynamical simulations
pass at :math:`k_{\max} = 3\,h\,{\rm Mpc^{-1}}` with the model alone.
Each coefficient carries a Gaussian prior of width 0.1 in :math:`\ln S`, the
:math:`10\%` of the proposal; the likelihood decides whether to use it.

Off by default
--------------

Every coefficient is 0 by default, and :func:`response_is_off` is then true:
the weights are returned unchanged, bit for bit.
A traced coefficient is never off, so the gradient exists at zero.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .params import Gaussian, Param, SectorParams, sector_params

__all__ = ["MatterResponseParams", "response_basis", "delta_ln_s",
           "apply_response", "response_is_off", "KNOTS", "K_ZERO", "Z_PIVOT"]

#: The knots of the hats [:math:`h\,{\rm Mpc^{-1}}`].
KNOTS = (0.3, 0.6, 1.2, 2.5, 5.0, 10.0)
#: Below this wavenumber the response is zero [:math:`h\,{\rm Mpc^{-1}}`].
K_ZERO = 0.15
#: The redshift pivot of the linear term in redshift.
Z_PIVOT = 0.35

_N = len(KNOTS)
#: :math:`\ln k` of the zero point and of the knots, the nodes of the hats.
_NODES = tuple(float(x) for x in np.log(np.array((K_ZERO,) + KNOTS)))
_AMP = tuple(f"dlns_a{j}" for j in range(_N))
_ZSL = tuple(f"dlns_b{j}" for j in range(_N))


def _amp(j):
    return Param(
        0.0, (-0.5, 0.5), Gaussian(0.0, 0.1), "",
        f"the response ln S at the knot k = {KNOTS[j]} h/Mpc at z = {Z_PIVOT}. "
        "Zero is the model's own matter field. The prior of 0.1 is the 10 per "
        "cent in ln S of the fallback R2 of the ERC proposal; the box, "
        "a factor e^0.5 either way, is wider than the spread of S(k) among "
        "hydrodynamical simulations at k <= 10 h/Mpc", "prior")


def _zsl(j):
    return Param(
        0.0, (-0.5, 0.5), Gaussian(0.0, 0.1), "per unit redshift",
        f"the change of the response at the knot k = {KNOTS[j]} h/Mpc per unit "
        f"of z - {Z_PIVOT}. Zero is a response the same at every redshift. The "
        "prior and box are those of the amplitude, per unit redshift", "prior")


@sector_params
class MatterResponseParams(SectorParams):
    r"""The twelve coefficients of :math:`\delta\ln S(k, z)`, with bounds, priors and reasons.

    ``dlns_a{j}`` is the response at knot ``j`` at :data:`Z_PIVOT`, and
    ``dlns_b{j}`` its change per unit redshift.
    """

    dlns_a0: float = 0.0
    dlns_a1: float = 0.0
    dlns_a2: float = 0.0
    dlns_a3: float = 0.0
    dlns_a4: float = 0.0
    dlns_a5: float = 0.0
    dlns_b0: float = 0.0
    dlns_b1: float = 0.0
    dlns_b2: float = 0.0
    dlns_b3: float = 0.0
    dlns_b4: float = 0.0
    dlns_b5: float = 0.0

    _PARAMS = {**{n: _amp(j) for j, n in enumerate(_AMP)},
               **{n: _zsl(j) for j, n in enumerate(_ZSL)}}
    _STATIC = ()


def response_is_off(params: MatterResponseParams | None) -> bool:
    """True when ``params`` is ``None`` or every coefficient is a plain zero.

    A traced coefficient is never off, so its gradient exists at zero.
    """
    if params is None:
        return True
    for n in (*_AMP, *_ZSL):
        v = getattr(params, n)
        if isinstance(v, jax.core.Tracer) or float(v) != 0.0:
            return False
    return True


def response_basis(k):
    r""":math:`B_j(\ln k)`, shape ``(6, Nk)``: the hats on :data:`KNOTS`.

    Hat ``j`` rises linearly in :math:`\ln k` from the knot below it (from
    :data:`K_ZERO` for the first) to one at its knot, and falls to zero at the
    knot above; the last stays at one beyond the last knot.
    The hats sum to one from the first knot up.
    """
    lk = jnp.log(jnp.maximum(jnp.asarray(k, dtype=float), 1e-30))
    nodes = _NODES
    rows = []
    for j in range(_N):
        lo, c = nodes[j], nodes[j + 1]
        up = (lk - lo) / (c - lo)
        if j + 1 < _N:
            down = (nodes[j + 2] - lk) / (nodes[j + 2] - c)
        else:
            down = jnp.ones_like(lk)
        rows.append(jnp.clip(jnp.minimum(up, down), 0.0, 1.0))
    return jnp.stack(rows)


def delta_ln_s(k, z, params: MatterResponseParams):
    r""":math:`\delta\ln S(k, z)`, shape ``(Nk,)``, for one redshift ``z``.

    Parameters
    ----------
    k : array
        Wavenumbers [:math:`h\,{\rm Mpc^{-1}}`].
    z : float
        Redshift.
    params : MatterResponseParams
        The coefficients; all zero is no response.
    """
    a = jnp.stack([jnp.asarray(getattr(params, n), dtype=float) for n in _AMP])
    b = jnp.stack([jnp.asarray(getattr(params, n), dtype=float) for n in _ZSL])
    coef = a + b * (jnp.asarray(z, dtype=float) - Z_PIVOT)
    return coef @ response_basis(k)


def apply_response(weights, k, z, params: MatterResponseParams | None):
    r"""The matter weights times :math:`e^{\delta\ln S(k, z)/2}`.

    Every component (the point term, the extended term, the mass below the
    grid and the linear leg of the neutrinos) takes the same factor at each
    :math:`k`, so the matter auto-spectrum takes :math:`e^{\delta\ln S}` in
    both halo terms.
    With :func:`response_is_off` true, ``weights`` is returned as it is.
    """
    if response_is_off(params):
        return weights
    f = jnp.exp(0.5 * delta_ln_s(k, z, params))            # (Nk,)
    col = f[:, None]
    kw = {}
    if weights.w_point is not None:
        wp = jnp.asarray(weights.w_point)
        kw["w_point"] = (wp[None, :] if wp.ndim == 1 else wp) * col
    if weights.w_extended is not None:
        kw["w_extended"] = jnp.asarray(weights.w_extended) * col
    if weights.w_unresolved is not None:
        kw["w_unresolved"] = jnp.asarray(weights.w_unresolved) * f
    if weights.neutrino_weight is not None:
        kw["neutrino_weight"] = jnp.asarray(weights.neutrino_weight) * f
    return weights.replace(**kw)
