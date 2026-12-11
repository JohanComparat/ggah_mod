r"""Mid-infrared emission of the AGN torus, tied to the X-ray obscuration.

The torus re-emits the disc light it absorbs, so the infrared and the X-ray
absorption share one covering factor (Part 6.2 of the plan,
``plans/agn_multiband_plan.md``).

**(I1) Covering factor from the obscuration model.** The dust covering factor is
the obscured fraction :math:`f_{\rm obs}(L_X, z, M_h)` of
:func:`~ggah_mod.sectors.agn.obscured_fraction` (everything above
:math:`10^{22}\,{\rm cm^{-2}}`, Compton-thick included), and

.. math::

    L_{\rm torus} = R_v\!\big(f_{\rm obs}\big)\,L_{\rm bol}, \qquad
    \nu L_\nu(6\,\mu{\rm m}) = f_6\,L_{\rm torus},

with :math:`R_v` the observed :math:`L_{\rm torus}/L_{\rm bol}` at covering
factor :math:`C`, seen face-on (type 1, the unobscured AGN) or edge-on (type 2,
the obscured ones): the inverse of the anisotropy-corrected relations of
Stalevski et al. (2016, MNRAS 458, 2288), their Eq. 8 and Table 1,
:math:`C = \sum_k a_k R^k`, for a clumpy two-phase torus of optical depth
:math:`\tau_{9.7}` = 3, 5 or 10.
:math:`f_6` (``log10_f6``) is the 6 micron share of the torus SED,
:math:`\nu L_\nu(6\,\mu{\rm m}) = f_6 L_{\rm torus}`.

**(I2) Empirical check.** Stern (2015, ApJ 807, 129):
:math:`\log L_{2-10} = 40.981 + 1.024x - 0.047x^2`,
:math:`x = \log(\nu L_\nu(6\,\mu{\rm m})/10^{41})`, for unobscured AGN.
:meth:`TorusSector.stern15_residual` gives I1 against it.

**The Compton-thick fraction.** Mid-IR emission is nearly independent of
:math:`N_{\rm H}`, so the 6 micron luminosity function
(:meth:`TorusSector.luminosity_function_6um`) counts every AGN, Compton-thick
included, while an X-ray one misses those; ``ObscurationParams.f_thick`` is
free for that comparison.

Every function is differentiable in :class:`TorusParams`,
:class:`~ggah_mod.sectors.agn.AgnParams`,
:class:`~ggah_mod.sectors.agn.ObscurationParams` and the galaxy parameters.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .agn import (CATALOGUE_BRANCHES, ObscurationParams, log10_lbol_of_lx_duras20,
                  obscuration_branches, obscured_fraction)
from .params import Flat, Param, SectorParams, sector_params

__all__ = ["TorusParams", "TorusSector", "STALEVSKI16", "TORUS_VIEWS",
           "covering_factor_stalevski16", "torus_ratio_stalevski16",
           "log10_lx_stern15"]

_LN10 = math.log(10.0)

#: Stalevski et al. (2016) Table 1, aligned disc and torus:
#: ``{(tau_9.7, view): ((a4, a3, a2, a1, a0), R_max)}`` for
#: :math:`C = a_4R^4 + a_3R^3 + a_2R^2 + a_1R + a_0`, valid for
#: :math:`R \le R_{\max}`.
STALEVSKI16 = {
    (3, "type1"): ((-0.177798, 0.875215, -1.48727, 1.40827, 0.192478), 1.3),
    (5, "type1"): ((-0.0601471, 0.47493, -1.04546, 1.20218, 0.195615), 1.5),
    (10, "type1"): ((-0.0255416, 0.299937, -0.782418, 1.02696, 0.196387), 1.7),
    (3, "type2"): ((0.0, 2.03866, -3.97589, 2.76458, 0.204995), 1.0),
    (5, "type2"): ((0.0, 2.22844, -4.28061, 2.8593, 0.22625), 1.0),
    (10, "type2"): ((0.0, 2.50138, -4.68318, 2.96875, 0.258279), 1.0),
}
#: Lines of sight: face-on (type 1, unobscured) and edge-on (type 2, obscured).
TORUS_VIEWS = ("type1", "type2")


def covering_factor_stalevski16(ratio, tau97=5, view="type1"):
    r""":math:`C(R)`, Stalevski et al. (2016) Eq. 8, for
    :math:`R = L_{\rm torus}/L_{\rm bol}` as seen from ``view``."""
    (a4, a3, a2, a1, a0), _ = STALEVSKI16[(int(tau97), str(view))]
    r = jnp.asarray(ratio)
    return (((a4 * r + a3) * r + a2) * r + a1) * r + a0


def torus_ratio_stalevski16(cf, tau97=5, view="type1", n: int = 801):
    r""":math:`R(C)`, the inverse of :func:`covering_factor_stalevski16` on
    :math:`[0, R_{\max}]`, by interpolation on the monotone part.

    Below :math:`C(0) = a_0 \approx 0.2` the relation is extrapolated linearly
    to :math:`R = 0` at :math:`C = 0`; above :math:`C(R_{\max})` it is held at
    :math:`R_{\max}`, the end of the fitted range.
    """
    _, r_max = STALEVSKI16[(int(tau97), str(view))]
    r = jnp.linspace(0.0, r_max, n)
    c = covering_factor_stalevski16(r, tau97, view)
    # The fitted quartic turns over just before R_max: keep the rising part.
    c = jax.lax.cummax(c)
    r = jnp.concatenate([jnp.zeros(1), r])
    c = jnp.concatenate([jnp.zeros(1), c + 1e-12 * jnp.arange(1, n + 1)])
    return jnp.interp(jnp.asarray(cf), c, r)


def log10_lx_stern15(log10_l6):
    r"""Stern (2015): :math:`\log L_{2-10}` [erg/s] from
    :math:`\log\nu L_\nu(6\,\mu{\rm m})` [erg/s]."""
    x = jnp.asarray(log10_l6) - 41.0
    return 40.981 + 1.024 * x - 0.047 * x ** 2


@sector_params
class TorusParams(SectorParams):
    r"""The torus emission's freedoms (I1)."""

    log10_f6: float = -0.43
    sig_l6: float = 0.3
    tau97: int = 5

    _STATIC = ("tau97",)

    _PARAMS = {
        "log10_f6": Param(
            -0.43, (-1.5, 0.0), Flat(), "",
            "log10 of nu L_nu(6 micron) / L_torus, the 6 micron share of the "
            "torus SED. A torus SED flat in nu L_nu from about 2 to 30 micron "
            "puts 1/ln(15) = 0.37 of its luminosity per e-fold at 6 micron, "
            "the default; zero is all of it at 6 micron, the definitional "
            "ceiling. Stern (2015) checks it (stern15_residual)", "physical"),
        "sig_l6": Param(
            0.3, (0.05, 1.0), Flat(), "dex",
            "the log-normal scatter of the 6 micron luminosity at fixed "
            "intrinsic L_X and covering factor: torus geometry, inclination "
            "within a class and SED shape. The L_X-L_6 relations scatter by "
            "about 0.3 dex (Stern 2015); the floor keeps the luminosity "
            "function a smooth density", "physical"),
    }


class TorusSector:
    r"""Mid-IR torus emission on the AGN sector's X-ray chain.

    Parameters
    ----------
    agn : AgnSector
        Its luminosity grid, bolometric correction (``kbol``) and the
        luminosity distributions of centrals and satellites.
    """

    name = "torus"
    differentiable = True

    def __init__(self, agn):
        self.agn = agn

    def log10_lbol(self, log10_lx, ap):
        r""":math:`\log L_{\rm bol}` at 2--10 keV ``log10_lx``, with the AGN
        sector's bolometric correction."""
        lx = jnp.asarray(log10_lx)
        if self.agn.kbol == "duras20":
            return log10_lbol_of_lx_duras20(lx)
        return lx + jnp.log10(ap.k_bol)

    def log10_l6(self, log10_lx, z, ap, tp: TorusParams = None,
                 op: ObscurationParams = None, *, view="type1", log10m=None):
        r""":math:`\log\nu L_\nu(6\,\mu{\rm m})` [erg/s] of an AGN of intrinsic
        2--10 keV luminosity ``log10_lx`` seen from ``view`` (I1).
        ``log10m`` tilts the covering factor with host halo mass as
        :func:`~ggah_mod.sectors.agn.obscured_fraction` does, giving
        ``(NM, N_lx)``."""
        tp = TorusParams() if tp is None else tp
        if view not in TORUS_VIEWS:
            raise ValueError(f"view {view!r} is not one of {TORUS_VIEWS}")
        cf = obscured_fraction(log10_lx, z, op, log10m=log10m)
        r = torus_ratio_stalevski16(cf, tp.tau97, view)
        return (self.log10_lbol(log10_lx, ap) + jnp.log10(r) + tp.log10_f6)

    def stern15_residual(self, log10_lx, z, ap, tp=None, op=None):
        r"""I2: Stern (2015)'s :math:`\log L_X` at the 6 micron luminosity I1
        gives an unobscured AGN, minus ``log10_lx`` [dex]."""
        return log10_lx_stern15(self.log10_l6(log10_lx, z, ap, tp, op,
                                              view="type1")) - jnp.asarray(log10_lx)

    def _branch_densities(self, field, ap, galaxy_params, op):
        r"""Per branch, ``(log10_l6 (NM, Nlx), dN/dlogLX per halo (NM, Nlx))``
        of the centrals (tilted with halo mass) and, separately, the satellites
        (untilted, one row)."""
        agn = self.agn
        log10m = jnp.log10(field.m)
        prob = agn.p_active_loglx_given_m(log10m, ap, galaxy_params,
                                          h=field.cosmo.h, z=field.z)
        f_c = obscuration_branches(agn.loglx, field.z, op, log10m=log10m)
        out = {}
        for b in CATALOGUE_BRANCHES:
            out[b] = prob * f_c[b]
        sat = None
        if agn.has_satellites(ap):
            lg_ms, dn, prob_s = agn._satellite_kernel(field, ap, galaxy_params)
            f_s = obscuration_branches(agn.loglx, field.z, op)
            sat = (lg_ms, dn, prob_s, f_s)
        return log10m, out, sat

    def luminosity_function_6um(self, field, ap, galaxy_params, tp=None,
                                op=None, *, log10_l6=None, branches=None):
        r""":math:`\Phi(\nu L_\nu(6\,\mu{\rm m}))` [(Mpc/h)^-3 dex^-1] of the
        AGN torus emission, every obscuration class included unless
        ``branches`` names some of :data:`~ggah_mod.sectors.agn.CATALOGUE_BRANCHES`:

        .. math::

            \Phi_6(L_6) = \sum_b \int{\rm d}\log M\,\frac{{\rm d}n}{{\rm d}\log M}
                \,\frac{{\rm d}N_b}{{\rm d}\log L_X}\bigg|_{L_X(L_6)}
                \frac{{\rm d}\log L_X}{{\rm d}\log L_6},

        type-1 view for the unobscured branch, type-2 for the others.
        Returns ``(log10_l6, phi)``.
        """
        tp = TorusParams() if tp is None else tp
        agn = self.agn
        grid = (jnp.linspace(40.0, 47.5, 151) if log10_l6 is None
                else jnp.asarray(log10_l6))
        branches = CATALOGUE_BRANCHES if branches is None else tuple(branches)
        log10m, dens, sat = self._branch_densities(field, ap, galaxy_params, op)
        dn_dlog10m = field.dndm * field.m * _LN10
        lx = agn.loglx
        sig = tp.sig_l6

        def deposit(l6, d):
            """sum over L_X nodes of d * N(grid; l6, sig) dlogLX; the map
            L_X -> L_6 need not be monotone (the obscured fraction can step)."""
            u = (grid[None, :] - l6[..., None]) / sig
            k = jnp.exp(-0.5 * u ** 2) / (sig * math.sqrt(2.0 * math.pi))
            return jnp.trapezoid(d[..., None] * k, lx, axis=-2)

        phi = jnp.zeros_like(grid)
        for b in branches:
            view = "type1" if b == "unobscured" else "type2"
            l6 = self.log10_l6(lx, field.z, ap, tp, op, view=view,
                               log10m=log10m)
            mapped = deposit(l6, dens[b])                         # (NM, N6)
            phi = phi + jnp.trapezoid(dn_dlog10m[:, None] * mapped, log10m,
                                      axis=0)
            if sat is not None:
                lg_ms, dn, prob_s, f_s = sat
                smf_sat = field.integrate(field.dndm[None, :] * dn, axis=-1)
                d_s = agn._satellite_duty(ap) * jnp.trapezoid(
                    smf_sat[:, None] * prob_s, lg_ms, axis=0) * f_s[b]
                l6_s = self.log10_l6(lx, field.z, ap, tp, op, view=view)
                phi = phi + deposit(l6_s, d_s)
        return grid, phi
