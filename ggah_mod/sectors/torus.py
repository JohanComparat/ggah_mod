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

**(I3) Host light and WISE selection.** The rest-frame W1 and W2 luminosity
densities of a galaxy are those of its stars (a Rayleigh--Jeans tail,
:math:`F_\nu \propto \nu^2`, normalised by ``log10_l34_per_msun``), of its
star-formation dust (:math:`L_{\rm TIR}` from the SFR by Kennicutt & Evans
2012, :math:`\log{\rm SFR} = \log L_{\rm TIR} - 43.41`, a share
``log10_f46_sf`` at 4.6 micron) and of its AGN (the 6 micron luminosity moved
to 3.4 and 4.6 micron with ``alpha_mir``).  A sample selected by
:math:`W1 - W2 \ge c` keeps the AGN whose W2 luminosity exceeds

.. math::

    A_2^{\rm crit} = \frac{H_1 - qH_2}{q - k},\qquad
    q = 10^{-0.4(c - c_0)},\qquad k = (\nu_1/\nu_2)^{-\alpha_{\rm mir}},

with :math:`H_{1,2}` the host's luminosity densities and :math:`c_0` =
:data:`WISE_VEGA_W1_W2`; with the 6 micron scatter, the selected fraction is
:math:`\Phi[(\log A_2 - \log A_2^{\rm crit})/\sigma_6]`.  The colours are
rest-frame, so the selection is valid at :math:`z \lesssim 0.5` until
k-corrections are added; extinction of the type-2 torus at 3.4 micron is not
modelled.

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
           "WISE_W1_UM", "WISE_W2_UM", "WISE_VEGA_W1_W2", "STERN12_CUT",
           "covering_factor_stalevski16", "torus_ratio_stalevski16",
           "log10_lx_stern15"]

_LN10 = math.log(10.0)
_C_UM_HZ = 2.99792458e14            # c in micron Hz

#: WISE W1 and W2 isophotal wavelengths [micron] (Wright et al. 2010,
#: Table 1), the wavelengths of the Jarrett et al. (2011) zero points below.
WISE_W1_UM, WISE_W2_UM = 3.3526, 4.6028
#: 2.5 log10 of the ratio of the W1 and W2 Vega zero points, 309.540 and
#: 171.787 Jy (Jarrett et al. 2011): W1 - W2 of a source flat in F_nu.
WISE_VEGA_W1_W2 = 2.5 * math.log10(309.540 / 171.787)
#: The W1 - W2 >= 0.8 (Vega) mid-IR AGN selection of Stern et al. (2012).
STERN12_CUT = 0.8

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

    log10_f6: float = -0.478
    sig_l6: float = 0.05
    alpha_mir: float = 1.869
    log10_l34_per_msun: float = 32.44
    log10_f46_sf: float = -2.0
    alpha_sf: float = 0.0
    tau97: int = 5

    _STATIC = ("tau97",)

    _PARAMS = {
        "log10_f6": Param(
            -0.478, (-1.5, 0.0), Flat(), "",
            "log10 of nu L_nu(6 micron) / L_torus, the 6 micron share of the "
            "torus SED. A torus SED flat in nu L_nu from about 2 to 30 micron "
            "puts 1/ln(15) = 0.37 of its luminosity per e-fold at 6 micron, "
            "the default; zero is all of it at 6 micron, the definitional "
            "ceiling. Stern (2015) checks it (stern15_residual)", "physical"),
        "sig_l6": Param(
            0.05, (0.05, 1.0), Flat(), "dex",
            "the log-normal scatter of the 6 micron luminosity at fixed "
            "intrinsic L_X and covering factor: torus geometry, inclination "
            "within a class and SED shape. 0.3 dex is provisional, read off "
            "the spread of Stern (2015, Fig. 2), which quotes no number; the "
            "floor keeps the luminosity function a smooth density", "physical"),
        "alpha_mir": Param(
            1.869, (0.0, 3.0), Flat(), "",
            "the AGN's hot-dust spectral index between 3.4 and 6 micron, "
            "F_nu ~ nu^-alpha. W1 - W2 = 0.344 alpha + 0.639 (Vega) for a power "
            "law, so 1.5 gives 1.16, the colour of AGN-dominated WISE sources "
            "and of the Assef et al. (2010) AGN template; W1 - W2 = 0.8 (Stern "
            "et al. 2012) is alpha = 0.47", "physical"),
        "log10_l34_per_msun": Param(
            32.44, (31.5, 33.5), Flat(), "log10(erg/s/Msun)",
            "the host's stellar nu L_nu(3.4 micron) per solar mass: the Sun's "
            "W1 absolute magnitude 3.24 (Vega) and a mass-to-light ratio of 0.6 "
            "(Meidt et al. 2014 at 3.6 micron). The box spans M/L of 0.06 to "
            "5, every stellar population", "physical"),
        "log10_f46_sf": Param(
            -2.0, (-4.0, -0.5), Flat(), "",
            "log10 of nu L_nu(4.6 micron) / L_TIR of the star-formation dust "
            "(hot grains and PAH continuum). Provisional: a few per cent of "
            "the infrared luminosity falls in the WISE bands of star-forming "
            "galaxies; to be fitted to their W1 - W2 colours", "physical"),
        "alpha_sf": Param(
            0.0, (-2.0, 2.0), Flat(), "",
            "the spectral index of that dust emission between 3.4 and 4.6 "
            "micron, F_nu ~ nu^-alpha; zero puts it at W1 - W2 = 0.64 on its "
            "own. Provisional", "physical"),
    }


class TorusSector:
    r"""Mid-IR torus emission on the AGN sector's X-ray chain.

    Parameters
    ----------
    agn : AgnSector
        Its luminosity grid, bolometric correction (``kbol``) and the
        luminosity distributions of centrals and satellites.
    cut : float
        The W1 - W2 colour cut of the sample :meth:`weights` counts [Vega];
        0.8, the cut of Stern et al. (2012).
    """

    name = "torus"
    differentiable = True

    def __init__(self, agn, *, cut: float = STERN12_CUT):
        self.agn = agn
        self.cut = float(cut)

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
                                          h=field.cosmo.h, z=field.z,
                                          field=field)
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

    # -- I3: host light and the WISE colour selection ---------------------
    @staticmethod
    def _nu(um):
        return _C_UM_HZ / um

    def host_lnu(self, log10_mstar, z, tp: TorusParams = None, xp=None, *,
                 red_fraction=None):
        r"""``(L_nu(W1), L_nu(W2))`` [erg/s/Hz] of a host of stellar mass
        ``log10_mstar`` (physical) at redshift ``z``: stars plus
        star-formation dust, on the mean SFR of
        :func:`~ggah_mod.sectors.xrb.mean_sfr`.

        Formed in logarithms: the luminosities, 1e43--1e45 erg/s, exceed the
        largest single-precision number, while the densities do not.
        """
        from .xrb import XrbParams, mean_sfr
        tp = TorusParams() if tp is None else tp
        xp = XrbParams() if xp is None else xp
        ms = jnp.asarray(log10_mstar)
        nu1, nu2 = self._nu(WISE_W1_UM), self._nu(WISE_W2_UM)
        star1 = jnp.power(10.0, tp.log10_l34_per_msun + ms - jnp.log10(nu1))
        star2 = star1 * (nu2 / nu1) ** 2
        log10_l_tir = jnp.log10(mean_sfr(ms, z, xp, red_fraction)) + 43.41
        dust2 = jnp.power(10.0, tp.log10_f46_sf + log10_l_tir - jnp.log10(nu2))
        dust1 = dust2 * jnp.power(nu1 / nu2, -tp.alpha_sf)
        return star1 + dust1, star2 + dust2

    def agn_lnu(self, log10_l6, tp: TorusParams = None):
        r"""``(L_nu(W1), L_nu(W2))`` [erg/s/Hz] of an AGN of
        :math:`\log\nu L_\nu(6\,\mu{\rm m})` = ``log10_l6``, formed in
        logarithms for single precision (:meth:`host_lnu`)."""
        tp = TorusParams() if tp is None else tp
        nu6 = self._nu(6.0)
        lnu6 = jnp.power(10.0, jnp.asarray(log10_l6) - jnp.log10(nu6))
        a1 = lnu6 * jnp.power(self._nu(WISE_W1_UM) / nu6, -tp.alpha_mir)
        a2 = lnu6 * jnp.power(self._nu(WISE_W2_UM) / nu6, -tp.alpha_mir)
        return a1, a2

    @staticmethod
    def w1_w2(lnu1, lnu2):
        """W1 - W2 [Vega] of luminosity densities at W1 and W2."""
        return WISE_VEGA_W1_W2 - 2.5 * jnp.log10(jnp.asarray(lnu1)
                                                 / jnp.asarray(lnu2))

    def wise_selected_fraction(self, log10_lx, log10_mstar, z, ap,
                               tp: TorusParams = None, op=None, *,
                               view="type1", cut=STERN12_CUT, log10m=None,
                               xp=None, red_fraction=None):
        r"""The fraction of AGN of intrinsic ``log10_lx`` in hosts of
        ``log10_mstar`` that :math:`W1 - W2 \ge` ``cut`` selects (I3),
        broadcast over the two."""
        tp = TorusParams() if tp is None else tp
        h1, h2 = self.host_lnu(log10_mstar, z, tp, xp,
                               red_fraction=red_fraction)
        l6 = self.log10_l6(log10_lx, z, ap, tp, op, view=view, log10m=log10m)
        _, a2 = self.agn_lnu(l6, tp)
        q = jnp.power(10.0, -0.4 * (cut - WISE_VEGA_W1_W2))
        k = jnp.power(self._nu(WISE_W1_UM) / self._nu(WISE_W2_UM),
                      -tp.alpha_mir)
        num = h1 - q * h2
        reachable = q > k                 # a pure AGN is redder than the cut
        host_red = num <= 0.0             # the host alone already passes
        crit = jnp.where(reachable & ~host_red,
                         jnp.abs(num) / jnp.where(reachable, q - k, 1.0), 1.0)
        u = (jnp.log10(a2) - jnp.log10(crit)) / tp.sig_l6
        frac = 0.5 * (1.0 + jax.scipy.special.erf(u / math.sqrt(2.0)))
        frac = jnp.where(host_red, 1.0, frac)
        return jnp.where(reachable, frac, 0.0)

    def wise_occupation(self, field, ap, galaxy_params, tp: TorusParams = None,
                        op=None, *, cut=STERN12_CUT, xp=None,
                        satellites=True):
        r"""Mean number of :math:`W1 - W2 \ge` ``cut`` AGN per halo, shape
        ``(NM,)``: every obscuration class (type-1 view for the unobscured,
        type-2 for the others), the central in a host of the mean stellar
        mass of its halo, the satellites at their own (I3).

        The number weight of a volume-limited WISE AGN sample; a flux limit is
        not applied.  ``satellites=False`` counts the centrals only."""
        tp = TorusParams() if tp is None else tp
        agn = self.agn
        log10m, dens, sat = self._branch_densities(field, ap, galaxy_params, op)
        ms_c = agn.log10_mstar(log10m, galaxy_params, h=field.cosmo.h, z=field.z)
        lx = agn.loglx
        n = jnp.zeros_like(log10m)
        for b in CATALOGUE_BRANCHES:
            view = "type1" if b == "unobscured" else "type2"
            sel = self.wise_selected_fraction(
                lx[None, :], ms_c[:, None], field.z, ap, tp, op, view=view,
                cut=cut, log10m=log10m, xp=xp)
            n = n + jnp.trapezoid(dens[b] * sel, lx, axis=-1)
            if sat is not None and satellites:
                lg_ms, dn, prob_s, f_s = sat
                sel_s = self.wise_selected_fraction(
                    lx[None, :], lg_ms[:, None], field.z, ap, tp, op,
                    view=view, cut=cut, xp=xp)
                per_ms = jnp.trapezoid(prob_s * f_s[b][None, :] * sel_s, lx,
                                       axis=-1)
                n = n + agn._satellite_duty(ap) * jnp.trapezoid(
                    dn * per_ms[:, None], lg_ms, axis=0)
        # one value per halo: the selection broadcasts a leading axis
        return jnp.reshape(n, jnp.shape(log10m))

    def weights(self, field, params: "TorusParams", agn_params, galaxy_params,
                *, obsc=None):
        r"""WISE-selected AGN (:math:`W1 - W2 \ge` ``cut``) as a **discrete**
        tracer: centrals at the halo centre, satellites on the galaxy sector's
        satellite profile; the weights are :meth:`wise_occupation`."""
        from .protocol import TracerWeights
        kw = dict(cut=self.cut)
        n_all = self.wise_occupation(field, agn_params, galaxy_params, params,
                                     obsc, **kw)
        n_cen = self.wise_occupation(field, agn_params, galaxy_params, params,
                                     obsc, satellites=False, **kw)
        n_sat = n_all - n_cen
        w_ext = n_sat[None, :] * self.agn.galaxies.satellite_uk(field,
                                                                galaxy_params)
        return TracerWeights(w_point=n_cen, w_extended=w_ext, self_pair=n_all,
                             norm=field.number_density(n_all), discrete=True,
                             bias_weight=None, name="agn_ir")
