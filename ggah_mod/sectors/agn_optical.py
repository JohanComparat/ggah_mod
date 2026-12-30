r"""Ultraviolet, optical and [O III] emission of the AGN of the X-ray chain.

This module takes the intrinsic 2--10 keV luminosity distribution of
:class:`~ggah_mod.sectors.agn.AgnSector` (centrals and satellites, per halo
mass) and returns the rest-frame ultraviolet and optical luminosities of the
same AGN, the type-1 luminosity function at 1450 Å, the [O III] 5007 Å
luminosity function, and the mean number of AGN per halo above a magnitude or
an [O III] cut.
It adds no AGN: every number density integrates to the sector's own X-ray
luminosity function.

**(O1) Bands.** The bolometric luminosity is the sector's own,
:math:`L_{\rm bol}(L_X)`: the inverse of Duras et al. (2020, A&A 636, A73,
Eq. 2) at ``kbol="duras20"``, :math:`k_{\rm bol}L_X` at ``"constant"``.
The rest-frame :math:`\nu L_\nu` at 1450 Å and in the B band (4400 Å) follow
from the bolometric corrections of Shen et al. (2020, MNRAS 495, 3252, Eq. 5
and Table 1):

.. math::

    \frac{L_{\rm bol}}{L_{\rm band}} = c_1 x^{k_1} + c_2 x^{k_2},\qquad
    x = \frac{L_{\rm bol}}{10^{10}\,L_\odot},

with :math:`(c_1, k_1, c_2, k_2)` = (1.862, −0.361, 4.870, −0.0063) at
1450 Å and (3.759, −0.361, 9.830, −0.0063) in B (:data:`SHEN20_BC`).
The other bands (rest r at 6200 Å, K at 2.2 µm, 3.4 and 4.6 µm) scale from
B with the mean type-1 quasar SED of Richards et al. (2006, ApJS 166, 470,
Table 3, column "All"), interpolated linearly in :math:`\log\nu` between the
two tabulated rows that bracket each band (:data:`RICHARDS06_ROWS`).
With ``OpticalAgnParams(sed="temple21")`` the r and K bands scale from B with the
spectrum of Temple et al. (2021, :func:`temple21_to_b`), which has no host light
(−0.249 and −0.060 dex against −0.121 and −0.088), and 3.4 and 4.6 µm keep the
Richards et al. ratios.
The absolute AB magnitude at 1450 Å is

.. math::

    M_{1450} = -2.5\log_{10}\frac{L_\nu(1450\,{\rm Å})}
        {4\pi(10\,{\rm pc})^2\ {\rm erg\,s^{-1}\,Hz^{-1}}} - 48.60 .

A log-normal scatter ``sig_uv`` about the mean correction gives the
luminosity function a smooth kernel.

**(O2) Types.** An AGN is of type 1 when :math:`N_{\rm H} < 10^{22}` cm⁻²,
the unobscured class of
:func:`~ggah_mod.sectors.agn.obscuration_branches`; the type-1 fraction is
:math:`1 - f_{\rm obs}(L_X, z, M_h)` of
:func:`~ggah_mod.sectors.agn.obscured_fraction`, tilted with halo mass for
centrals and untilted for satellites, as in
:mod:`~ggah_mod.sectors.torus`.
At :math:`N_{\rm H} = 10^{22}` cm⁻² and the Galactic
:math:`N_{\rm H}/A_V = 2.21\times10^{21}` cm⁻² mag⁻¹ (Güver & Özel 2009,
MNRAS 400, 2050, Eq. 1), a type-2 AGN has :math:`A_V \ge 4.5` mag
(:data:`A_V_TYPE2`), so it is removed from the observed ultraviolet and
optical functions; ``population="type2"`` gives its intrinsic, unextinguished
function, for bookkeeping.
The narrow [O III] 5007 Å line is emitted outside the torus and is given to
every AGN, with :math:`L_{\rm bol} = 3500\,L_{\rm [O\,III]}` (Heckman et al.
2004, ApJ 613, 109; ``log10_kbol_oiii``), uncorrected for
extinction, and a log-normal scatter ``sig_oiii``.

**(O3) Host dilution.** The host of an AGN has rest r-band luminosity

.. math::

    \log_{10}\frac{\nu L_\nu^{\rm host}(6200\,{\rm Å})}{\rm erg\,s^{-1}} =
        \log_{10}M_* - \big[a_r + b_r(g-r) + \Delta_{\rm IMF}\big]
        - 0.4\,(M_{\odot,r} + 48.60)
        + \log_{10}\big(4\pi(10\,{\rm pc})^2\,\nu_r\big),

with :math:`(a_r, b_r)` = (−0.306, 1.097) of Bell et al. (2003, ApJS 149,
289, Table 7, :math:`g-r`), :math:`\Delta_{\rm IMF} = -0.15` dex for a
Kroupa IMF (their Sec. 6.1), :math:`M_{\odot,r} = 4.65` (AB; Willmer 2018,
ApJS 236, 47, Table 3, SDSS r) and the host colour a smooth step in stellar
mass (``host_gr_blue``, ``host_gr_red``, ``log10_mstar_gr``,
``dlog10_mstar_gr``).
The central's stellar mass is
:meth:`~ggah_mod.sectors.agn.AgnSector.log10_mstar` of its halo, a satellite
its own.
An AGN outshines its host with probability
:math:`\Phi[(\log L_r^{\rm AGN} - \log L_r^{\rm host})/\sigma_{\rm dil}]`
(``sig_dil``); ``dilution=True`` keeps only those AGN.

Conventions: halo masses in :math:`h^{-1}M_\odot`, stellar masses in
physical :math:`M_\odot`, luminosities :math:`\nu L_\nu` in erg/s for the
model's :math:`h`, magnitudes AB, number densities in
:math:`(h^{-1}{\rm Mpc})^{-3}` per magnitude or per dex.
Every function is differentiable in :class:`OpticalAgnParams`,
:class:`~ggah_mod.sectors.agn.AgnParams`,
:class:`~ggah_mod.sectors.agn.ObscurationParams` and the galaxy parameters.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp

from ..cosmology.constants import L_SUN_ERG_S, MPC_CM
from .agn import ObscurationParams, log10_lbol_of_lx_duras20, obscured_fraction
from .params import Flat, Gaussian, Param, SectorParams, sector_params

__all__ = ["OpticalAgnParams", "OpticalAgnSector", "SHEN20_BC",
           "RICHARDS06_ROWS", "RICHARDS06_TO_B", "BAND_WAVELENGTH_A",
           "A_V_TYPE2", "NH_PER_AV_GUVER09", "LOG10_NH_TYPE2",
           "BELL03_GR_R", "BELL03_IMF_KROUPA", "M_SUN_R_AB", "SED_MODES",
           "POPULATIONS", "m1450_of_log10_l1450", "log10_lband_shen20", "temple21_to_b"]

_LN10 = math.log(10.0)
#: Speed of light [Å/s].
_C_A_S = 2.99792458e18
#: :math:`\log_{10}4\pi(10\,{\rm pc})^2` [cm²].
_LOG10_4PI_10PC2 = math.log10(4.0 * math.pi * (1.0e-5 * MPC_CM) ** 2)

#: Rest wavelengths [Å] of the bands of :meth:`OpticalAgnSector.log10_band`.
BAND_WAVELENGTH_A = {"1450": 1450.0, "B": 4400.0, "r": 6200.0, "K": 22000.0,
                     "3.4um": 34000.0, "4.6um": 46000.0}

#: Shen et al. (2020) Table 1, bolometric corrections
#: :math:`L_{\rm bol}/L_{\rm band} = c_1x^{k_1} + c_2x^{k_2}`:
#: ``{band: (c1, k1, c2, k2)}`` for :math:`\nu L_\nu` at 1450 Å ("UV") and
#: 4400 Å ("B band").
SHEN20_BC = {"1450": (1.862, -0.361, 4.870, -0.0063),
             "B": (3.759, -0.361, 9.830, -0.0063)}

#: Richards et al. (2006) Table 3, column "All": the two rows
#: ``((log10 nu [Hz], log10 nu L_nu [erg/s]), ...)`` that bracket each band,
#: read from the arXiv source (astro-ph/0601558, ``tab3.tex``).
RICHARDS06_ROWS = {"B": ((14.82, 45.42), (14.84, 45.44)),
                   "r": ((14.68, 45.31), (14.70, 45.32)),
                   "K": ((14.12, 45.36), (14.14, 45.34)),
                   "3.4um": ((13.94, 45.44), (13.96, 45.43)),
                   "4.6um": ((13.80, 45.45), (13.82, 45.45))}


def _richards06(band):
    (x0, y0), (x1, y1) = RICHARDS06_ROWS[band]
    x = math.log10(_C_A_S / BAND_WAVELENGTH_A[band])
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


#: :math:`\log_{10}[\nu L_\nu(\lambda)/\nu L_\nu(4400\,{\rm Å})]` of the
#: Richards et al. (2006) mean SED: −0.121 (r), −0.088 (K), +0.004 (3.4 µm),
#: +0.017 (4.6 µm).
RICHARDS06_TO_B = {b: _richards06(b) - _richards06("B")
                   for b in ("r", "K", "3.4um", "4.6um")}

#: Galactic :math:`N_{\rm H}/A_V` [cm⁻² mag⁻¹], Güver & Özel (2009) Eq. 1.
NH_PER_AV_GUVER09 = 2.21e21
#: The column that separates type 1 from type 2 [log10 cm⁻²].
LOG10_NH_TYPE2 = 22.0
#: The least V-band extinction of a type-2 AGN [mag]: 4.52.
A_V_TYPE2 = 10.0 ** LOG10_NH_TYPE2 / NH_PER_AV_GUVER09

#: Bell et al. (2003) Table 7: :math:`\log_{10}(M/L_r) = a_r + b_r(g-r)`.
BELL03_GR_R = (-0.306, 1.097)
#: Their offset from the "diet Salpeter" to a Kroupa IMF [dex].
BELL03_IMF_KROUPA = -0.15
#: The Sun's absolute magnitude in SDSS r [AB], Willmer (2018) Table 3.
M_SUN_R_AB = 4.65

#: SED models for the bands beyond B: the mean SED of Richards et al. (2006), or the spectrum of Temple et al.
#: (2021, :mod:`~ggah_mod.sectors.qso_sed`) in r and K, with Richards et al. at 3.4 and 4.6 µm, beyond its 3 µm.
SED_MODES = ("richards06", "temple21")


@functools.lru_cache(maxsize=1)
def temple21_to_b() -> dict:
    r""":math:`\log_{10}[\nu L_\nu(\lambda)/\nu L_\nu(4400\,{\rm Å})]` of the spectrum of Temple et al. (2021) in
    r and K: the median emission lines (``emline_type`` 0), no host, no reddening, no intergalactic absorption;
    3.4 and 4.6 µm are those of :data:`RICHARDS06_TO_B`."""
    from .qso_sed import QsoSed

    q = QsoSed(lyman_forest=False)
    b = float(q.log10_nu_l_nu(2.0, BAND_WAVELENGTH_A["B"], emline_type=0.0))
    out = {k: float(q.log10_nu_l_nu(2.0, BAND_WAVELENGTH_A[k], emline_type=0.0)) - b for k in ("r", "K")}
    out.update({k: RICHARDS06_TO_B[k] for k in ("3.4um", "4.6um")})
    return out
#: The populations a luminosity function or an occupation counts.
POPULATIONS = ("type1", "type2", "all")


def log10_lband_shen20(log10_lbol, band="1450"):
    r""":math:`\log_{10}\nu L_\nu` [erg/s] at 1450 Å or in B, from
    :math:`\log_{10}L_{\rm bol}` [erg/s], Shen et al. (2020) Eq. 5 and
    Table 1."""
    c1, k1, c2, k2 = SHEN20_BC[band]
    lx = jnp.asarray(log10_lbol) - math.log10(L_SUN_ERG_S) - 10.0
    return jnp.asarray(log10_lbol) - jnp.log10(
        c1 * jnp.power(10.0, k1 * lx) + c2 * jnp.power(10.0, k2 * lx))


def m1450_of_log10_l1450(log10_l1450):
    r"""Absolute AB magnitude :math:`M_{1450}` of :math:`\log_{10}\nu
    L_\nu(1450\,{\rm Å})` [erg/s]."""
    log10_lnu = jnp.asarray(log10_l1450) - math.log10(_C_A_S / 1450.0)
    return -2.5 * (log10_lnu - _LOG10_4PI_10PC2) - 48.60


def _gauss_cdf(u):
    return 0.5 * (1.0 + jax.scipy.special.erf(u / math.sqrt(2.0)))


@sector_params
class OpticalAgnParams(SectorParams):
    r"""The freedoms of the ultraviolet, optical and [O III] emission (O1--O3)."""

    sig_uv: float = 0.1
    log10_kbol_oiii: float = 3.544
    sig_oiii: float = 0.38
    host_gr_blue: float = 0.2
    host_gr_red: float = 0.65
    log10_mstar_gr: float = 10.6
    dlog10_mstar_gr: float = 0.3
    sig_dil: float = 0.2
    sed: str = "richards06"

    _STATIC = ("sed",)

    _PARAMS = {
        "sig_uv": Param(
            0.1, (0.02, 1.0), Flat(), "dex",
            "the log-normal scatter of nu L_nu(1450 A) and of every band "
            "scaled from it at fixed L_bol: Shen et al. (2020, Sec. 3.1) find "
            "about 0.1 dex of uncorrelated SED dispersion. The floor keeps "
            "the luminosity function a smooth density; above 1 dex the "
            "correction no longer describes a population", "physical"),
        "log10_kbol_oiii": Param(
            3.544, (2.5, 4.5), Gaussian(3.544, 0.3), "",
            "log10 of L_bol / L_[OIII], the [OIII] 5007 line uncorrected for "
            "extinction: 3500 (Heckman et al. 2004). Provisional "
            "prior width: published bolometric corrections of the line "
            "differ by a few tenths of a dex with the extinction correction "
            "and the luminosity range; the box spans a factor of 100",
            "prior"),
        "sig_oiii": Param(
            0.38, (0.05, 1.0), Flat(), "dex",
            "the log-normal scatter of L_[OIII] at fixed L_bol: 0.38 dex, the "
            "scatter of L_5100/L_[OIII] among type-1 AGN of Heckman et al. "
            "(2004). The floor keeps the function smooth",
            "physical"),
        "host_gr_blue": Param(
            0.2, (0.0, 1.0), Flat(), "mag",
            "rest g - r (AB) of low-mass hosts, below the colour transition: "
            "0.17-0.23 for the Diffstar centrals of 10^11-10^12 Msun haloes "
            "at z = 0.5-1 used by the WP2 prototype. [0, 1] spans the colours "
            "of galaxies", "physical"),
        "host_gr_red": Param(
            0.65, (0.0, 1.0), Flat(), "mag",
            "rest g - r (AB) of massive hosts, above the transition: 0.61-0.70 "
            "for the centrals of 10^14-10^15 Msun haloes at z = 0.5-1 in the "
            "same prototype; the red sequence at z = 0.1 sits near 0.75",
            "physical"),
        "log10_mstar_gr": Param(
            10.6, (9.5, 11.5), Flat(), "log10 Msun",
            "the stellar mass (physical) at the middle of the colour "
            "transition: the prototype's colour rises from 10^12.2 to "
            "10^13 Msun of halo mass, about 10^10.5-10^10.8 Msun of stellar "
            "mass. The box holds the transition masses of z = 0-2",
            "physical"),
        "dlog10_mstar_gr": Param(
            0.3, (0.05, 1.5), Flat(), "dex",
            "the width of that transition (logistic scale). Strictly positive "
            "so the colour is smooth; above 1.5 dex the step is a slope "
            "across all hosts", "physical"),
        "sig_dil": Param(
            0.2, (0.02, 1.0), Flat(), "dex",
            "the scatter of log(L_r^AGN / L_r^host) at fixed L_X and M_*: "
            "the host's M/L at fixed colour (about 0.1 dex, Bell et al. "
            "2003) and the AGN SED (sig_uv), in quadrature. It sets the "
            "width of the smooth step that decides which AGN outshine their "
            "host", "physical"),
    }


class OpticalAgnSector:
    r"""Ultraviolet, optical and [O III] emission on the AGN sector's X-ray
    chain.

    Parameters
    ----------
    agn : AgnSector
        Its luminosity grid, bolometric correction (``kbol``), stellar masses
        and the luminosity distributions of centrals and satellites.
    m1450_max : float
        The magnitude limit of the type-1 sample :meth:`weights` counts
        [AB, :math:`M_{1450}`]; :math:`-22`, the faint end of the quasar
        luminosity function of Kulkarni et al. (2019) at :math:`z \lesssim 1`.
    population : str
        The obscuration class :meth:`weights` counts, ``"type1"`` by default.
    """

    name = "agn_optical"
    differentiable = True

    def __init__(self, agn, *, m1450_max: float = -22.0,
                 population: str = "type1"):
        self.agn = agn
        self.m1450_max = float(m1450_max)
        self.population = str(population)

    # -- O1: bands --------------------------------------------------------
    def log10_lbol(self, log10_lx, ap):
        r""":math:`\log_{10}L_{\rm bol}` [erg/s] at 2--10 keV ``log10_lx``
        [erg/s], with the AGN sector's bolometric correction."""
        lx = jnp.asarray(log10_lx)
        if self.agn.kbol == "duras20":
            return log10_lbol_of_lx_duras20(lx)
        return lx + jnp.log10(ap.k_bol)

    @staticmethod
    def _check(opp):
        if opp.sed not in SED_MODES:
            raise ValueError(f"sed {opp.sed!r} is not one of {SED_MODES}")

    def log10_band(self, log10_lx, ap, band="1450",
                   opp: OpticalAgnParams = None):
        r"""Mean rest-frame :math:`\log_{10}\nu L_\nu` [erg/s] in ``band`` (a
        key of :data:`BAND_WAVELENGTH_A`) of an unextinguished AGN of
        intrinsic 2--10 keV luminosity ``log10_lx`` [erg/s] (O1)."""
        opp = OpticalAgnParams() if opp is None else opp
        self._check(opp)
        if band not in BAND_WAVELENGTH_A:
            raise ValueError(f"band {band!r} is not one of "
                             f"{tuple(BAND_WAVELENGTH_A)}")
        lbol = self.log10_lbol(log10_lx, ap)
        if band in SHEN20_BC:
            return log10_lband_shen20(lbol, band)
        to_b = temple21_to_b() if opp.sed == "temple21" else RICHARDS06_TO_B
        return log10_lband_shen20(lbol, "B") + to_b[band]

    def log10_l1450(self, log10_lx, ap, opp: OpticalAgnParams = None):
        r"""Mean :math:`\log_{10}\nu L_\nu(1450\,{\rm Å})` [erg/s] at
        ``log10_lx`` [erg/s]."""
        return self.log10_band(log10_lx, ap, "1450", opp)

    def m1450(self, log10_lx, ap, opp: OpticalAgnParams = None):
        r"""Mean absolute magnitude :math:`M_{1450}` [AB] of an unextinguished
        AGN at ``log10_lx`` [erg/s]."""
        return m1450_of_log10_l1450(self.log10_l1450(log10_lx, ap, opp))

    def log10_l_oiii(self, log10_lx, ap, opp: OpticalAgnParams = None):
        r"""Median :math:`\log_{10}L_{\rm [O\,III]}` [erg/s],
        :math:`\log L_{\rm bol}` − ``log10_kbol_oiii`` (O2)."""
        opp = OpticalAgnParams() if opp is None else opp
        return self.log10_lbol(log10_lx, ap) - opp.log10_kbol_oiii

    def mean_l_oiii(self, log10_lx, ap, opp: OpticalAgnParams = None):
        r"""Mean :math:`L_{\rm [O\,III]}` [erg/s] at ``log10_lx``: the median
        times the log-normal factor :math:`\exp[(\sigma\ln 10)^2/2]`,
        :math:`\sigma` = ``sig_oiii``."""
        opp = OpticalAgnParams() if opp is None else opp
        return (jnp.power(10.0, self.log10_l_oiii(log10_lx, ap, opp))
                * jnp.exp(0.5 * (opp.sig_oiii * _LN10) ** 2))

    # -- O3: host dilution ------------------------------------------------
    @staticmethod
    def host_g_r(log10_mstar, opp: OpticalAgnParams = None):
        r"""Rest :math:`g-r` [AB] of a host of physical stellar mass
        ``log10_mstar`` [log10 Msun]: a logistic step from ``host_gr_blue``
        to ``host_gr_red``."""
        opp = OpticalAgnParams() if opp is None else opp
        s = jax.nn.sigmoid((jnp.asarray(log10_mstar) - opp.log10_mstar_gr)
                           / opp.dlog10_mstar_gr)
        return opp.host_gr_blue + (opp.host_gr_red - opp.host_gr_blue) * s

    def host_log10_lr(self, log10_mstar, opp: OpticalAgnParams = None):
        r""":math:`\log_{10}\nu L_\nu(6200\,{\rm Å})` [erg/s] of the stars of
        a host of physical stellar mass ``log10_mstar``, from the Bell et al.
        (2003) Table 7 :math:`M/L_r` at :meth:`host_g_r`, Kroupa IMF."""
        a, b = BELL03_GR_R
        log10_ml = a + b * self.host_g_r(log10_mstar, opp) + BELL03_IMF_KROUPA
        log10_lsun_nu = _LOG10_4PI_10PC2 - 0.4 * (M_SUN_R_AB + 48.60)
        return (jnp.asarray(log10_mstar) - log10_ml + log10_lsun_nu
                + math.log10(_C_A_S / BAND_WAVELENGTH_A["r"]))

    def outshine_fraction(self, log10_lx, log10_mstar, ap,
                          opp: OpticalAgnParams = None):
        r"""Probability that an unextinguished AGN at ``log10_lx`` [erg/s]
        outshines, at rest r, a host of physical stellar mass
        ``log10_mstar``, broadcast over the two (O3)."""
        opp = OpticalAgnParams() if opp is None else opp
        d = (self.log10_band(log10_lx, ap, "r", opp)
             - self.host_log10_lr(log10_mstar, opp))
        return _gauss_cdf(d / opp.sig_dil)

    # -- the populations ----------------------------------------------------
    @staticmethod
    def _population_fraction(population, log10_lx, z, op, log10m=None):
        if population not in POPULATIONS:
            raise ValueError(f"population {population!r} is not one of "
                             f"{POPULATIONS}")
        if population == "all":
            return 1.0
        f_obs = obscured_fraction(log10_lx, z, op, log10m=log10m)
        return 1.0 - f_obs if population == "type1" else f_obs

    def _densities(self, field, ap, galaxy_params, opp, op, population,
                   dilution):
        r"""``(d_cen (NM, N_lx), sat)``: the central's
        :math:`{\rm d}N/{\rm d}\log L_X` per halo of the population, and the
        satellites' kernel ``(lg_ms, dn, w_s (N_*, N_lx))`` with the duty
        cycle, population fraction and dilution applied, or ``None``."""
        agn = self.agn
        log10m = jnp.log10(field.m)
        lx = agn.loglx
        prob = agn.p_active_loglx_given_m(log10m, ap, galaxy_params,
                                          h=field.cosmo.h, z=field.z,
                                          field=field)
        d_cen = prob * self._population_fraction(population, lx, field.z, op,
                                                 log10m=log10m)
        if dilution:
            ms_c = agn.log10_mstar(log10m, galaxy_params, h=field.cosmo.h,
                                   z=field.z)
            d_cen = d_cen * self.outshine_fraction(lx[None, :], ms_c[:, None],
                                                   ap, opp)
        sat = None
        if agn.has_satellites(ap):
            lg_ms, dn, prob_s = agn._satellite_kernel(field, ap, galaxy_params)
            w_s = (agn._satellite_duty(ap) * prob_s
                   * self._population_fraction(population, lx, field.z, op))
            if dilution:
                w_s = w_s * self.outshine_fraction(lx[None, :], lg_ms[:, None],
                                                   ap, opp)
            sat = (lg_ms, dn, w_s)
        return log10m, d_cen, sat

    def _phi_lx(self, field, ap, galaxy_params, opp, op, population, dilution):
        r""":math:`\Phi(\log L_X)` [(Mpc/h)^-3 dex^-1] of the population."""
        log10m, d_cen, sat = self._densities(field, ap, galaxy_params, opp, op,
                                             population, dilution)
        dn_dlog10m = field.dndm * field.m * _LN10
        phi = jnp.trapezoid(dn_dlog10m[:, None] * d_cen, log10m, axis=0)
        if sat is not None:
            lg_ms, dn, w_s = sat
            smf_sat = field.integrate(field.dndm[None, :] * dn, axis=-1)
            phi = phi + jnp.trapezoid(smf_sat[:, None] * w_s, lg_ms, axis=0)
        return phi

    def _deposit(self, phi_lx, centre, grid, sig):
        r""":math:`\int{\rm d}\log L_X\,\Phi(\log L_X)\,
        \mathcal{N}({\rm grid};\,{\rm centre}(L_X), \sigma)`."""
        u = (grid[None, :] - centre[:, None]) / sig
        k = jnp.exp(-0.5 * u ** 2) / (sig * math.sqrt(2.0 * math.pi))
        return jnp.trapezoid(phi_lx[:, None] * k, self.agn.loglx, axis=0)

    # -- luminosity functions ---------------------------------------------
    def luminosity_function_1450(self, field, ap, galaxy_params,
                                 opp: OpticalAgnParams = None,
                                 op: ObscurationParams = None, *, m1450=None,
                                 population="type1", dilution=False):
        r""":math:`\Phi(M_{1450})` [(Mpc/h)^-3 mag^-1] at the field's
        redshift.

        .. math::

            \Phi(M) = \int{\rm d}\log L_X\,\Phi_p(\log L_X)\,
                \mathcal{N}\big(M;\,M_{1450}(L_X),\,2.5\,\sigma_{\rm UV}\big),

        with :math:`\Phi_p` the X-ray function of the population ``p``:
        ``"type1"`` (the default, the observed quasar function), ``"type2"``
        (intrinsic, unextinguished; observed, it is removed by
        :math:`A_V \ge` :data:`A_V_TYPE2`) or ``"all"``.
        Centrals and satellites, as in
        :meth:`~ggah_mod.sectors.agn.AgnSector.xlf`; ``dilution=True`` keeps
        only the AGN that outshine their host (O3).
        Magnitudes are for the model's :math:`h`; a function published at
        :math:`h_{\rm pub}` is read at
        :math:`M + 5\log_{10}(h_{\rm pub}/h)` and divided by
        :math:`h_{\rm pub}^3`, as
        :func:`~ggah_mod.sectors.agn.xlf_in_h_units` does for X-rays.
        Returns ``(m1450, phi)``.
        """
        opp = OpticalAgnParams() if opp is None else opp
        grid = (jnp.linspace(-32.0, -14.0, 181) if m1450 is None
                else jnp.asarray(m1450))
        phi_lx = self._phi_lx(field, ap, galaxy_params, opp, op, population,
                              dilution)
        centre = self.m1450(self.agn.loglx, ap, opp)
        return grid, self._deposit(phi_lx, centre, grid, 2.5 * opp.sig_uv)

    def luminosity_function_oiii(self, field, ap, galaxy_params,
                                 opp: OpticalAgnParams = None,
                                 op: ObscurationParams = None, *,
                                 log10_l_oiii=None, population="all",
                                 dilution=False):
        r""":math:`\Phi(\log_{10}L_{\rm [O\,III]})` [(Mpc/h)^-3 dex^-1] of
        the [O III] 5007 Å line, every AGN by default (``population`` as in
        :meth:`luminosity_function_1450`; ``"type2"`` is the narrow-line
        sample), with the log-normal scatter ``sig_oiii``.
        Returns ``(log10_l_oiii, phi)``, luminosities in erg/s."""
        opp = OpticalAgnParams() if opp is None else opp
        grid = (jnp.linspace(38.0, 45.0, 141) if log10_l_oiii is None
                else jnp.asarray(log10_l_oiii))
        phi_lx = self._phi_lx(field, ap, galaxy_params, opp, op, population,
                              dilution)
        centre = self.log10_l_oiii(self.agn.loglx, ap, opp)
        return grid, self._deposit(phi_lx, centre, grid, opp.sig_oiii)

    # -- occupation ------------------------------------------------------
    def occupation(self, field, ap, galaxy_params,
                   opp: OpticalAgnParams = None,
                   op: ObscurationParams = None, *, m1450_max=None,
                   log10_l_oiii_min=None, population=None, dilution=False):
        r"""Mean numbers of central and satellite AGN per halo above a cut,
        ``(n_cen, n_sat)``, each of shape ``(NM,)``.

        The cut is one of ``m1450_max`` (:math:`M_{1450} \le` the value, AB,
        type 1 by default) or ``log10_l_oiii_min``
        (:math:`\log L_{\rm [O\,III]} \ge` the value [erg/s], every AGN by
        default), with the scatter of each band:

        .. math::

            N_{\rm cen}(M_h) = \int{\rm d}\log L_X\,
                \frac{{\rm d}N_p}{{\rm d}\log L_X}(L_X|M_h)\,
                \Phi\!\left[\frac{M_{\rm max} - M_{1450}(L_X)}
                {2.5\,\sigma_{\rm UV}}\right].

        Their sum is the number weight of a volume-limited sample, the
        analogue of :meth:`~ggah_mod.sectors.torus.TorusSector.wise_occupation`;
        ``n_sat`` is zero when ``f_duty_sat`` is.
        """
        opp = OpticalAgnParams() if opp is None else opp
        if (m1450_max is None) == (log10_l_oiii_min is None):
            raise ValueError("give exactly one of m1450_max and "
                             "log10_l_oiii_min")
        lx = self.agn.loglx
        if m1450_max is not None:
            population = "type1" if population is None else population
            sel = _gauss_cdf((m1450_max - self.m1450(lx, ap, opp))
                             / (2.5 * opp.sig_uv))
        else:
            population = "all" if population is None else population
            sel = _gauss_cdf((self.log10_l_oiii(lx, ap, opp)
                              - log10_l_oiii_min) / opp.sig_oiii)
        log10m, d_cen, sat = self._densities(field, ap, galaxy_params, opp, op,
                                             population, dilution)
        n_cen = jnp.trapezoid(d_cen * sel[None, :], lx, axis=-1)
        n_sat = jnp.zeros_like(n_cen)
        if sat is not None:
            lg_ms, dn, w_s = sat
            per_ms = jnp.trapezoid(w_s * sel[None, :], lx, axis=-1)
            n_sat = jnp.trapezoid(dn * per_ms[:, None], lg_ms, axis=0)
        return n_cen, n_sat

    def outshine_fraction_centrals(self, field, ap, galaxy_params,
                                   opp: OpticalAgnParams = None,
                                   op: ObscurationParams = None, *,
                                   log10_lx_min=43.0, population="all"):
        r"""The fraction of the central AGN of the population with
        :math:`\log L_X \ge` ``log10_lx_min`` [erg/s] that outshine their
        host at rest r (O3), averaged over the halo mass function."""
        opp = OpticalAgnParams() if opp is None else opp
        lx = self.agn.loglx
        w = jnp.where(lx >= log10_lx_min, 1.0, 0.0)
        dn_dlog10m = field.dndm * field.m * _LN10

        def total(dilution):
            log10m, d_cen, _ = self._densities(field, ap, galaxy_params, opp,
                                               op, population, dilution)
            per_m = jnp.trapezoid(d_cen * w[None, :], lx, axis=-1)
            return jnp.trapezoid(dn_dlog10m * per_m, log10m)

        return total(True) / total(False)

    def weights(self, field, params: OpticalAgnParams, agn_params,
                galaxy_params, *, obsc=None):
        r"""Optically selected AGN brighter than ``m1450_max`` as a
        **discrete** tracer: centrals at the halo centre, satellites on the
        galaxy sector's satellite profile; the weights are :meth:`occupation`."""
        from .protocol import TracerWeights
        n_cen, n_sat = self.occupation(field, agn_params, galaxy_params,
                                       params, obsc, m1450_max=self.m1450_max,
                                       population=self.population)
        n_all = n_cen + n_sat
        w_ext = n_sat[None, :] * self.agn.galaxies.satellite_uk(field,
                                                                galaxy_params)
        return TracerWeights(w_point=n_cen, w_extended=w_ext, self_pair=n_all,
                             norm=field.number_density(n_all), discrete=True,
                             bias_weight=None, name="agn_optical")
