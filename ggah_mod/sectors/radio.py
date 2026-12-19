r"""Radio emission of galaxies and their black holes: jets, cores and star formation.

A radio sector built on the black-hole chain of :class:`~ggah_mod.sectors.agn.AgnSector`,
so that the X-ray, radio and (later) mid-IR data constrain one population of
black holes.
Its main product is the time-averaged jet power per halo,
:math:`\langle P_{\rm kin}\rangle(M_h, z)`, which
:mod:`~ggah_mod.sectors.budget` turns into the kinetic share of the AGN energy.

The 150 MHz luminosity density of a galaxy has three parts,

.. math::

    L_\nu^{\rm R} = L_\nu^{\rm jet} + L_\nu^{\rm core} + L_\nu^{\rm SF},
    \qquad L_\nu \propto \nu^{\alpha},

each written at fixed stellar mass :math:`M_*` (physical
:math:`M_\odot`) and averaged over the stellar-mass distribution of a halo
(the central's lognormal plus the satellites' conditional stellar-mass function
of the galaxy sector).

**(R1) Radio-loud duty cycle.** The fraction of black holes with an active jet
rises steeply with stellar mass and saturates (Best et al. 2005; Sabater et al.
2019).  The same smooth cap as the X-ray duty cycle
(:func:`~ggah_mod.sectors.agn.duty`):

.. math::

    f_{\rm RL}(M_*, z) = {\rm smin}_{64}\!\left(10^{\log f_{\rm RL,0}
        + \beta_{\rm RL}(\lg M_* - 11) + \gamma_{\rm RL}\log(1+z)},\ 1\right).

**(R2) Jet power.** The jet power is a jet Eddington ratio,
:math:`\lambda_j = P_{\rm jet}/L_{\rm Edd}`, drawn from a broken power law
:math:`\xi_j \propto 1/[(\lambda_j/\lambda_j^*)^{\delta_1} +
(\lambda_j/\lambda_j^*)^{\delta_2}]` on
:math:`10^{-8} \le \lambda_j \le 1`, the shape of the X-ray ERDF
(:func:`~ggah_mod.sectors.agn.erdf`), with the black-hole mass lognormal about
the AGN sector's :math:`\langle\log M_{\rm BH}\rangle(M_*)` with ``sig_bh``.

**(R3) Jet power to radio luminosity.** The cavity calibration of Cavagnolo et
al. (2010), :math:`\log(P_{\rm jet}/10^{42}) = 0.75\log(P_{1.4}/10^{40}) +
1.91`, inverted, with its scatter as a Gaussian in :math:`\log L` and the
normalisation and slope free with the paper's errors as priors; 1.4 GHz is
moved to 150 MHz with :math:`\alpha`.

**(R4) Cores of radiative-mode AGN.** The fundamental plane of Merloni, Heinz &
Di Matteo (2003), :math:`\log L_{5\,\rm GHz} = 0.60\log L_X + 0.78\log
M_{\rm BH} + 7.33`, on the AGN sector's ERDF and duty cycle, with a constant
hard-band bolometric correction ``AgnParams.k_bol`` (the ``duras20``
correction of the X-ray chain is not carried here).

**(R5) Star formation.** The LoTSS relation of Smith et al. (2021),
:math:`\log L_{150} = 0.90\log\psi + 0.33\log(M_*/10^{10}) + 22.22`, on the
main sequence of :mod:`~ggah_mod.sectors.xrb` with its scatter and quenched
offset.

**(R6) Host terms of the jet mode.** At fixed stellar mass the jet duty cycle
of a galaxy depends on where it sits and on its star formation
(:meth:`RadioSector.jet_distribution`): above the halo mass :math:`M_p` =
``lg_mh_rl_pivot`` a central's rises as :math:`(1 + M_h/M_p)^{\kappa_{\rm RL}}`
under the cap of R1, a satellite's is ``f_sat_rl`` times
:math:`(1 + M_h/M_p)^{-\gamma_{\rm sat}^{\rm RL}}`, and a star-forming host's
is ``10**log10_a_sf_rl`` times a quiescent one's at :math:`M_* = 10^{11}\,M_\odot`,
tilted by ``log10_a_sf_rl_mslope`` per dex of :math:`M_*`, normalised so that the
number of jets at fixed :math:`M_*` is unchanged.
At their defaults the jets follow the galaxies, as in R1--R3.

The three components are returned separately.  A luminosity function of the
total is formed as the sum of the components' functions, which counts a galaxy
once per component: exact where one component dominates a galaxy's luminosity,
which is the regime radio-AGN samples are selected in (a radio excess over the
star-formation relation, Part 6 of the plan).

Every function is differentiable in :class:`RadioParams`, in
:class:`~ggah_mod.sectors.agn.AgnParams` and in the galaxy parameters.
The defaults are the maximum a posteriori point of run 137n_v51d, the
multi-band AGN fit of ``ggah_cal`` (``scripts/137n_agn_final_joint_fit.py``; the
:class:`~ggah_mod.sectors.agn.AgnParams` docstring), in which the radio
census of AGN per host constrains the jet mode jointly with the X-ray,
optical and mid-infrared data.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from .agn import (AgnParams, DUTY_CEILING_SHARPNESS, HOST_MSLOPE_PIVOT, LBOL_COEF,
                  _smooth_min, capped_boost, duty, erdf, erdf_agn, halo_mass_suppression,
                  host_duty_ratio, lstar_of_mstar)
from .galaxies import _is_active
from .params import Flat, Gaussian, Param, SectorParams, sector_params

__all__ = ["RadioParams", "RadioSector", "RADIO_COMPONENTS", "LOG10_LEDD_COEF",
           "radio_loud_duty", "log10_l14_of_l150"]

#: :math:`\log_{10}` of the Eddington luminosity per solar mass [erg/s].
LOG10_LEDD_COEF = math.log10(LBOL_COEF)

#: The radio components this sector predicts.
RADIO_COMPONENTS = ("jet", "core", "sf")

#: Jet Eddington-ratio range, definitional: from a jet too faint for any radio
#: survey to the Eddington limit.
LOGLAMJ_MIN, LOGLAMJ_MAX = -8.0, 0.0
#: the jet distribution is tabulated in the median jet Eddington ratio over the ERDF's range
#: widened by this many dex on each side (beyond it the table's edge value is kept)
JET_C_PAD = 8.0

_LN10 = math.log(10.0)

#: Where the jet-mode defaults come from, for the ``why`` texts.
_FIT = ("the MAP of run 137n_v51d, with its Laplace error where the Hessian gives one "
        "(AgnParams docstring)")
_SEC_PER_GYR = 3.15576e16


@sector_params
class RadioParams(SectorParams):
    r"""The radio sector's freedoms (R1--R5 of the module docstring)."""

    # -- R1: radio-loud duty cycle -------------------------------------------
    log10_f_rl0: float = -0.995
    beta_rl: float = 0.743
    gamma_rl: float = 2.447
    # -- R2: jet Eddington-ratio distribution ---------------------------------
    log10_lamj_star: float = -4.153
    delta1_j: float = -2.669
    delta2_j: float = 0.962
    # -- R3: cavity power to radio luminosity --------------------------------
    cav_norm: float = 1.551
    cav_slope: float = 0.759
    sig_cav: float = 0.407
    alpha_radio: float = -0.7
    # -- R4: fundamental plane ----------------------------------------------
    fp_lx: float = 0.60
    fp_mbh: float = 0.78
    fp_norm: float = 7.33
    sig_fp: float = 0.88
    alpha_core: float = 0.0
    # -- R5: star formation ---------------------------------------------------
    sf_sfr: float = 0.90
    sf_mstar: float = 0.33
    sf_norm: float = 22.22
    sig_sf: float = 0.3
    # -- host terms of the jet mode (stage 9) ----------------------------------
    f_sat_rl: float = 0.36
    gamma_sat_rl: float = -0.373
    kappa_rl: float = -0.102
    log10_a_sf_rl: float = 0.228
    log10_a_sf_rl_mslope: float = -1.042
    lg_mh_rl_pivot: float = 13.0

    _STATIC = ()

    _PARAMS = {
        "log10_f_rl0": Param(
            -0.995, (-4.0, 0.5), Flat(), "",
            "log10 of the fraction of black holes with an active jet at "
            "M* = 1e11 Msun, z = 0, before the cap at one. The default, "
            "-1.020 +- 0.028, is " + _FIT + "; the box runs from almost no "
            "jets to the cap binding at 1e11", "physical"),
        "beta_rl": Param(
            0.743, (0.0, 5.0), Flat(), "",
            "the stellar-mass slope of the duty cycle, f_RL ~ M*^beta. The "
            "default, 1.072, is " + _FIT + ". It is shallower than the "
            "2.5 of the fraction above 1e23 W/Hz (Best et al. 2005) because "
            "the black-hole mass, and with it the jet power, also rises with "
            "M*. Zero is no mass dependence", "physical"),
        "gamma_rl": Param(
            2.447, (-3.0, 5.0), Flat(), "",
            "the redshift evolution of the duty cycle, (1+z)^gamma. The "
            "default, 2.685 +- 0.142, is " + _FIT + "; the LoTSS Deep Fields "
            "LERG functions of Kondapally et al. (2022) at 0.5 < z < 2.5 set "
            "it. Zero is no evolution", "physical"),
        "log10_lamj_star": Param(
            -4.153, (-6.0, -0.5), Flat(), "",
            "log10 of the break of the jet Eddington-ratio distribution, "
            "P_jet/L_Edd. The default, -3.971 +- 0.267, is " + _FIT + "; "
            "low-excitation radio galaxies accrete at lambda < 0.01 (Heckman "
            "& Best 2014)", "physical"),
        "delta1_j": Param(
            -2.669, (-3.0, 2.0), Flat(), "",
            "the slope of the jet Eddington-ratio distribution below its "
            "break, as delta1 of the X-ray ERDF; a negative value is a "
            "distribution that falls below the break. The default, "
            "-1.484 +- 0.355, is " + _FIT + ": the data ask for "
            "a distribution peaked at the break. Must stay below delta2_j",
            "physical"),
        "delta2_j": Param(
            0.962, (0.5, 4.0), Flat(), "",
            "the slope above the break. The default, 0.736 +- 0.116, is " + _FIT
            + ". Above one the mean jet power converges at the break; below "
            "one, as at the default, it is set at the top of the "
            "Eddington-ratio grid", "physical"),
        "cav_norm": Param(
            1.551, (0.5, 3.5), Gaussian(1.91, 0.18), "",
            "the normalisation of the cavity calibration, "
            "log(P_jet/1e42 erg/s) = slope log(P_1.4/1e40 erg/s) + norm, "
            "Cavagnolo et al. (2010) Eq. 1, whose value and error are the "
            "prior. The default, 2.310 +- 0.264, is " + _FIT + ", 2.2 sigma "
            "above the prior. It sets the absolute kinetic budget for a given "
            "radio luminosity function, the calibration Part 7 of the plan "
            "names as limiting", "prior"),
        "cav_slope": Param(
            0.759, (0.3, 1.5), Gaussian(0.75, 0.14), "",
            "the slope of the cavity calibration, Cavagnolo et al. (2010), "
            "whose value and error are the prior. The default, 0.940 +- 0.115, "
            "is " + _FIT + ", 1.4 sigma above the prior", "prior"),
        "sig_cav": Param(
            0.407, (0.1, 2.5), Gaussian(1.30, 0.25), "dex",
            "the scatter of the radio luminosity at fixed jet power, carried "
            "as a Gaussian in log L. Cavagnolo et al. (2010, Sect. 4) quote "
            "0.78 dex, a weighted scatter orthogonal to their relation; at "
            "its slope of 0.75 the scatter in log L at fixed P_jet is "
            "0.78 (1 + 1/0.75^2)^(1/2) = 1.30 dex, the prior. The default, "
            "0.705, is " + _FIT + ", 2.4 sigma below the prior, and closer "
            "to the orthogonal 0.78 dex than to its projection", "prior"),
        "alpha_radio": Param(
            -0.7, (-1.5, 0.0), Gaussian(-0.7, 0.1), "",
            "the spectral index of extended jet emission, L_nu ~ nu^alpha, to "
            "move 1.4 GHz to 150 MHz; -0.7 is the usual optically thin "
            "synchrotron value", "physical"),
        "fp_lx": Param(
            0.60, (0.3, 1.0), Gaussian(0.60, 0.11), "",
            "the X-ray coefficient of the radio fundamental plane, Merloni, "
            "Heinz & Di Matteo (2003) Eq. 5, whose error is the prior",
            "prior"),
        "fp_mbh": Param(
            0.78, (0.3, 1.3), Gaussian(0.78, 0.11), "",
            "the black-hole mass coefficient of the fundamental plane, "
            "Merloni et al. (2003), whose error is the prior", "prior"),
        "fp_norm": Param(
            7.33, (0.0, 15.0), Gaussian(7.33, 4.07), "",
            "the normalisation of the fundamental plane, Merloni et al. "
            "(2003), whose error is the prior", "prior"),
        "sig_fp": Param(
            0.88, (0.2, 1.5), Flat(), "dex",
            "the scatter of the fundamental plane, 0.88 dex in Merloni et al. "
            "(2003)", "physical"),
        "alpha_core": Param(
            0.0, (-1.0, 0.5), Flat(), "",
            "the spectral index of a core, to move 5 GHz to 150 MHz; zero is "
            "a flat, self-absorbed core", "physical"),
        "sf_sfr": Param(
            0.90, (0.5, 1.5), Gaussian(0.90, 0.01), "",
            "the SFR slope of the 150 MHz star-formation relation, Smith et "
            "al. (2021), whose error is the prior", "prior"),
        "sf_mstar": Param(
            0.33, (-0.5, 1.0), Gaussian(0.33, 0.04), "",
            "the stellar-mass term of that relation, Smith et al. (2021)",
            "prior"),
        "sf_norm": Param(
            22.22, (21.0, 23.5), Gaussian(22.22, 0.02), "log10(W/Hz)",
            "the normalisation of that relation at SFR = 1 Msun/yr and "
            "M* = 1e10 Msun, Smith et al. (2021)", "prior"),
        "sig_sf": Param(
            0.3, (0.0, 0.8), Flat(), "dex",
            "the scatter of L_150 at fixed SFR and M*; Smith et al. (2021) "
            "find SFRs good to < 0.5 dex once the mass term is included",
            "physical"),
        "f_sat_rl": Param(
            0.36, (0.0, 2.0), Gaussian(1.0, 0.5), "",
            "the jet duty cycle of a satellite relative to a central of the "
            "same stellar mass, in hosts below lg_mh_rl_pivot "
            "(RadioSector.jet_distribution). ONE IS THE STAGE-8 MODEL, BIT FOR "
            "BIT: satellites follow the galaxies; the default, 0.36, is "
            "the MAP of run 137n_v51d. Best et al. "
            "(2007) find the brightest cluster galaxies more often radio-loud "
            "than other galaxies of the same stellar mass, and Pan et al. "
            "(2026, arXiv:2605.23750) find 75 per cent of the cluster-"
            "associated FRI galaxies of LoTSS DR2 to be brightest cluster "
            "galaxies; that preference for centrals in massive haloes is "
            "kappa_rl's. The prior is centred on no preference "
            "and 0.5 wide, so a satellite three times less often radio-loud "
            "is 1.3 sigma away; the box reaches 2 as f_duty_sat's does",
            "prior"),
        "gamma_sat_rl": Param(
            -0.373, (-1.0, 3.0), Gaussian(0.0, 0.5), "",
            "how the satellite jet duty falls with the host's halo mass above "
            "lg_mh_rl_pivot, f_sat_rl S(M_h) with S = "
            "halo_mass_suppression(log10 M_h, gamma_sat_rl, lg_mh_rl_pivot): "
            "one well below the pivot, (M_h/M_p)^(-gamma_sat_rl) well above. "
            "ZERO IS THE STAGE-8 MODEL, BIT FOR BIT. No measurement of the "
            "slope is adopted: the prior is that of AgnParams.gamma_sat",
            "prior"),
        "kappa_rl": Param(
            -0.102, (-1.0, 2.0), Gaussian(0.3, 0.3), "",
            "how the jet duty of a central rises with its halo mass above "
            "lg_mh_rl_pivot, f_RL,cen = f_RL(M*) capped_boost(B, f_RL(M*)) "
            "with B = halo_mass_suppression(log10 M_h, -kappa_rl, "
            "lg_mh_rl_pivot): one well below the pivot, (M_h/M_p)^kappa_rl "
            "well above it, capped smoothly at one, for the "
            "hot-halo fuelling that puts luminous radio AGN at the centres of "
            "groups and clusters. ZERO IS THE STAGE-8 MODEL, BIT FOR BIT; the "
            "default, -0.102, is the MAP of run 137n_v51d. The fraction of radio AGN "
            "in clusters rises with "
            "radio luminosity at fixed stellar mass (Croston et al. 2019, "
            "LoTSS DR1), and brightest cluster galaxies are more often "
            "radio-loud than other galaxies of their stellar mass (Best et "
            "al. 2007). The prior, 0.3 +- 0.3, is a factor 2 per decade of "
            "halo mass above the pivot, and admits none at 1 sigma; it is a "
            "reading of these trends, not a fit",
            "prior"),
        "log10_a_sf_rl": Param(
            0.228, (-2.0, 1.0), Gaussian(-0.4, 0.3), "",
            "log10 of the jet duty cycle of a star-forming host relative to a "
            "quiescent one at fixed M*, applied through "
            "host_duty_ratio(1 - f_q, 1 - f_bar_q, log10_a_sf_rl), normalised "
            "so that the number of jets at fixed M* does not change. ZERO IS "
            "THE STAGE-8 MODEL, BIT FOR BIT; the default, 0.228, is the "
            "MAP of run 137n_v51d. The prior is "
            "Kondapally et al. (2022, Sec. 5, Fig. 10): at M* = 1e11 Msun the "
            "LERG fraction of star-forming hosts rises by a factor of about 4 "
            "from 0.3 < z < 0.5 to z ~ 1.5, where it slightly exceeds that of "
            "quiescent hosts, which does not evolve; at z < 0.5 a star-forming "
            "host is therefore 2.5-4 times less often a LERG, -0.4 +- 0.3. "
            "Their stellar-mass slopes differ (beta = 1.5 against 2.5), which "
            "this normalisation does not carry; log10_a_sf_rl_mslope does",
            "prior"),
        "log10_a_sf_rl_mslope": Param(
            -1.042, (-3.0, 3.0), Gaussian(0.0, 1.5), "1/dex",
            "the slope of log10 A_sf in log10 M*, about M* = 1e11 Msun "
            "(agn.HOST_MSLOPE_PIVOT): log10 A_sf(M*) = log10_a_sf_rl + slope "
            "(log10 M* - 11). ZERO IS THE MASS-INDEPENDENT TERM, BIT FOR BIT; "
            "the default, -1.042, is the MAP of run 137n_v51d. Kondapally et al. "
            "(2025, fig:lerg_frac_sfr_ms) "
            "find star-forming hosts more often LERGs than quiescent ones below "
            "1e11 Msun and less often above it, at 0.3 < z < 0.7: the ratio "
            "falls by about 1.4 dex per dex of M*; the prior, 0 +- 1.5, takes "
            "no sign from that",
            "prior"),
        "lg_mh_rl_pivot": Param(
            13.0, (12.0, 14.5), Flat(), "log10 h^-1 Msun",
            "M_p of gamma_sat_rl and kappa_rl, the halo mass above which the "
            "satellite jets are suppressed and the central jets boosted, in "
            "the field's mass definition. Read only when one of them is "
            "non-zero. The box runs from Milky-Way groups to rich clusters; "
            "flat, because where the hot-halo mode sets in is what a fit is "
            "to find",
            "physical"),
    }


def radio_loud_duty(log10_mstar, p: RadioParams, z=0.0):
    r""":math:`f_{\rm RL}(M_*, z)` (R1), capped smoothly at one as
    :func:`~ggah_mod.sectors.agn.duty` is."""
    lg = (p.log10_f_rl0 + p.beta_rl * (jnp.asarray(log10_mstar) - 11.0)
          + p.gamma_rl * jnp.log10(1.0 + jnp.asarray(z)))
    return _smooth_min(jnp.power(10.0, lg), 1.0, DUTY_CEILING_SHARPNESS)


def log10_l14_of_l150(log10_l150, alpha):
    r""":math:`\log_{10}\nu L_\nu` at 1.4 GHz [erg/s] from
    :math:`\log_{10}L_\nu` at 150 MHz [W/Hz], for :math:`L_\nu\propto\nu^\alpha`."""
    return (jnp.asarray(log10_l150) + 7.0 + math.log10(1.4e9)
            + alpha * math.log10(1400.0 / 150.0))


class RadioSector:
    r"""Radio emission at fixed stellar mass and per halo.

    Parameters
    ----------
    agn : AgnSector
        The black-hole chain read for :math:`\langle\log M_{\rm BH}\rangle(M_*)`,
        ``sig_bh``, the ERDF and the duty cycle, and through it the galaxy
        sector (the stellar-mass distribution of a halo).
    lg_ms : array, optional
        Physical :math:`\log_{10}M_*` grid on which a halo's stellar mass is
        distributed; 8 to 12.5 by 0.025 dex by default.
    log10_l150 : array, optional
        :math:`\log_{10}(L_{150}/{\rm W\,Hz^{-1}})` grid of the distributions;
        19 to 29 by 0.05 dex by default.
    n_gh : int
        Gauss--Hermite nodes for the Gaussian scatter of every component.
    log10_l150_min : float
        The luminosity limit of the radio-AGN sample :meth:`weights` counts
        [log10 W/Hz at 150 MHz]; 10^23 W/Hz by default, a common LoTSS
        radio-AGN limit.  Above it a sample needs the radio excess over star
        formation to classify its AGN: star-forming galaxies outnumber AGN up
        to about 10^23.7 W/Hz in the local 150 MHz luminosity function of
        Sabater et al. (2019, Table 3).
    """

    name = "radio"
    differentiable = True

    def __init__(self, agn, *, lg_ms=None, log10_l150=None, n_lamj: int = 801,
                 n_gh: int = 32, log10_l150_min: float = 23.0):
        self.agn = agn
        self.log10_l150_min = float(log10_l150_min)
        self.lg_ms = (jnp.linspace(8.0, 12.5, 181) if lg_ms is None
                      else jnp.asarray(lg_ms, dtype=float))
        self.log10_l150 = (jnp.linspace(19.0, 29.0, 201) if log10_l150 is None
                           else jnp.asarray(log10_l150, dtype=float))
        self.loglamj = jnp.linspace(LOGLAMJ_MIN, LOGLAMJ_MAX, int(n_lamj))
        # the median jet Eddington ratio of a (M*, L) pair, on which the jet distribution is
        # tabulated: the ERDF's range widened by JET_C_PAD dex on each side, at its spacing
        dx = (LOGLAMJ_MAX - LOGLAMJ_MIN) / (int(n_lamj) - 1)
        n_c = int(round((LOGLAMJ_MAX - LOGLAMJ_MIN + 2 * JET_C_PAD) / dx)) + 1
        self._jet_c_grid = jnp.linspace(LOGLAMJ_MIN - JET_C_PAD, LOGLAMJ_MAX + JET_C_PAD, n_c)
        tw = np.full(int(n_lamj), dx)
        tw[[0, -1]] = 0.5 * dx
        self._lamj_trap_w = jnp.asarray(tw)
        x, w = np.polynomial.hermite_e.hermegauss(int(n_gh))
        self._gh_x = jnp.asarray(x)
        self._gh_w = jnp.asarray(w / w.sum())

    # -- R2: the jet Eddington-ratio distribution ------------------------------
    def _xi_j(self, p):
        """Unnormalised jet ERDF on :attr:`loglamj`, and its integral per dex."""
        xi = erdf(self.loglamj, p.log10_lamj_star, p.delta1_j, p.delta2_j)
        return xi, jnp.trapezoid(xi, self.loglamj)

    def p_log10_lamj(self, loglam, p: RadioParams):
        r""":math:`\xi_j(\log\lambda_j)` per dex, normalised on
        :math:`[10^{-8}, 1]`, zero outside it."""
        _, norm = self._xi_j(p)
        loglam = jnp.asarray(loglam)
        inside = (loglam >= LOGLAMJ_MIN) & (loglam <= LOGLAMJ_MAX)
        val = erdf(jnp.clip(loglam, LOGLAMJ_MIN, LOGLAMJ_MAX),
                   p.log10_lamj_star, p.delta1_j, p.delta2_j) / norm
        return jnp.where(inside, val, 0.0)

    def _sf_lamj(self, loglam, p):
        r""":math:`P(\log\lambda_j > {\rm loglam})`, the complementary CDF."""
        xi, norm = self._xi_j(p)
        dx = self.loglamj[1] - self.loglamj[0]
        cdf = jnp.concatenate([jnp.zeros(1),
                               jnp.cumsum(0.5 * (xi[1:] + xi[:-1]) * dx)]) / norm
        return 1.0 - jnp.interp(loglam, self.loglamj, cdf, left=0.0, right=1.0)

    def mean_lamj(self, p: RadioParams):
        r""":math:`\langle\lambda_j\rangle` over the jet ERDF."""
        xi, norm = self._xi_j(p)
        return jnp.trapezoid(xi * jnp.power(10.0, self.loglamj),
                             self.loglamj) / norm

    # -- per stellar mass ---------------------------------------------------
    def _mu_bh(self, log10_mstar, ap, z):
        return self.agn._mbh(jnp.asarray(log10_mstar), ap, z)

    def _sig_bh(self, ap):
        return self.agn._sigma_bh_at_fixed_mstar(ap)

    def f_rl(self, log10_mstar, p: RadioParams, z=0.0):
        """:func:`radio_loud_duty`."""
        return radio_loud_duty(log10_mstar, p, z)

    def mean_jet_power_given_mstar(self, log10_mstar, p: RadioParams,
                                   ap: AgnParams, *, z=0.0):
        r""":math:`f_{\rm RL}\langle P_{\rm jet}\rangle(M_*)` [erg/s], the
        time-averaged jet power of a galaxy of stellar mass ``log10_mstar``:

        .. math::

            f_{\rm RL}(M_*)\,\langle\lambda_j\rangle\,1.26\times10^{38}\,
            10^{\langle\log M_{\rm BH}\rangle}e^{(\ln10\,\sigma_{\rm BH})^2/2}.

        It does not depend on the radio calibration (R3): the jet power is the
        primary quantity, the radio luminosity is derived from it.
        """
        ms = jnp.asarray(log10_mstar)
        mbh = (jnp.power(10.0, self._mu_bh(ms, ap, z) + LOG10_LEDD_COEF)
               * jnp.exp(0.5 * (_LN10 * self._sig_bh(ap)) ** 2))
        return self.f_rl(ms, p, z) * self.mean_lamj(p) * mbh

    def _jet_lamj(self, log10_l150, log10_mstar, p, ap, z):
        r"""``(loglam, jac, w)``: the jet Eddington ratio that gives ``log10_l150`` at each
        Gauss--Hermite node of the combined scatter, shape ``(N*, NL, n_gh)``, the Jacobian
        :math:`d\log\lambda/d\log L`, and the node weights.  Kept for callers outside the
        package; the sector integrates the scatter with :meth:`_jet_table`, whose result is
        smooth in the parameters where the nodes would cross the ERDF's truncation."""
        s = p.cav_slope
        g = (self._jet_scatter(p, ap) / s) * self._gh_x
        c = self._jet_c(log10_l150, log10_mstar, p, ap, z)
        return c[:, :, None] - s * g[None, None, :], s, self._gh_w

    def _jet_scatter(self, p, ap):
        r"""The scatter of the jet Eddington ratio at fixed :math:`L` and :math:`M_*` [dex]:
        the cavity slope times the combined scatter of :math:`\log L` at fixed jet power and
        of the black-hole mass, :math:`s\,(\sigma_{\rm cav}^2 + (\sigma_{\rm BH}/s)^2)^{1/2}`."""
        s = p.cav_slope
        return s * jnp.sqrt(p.sig_cav ** 2 + (self._sig_bh(ap) / s) ** 2)

    def _jet_c(self, log10_l150, log10_mstar, p, ap, z):
        r"""The median jet :math:`\log\lambda_j` that gives ``log10_l150`` at
        ``log10_mstar`` (the scatter at zero), shape ``(N*, NL)``: the cavity calibration
        :math:`\log P_{\rm jet} = 42 + {\rm cav\_norm} + s(\log L_{1.4} - 40)` [erg/s]
        divided by the Eddington luminosity of :math:`\langle\log M_{\rm BH}\rangle(M_*)`."""
        l14 = log10_l14_of_l150(jnp.atleast_1d(jnp.asarray(log10_l150)), p.alpha_radio)
        mu = self._mu_bh(jnp.atleast_1d(jnp.asarray(log10_mstar)), ap, z)
        return (42.0 + p.cav_norm + p.cav_slope * (l14[None, :] - 40.0)
                - LOG10_LEDD_COEF - mu[:, None])

    def _jet_table(self, p, ap, kind):
        r"""``(y, dy)``: the jet ERDF, normalised on :math:`[10^{-8}, 1]` and zero outside it,
        convolved with the Gaussian scatter of :meth:`_jet_scatter`, and its derivative in
        :math:`c`, on :attr:`_jet_c_grid`.

        ``kind="pdf"`` gives :math:`\int \xi_j(u)\,N(c - u; S)\,du` per dex of :math:`c`;
        ``kind="sf"`` gives :math:`\int \xi_j(u)\,\Phi((u - c)/S)\,du`, the probability that
        the jet's Eddington ratio exceeds the median :math:`c`.  The integral runs over the fixed
        :attr:`loglamj` grid, so the truncation of the ERDF at its ends is integrated exactly
        and the result is smooth in every parameter (Gauss--Hermite nodes placed by the
        parameters would cross the truncation and make it jump)."""
        xi, norm = self._xi_j(p)
        w = self._lamj_trap_w * xi / norm
        S = self._jet_scatter(p, ap)
        d = (self._jet_c_grid[:, None] - self.loglamj[None, :]) / S
        phi = jnp.exp(-0.5 * d ** 2) / (S * math.sqrt(2.0 * math.pi))
        pdf = jnp.sum(phi * w[None, :], axis=-1)
        if kind == "pdf":
            return pdf, jnp.sum(-phi * d / S * w[None, :], axis=-1)
        return jnp.sum(jax.scipy.special.ndtr(-d) * w[None, :], axis=-1), -pdf

    def _jet_lookup(self, c, table):
        """Cubic Hermite interpolation of ``table = (y, dy)`` on :attr:`_jet_c_grid` at ``c``,
        continuous with its first derivative; the edge values beyond the grid."""
        y, dy = table
        g = self._jet_c_grid
        h = g[1] - g[0]
        n = g.shape[0]
        cc = jnp.clip(c.ravel(), g[0], g[-1])
        t = (cc - g[0]) / h
        i = jnp.clip(jnp.floor(t).astype(jnp.int32), 0, n - 2)
        u = t - i
        u2, u3 = u * u, u * u * u
        out = ((2 * u3 - 3 * u2 + 1) * y[i] + (u3 - 2 * u2 + u) * h * dy[i]
               + (-2 * u3 + 3 * u2) * y[i + 1] + (u3 - u2) * h * dy[i + 1])
        return out.reshape(c.shape)

    def p_log10_l150_jet(self, log10_mstar, p: RadioParams, ap: AgnParams, *,
                         z=0.0, log10_l150=None):
        r""":math:`dP(\log L_{150}^{\rm jet}|M_*)/d\log L`, shape ``(N*, NL)``,
        per dex, integrating to :math:`f_{\rm RL}(M_*)` (R1--R3): the cavity slope times the
        jet ERDF convolved with the scatter, at the median Eddington ratio of each pair."""
        ll = self.log10_l150 if log10_l150 is None else jnp.asarray(log10_l150)
        ms = jnp.atleast_1d(jnp.asarray(log10_mstar, dtype=float))
        c = self._jet_c(ll, ms, p, ap, z)
        dens = self._jet_lookup(c, self._jet_table(p, ap, "pdf")) * p.cav_slope
        return dens * self.f_rl(ms, p, z)[:, None]

    def jet_fraction_above(self, log10_mstar, log10_l150_min, p: RadioParams,
                           ap: AgnParams, *, z=0.0):
        r"""The fraction of galaxies of stellar mass ``log10_mstar`` whose jet
        is brighter than ``log10_l150_min`` [W/Hz]: the radio-loud fraction a
        survey measures above that luminosity (Best et al. 2005; Sabater et
        al. 2019), shape ``(N*,)``."""
        ms = jnp.atleast_1d(jnp.asarray(log10_mstar, dtype=float))
        c = self._jet_c(jnp.atleast_1d(log10_l150_min), ms, p, ap, z)
        frac = self._jet_lookup(c, self._jet_table(p, ap, "sf"))[:, 0]
        return frac * self.f_rl(ms, p, z)

    def p_log10_l150_core(self, log10_mstar, p: RadioParams, ap: AgnParams, *,
                          z=0.0, log10_l150=None):
        r""":math:`dP(\log L_{150}^{\rm core}|M_*)/d\log L` (R4), shape
        ``(N*, NL)``, integrating to the X-ray duty cycle.

        With a constant bolometric correction,
        :math:`\log L_X = \log\lambda + \log M_{\rm BH} + \log(1.26\times10^{38})
        - \log k_{\rm bol}`, so the fundamental plane is
        :math:`\log L_5 = a\log\lambda + (a+b)\log M_{\rm BH} + {\rm const}`,
        and the black-hole scatter at fixed :math:`M_*` adds
        :math:`(a+b)\sigma_{\rm BH}` in quadrature to the plane's own.
        The ERDF is the AGN sector's, with its break at
        :func:`~ggah_mod.sectors.agn.lstar_of_mstar`, normalised on the
        sector's :math:`\log\lambda` grid.
        """
        ll = self.log10_l150 if log10_l150 is None else jnp.asarray(log10_l150)
        ms = jnp.atleast_1d(jnp.asarray(log10_mstar, dtype=float))
        a, b = p.fp_lx, p.fp_mbh
        sig = jnp.sqrt(p.sig_fp ** 2 + ((a + b) * self._sig_bh(ap)) ** 2)
        mu = self._mu_bh(ms, ap, z)
        # log nu L_nu(5 GHz) [erg/s] from L_nu(150 MHz) [W/Hz]
        l5 = (ll + 7.0 + math.log10(5e9)
              - p.alpha_core * math.log10(150.0 / 5000.0))
        const = (a * (LOG10_LEDD_COEF - jnp.log10(ap.k_bol)) + p.fp_norm)
        # the median log lambda of each (M*, L) pair; the scatter, sig / a in log lambda, is
        # integrated over the sector's fixed log lambda grid, so that the ERDF's truncation at the
        # grid's ends is integrated exactly and the density is smooth in every parameter
        c = (l5[None, :] - (a + b) * mu[:, None] - const) / a
        S = sig / a
        lstar = lstar_of_mstar(ms, ap, z)
        grid = self.agn.loglam
        e_grid = erdf_agn(grid[None, :], lstar[:, None], ap, ms[:, None], z=z)
        norm = jnp.trapezoid(e_grid, grid, axis=-1)
        dg = jnp.diff(grid)
        tw = 0.5 * (jnp.concatenate([dg, jnp.zeros(1)]) + jnp.concatenate([jnp.zeros(1), dg]))
        en = e_grid * tw[None, :] / norm[:, None]
        k = jnp.exp(-0.5 * ((c[:, :, None] - grid[None, None, :]) / S) ** 2) / (
            S * math.sqrt(2.0 * math.pi))
        dens = jnp.sum(k * en[:, None, :], axis=-1) / a
        return dens * self.agn._duty_above_cut(ms, ap, z)[:, None]

    def p_log10_l150_sf(self, log10_mstar, p: RadioParams, xp=None, *, z=0.0,
                        red_fraction=None, log10_l150=None):
        r""":math:`dP(\log L_{150}^{\rm SF}|M_*)/d\log L` (R5), shape
        ``(N*, NL)``, integrating to one: every galaxy forms some stars.

        :math:`\log\psi` is Gaussian about the main sequence of
        :func:`~ggah_mod.sectors.xrb.log10_sfr_main_sequence` with
        ``sigma_sfr``, a fraction ``red_fraction`` offset by
        ``dlog10_sfr_red`` (:class:`~ggah_mod.sectors.xrb.XrbParams`), as
        :func:`~ggah_mod.sectors.xrb.mean_sfr` assumes.
        """
        from .xrb import XrbParams, log10_sfr_main_sequence
        xp = XrbParams() if xp is None else xp
        ll = self.log10_l150 if log10_l150 is None else jnp.asarray(log10_l150)
        ms = jnp.atleast_1d(jnp.asarray(log10_mstar, dtype=float))
        f_red = (jnp.zeros_like(ms) if red_fraction is None
                 else jnp.broadcast_to(jnp.asarray(red_fraction), ms.shape))
        sig = jnp.sqrt(p.sig_sf ** 2 + (p.sf_sfr * xp.sigma_sfr) ** 2)
        base = (p.sf_sfr * log10_sfr_main_sequence(ms, z)
                + p.sf_mstar * (ms - 10.0) + p.sf_norm)

        def gauss(mean):
            u = (ll[None, :] - mean[:, None]) / sig
            return jnp.exp(-0.5 * u ** 2) / (sig * math.sqrt(2.0 * math.pi))

        return ((1.0 - f_red)[:, None] * gauss(base)
                + f_red[:, None] * gauss(base + p.sf_sfr * xp.dlog10_sfr_red))

    def p_log10_l150(self, log10_mstar, p, ap, *, component="jet", z=0.0,
                     xp=None, red_fraction=None, log10_l150=None):
        """The distribution of one of :data:`RADIO_COMPONENTS`, or their sum
        (``"total"``, see the module docstring)."""
        if component == "total":
            return sum(self.p_log10_l150(log10_mstar, p, ap, component=c, z=z,
                                         xp=xp, red_fraction=red_fraction,
                                         log10_l150=log10_l150)
                       for c in RADIO_COMPONENTS)
        if component == "jet":
            return self.p_log10_l150_jet(log10_mstar, p, ap, z=z,
                                         log10_l150=log10_l150)
        if component == "core":
            return self.p_log10_l150_core(log10_mstar, p, ap, z=z,
                                          log10_l150=log10_l150)
        if component == "sf":
            return self.p_log10_l150_sf(log10_mstar, p, xp, z=z,
                                        red_fraction=red_fraction,
                                        log10_l150=log10_l150)
        raise ValueError(f"unknown radio component {component!r}; expected one "
                         f"of {RADIO_COMPONENTS + ('total',)}")

    # -- per halo ----------------------------------------------------------
    def _distribution_parts(self, field, galaxy_params):
        r"""``(cen, sat)``: the central's and the satellites' galaxies per
        halo per dex on :attr:`lg_ms`, each of shape ``(NM, N*)`` and cut at
        ``lg_mstar_min`` (:meth:`stellar_mass_distribution`)."""
        lgm = jnp.log10(field.m)
        h, z = field.cosmo.h, field.z
        mu = self.agn.log10_mstar(lgm, galaxy_params, h=h, z=z)
        sig = jnp.maximum(self.agn.sigma_mstar(lgm, galaxy_params, h=h, z=field.z), 1e-3)
        u = (self.lg_ms[None, :] - mu[:, None]) / sig[:, None]
        cen = jnp.exp(-0.5 * u ** 2) / (sig[:, None] * math.sqrt(2 * math.pi))
        cut = (self.lg_ms >= self.agn.lg_mstar_min)[None, :]
        _, sat = self.agn.galaxies.satellite_csmf_msun(
            field, galaxy_params, lg_ms_msun=self.lg_ms)
        return jnp.where(cut, cen, 0.0), jnp.where(cut, jnp.asarray(sat).T, 0.0)

    @staticmethod
    def jet_host_terms_active(p: RadioParams) -> bool:
        r"""Whether a host term of the jet mode can move a number: any of
        ``f_sat_rl`` away from one, ``gamma_sat_rl``, ``kappa_rl`` or
        ``log10_a_sf_rl`` away from zero, or any value under tracing."""
        return (_is_active(getattr(p, "f_sat_rl", 1.0) - 1.0)
                or any(_is_active(getattr(p, n, 0.0)) for n in
                       ("gamma_sat_rl", "kappa_rl", "log10_a_sf_rl",
                        "log10_a_sf_rl_mslope")))

    def jet_distribution(self, field, p: RadioParams, galaxy_params, *,
                         satellites=True):
        r"""``(lg_ms, dn)``: :meth:`stellar_mass_distribution` with each galaxy
        weighted by the host terms of its jet duty cycle, shape ``(NM, N*)``:

        .. math::

            \frac{{\rm d}N^{\rm jet}}{{\rm d}\lg M_*} =
                \frac{{\rm d}N_{\rm c}}{{\rm d}\lg M_*}\,c(B, f_{\rm RL})
                \,D_{\rm c} + \frac{{\rm d}N_{\rm s}}{{\rm d}\lg M_*}\,
                f_{\rm sat}^{\rm RL}\,S(M_h)\,D_{\rm s},

        with :math:`B(M_h) = (1 + M_h/M_p)^{\kappa_{\rm RL}}` and
        :math:`S(M_h) = (1 + M_h/M_p)^{-\gamma_{\rm sat}^{\rm RL}}`
        (:func:`~ggah_mod.sectors.agn.halo_mass_suppression`, one-sided: one
        below :math:`M_p` = ``lg_mh_rl_pivot``), :math:`c` the cap
        :func:`~ggah_mod.sectors.agn.capped_boost`, so that
        :math:`f_{\rm RL}c` stays below one, and
        :math:`D_x` = :func:`~ggah_mod.sectors.agn.host_duty_ratio` of
        :math:`1 - f_q^x` and :math:`1 - \bar f_q(M_*)` with ``log10_a_sf_rl``.
        :math:`\bar f_q` is
        :meth:`~ggah_mod.sectors.galaxies.GalaxySector.mean_red_fraction` over
        this sector's own centrals and satellites, so the number of jets at
        fixed :math:`M_*` does not depend on ``log10_a_sf_rl``.
        At the null of the four (``lg_mh_rl_pivot`` alone moves nothing) it is
        :meth:`stellar_mass_distribution`, bit for bit.
        The jet terms (:meth:`mean_jet_power`, :meth:`occupation`,
        :meth:`luminosity_function` of the jet) integrate it; the cores (R4)
        and star formation (R5) do not.
        """
        if not self.jet_host_terms_active(p):
            return self.stellar_mass_distribution(field, galaxy_params,
                                                  satellites=satellites)
        cen, sat = self._distribution_parts(field, galaxy_params)
        lgm = jnp.log10(field.m)
        f_rl = self.f_rl(self.lg_ms, p, field.z)
        w_c = capped_boost(halo_mass_suppression(lgm, -p.kappa_rl,
                                                 p.lg_mh_rl_pivot)[:, None],
                           f_rl[None, :])
        w_s = p.f_sat_rl * halo_mass_suppression(lgm, p.gamma_sat_rl,
                                                 p.lg_mh_rl_pivot)[:, None]
        slope = getattr(p, "log10_a_sf_rl_mslope", 0.0)
        if _is_active(p.log10_a_sf_rl) or _is_active(slope):
            gal = self.agn.galaxies
            f_bar = gal.mean_red_fraction(field, galaxy_params, self.lg_ms,
                                          dn_cen=cen.T, dn_sat=sat.T)
            ms = self.lg_ms[:, None]
            f_c = gal.red_fraction(field, galaxy_params, "cen", log10_mstar=ms)
            f_s = gal.red_fraction(field, galaxy_params, "sat", log10_mstar=ms)
            sf_bar = (1.0 - f_bar)[:, None]
            a_sf = (p.log10_a_sf_rl if not _is_active(slope) else
                    p.log10_a_sf_rl + slope * (ms - HOST_MSLOPE_PIVOT))
            w_c = w_c * host_duty_ratio(1.0 - f_c, sf_bar, a_sf).T
            w_s = w_s * host_duty_ratio(1.0 - f_s, sf_bar, a_sf).T
        dn = cen * w_c
        if satellites:
            dn = dn + sat * w_s
        return self.lg_ms, dn

    def stellar_mass_distribution(self, field, galaxy_params, *,
                                  satellites=True):
        r"""``(lg_ms, dn)``: galaxies per halo per dex of physical
        :math:`M_*` on :attr:`lg_ms`, shape ``(NM, N*)``.

        The central is lognormal about the galaxy sector's relation with its
        scatter (:meth:`~ggah_mod.sectors.agn.AgnSector.log10_mstar`,
        :meth:`~ggah_mod.sectors.agn.AgnSector.sigma_mstar`), and the
        satellites are the galaxy sector's conditional stellar-mass function,
        both cut at the AGN sector's ``lg_mstar_min`` as its black holes are.
        """
        cen, sat = self._distribution_parts(field, galaxy_params)
        return self.lg_ms, (cen + sat if satellites else cen)

    def mean_jet_power(self, field, p: RadioParams, ap: AgnParams,
                       galaxy_params, *, satellites=True):
        r""":math:`\langle P_{\rm kin}\rangle(M_h, z)` [erg/s], the
        time-averaged jet power of every galaxy in a halo, shape ``(NM,)``:

        .. math::

            \langle P_{\rm kin}\rangle(M_h) = \int{\rm d}\lg M_*\,
            \frac{{\rm d}N}{{\rm d}\lg M_*}(M_*|M_h)\,f_{\rm RL}(M_*)\,
            \langle P_{\rm jet}\rangle(M_*).

        The input to the kinetic channel of :mod:`~ggah_mod.sectors.budget`.
        The galaxies carry the host terms of their jet duty cycle
        (:meth:`jet_distribution`).
        """
        lg, dn = self.jet_distribution(field, p, galaxy_params,
                                       satellites=satellites)
        pj = self.mean_jet_power_given_mstar(lg, p, ap, z=field.z)
        return jnp.trapezoid(dn * pj[None, :], lg, axis=-1)

    def occupation(self, field, p: RadioParams, ap: AgnParams, galaxy_params,
                   log10_l150_min, *, satellites=True):
        r"""Mean number of jet-mode radio AGN brighter than
        ``log10_l150_min`` [W/Hz at 150 MHz] per halo, shape ``(NM,)``: the
        number weight of a luminosity-limited radio-AGN sample, with the
        host terms of :meth:`jet_distribution`."""
        lg, dn = self.jet_distribution(field, p, galaxy_params,
                                       satellites=satellites)
        frac = self.jet_fraction_above(lg, log10_l150_min, p, ap, z=field.z)
        return jnp.trapezoid(dn * frac[None, :], lg, axis=-1)

    def luminosity_function(self, field, p: RadioParams, ap: AgnParams,
                            galaxy_params, *, component="jet", xp=None,
                            red_fraction=None):
        r""":math:`\Phi(L_{150})` [(Mpc/h)^-3 dex^-1] on :attr:`log10_l150`:

        .. math::

            \Phi(L) = \int{\rm d}M\,\frac{{\rm d}n}{{\rm d}M}\int{\rm d}\lg M_*
            \,\frac{{\rm d}N}{{\rm d}\lg M_*}(M_*|M)\,
            \frac{{\rm d}P}{{\rm d}\log L}(L|M_*).

        Galaxies in haloes off the field's mass grid are not counted.
        The jet's galaxies carry the host terms of :meth:`jet_distribution`,
        in ``"jet"`` and in ``"total"``; the cores and star formation do not.
        """
        lg, dn = self.stellar_mass_distribution(field, galaxy_params)
        pdf = self.p_log10_l150(lg, p, ap, component=component, z=field.z,
                                xp=xp, red_fraction=red_fraction)
        smf = jnp.trapezoid(dn * field.dndm[:, None], field.m, axis=0)
        integrand = smf[:, None] * pdf
        if self.jet_host_terms_active(p) and component in ("jet", "total"):
            _, dn_j = self.jet_distribution(field, p, galaxy_params)
            smf_j = jnp.trapezoid(dn_j * field.dndm[:, None], field.m, axis=0)
            if component == "jet":
                integrand = smf_j[:, None] * pdf
            else:
                # The jet's correction added to the shared sum, so that at the
                # null it adds an exact zero.
                pdf_j = self.p_log10_l150_jet(lg, p, ap, z=field.z)
                integrand = integrand + (smf_j - smf)[:, None] * pdf_j
        return jnp.trapezoid(integrand, lg, axis=0)

    def weights(self, field, params: RadioParams, agn_params: AgnParams,
                galaxy_params):
        r"""Jet-mode radio AGN above ``log10_l150_min`` as a **discrete**
        tracer: the central's jet at the halo centre, the satellites' on the
        galaxy sector's satellite profile.

        The weights are :meth:`occupation` split into centrals and satellites;
        the self-pair term is their sum, so the shot noise is that of number
        counts.
        """
        from .protocol import TracerWeights
        lmin = self.log10_l150_min
        n_all = self.occupation(field, params, agn_params, galaxy_params, lmin)
        n_cen = self.occupation(field, params, agn_params, galaxy_params, lmin,
                                satellites=False)
        n_sat = n_all - n_cen
        w_ext = n_sat[None, :] * self.agn.galaxies.satellite_uk(field,
                                                                galaxy_params)
        return TracerWeights(w_point=n_cen, w_extended=w_ext, self_pair=n_all,
                             norm=field.number_density(n_all), discrete=True,
                             bias_weight=None, name="agn_radio")
