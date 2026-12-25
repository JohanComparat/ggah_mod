r"""The mean star-formation history of a central along the mean accretion history.

This module takes a halo field, the mean accretion history of its haloes
(:class:`~ggah_mod.sectors.history.AccretionHistory`, which can follow the
field's cosmology) and, optionally, the galaxy sector for quenching, and returns
the mean star-formation rate of the central of each halo at every time before
the observation, the stellar mass it has formed, and the energy its supernovae
have released.
Integrated over the mass function it gives the cosmic star-formation rate
density, compared with Madau & Dickinson (2014).

**The rate.**  By default (``form="emerge"``) the rate is the baryon
accretion rate times an efficiency, as in Emerge (Moster, Naab & White 2018,
MNRAS 477, 1822, Eqs. 1--3 and 5--8):

.. math::

    {\rm SFR}(t) = f_{\rm b}\,\dot M_{\rm h}\,\epsilon(M_{\rm h}, z), \qquad
    \epsilon = 2\epsilon_N\left[\left(\frac{M_{\rm h}}{M_1}\right)^{-\beta}
        + \left(\frac{M_{\rm h}}{M_1}\right)^{\gamma}\right]^{-1},

with :math:`\log_{10}M_1`, :math:`\epsilon_N` and :math:`\beta` linear in
:math:`z/(1+z)` and :math:`\gamma` constant, the growth rate averaged over one
dynamical time of the virial halo, :math:`\dot M_{\rm h} = [M(t) -
M(t - t_{\rm dyn})]/t_{\rm dyn}` with :math:`t_{\rm dyn} = (R_{\rm vir}^3/GM)^{1/2}`,
:math:`M_{\rm h}` the virial mass in physical :math:`M_\odot`, and
:math:`f_{\rm b} = \Omega_{\rm b}/\Omega_{\rm m}` the baryon fraction of the
field's cosmology.
The decline of :math:`\epsilon` at high mass carries the quenching of
centrals, so no red fraction is applied on top.
The defaults of :class:`SfhParams` are fitted on the mean history of each halo
mass at Planck 2018, the history carried to that cosmology, to the rate density
of Madau & Dickinson (2014, Chabrier IMF) at :math:`z` = 0, 0.25, 0.5, 0.75,
1, 1.5 and 2 (0.1 dex each) and to the mean stellar mass of the galaxy sector
at :math:`z = 0.1` for centrals of :math:`10^{11}` to
:math:`10^{12.5}\,h^{-1}M_\odot` (0.15 dex each), starting from the best fit
of Moster et al. (2018, Table 6): :math:`\chi^2 = 5.7` for 11 points and 7
parameters (ggah_cal ``scripts/139_sfh_md14_fit.py``).
The centrals then form 1.07, 1.04, 0.96, 0.98 and 1.17 times the rate density
of Madau & Dickinson at :math:`z` = 0, 0.5, 1, 1.5 and 2, and at :math:`z =
0.1` a surviving mass of 0.94, 1.77, 0.83 and 0.63 times the stellar mass of
the galaxy sector at :math:`10^{11}`, :math:`10^{11.5}`, :math:`10^{12}` and
:math:`10^{12.5}\,h^{-1}M_\odot`.
Emerge's own best fit, made on merger trees, forms 0.008 times the rate density
at :math:`z = 0` and 1.23 times at :math:`z = 2` on these mean histories,
its peak efficiency falling to 0.005 at :math:`z = 0`; the fit keeps the peak
efficiency near Emerge's at :math:`z = 2` (0.44 against 0.46) and lifts it at
:math:`z = 0` (0.55).
A second minimum, :math:`\chi^2 = 0.7` from another start, puts ``beta_z`` on
its bound, so that :math:`\beta < 0` above :math:`z = 4.7`, inside the
integral; we do not take it.

``form="diffstar"`` takes instead the main-sequence kernel of Diffstar
(Alarcon et al. 2023, MNRAS 518, 562; ``diffstar`` 1.0, ``sfh_ms_kernel``),
:math:`{\rm SFR}_{\rm MS} = f_{\rm b}\,M_{\rm h}\,10^{\epsilon_{\rm D}(\log_{10}M_{\rm h})}`
per year, with :math:`\epsilon_{\rm D} = y_{\rm c} + s\,(\log_{10}M_{\rm h} -
\log_{10}M_{\rm c})` and :math:`s` a sigmoid of speed 9 from ``indx_lo`` to
``indx_hi``, and quenching from the galaxy sector: a fraction :math:`f_q(t)` of
the centrals (the zu16 red fraction resolved at each epoch) forms stars at
:math:`10^{\rm lg\_drop}` times the main sequence,
:math:`\langle{\rm SFR}\rangle = {\rm SFR}_{\rm MS}[1 - f_q(1 - 10^{\rm lg\_drop})]`.
At Diffstar's defaults this rate rises with :math:`M_{\rm h}` down to
:math:`z = 0`: the cosmic rate density is 3.0 times that of Madau & Dickinson
(2014) at :math:`z = 0` and 0.26 times at :math:`z = 2`.

**What it gives.**  The mass formed
:math:`M_{\rm form}(t) = \int_{t_{\rm s}}^{t}\langle{\rm SFR}\rangle\,{\rm d}t'`,
the surviving mass :math:`(1-R)\,M_{\rm form}` with
:data:`~ggah_mod.sectors.energetics.RETURN_FRACTION`, and the cumulative energy
of the supernovae, :func:`~ggah_mod.sectors.energetics.e_supernova` of that
surviving mass, released along the history rather than at the observation.
Centrals of distinct haloes only, and in-situ star formation only: the stars a
central accretes from merging satellites are not in the integral.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..cosmology.background import cosmic_time
from ..halos.mass_definitions import parse_mass_def, translate_mass
from .energetics import RETURN_FRACTION, e_supernova
from .history import AccretionHistory, HistoryParams
from .occupation import quenched_fraction_zu16
from .params import Flat, Param, SectorParams, sector_params

__all__ = ["SfhParams", "SfhTrack", "StarFormationHistory",
           "efficiency_emerge", "sfr_efficiency_diffstar", "madau_dickinson14"]

#: Speed of the sigmoid of the main-sequence slope (Diffstar ``INDX_K``).
INDX_K = 9.0
#: Gravitational constant [Mpc^3 / (Msun Gyr^2)].
G_MPC3_MSUN_GYR2 = 4.49850215e-15
#: The forms of the rate.
FORMS = ("emerge", "diffstar")
#: Madau & Dickinson (2014) Sect. 3.1: Chabrier and Kroupa from Salpeter.
CHABRIER_FROM_SALPETER = 0.63
KROUPA_FROM_SALPETER = 0.67


@sector_params
class SfhParams(SectorParams):
    r"""The efficiency of star formation: Emerge's form (Moster et al. 2018),
    fitted to the cosmic rate density, and Diffstar's main sequence with its
    quenched drop."""

    m1_0: float = 11.361
    m1_z: float = -0.464
    eps_0: float = 0.545
    eps_z: float = -0.165
    beta_0: float = 4.857
    beta_z: float = -2.236
    gamma_0: float = 0.852
    lgmcrit: float = 12.0
    lgy_at_mcrit: float = -10.0
    indx_lo: float = 1.0
    indx_hi: float = -1.0
    lg_drop: float = -1.01773

    _PARAMS = {
        "m1_0": Param(
            11.361, (10.0, 13.0), Flat(), "log10(Msun)",
            "log10 of the virial mass where the efficiency of Emerge peaks, at "
            "z = 0; the fit to Madau & Dickinson (2014) of ggah_cal "
            "scripts/139 (Moster et al. 2018, Table 6: 11.339)", "physical"),
        "m1_z": Param(
            -0.464, (-2.0, 3.0), Flat(), "log10(Msun)",
            "its change per unit z/(1+z); the fit to Madau & Dickinson "
            "(2014) of ggah_cal scripts/139 (Moster et al. 2018, Table 6: 0.692)",
            "physical"),
        "eps_0": Param(
            0.545, (0.0, 1.0), Flat(), "",
            "the peak efficiency at z = 0, the fraction of the infalling "
            "baryons turned into stars; the fit to Madau & Dickinson (2014) of "
            "ggah_cal scripts/139 (Moster et al. 2018, Table 6: 0.005)",
            "physical"),
        "eps_z": Param(
            -0.165, (-1.0, 2.0), Flat(), "",
            "its change per unit z/(1+z); the fit to Madau & Dickinson "
            "(2014) of ggah_cal scripts/139 (Moster et al. 2018, Table 6: 0.689)",
            "physical"),
        "beta_0": Param(
            4.857, (0.0, 8.0), Flat(), "",
            "the slope of the efficiency below the peak, at z = 0; the fit to "
            "Madau & Dickinson (2014) of ggah_cal scripts/139 (Moster et al. "
            "2018, Table 6: 3.344)", "physical"),
        "beta_z": Param(
            -2.236, (-6.0, 4.0), Flat(), "",
            "its change per unit z/(1+z); the fit to Madau & Dickinson "
            "(2014) of ggah_cal scripts/139 (Moster et al. 2018, Table 6: -2.079)",
            "physical"),
        "gamma_0": Param(
            0.852, (0.0, 4.0), Flat(), "",
            "the slope of its decline above the peak, which carries the "
            "quenching of centrals; the fit to Madau & Dickinson (2014) of "
            "ggah_cal scripts/139 (Moster et al. 2018, Table 6: 0.966)", "physical"),
        "lgmcrit": Param(
            12.0, (9.0, 13.5), Flat(), "log10(Msun)",
            "form='diffstar': log10 of the virial mass where the "
            "main-sequence efficiency peaks; Diffstar's default and box",
            "physical"),
        "lgy_at_mcrit": Param(
            -10.0, (-12.0, -8.0), Flat(), "log10(1/yr)",
            "form='diffstar': log10 of the fraction of the halo's gas turned "
            "into stars per year at that mass; Diffstar's default and box",
            "physical"),
        "indx_lo": Param(
            1.0, (0.0, 5.0), Flat(), "",
            "form='diffstar': slope of the efficiency below the peak; "
            "Diffstar's default and box", "physical"),
        "indx_hi": Param(
            -1.0, (-5.0, 0.0), Flat(), "",
            "form='diffstar': slope above the peak; Diffstar's default and "
            "box", "physical"),
        "lg_drop": Param(
            -1.01773, (-3.0, 0.0), Flat(), "dex",
            "form='diffstar': log10 of the rate of a quenched central "
            "relative to the main sequence; the default drop of Diffstar's "
            "quenching kernel", "physical"),
    }


class SfhTrack(NamedTuple):
    r"""Centrals along their mean history: ``t``, ``z`` ``(Nt,)``, earliest
    first and the observation last; the rest ``(NM, Nt)``."""

    t: jnp.ndarray
    z: jnp.ndarray
    #: log10 virial mass [physical Msun].
    log10_mvir: jnp.ndarray
    #: central red fraction.
    f_q: jnp.ndarray
    #: mean star-formation rate [Msun/yr].
    sfr: jnp.ndarray
    #: mass formed and surviving mass [Msun].
    m_formed: jnp.ndarray
    m_surv: jnp.ndarray


def efficiency_emerge(log10_mvir, z, p: SfhParams):
    r"""Return the efficiency :math:`\epsilon(M_{\rm h}, z)` of Emerge (Moster et al. 2018, Eqs. 5, 7, 8).

    ``log10_mvir`` is the virial mass [log10 physical Msun]; ``z`` broadcasts
    against it.
    """
    a = jnp.asarray(z) / (1.0 + jnp.asarray(z))
    x = jnp.power(10.0, log10_mvir - (p.m1_0 + p.m1_z * a))
    beta = p.beta_0 + p.beta_z * a
    return 2.0 * (p.eps_0 + p.eps_z * a) / (x ** (-beta) + x ** p.gamma_0)


def sfr_efficiency_diffstar(log10_mvir, p: SfhParams):
    r"""Return :math:`\epsilon`, log10 of the fraction of gas turned into stars per year.

    ``log10_mvir`` is the virial mass [log10 physical Msun]; Diffstar's
    ``_sfr_eff_plaw`` with the parameters of ``p``.
    """
    slope = p.indx_lo + (p.indx_hi - p.indx_lo) / (
        1.0 + jnp.exp(-INDX_K * (log10_mvir - p.lgmcrit)))
    return p.lgy_at_mcrit + slope * (log10_mvir - p.lgmcrit)


def madau_dickinson14(z, h=0.7, imf="chabrier"):
    r"""Return the cosmic star-formation rate density of Madau & Dickinson (2014) [Msun/yr/Mpc^3].

    Their Eq. (15), Salpeter, :math:`H_0 = 70`, converted to the IMF ``imf``
    (``"chabrier"``, ``"kroupa"`` or ``"salpeter"``, their Sect. 3.1) and to
    :math:`h` by :math:`\psi \propto h` (a luminosity density per volume).
    """
    z = jnp.asarray(z, dtype=float)
    psi = 0.015 * (1.0 + z) ** 2.7 / (1.0 + ((1.0 + z) / 2.9) ** 5.6)
    conv = {"chabrier": CHABRIER_FROM_SALPETER, "kroupa": KROUPA_FROM_SALPETER,
            "salpeter": 1.0}[imf]
    return psi * conv * h / 0.7


class StarFormationHistory:
    r"""The mean in-situ star formation of centrals along their mean history.

    Parameters
    ----------
    galaxies : GalaxySector, optional
        Gives the central red fraction along the history; without it every
        central is on the main sequence.
    history : AccretionHistory, optional
        One without an AGN sector by default.
    n_t : int
        Points of the time grid, uniform in cosmic time from ``z_start`` to the
        observation.
    z_start : float
        Redshift where star formation starts.
    form : ``"emerge"`` or ``"diffstar"``
        The rate (module docstring).
    """

    def __init__(self, galaxies=None, history: AccretionHistory = None, *,
                 n_t: int = 160, z_start: float = 8.0, form: str = "emerge"):
        if form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}, got {form!r}")
        self.galaxies = galaxies
        self.history = AccretionHistory(None) if history is None else history
        self.n_t, self.z_start, self.form = int(n_t), float(z_start), form

    def _times(self, field):
        cosmo = field.cosmo
        t_s = cosmic_time(self.z_start, cosmo)[0]
        t0 = cosmic_time(field.z, cosmo)[0]
        t = t_s + (t0 - t_s) * jnp.linspace(0.0, 1.0, self.n_t)
        # The redshift of each time, by interpolation on a fine grid.
        z_g = jnp.expm1(jnp.linspace(jnp.log1p(self.z_start), jnp.log1p(field.z), 512))
        z = jnp.interp(t, cosmic_time(z_g, cosmo), z_g)
        return t, z.at[-1].set(field.z)

    def red_fraction(self, log10m, galaxy_params, z):
        r"""The zu16 central red fraction at halo masses ``log10m`` ``(NM, Nt)``
        [Msun/h, the field's definition] and redshifts ``z`` ``(Nt,)``."""
        cols = []
        for i in range(log10m.shape[1]):
            q = self.galaxies._quenching_params(galaxy_params, z[i])
            cols.append(quenched_fraction_zu16(log10m[:, i], q["lg_mh_qc"], q["mu_c"]))
        return jnp.stack(cols, axis=1)

    def track(self, field, p: SfhParams = None, galaxy_params=None,
              history_params: HistoryParams = None) -> SfhTrack:
        r"""The centrals of every halo of the field along their mean history."""
        p = SfhParams() if p is None else p
        cosmo, h = field.cosmo, field.cosmo.h
        t, z = self._times(field)
        lgm = self.history.log10_m_at(field, t, history_params)
        # Diffstar's masses are virial and physical; the ratio to the field's
        # definition is held at its value at the observation.
        m_vir, _, _ = translate_mass(field.m, field.conc, field.mdef, "vir",
                                     field.z, cosmo)
        lgmv = lgm + (jnp.log10(m_vir) - jnp.log10(field.m))[:, None] - jnp.log10(h)
        f_b = cosmo.Omega_b / cosmo.Omega_m
        dlgv = (jnp.log10(m_vir) - jnp.log10(field.m))[:, None] - jnp.log10(h)
        if self.form == "emerge":
            # The growth over one dynamical time of the virial halo, which
            # depends on the redshift only.
            r = parse_mass_def("vir").radius(jnp.full_like(z, 1.0e12), z, cosmo)
            r_phys = r / (1.0 + z) / h
            t_dyn = jnp.sqrt(r_phys ** 3 / (G_MPC3_MSUN_GYR2 * 1.0e12 / h))
            lgm_b = self.history.log10_m_at(field, t - t_dyn, history_params)
            mdot = (jnp.power(10.0, lgmv) - jnp.power(10.0, lgm_b + dlgv)) / (
                t_dyn[None, :] * 1.0e9)
            sfr = f_b * mdot * efficiency_emerge(lgmv, z[None, :], p)
            f_q = jnp.zeros_like(sfr)
        else:
            sfr_ms = f_b * jnp.power(10.0, lgmv + sfr_efficiency_diffstar(lgmv, p))
            if self.galaxies is None or galaxy_params is None:
                f_q = jnp.zeros_like(sfr_ms)
            else:
                f_q = self.red_fraction(lgm, galaxy_params, z)
            sfr = sfr_ms * (1.0 - f_q * (1.0 - jnp.power(10.0, p.lg_drop)))
        dt_yr = jnp.diff(t) * 1.0e9
        steps = 0.5 * (sfr[:, 1:] + sfr[:, :-1]) * dt_yr[None, :]
        m_formed = jnp.concatenate([jnp.zeros_like(sfr[:, :1]),
                                    jnp.cumsum(steps, axis=1)], axis=1)
        return SfhTrack(t=t, z=z, log10_mvir=lgmv, f_q=f_q, sfr=sfr,
                        m_formed=m_formed, m_surv=(1.0 - RETURN_FRACTION) * m_formed)

    @staticmethod
    def e_supernova(track: SfhTrack, eps_sn=0.1):
        r"""The cumulative supernova energy along the history [physical Msun (km/s)^2], ``(NM, Nt)``."""
        return e_supernova(track.m_surv, eps_sn)

    @staticmethod
    def sfrd(field, track: SfhTrack):
        r"""The star-formation rate density of the centrals at the observation
        [Msun/yr/Mpc^3, physical], over the field's mass grid."""
        return field.integrate(field.dndm * track.sfr[:, -1]) * field.cosmo.h ** 3

    def mstar_ratio(self, field, track: SfhTrack, galaxy_params):
        r"""The surviving mass of the history over the mean stellar mass of the
        galaxy sector at the observation, ``(NM,)``: the consistency of the two."""
        lgm = jnp.log10(field.m)
        h = field.cosmo.h
        mu = self.galaxies.log10_mstar_msun(lgm, galaxy_params, h=h, z=field.z)
        sig = self.galaxies.log10_mstar_scatter(lgm, galaxy_params, h=h, z=field.z)
        mean = jnp.power(10.0, mu) * jnp.exp(0.5 * (jnp.log(10.0) * sig) ** 2)
        return track.m_surv[:, -1] / mean
