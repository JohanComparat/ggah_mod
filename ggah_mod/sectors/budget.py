r"""The AGN feedback budget split by channel, and heat split from ejection.

:func:`~ggah_mod.sectors.energetics.f_retained_energy` balances one AGN energy,
:math:`E_{\rm AGN} = \epsilon_{\rm AGN}(M)\,\epsilon_r M_{\rm BH}c^2`, plus the
supernova energy, against the binding energy of the expelled baryons, and
discards whatever the soft saturation leaves over.
This module writes the same closure with the AGN energy split by the channel
that delivers it, and with a share of the injected energy kept as heat before
any gas is ejected:

.. math::

    E_{\rm AGN} &= \underbrace{\epsilon_{\rm qso}\,E_{\rm rad}}_{\rm radiative}
                 + \underbrace{E_{\rm kin}}_{\rm jets},
    \qquad E_{\rm rad} = \epsilon_r\,M_{\rm BH}c^2, \\
    x &= (1 - f_{\rm th})\,\frac{E_{\rm AGN} + E_{\rm SN}}
                               {M v_\Delta^2\,(1-\eta_{\rm ej}^{-1})},
    \qquad \Delta f_b = c\,(1 - e^{-x/c}), \\
    E_{\rm ej} &= \Delta f_b\,M v_\Delta^2\,(1-\eta_{\rm ej}^{-1}),
    \qquad E_{\rm th} = f_{\rm th}\,f_{\rm surv}\,(E_{\rm AGN} + E_{\rm SN}).

Heat and ejection then compete for one budget: raising :math:`f_{\rm th}` at
fixed energy keeps more gas and heats it, raising the energy at fixed
:math:`f_{\rm th}` removes more gas, so :math:`f_{\rm gas}(M)` and
:math:`T(M)` or :math:`K(M)` separate the two (Part 4.3 of the review).

**Channels.**

* Radiative (``qso_coupling``): ``"eps_dpl"`` is the shipped coupling
  :func:`~ggah_mod.sectors.energetics.eps_agn_dpl` of the halo mass, read off
  :class:`~ggah_mod.sectors.energetics.EnergeticsParams`; ``"constant"`` is one
  coupling :math:`\epsilon_{\rm qso}` = ``10**log10_eps_qso``, the form whose
  floor outflow measurements set (Fiore et al. 2017).
* Kinetic (``kinetic``): ``"none"``; ``"efficiency"``,
  :math:`E_{\rm kin} = f_{\rm kin}\,\epsilon_{\rm kin}M_{\rm BH}c^2`, the
  integrated kinetic efficiency of Merloni & Heinz (2008); or ``"radio"``,
  :math:`E_{\rm kin} = f_{\rm kin}\,\langle P_{\rm kin}\rangle(M, z)\,t_{\rm kin}`,
  the time-averaged jet power of
  :meth:`~ggah_mod.sectors.radio.RadioSector.mean_jet_power` held for an
  effective time :math:`t_{\rm kin}`.

**Timing** (``timing``). ``"snapshot"`` releases the energy at the observed
redshift, as above.  ``"history"`` releases both channels as rates along the
mean accretion history of the halo, each increment weighted by the binding
energy then (Part 5.3), and ``"memory"`` adds the decays of Part 8.1: displaced
gas falls back on :math:`t_{\rm ret}` and heat is radiated on
:math:`t_{\rm cool}`, so :math:`E_{\rm th}` is the heat still held at the
observation.  Both read :class:`~ggah_mod.sectors.history.AccretionHistory`;
the supernova energy stays the snapshot one.

**The null setting.** ``qso_coupling="eps_dpl"``, ``kinetic="none"`` and
``f_th = 0`` and ``timing="snapshot"`` (the defaults) is
:func:`~ggah_mod.sectors.energetics.f_retained_energy` bit for bit: both call
:func:`~ggah_mod.sectors.energetics._closure_terms`, and :math:`1 - 0` is an
exact one.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from ..numerics import soft_saturate
from .energetics import (C2_KMS2, ERG_PER_MSUN_KMS2, EnergeticsParams,
                         _closure_terms, e_agn_soltan)
from .params import Flat, Gaussian, Param, SectorParams, sector_params

__all__ = ["BudgetParams", "BudgetTerms", "ChannelBudget", "channel_budget",
           "QSO_COUPLINGS", "KINETIC_MODES", "TIMINGS", "SEC_PER_GYR"]

#: Radiative-channel couplings of :class:`BudgetParams`.
QSO_COUPLINGS = ("eps_dpl", "constant")
#: Kinetic-channel modes of :class:`BudgetParams`.
KINETIC_MODES = ("none", "efficiency", "radio")
#: When the AGN energy is released: :class:`BudgetParams` ``timing``.
TIMINGS = ("snapshot", "history", "memory")
#: Seconds in a gigayear (Julian years).
SEC_PER_GYR = 3.15576e16


@sector_params
class BudgetParams(SectorParams):
    r"""The channel split and the thermal share of the feedback budget."""

    f_th: float = 0.0
    f_surv: float = 1.0
    log10_eps_qso: float = -2.0
    log10_eps_kin: float = -2.4
    log10_t_kin: float = 1.0
    f_kin: float = 1.0
    qso_coupling: str = "eps_dpl"
    kinetic: str = "none"
    timing: str = "snapshot"

    _STATIC = ("qso_coupling", "kinetic", "timing")

    _PARAMS = {
        "f_th": Param(
            0.0, (0.0, 1.0), Flat(), "",
            "the share of the injected AGN and supernova energy kept as heat "
            "by the gas that stays, split off before any gas is ejected "
            "(Part 4.3 of the review). A fraction, so [0, 1] is definitional; "
            "zero is ggah_mod 1.7.7", "definitional"),
        "f_surv": Param(
            1.0, (0.0, 1.0), Flat(), "",
            "the share of that heat not radiated within a dynamical time "
            "(Part 3 Eq. 6). One until the hydrostatic, cooling-aware model "
            "derives it; a fraction, so [0, 1] is definitional",
            "definitional"),
        "log10_eps_qso": Param(
            -2.0, (-4.0, 0.0), Flat(), "",
            "log10 of the radiative-mode coupling, the fraction of the "
            "radiated energy that couples to the gas, read when qso_coupling "
            "is 'constant'. Outflows give a floor, 0.2 per cent (ionised) to "
            "2.5 per cent (molecular) of L_bol (Fiore et al. 2017); "
            "simulations need eps_f = 0.15 of the radiated energy (Booth & "
            "Schaye 2009). Zero is total coupling", "physical"),
        "log10_eps_kin": Param(
            -2.4, (-4.0, -0.5), Gaussian(-2.4, 0.2), "",
            "log10 of the kinetic efficiency, E_kin = eps_kin M_BH c^2, read "
            "when kinetic is 'efficiency': Merloni & Heinz (2008) find "
            "3-5e-3 averaged over the population, whose spread is the prior",
            "prior"),
        "log10_t_kin": Param(
            1.0, (-1.0, 1.2), Flat(), "log10(Gyr)",
            "log10 of the effective time over which the present jet power "
            "has acted, read when kinetic is 'radio'. Ten Gyr is the jet "
            "power held constant over most of a Hubble time; the box runs "
            "from 0.1 Gyr to the age of the Universe", "physical"),
        "f_kin": Param(
            1.0, (0.0, 1.0), Flat(), "",
            "the fraction of the jet energy that couples to the halo gas. "
            "Jets inflate cavities and drive shocks in the atmosphere they "
            "sit in, so one is the default; a fraction, so [0, 1] is "
            "definitional", "definitional"),
    }


class BudgetTerms(NamedTuple):
    r"""The closure's energies [Msun/h (km/s)^2] and fractions, on the mass grid."""

    f_retained: jnp.ndarray
    f_expelled: jnp.ndarray
    #: :math:`(1-f_{\rm th})(E_{\rm AGN}+E_{\rm SN})/(f_b E_{\rm bind})`, the
    #: ratio :meth:`~ggah_mod.sectors.gas.HotGasDPM.closure_shape` reads.
    q: jnp.ndarray
    e_rad: jnp.ndarray
    e_qso: jnp.ndarray
    e_kin: jnp.ndarray
    e_sn: jnp.ndarray
    #: :math:`E_{\rm AGN} + E_{\rm SN}`, everything injected.
    e_inj: jnp.ndarray
    #: The binding energy of the expelled baryons, the work actually done.
    e_ej: jnp.ndarray
    #: The heat kept by the gas that stays.
    e_th: jnp.ndarray


def _check_modes(p):
    if p.qso_coupling not in QSO_COUPLINGS:
        raise ValueError(f"qso_coupling {p.qso_coupling!r} is not one of "
                         f"{QSO_COUPLINGS}")
    if p.kinetic not in KINETIC_MODES:
        raise ValueError(f"kinetic {p.kinetic!r} is not one of {KINETIC_MODES}")
    if p.timing not in TIMINGS:
        raise ValueError(f"timing {p.timing!r} is not one of {TIMINGS}")


def channel_budget(m, z, cosmo, m_star, f_b_cosmic, *, m_bh=None, p_kin=None,
                   history=None, budget: BudgetParams = None,
                   energetics: EnergeticsParams = None, mdef=None,
                   m_cold=None, conc=None, m_icl=None) -> BudgetTerms:
    r"""The closure with the AGN energy split by channel and heat split off.

    Parameters
    ----------
    m, z, cosmo, m_star, f_b_cosmic, mdef, m_cold, conc, m_icl
        As :func:`~ggah_mod.sectors.energetics.f_retained_energy`.
    m_bh : array (NM,) [Msun], physical
        Every black hole of a halo, central plus satellites.
    p_kin : array (NM,) [erg/s], optional
        :math:`\langle P_{\rm kin}\rangle(M, z)`, required by
        ``kinetic="radio"`` at ``timing="snapshot"``.
    history : HistoryTerms, optional
        The energies along the accretion history
        (:meth:`~ggah_mod.sectors.history.AccretionHistory.terms`), required
        by ``timing="history"`` and ``"memory"``.
    budget : BudgetParams
    energetics : EnergeticsParams
        The closure's other coefficients; its ``agn_energy`` must be
        ``"eps_dpl"`` or ``"soltan"``, the modes built on a black hole.
    """
    b = BudgetParams() if budget is None else budget
    e = EnergeticsParams() if energetics is None else energetics
    _check_modes(b)
    if e.agn_energy == "dpl":
        raise ValueError(
            "channel_budget splits the energy the black holes released by "
            "channel, so it needs the black-hole modes of agn_energy "
            "('eps_dpl' or 'soltan'), not the law in halo mass 'dpl'")
    if m_bh is None:
        raise ValueError("channel_budget needs `m_bh`, every black hole of a "
                         "halo [Msun]: AgnSector.mean_mbh + mean_mbh_satellites")
    m = jnp.asarray(m)
    mbh_h = jnp.asarray(m_bh) * cosmo.h        # physical Msun -> Msun/h
    e_rad = e_agn_soltan(mbh_h, 0.0, e.eps_radiative)
    # The shipped arithmetic for the radiative channel, so that the null
    # setting is f_retained_energy to the last bit.
    e_qso, e_sn, e_per_fraction, cap = _closure_terms(
        m, z, cosmo, m_star, f_b_cosmic, m_bh=m_bh, params=e, mdef=mdef,
        m_cold=m_cold, conc=conc, m_icl=m_icl)
    if b.qso_coupling == "constant":
        e_qso = jnp.power(10.0, b.log10_eps_qso) * e_rad

    if b.timing != "snapshot":
        if history is None:
            raise ValueError(
                f"timing={b.timing!r} needs `history`, the energies along the "
                f"accretion history: AccretionHistory.terms")
        e_qso, e_kin = history.e_qso, history.e_kin
        e_agn = e_qso + e_kin
    elif b.kinetic == "none":
        e_kin = jnp.zeros_like(e_qso)
        e_agn = e_qso
    else:
        if b.kinetic == "efficiency":
            e_kin = b.f_kin * jnp.power(10.0, b.log10_eps_kin) * mbh_h * C2_KMS2
        else:
            if p_kin is None:
                raise ValueError(
                    "kinetic='radio' needs `p_kin`, the time-averaged jet power "
                    "per halo [erg/s]: RadioSector.mean_jet_power")
            seconds = jnp.power(10.0, b.log10_t_kin) * SEC_PER_GYR
            e_kin = (b.f_kin * jnp.asarray(p_kin) * seconds * cosmo.h
                     / ERG_PER_MSUN_KMS2)
        e_agn = e_qso + e_kin

    e_inj = e_agn + e_sn
    e_th = b.f_th * b.f_surv * e_inj
    if b.timing == "memory":
        e_th = b.f_th * (history.e_heat + b.f_surv * e_sn)
    x = (1.0 - b.f_th) * (e_inj / e_per_fraction)
    expelled = soft_saturate(x, cap)
    retained = f_b_cosmic - expelled
    return BudgetTerms(
        f_retained=retained, f_expelled=expelled,
        q=(1.0 - b.f_th) * (e_inj / (f_b_cosmic * e_per_fraction)),
        e_rad=e_rad, e_qso=e_qso, e_kin=e_kin, e_sn=e_sn, e_inj=e_inj,
        e_ej=expelled * e_per_fraction, e_th=e_th)


class ChannelBudget:
    r"""The split budget as a peer of
    :class:`~ggah_mod.sectors.gas.HotGasDPM`.

    ``HotGasDPM(feedback="closure", budget=ChannelBudget(...))`` replaces the
    closure of :func:`~ggah_mod.sectors.energetics.f_retained_energy` by
    :func:`channel_budget`; with the default :class:`BudgetParams` the gas
    sector's numbers are unchanged bit for bit.

    Parameters
    ----------
    params : BudgetParams
    radio : RadioSector, optional
        Required by ``kinetic="radio"``.
    radio_params : RadioParams, optional
        The radio sector's parameters; its defaults when ``None``.
    history : AccretionHistory, optional
        Required by ``timing="history"`` and ``"memory"``.
    history_params : HistoryParams, optional
        Its parameters; its defaults when ``None``.
    """

    def __init__(self, params: BudgetParams = None, *, radio=None,
                 radio_params=None, history=None, history_params=None):
        self.params = BudgetParams() if params is None else params
        _check_modes(self.params)
        if self.params.kinetic == "radio" and radio is None:
            raise ValueError("kinetic='radio' needs a RadioSector: "
                             "ChannelBudget(params, radio=RadioSector(agn))")
        self.radio = radio
        if radio_params is None and radio is not None:
            from .radio import RadioParams
            radio_params = RadioParams()
        self.radio_params = radio_params
        if self.params.timing != "snapshot" and history is None:
            raise ValueError(f"timing={self.params.timing!r} needs an "
                             f"AccretionHistory: ChannelBudget(params, "
                             f"history=AccretionHistory(agn, radio=...))")
        self.history = history
        if history_params is None and history is not None:
            from .history import HistoryParams
            history_params = HistoryParams()
        self.history_params = history_params

    def terms(self, field, *, m_star, m_bh, energetics, agn_params,
              galaxies_params, m_cold=None, m_icl=None) -> BudgetTerms:
        """:func:`channel_budget` on a halo field."""
        from .matter import cosmic_baryon_fraction
        p_kin = hist = None
        if self.params.timing != "snapshot":
            hist = self.history.terms(field, agn_params, galaxies_params,
                                      energetics, budget=self.params,
                                      p=self.history_params,
                                      radio_params=self.radio_params)
        elif self.params.kinetic == "radio":
            p_kin = self.radio.mean_jet_power(field, self.radio_params,
                                              agn_params, galaxies_params)
        return channel_budget(
            field.m, field.z, field.cosmo, m_star,
            cosmic_baryon_fraction(field.cosmo), m_bh=m_bh, p_kin=p_kin,
            history=hist, budget=self.params, energetics=energetics, mdef=field.mdef,
            m_cold=m_cold, m_icl=m_icl,
            conc=None if energetics.binding == "point" else field.conc)
