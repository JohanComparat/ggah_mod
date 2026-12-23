r"""Quenching of centrals by the AGN energy coupled to the gas along the mean accretion history.

This module takes a halo field, the AGN sector's mean accretion history
(:class:`~ggah_mod.sectors.history.AccretionHistory` with an AGN sector) and an
energy budget (:class:`~ggah_mod.sectors.budget.BudgetParams`), and returns the
quenched fraction of centrals as a function of the AGN energy coupled to the
gas, in units of the binding energy, in place of the halo mass of Zu &
Mandelbaum (2016, Eq. 12):

.. math::

    f_q^c = 1 - \exp\left[-\left(\mathcal{R}/\mathcal{R}_q\right)^{\mu_{\mathcal R}}\right],
    \qquad
    \mathcal{R}(t) = \int_{t_s}^{t}\frac{P_c(t')}{M(t')\,v^2(t')}\,{\rm d}t',

with :math:`P_c` the radiative and kinetic power coupled to the gas
(:meth:`~ggah_mod.sectors.history.AccretionHistory.terms`), :math:`M v^2` the
binding energy of the progenitor that receives it
(:func:`~ggah_mod.sectors.energetics.v_delta_squared`), and :math:`t_s` the
start of the history.
At the observation :math:`\mathcal{R}` is the whole integral; along the history
it is the running sum (``cumulative=True``).

**How the model takes it.**  No sector reads this module by default, so every
output is unchanged.
:meth:`EnergyQuenching.galaxy_params` returns the galaxy parameters of one
redshift shell with ``lg_mh_qc`` and ``mu_c`` replaced by the values of the
halo-mass form equivalent at that shell, so that every reader of the red
fraction (the occupation, the host terms of the AGN duty cycle, the radio,
torus and X-ray-binary sectors) takes the energy form without change.
The equivalent :math:`M_h^{qc}` is the mass :math:`M_{200m}` at which
:math:`\mathcal{R} = \mathcal{R}_q`, and :math:`\mu_c = \mu_{\mathcal R}\,s`
with :math:`s = {\rm d}\ln\mathcal{R}/{\rm d}\ln M_{200m}` there, so that the
two forms agree to first order around the threshold
(:meth:`EnergyQuenching.equivalent_zu16`).
The halo-mass form applies to ``quenching="halo"`` only; the satellites keep
their own parameters.

**The defaults.**  :math:`\mathcal{R}_q` and :math:`\mu_{\mathcal R}` are
fitted to the red fraction of centrals of Zu & Mandelbaum (2016, SDSS,
:data:`~ggah_mod.sectors.occupation.ZU16_PUBLISHED`) at :math:`z = 0.1`
from :math:`10^{11}` to :math:`10^{14}\,h^{-1}M_\odot`, with the AGN,
energetics and budget at their defaults, at Planck 2018 and with the history
carried to that cosmology (ggah_cal ``scripts/140_energy_quenching_zu16.py``).
At those defaults :math:`\mathcal{R}` rises by four decades from
:math:`10^{11}` to :math:`10^{13.5}\,h^{-1}M_\odot`, through the mass
dependence of the coupling efficiency, and flattens near 0.4 above it.
The fit gives :math:`\log_{10}\mathcal{R}_q = -1.994` and
:math:`\mu_{\mathcal R} = 0.263`, and reproduces the red fraction of
Zu & Mandelbaum to 0.04 rms (0.06 at most) on those masses.
Read at each shell, the equivalent threshold is
:math:`\log_{10}M_h^{qc}` = 12.09, 12.07, 12.04 and 12.01 at :math:`z` = 0.1,
0.5, 1 and 2, with :math:`\mu_c` from 0.45 to 0.48: the energy form
holds the threshold nearly constant in redshift.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..halos.mass_definitions import translate_mass
from .energetics import v_delta_squared
from .history import AccretionHistory, HistoryParams
from .occupation import ZU16_MASS_DEFINITION, quenched_fraction_zu16
from .params import Flat, Param, SectorParams, sector_params

__all__ = ["EnergyQuenchingParams", "EnergyQuenching", "quenched_fraction_energy"]

#: Floor of :math:`\mathcal{R}` before its logarithm.
_R_FLOOR = 1e-30


@sector_params
class EnergyQuenchingParams(SectorParams):
    r"""The energy ratio at which centrals quench, and the width of the transition."""

    log10_r_q: float = -1.994
    mu_r: float = 0.263

    _PARAMS = {
        "log10_r_q": Param(
            -1.994, (-6.0, 1.0), Flat(), "dex",
            "log10 of the coupled AGN energy, in units of the binding energy, "
            "at which a fraction 1 - 1/e of the centrals is quenched; the fit "
            "to Zu & Mandelbaum (2016) at z = 0.1 of ggah_cal scripts/140",
            "physical"),
        "mu_r": Param(
            0.263, (0.01, 3.0), Flat(), "",
            "the index of the transition in the energy ratio; the halo-mass "
            "index mu_c divided by d ln R / d ln M; the fit to Zu & Mandelbaum "
            "(2016) at z = 0.1 of ggah_cal scripts/140", "physical"),
    }


def quenched_fraction_energy(r, log10_r_q, mu_r):
    r"""Return :math:`f_q^c = 1 - \exp[-(\mathcal{R}/\mathcal{R}_q)^{\mu_{\mathcal R}}]`.

    ``r`` is the energy ratio :math:`\mathcal{R}`, dimensionless; the form of
    :func:`~ggah_mod.sectors.occupation.quenched_fraction_zu16` in
    :math:`\log_{10}\mathcal{R}`.
    """
    lr = jnp.log10(jnp.maximum(jnp.asarray(r), _R_FLOOR))
    return quenched_fraction_zu16(lr, log10_r_q, mu_r)


class EnergyQuenching:
    r"""The quenched fraction of centrals from the AGN energy along the history.

    Parameters
    ----------
    history : AccretionHistory
        With its AGN sector (and its radio sector for ``kinetic="radio"``).
    """

    def __init__(self, history: AccretionHistory):
        if history.agn is None:
            raise ValueError("EnergyQuenching needs AccretionHistory(agn, ...)")
        self.history = history

    def energy_ratio(self, field, ap, galaxy_params, energetics, budget, *,
                     history_params: HistoryParams = None, radio_params=None,
                     cumulative: bool = False):
        r""":math:`\mathcal{R}` of the central of each halo of the field.

        Shape ``(NM,)`` at the observation, or ``(NM, Nt)`` along the
        history's nodes (earliest first) with ``cumulative=True``.
        ``budget`` is a :class:`~ggah_mod.sectors.budget.BudgetParams`; its
        timing ``"memory"`` weights each step by the energy the gas keeps.
        """
        if budget is None:
            raise ValueError("the energy ratio needs a budget (BudgetParams)")
        terms = self.history.terms(field, ap, galaxy_params, energetics,
                                   budget=budget, p=history_params,
                                   radio_params=radio_params,
                                   cumulative=cumulative)
        e0 = field.m * v_delta_squared(field.m, field.z, field.cosmo, field.mdef)
        e = terms.e_qso + terms.e_kin
        return e / (e0[:, None] if cumulative else e0)

    def red_fraction(self, field, qp: EnergyQuenchingParams, ap, galaxy_params,
                     energetics, budget, **kw):
        r"""The quenched fraction of the centrals at the observation, ``(NM,)``."""
        r = self.energy_ratio(field, ap, galaxy_params, energetics, budget, **kw)
        return quenched_fraction_energy(r, qp.log10_r_q, qp.mu_r)

    def equivalent_zu16(self, field, qp: EnergyQuenchingParams, ap,
                        galaxy_params, energetics, budget, **kw):
        r"""``(lg_mh_qc, mu_c)`` of the halo-mass form equivalent at the field's redshift.

        :math:`\log_{10}M_h^{qc}` [:math:`h^{-1}M_\odot`, 200m] is where
        :math:`\log_{10}\mathcal{R}` first reaches ``log10_r_q`` on the
        field's mass grid, interpolated linearly, and :math:`\mu_c` is
        ``mu_r`` times the slope :math:`{\rm d}\ln\mathcal{R}/{\rm d}\ln
        M_{200m}` there.
        Where :math:`\mathcal{R}` stays below :math:`\mathcal{R}_q` on the
        whole grid the mass is clipped to the top of the grid.
        """
        r = self.energy_ratio(field, ap, galaxy_params, energetics, budget, **kw)
        m200m, _, _ = translate_mass(field.m, field.conc, field.mdef,
                                     ZU16_MASS_DEFINITION, field.z, field.cosmo)
        lgm = jnp.log10(m200m)
        lr = jnp.log10(jnp.maximum(r, _R_FLOOR))
        # The rising branch: R flattens and can fall at the top of the grid.
        rising = jax.lax.cummax(lr)
        lg_q = jnp.interp(qp.log10_r_q, rising, lgm)
        slope = jnp.interp(lg_q, lgm, jnp.gradient(lr, lgm))
        return lg_q, qp.mu_r * slope

    def galaxy_params(self, field, qp: EnergyQuenchingParams, ap, galaxy_params,
                      energetics, budget, **kw):
        r"""Return the galaxy parameters of the shell with the energy form's ``lg_mh_qc``, ``mu_c``.

        ``galaxy_params`` is a mapping or a
        :class:`~ggah_mod.sectors.galaxies.GalaxyParams`; the same kind is
        returned.
        Their redshift slopes, where present, are set to zero: the energy
        form carries the evolution of the threshold.
        """
        lg_q, mu = self.equivalent_zu16(field, qp, ap, galaxy_params,
                                        energetics, budget, **kw)
        new = {"lg_mh_qc": lg_q, "mu_c": mu}
        if isinstance(galaxy_params, dict):
            out = dict(galaxy_params)
            out.update(new)
            for key in ("lg_mh_qc_zslope", "mu_c_zslope"):
                if key in out:
                    out[key] = 0.0
            return out
        names = galaxy_params.as_dict()
        for key in ("lg_mh_qc_zslope", "mu_c_zslope"):
            if key in names:
                new[key] = 0.0
        return galaxy_params.replace(**new)
