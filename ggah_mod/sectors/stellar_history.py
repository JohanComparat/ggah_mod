r"""The stellar mass a galaxy model implies along the mean accretion history.

The galaxy sector (:mod:`~ggah_mod.sectors.galaxies`) gives the stellar mass of
a central at fixed halo mass and redshift; it says nothing about how that mass
was assembled.
Following the mean main-branch history of the halo (DiffmahPop, through
:class:`~ggah_mod.sectors.history.AccretionHistory`) and reading the relation at
each epoch, with its redshift slopes resolved there
(:data:`~ggah_mod.sectors.galaxies.GALAXY_ZSLOPE_PARAMS`), turns the relation
into a growth history, which can be checked against what galaxies are seen to
do: form stars on the main sequence, quench above a halo mass, and add up to
the cosmic star-formation rate density.
This is a consistency layer: it does not change the galaxy model.

**The stellar mass.**  At the nodes :math:`t_i` of the history,

.. math::

    \langle M_*\rangle(t) = 10^{\mu(M(t),\,z(t))}\,
        e^{(\ln 10\,\sigma(M(t),\,z(t)))^2/2},

with :math:`\mu` and :math:`\sigma` the mean and scatter of
:math:`\log_{10}M_*` at fixed halo mass
(:meth:`~ggah_mod.sectors.galaxies.GalaxySector.log10_mstar_msun`,
:meth:`~ggah_mod.sectors.galaxies.GalaxySector.log10_mstar_scatter`), physical
:math:`M_\odot`.

**The star formation it implies.**  The growth rate
:math:`\dot M_* = {\rm d}\langle M_*\rangle/{\rm d}t` (a backward difference over
``dt_gyr``) is the surviving mass, so the mass formed in situ is

.. math::

    {\rm SFR}_{\rm impl} = \frac{(1 - f_{\rm ex})\,\dot M_*}{1 - R},

with :math:`R` the return fraction
(:data:`~ggah_mod.sectors.energetics.RETURN_FRACTION`) and :math:`f_{\rm ex}`
the fraction of the growth brought in by mergers
(:class:`StellarHistoryParams`; zero by default, an upper bound on the in-situ
rate).
:meth:`StellarHistory.sfr_ratio` divides it by the mean rate of galaxies of that
stellar mass, :func:`~ggah_mod.sectors.xrb.mean_sfr` (Speagle et al. 2014 main
sequence, quenched galaxies offset), with the central red fraction of the
galaxy sector at that epoch.

**Quenching.**  The red fraction of a central along the history is the zu16
form (:func:`~ggah_mod.sectors.occupation.quenched_fraction_zu16`) with the
quenching parameters resolved at each epoch, on the field's own mass definition,
as :meth:`~ggah_mod.sectors.galaxies.GalaxySector.occupation` evaluates it.
:meth:`StellarHistory.quench_redshift` is where it crosses one half.

Centrals only: the history is that of the main branch.
The stellar masses of the relation are those of its calibration (Chabrier-like
SED fits); the main sequence is in a Kroupa IMF; the two differ by less than
0.05 dex, below the tolerances these checks are read at.
"""

from __future__ import annotations

from typing import NamedTuple

import math

import jax
import jax.numpy as jnp

from ..cosmology.background import cosmic_time, dt_dz
from .energetics import RETURN_FRACTION
from .history import AccretionHistory, HistoryParams
from .occupation import quenched_fraction_zu16
from .params import Flat, Param, SectorParams, sector_params
from .xrb import XrbParams, mean_sfr

__all__ = ["StellarHistoryParams", "StellarTrack", "StellarHistory"]

_LN10 = math.log(10.0)


@sector_params
class StellarHistoryParams(SectorParams):
    r"""The accreted share of a central's stellar growth."""

    f_ex: float = 0.0

    _PARAMS = {
        "f_ex": Param(
            0.0, (0.0, 0.95), Flat(), "",
            "the fraction of a central's stellar growth brought in by mergers "
            "rather than formed in situ.  0 makes the implied in-situ rate an "
            "upper bound; the accreted fractions of hydrodynamical simulations "
            "run from about 0.1 at Milky Way mass to 0.7-0.8 in cluster "
            "centrals, so a single value is a choice of halo mass.  Below 1, "
            "since some stars form in situ in every halo", "physical"),
    }


class StellarTrack(NamedTuple):
    r"""A central along its mean history; arrays ``(NM, Nt)`` but ``z``, ``t``
    ``(Nt,)``, the nodes earliest first and the observation last."""

    z: jnp.ndarray
    t: jnp.ndarray
    log10_m: jnp.ndarray
    #: mean and scatter of log10 M* [physical Msun, dex].
    mu: jnp.ndarray
    sigma: jnp.ndarray
    #: <M*> [Msun] and its growth rate [Msun/yr].
    mstar: jnp.ndarray
    mdot: jnp.ndarray
    #: central red fraction.
    f_q: jnp.ndarray


class StellarHistory:
    r"""The galaxy model read along the mean accretion history.

    Parameters
    ----------
    galaxies : GalaxySector
        A threshold occupation (it carries a stellar mass and its scatter).
    history : AccretionHistory, optional
        Its nodes and mass history; one without an AGN sector by default.
    dt_gyr : float
        The step of the backward difference of the growth rate [Gyr].
    """

    def __init__(self, galaxies, history: AccretionHistory = None, *,
                 dt_gyr: float = 0.05):
        self.galaxies = galaxies
        self.history = AccretionHistory(None) if history is None else history
        self.dt_gyr = float(dt_gyr)

    # ------------------------------------------------------------- the track
    def _times(self, field):
        z, t, _ = self.history.nodes(field.z, field.cosmo)
        z = jnp.concatenate([z, jnp.atleast_1d(jnp.asarray(field.z, dtype=float))])
        t = jnp.concatenate([t, cosmic_time(field.z, field.cosmo)])
        return z, t

    def _mean_mstar(self, lgm, gp, h, z):
        mu = jnp.stack([self.galaxies.log10_mstar_msun(lgm[:, i], gp, h=h, z=z[i])
                        for i in range(lgm.shape[1])], axis=1)
        sig = jnp.stack([self.galaxies.log10_mstar_scatter(lgm[:, i], gp, h=h, z=z[i])
                         for i in range(lgm.shape[1])], axis=1)
        return mu, sig, jnp.power(10.0, mu) * jnp.exp(0.5 * (_LN10 * sig) ** 2)

    def track(self, field, galaxy_params, history_params: HistoryParams = None
              ) -> StellarTrack:
        r"""The central of every halo of the field along its mean history."""
        h = field.cosmo.h
        z, t = self._times(field)
        lgm = self.history.log10_m_at(field, t, history_params)
        mu, sig, ms = self._mean_mstar(lgm, galaxy_params, h, z)
        # The epoch dt earlier: its time, its redshift to first order, its mass.
        t_b = t - self.dt_gyr
        z_b = z + self.dt_gyr / jnp.abs(dt_dz(z, field.cosmo))
        lgm_b = self.history.log10_m_at(field, t_b, history_params)
        _, _, ms_b = self._mean_mstar(lgm_b, galaxy_params, h, z_b)
        mdot = (ms - ms_b) / (self.dt_gyr * 1.0e9)
        f_q = self.red_fraction(lgm, galaxy_params, z)
        return StellarTrack(z=z, t=t, log10_m=lgm, mu=mu, sigma=sig, mstar=ms,
                            mdot=mdot, f_q=f_q)

    def red_fraction(self, log10m, galaxy_params, z):
        r"""The zu16 central red fraction at halo masses ``log10m``
        ``(NM, Nt)`` [Msun/h] and redshifts ``z`` ``(Nt,)``, its quenching
        parameters resolved at each."""
        cols = []
        for i in range(log10m.shape[1]):
            q = self.galaxies._quenching_params(galaxy_params, z[i])
            cols.append(quenched_fraction_zu16(log10m[:, i], q["lg_mh_qc"], q["mu_c"]))
        return jnp.stack(cols, axis=1)

    # ----------------------------------------------------------- the checks
    def implied_sfr(self, track: StellarTrack, sp: StellarHistoryParams = None):
        r""":math:`{\rm SFR}_{\rm impl}` [Msun/yr], ``(NM, Nt)``."""
        sp = StellarHistoryParams() if sp is None else sp
        return (1.0 - sp.f_ex) * track.mdot / (1.0 - RETURN_FRACTION)

    def sfr_ratio(self, track: StellarTrack, sp: StellarHistoryParams = None,
                  xp: XrbParams = None):
        r"""The implied in-situ rate over the mean rate of galaxies of that
        stellar mass and red fraction, ``(NM, Nt)``: one where the relation
        grows its centrals at the observed rate."""
        xp = XrbParams() if xp is None else xp
        obs = mean_sfr(track.mu, track.z[None, :], xp, track.f_q)
        return self.implied_sfr(track, sp) / obs

    def quench_redshift(self, track: StellarTrack):
        r"""The redshift at which the central red fraction first reaches one
        half, ``(NM,)``, linear in redshift between the nodes: NaN if it never
        does by the observation, the earliest node's redshift if it already
        had."""
        f = jnp.asarray(track.f_q)
        z = jnp.asarray(track.z)
        above = f >= 0.5
        i = jnp.argmax(above, axis=1)
        im1 = jnp.maximum(i - 1, 0)
        f1 = jnp.take_along_axis(f, i[:, None], axis=1)[:, 0]
        f0 = jnp.take_along_axis(f, im1[:, None], axis=1)[:, 0]
        df = jnp.where(f1 > f0, f1 - f0, 1.0)
        w = jnp.clip((0.5 - f0) / df, 0.0, 1.0)
        zq = jnp.where(i == 0, z[0], z[im1] + w * (z[i] - z[im1]))
        return jnp.where(jnp.any(above, axis=1), zq, jnp.nan)

    def quench_energy_ratio(self, field, track: StellarTrack, agn_history,
                            agn_params, galaxy_params, energetics, budget, *,
                            history_params: HistoryParams = None,
                            radio_params=None):
        r"""The AGN energy coupled to the gas by the time a central quenches,
        in units of the binding energy, ``(NM,)``:

        .. math::

            \mathcal{R}_q = \frac{1}{M_0v_0^2}\int_{t_s}^{t_q}
                P_c\,w_{\rm bind}\,{\rm d}t
              = \int_{t_s}^{t_q}\frac{P_c}{M(t)\,v^2(t)}\,{\rm d}t,

        each increment in units of the binding energy of the progenitor that
        received it, with :math:`P_c` the coupled power of ``budget``
        (:meth:`AccretionHistory.terms`, ``cumulative=True``) and :math:`t_q`
        :meth:`quench_redshift`, interpolated between the nodes in redshift.
        NaN where a central never quenches.  ``agn_history`` is an
        :class:`~ggah_mod.sectors.history.AccretionHistory` with an AGN sector
        and the same nodes as this one's.  A diagnostic: does a halo-mass
        threshold quench centrals at a common energy ratio?"""
        from .energetics import v_delta_squared
        terms = agn_history.terms(field, agn_params, galaxy_params, energetics,
                                  budget=budget, p=history_params,
                                  radio_params=radio_params, cumulative=True)
        e0 = field.m * v_delta_squared(field.m, field.z, field.cosmo, field.mdef)
        r = (terms.e_qso + terms.e_kin) / e0[:, None]
        # The nodes run earliest (highest z) first; interp wants x increasing.
        zn = jnp.asarray(track.z)[:-1][::-1]
        zq = self.quench_redshift(track)
        out = jax.vmap(lambda x, fp: jnp.interp(x, zn, fp))(
            jnp.nan_to_num(zq), r[:, ::-1])
        return jnp.where(jnp.isfinite(zq), out, jnp.nan)

    def sfrd(self, field, track: StellarTrack, sp: StellarHistoryParams = None):
        r"""The cosmic star-formation rate density of the centrals at the
        observation, :math:`\int ({\rm d}n/{\rm d}M)\,{\rm SFR}_{\rm impl}\,
        {\rm d}M` [Msun/yr/Mpc^3, physical h], over the field's mass grid."""
        sfr = self.implied_sfr(track, sp)[:, -1]
        return field.integrate(field.dndm * sfr) * field.cosmo.h ** 3
