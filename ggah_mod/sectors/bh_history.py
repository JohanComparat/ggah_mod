r"""The black hole of a central grown along the mean accretion history, and its energy.

This module takes a halo field, the AGN sector and the mean accretion history of
the haloes (:class:`~ggah_mod.sectors.history.AccretionHistory`) and returns,
at every node of the history, the mean bolometric luminosity of the central's
AGN, the energy it has radiated, the black-hole mass that this accretion has
built, and the black-hole mass that the AGN sector's relation assigns to the
progenitor.
The two masses agree when the relation and the accretion it implies are one
model (Soltan 1982); :meth:`BlackHoleHistory.growth_ratio` measures it.
For the population it gives the luminosity density of the centrals and the
mass density of black holes accreted since :math:`z_{\max}`, to compare with
the mass density the relation assigns (:meth:`~ggah_mod.sectors.agn.AgnSector.omega_bh`).

**The grown mass.**  Along the history, starting from the relation's mass at
the earliest node :math:`t_1`,

.. math::

    M_{\rm BH}^{\rm grown}(t) = \langle M_{\rm BH}\rangle(t_1)
        + \frac{1-\epsilon_r}{\epsilon_r c^2}
          \int_{t_1}^{t}\langle L_{\rm bol}\rangle\,{\rm d}t',

with :math:`\langle L_{\rm bol}\rangle` the mean luminosity of the central's
AGN, active fraction included
(:meth:`~ggah_mod.sectors.history.AccretionHistory.mean_lbol`, without the
host terms of the duty cycle, which read the field's mass function at the
observation), and :math:`\epsilon_r` the radiative efficiency of
:class:`~ggah_mod.sectors.energetics.EnergeticsParams`.
The relation's mass :math:`\langle M_{\rm BH}\rangle` is the mean, not
:math:`10^{\langle\log M\rangle}`, with the central fraction
(:meth:`~ggah_mod.sectors.agn.AgnSector.mean_mbh`); along the history the halo
term of the black hole keeps the descendant's offset, as in
:meth:`~ggah_mod.sectors.history.AccretionHistory.terms`.
Mergers of black holes are not counted: the grown mass is the accreted one.

**The population.**  With :math:`\rho_L(z) = \int({\rm d}n/{\rm d}M)
\langle L_{\rm bol}\rangle\,{\rm d}M` the luminosity density of the centrals,
the mass density accreted since :math:`z_{\max}` is

.. math::

    \rho_{\rm acc}(z) = \frac{1-\epsilon_r}{\epsilon_r c^2}
        \int_z^{z_{\max}}\rho_L(z')\left|\frac{{\rm d}t}{{\rm d}z'}\right|{\rm d}z'.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..cosmology.background import SEC_PER_GYR, dt_dz
from .energetics import C2_KMS2, ERG_PER_MSUN_KMS2
from .history import AccretionHistory, HistoryParams

__all__ = ["BhTrack", "BlackHoleHistory", "accreted_density"]

#: :math:`M_\odot c^2` [erg].
ERG_PER_MSUN_C2 = ERG_PER_MSUN_KMS2 * C2_KMS2
#: Marconi et al. (2004, MNRAS 351, 169): the local black-hole mass density,
#: :math:`4.6^{+1.9}_{-1.4}\times10^5\,h_{0.7}^2\,M_\odot\,{\rm Mpc^{-3}}`.
RHO_BH_MARCONI04 = (4.6e5, 1.9e5, 1.4e5)


class BhTrack(NamedTuple):
    r"""Centrals along their mean history: ``z``, ``t`` ``(Nt,)``, the nodes
    of the history earliest first; the rest ``(NM, Nt)``."""

    z: jnp.ndarray
    t: jnp.ndarray
    #: log10 halo mass [Msun/h, the field's definition].
    log10_m: jnp.ndarray
    #: mean bolometric luminosity of the central's AGN [erg/s].
    lbol: jnp.ndarray
    #: energy radiated since the first node [erg].
    e_rad: jnp.ndarray
    #: mean black-hole mass of the relation, and the one grown by accretion [Msun].
    mbh_relation: jnp.ndarray
    mbh_grown: jnp.ndarray


class BlackHoleHistory:
    r"""The central's black hole along the mean accretion history.

    Parameters
    ----------
    history : AccretionHistory
        With its AGN sector; its Gauss--Legendre nodes are the time grid.
    """

    def __init__(self, history: AccretionHistory):
        if history.agn is None:
            raise ValueError("BlackHoleHistory needs AccretionHistory(agn, ...)")
        self.history, self.agn = history, history.agn

    def track(self, field, ap, galaxy_params, energetics,
              history_params: HistoryParams = None) -> BhTrack:
        r"""The central's AGN and black hole of every halo of the field along its history."""
        hist, agn = self.history, self.agn
        h = field.cosmo.h
        z, t, dt = hist.nodes(field.z, field.cosmo)
        lgm = hist.log10_m(field, history_params)
        from .agn import _lstar_mh_active, _mbh_mh_active
        offset = (agn.central_halo_offset(field, galaxy_params)
                  if _mbh_mh_active(ap) or _lstar_mh_active(ap) else None)
        lbol = jnp.stack([hist.mean_lbol(lgm[:, i], ap, galaxy_params, h=h, z=z[i],
                                         halo_offset=offset)
                          for i in range(hist.n_t)], axis=1)
        mrel = jnp.stack([agn.mean_mbh(lgm[:, i], ap, galaxy_params, h=h, z=z[i],
                                       halo_offset=offset)
                          for i in range(hist.n_t)], axis=1)
        # The energy radiated between the first node and each node: the
        # Gauss--Legendre weights as a running sum, the first node's own
        # interval included.
        e_rad = jnp.cumsum(lbol * (dt * SEC_PER_GYR)[None, :], axis=1)
        e_rad = e_rad - e_rad[:, :1]
        eps = energetics.eps_radiative
        grown = mrel[:, :1] + (1.0 - eps) / eps * e_rad / ERG_PER_MSUN_C2
        return BhTrack(z=z, t=t, log10_m=lgm, lbol=lbol, e_rad=e_rad,
                       mbh_relation=mrel, mbh_grown=grown)

    @staticmethod
    def growth_ratio(track: BhTrack):
        r"""The grown mass over the relation's at each node, ``(NM, Nt)``; one at the first node."""
        return track.mbh_grown / track.mbh_relation

    def luminosity_density(self, field, ap, galaxy_params):
        r""":math:`\rho_L` of the centrals at the field's redshift [erg/s/Mpc^3, physical]."""
        offset = None
        from .agn import _lstar_mh_active, _mbh_mh_active
        if _mbh_mh_active(ap) or _lstar_mh_active(ap):
            offset = self.agn.central_halo_offset(field, galaxy_params)
        lbol = self.history.mean_lbol(jnp.log10(field.m), ap, galaxy_params,
                                      h=field.cosmo.h, z=field.z, halo_offset=offset)
        return field.integrate(field.dndm * lbol) * field.cosmo.h ** 3


def accreted_density(z, rho_l, cosmo, eps_radiative):
    r"""Return :math:`\rho_{\rm acc}(z_i)` [Msun/Mpc^3], the mass accreted after each redshift.

    Parameters
    ----------
    z : array (Nz,)
        Increasing redshifts; the last is :math:`z_{\max}`.
    rho_l : array (Nz,)
        :math:`\rho_L` at those redshifts [erg/s/Mpc^3]
        (:meth:`BlackHoleHistory.luminosity_density`).
    cosmo : Cosmology
    eps_radiative : float
        :math:`\epsilon_r`.
    """
    z = jnp.asarray(z, dtype=float)
    w = jnp.asarray(rho_l) * jnp.abs(dt_dz(z, cosmo)) * SEC_PER_GYR      # erg/Mpc^3 per unit z
    seg = 0.5 * (w[1:] + w[:-1]) * jnp.diff(z)
    tail = jnp.concatenate([jnp.cumsum(seg[::-1])[::-1], jnp.zeros(1)])
    return (1.0 - eps_radiative) / eps_radiative * tail / ERG_PER_MSUN_C2

