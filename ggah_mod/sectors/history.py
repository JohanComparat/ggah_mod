r"""The AGN energy integrated along the mean accretion history of a halo.

The closure of :mod:`~ggah_mod.sectors.energetics` balances the energy the
black holes released, :math:`\epsilon_r M_{\rm BH}c^2`, against the binding
energy of the halo at the redshift it is observed.
This module releases the same energy as a rate along the history of the halo,
so that energy released early, in a shallower progenitor, can count for more,
and heat released early can have cooled.
It takes a halo mass and redshift and returns the effective energies the
channel budget (:mod:`~ggah_mod.sectors.budget`, ``timing``) balances.

**The history.** The mean main-branch mass :math:`M(t)` of a halo of mass
:math:`M_0` at :math:`t_0` is the mean central history of DiffmahPop
(Hearin et al. 2021, OJAp 4, 7; the population model of the ``diffmah``
package), anchored at :math:`M_0`, with its growth stretched by
:math:`1 + s` (``growth_stretch``):

.. math::

    \log M(t) = \log M_0 + (1+s)\,[\overline{\log M}(t) - \overline{\log M}(t_0)].

The population model is that of Hearin et al. (2021), calibrated there on
Bolshoi-Planck, MDPL2 and IllustrisTNG; the kernels ``diffmah`` 0.7.3 ships
(``bimod_censat``) are a later recalibration, at one cosmology and in the
virial mass, that no paper describes yet.
This module reads the history at the virial mass the field's halo has, and
applies the logarithmic growth to the field's own mass definition.
The fitting function of Bera & Diemer (2026, arXiv:2606.09997), evaluated
with Colossus (model ``bera26``) over the cosmologies of the WP1 suite,
changes the accretion rate of a :math:`10^{13}\,h^{-1}M_\odot` halo at
:math:`z = 0.3` by :math:`-25` to :math:`+32` per cent.

**The cosmology.**  With ``cosmology_scaling=True`` the history follows the
field's cosmology.
DiffmahPop's history is read as a function of redshift in its own cosmology,
SMDPL (:data:`DIFFMAH_REFERENCE`), and each of its steps in :math:`\log M` is
multiplied by the ratio of the accretion rates of the two cosmologies at that
mass and redshift,
:math:`\Gamma_{\rm dyn}^{\rm field}/\Gamma_{\rm dyn}^{\rm SMDPL}`
(:func:`~ggah_mod.halos.accretion.accretion_rate_on_track`, Bera & Diemer
2026), integrated back from the observation on a grid in :math:`\ln a` that
stops at :data:`Z_MAX_SCALING`.
At SMDPL the history is the unscaled one, bit for bit.
Off by default, ``growth_stretch`` is the only freedom; on, it is a residual
on top of the scaling.

**The rates.** Along the history, centrals only (a progenitor's satellites are
mostly separate haloes at early times):

* :math:`\langle L_{\rm bol}\rangle(M, z)`, the mean bolometric luminosity of
  the central AGN, active fraction included, from
  :meth:`~ggah_mod.sectors.agn.AgnSector.p_active_loglx_given_m` and the
  sector's bolometric correction;
* :math:`\langle P_{\rm jet}\rangle(M, z)`, the time-averaged jet power of the
  central, from :meth:`~ggah_mod.sectors.radio.RadioSector.mean_jet_power_given_mstar`.

**The two timings.** With :math:`P_c` the power each channel couples to the gas
(:mod:`~ggah_mod.sectors.budget`) and
:math:`w_{\rm bind} = M_0v_0^2/(M v^2)`:

.. math::

    E^{\rm history}_c &= \int_{t_{\rm s}}^{t_0} P_c\,w_{\rm bind}\,{\rm d}t
    \qquad \text{(Part 5.3 of the review)}, \\
    E^{\rm memory}_{{\rm ej},c} &= \int_{t_{\rm s}}^{t_0} P_c\,w_{\rm bind}
        \,e^{-(t_0-t)/t_{\rm ret}}\,{\rm d}t, \qquad
    E^{\rm memory}_{{\rm th},c} = \int_{t_{\rm s}}^{t_0} P_c
        \,e^{-(t_0-t)/t_{\rm cool}}\,{\rm d}t \qquad \text{(Part 8.1)},

with :math:`t_{\rm ret}` in units of the dynamical time
:math:`R_\Delta/v_\Delta` at :math:`t_0` and :math:`t_{\rm cool}` in Gyr.
At a fixed overdensity :math:`t_{\rm dyn}` is the same for every halo mass,
2.59 Gyr at :math:`z = 0` in :math:`M_{\rm 200m}`.
By default :math:`t_{\rm ret}` is the free-fall time from rest at
:math:`R_\Delta` to the centre of the mass :math:`M_\Delta`,
:math:`t_{\rm ff} = (\pi/2)[R_\Delta^3/2GM_\Delta]^{1/2} =
(\pi/2\sqrt2)\,t_{\rm dyn}` (:data:`LOG10_T_FF`), which is also the collapse
time of a uniform sphere of the halo's mean density.
The integral runs over :math:`z_0 \le z \le z_{\max}` by Gauss--Legendre in
:math:`\ln(1+z)`.
:meth:`AccretionHistory.soltan_ratio` compares
:math:`\int\langle L_{\rm bol}\rangle{\rm d}t` with
:math:`\epsilon_r M_{\rm BH}c^2` of the snapshot closure, a check of the
history against the black-hole mass it should have grown.

``diffmah`` is an optional dependency (``pip install ggah_mod[history]``).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..cosmology import constants as C
from ..cosmology.amplitude import ln10A_s_for_sigma8
from ..cosmology.background import SEC_PER_GYR, cosmic_time, dt_dz
from ..cosmology.parameters import Cosmology
from ..halos.accretion import accretion_rate_on_track
from ..halos.mass_definitions import parse_mass_def, translate_mass
from .energetics import (ERG_PER_MSUN_KMS2, coupling_at_redshift, eps_agn_dpl,
                         v_delta_squared)
from .params import Flat, Gaussian, Param, SectorParams, sector_params

__all__ = ["HistoryParams", "HistoryTerms", "AccretionHistory",
           "mean_log10_history", "LOG10_T_FF"]

#: :math:`\log_{10}(t_{\rm ff}/t_{\rm dyn}) = \log_{10}(\pi/2\sqrt2) = 0.0456`:
#: the free-fall time from rest at :math:`R_\Delta` to the centre of
#: :math:`M_\Delta`, :math:`(\pi/2)[R_\Delta^3/2GM_\Delta]^{1/2}`, over
#: :math:`R_\Delta/v_\Delta`; the default of ``HistoryParams.log10_t_ret``.
LOG10_T_FF = float(np.log10(np.pi / (2.0 * np.sqrt(2.0))))

#: Mass range of the DiffmahPop calibration [log10 Msun, virial]; a halo
#: outside it is given the history of the nearest edge.
LOG10_M_DIFFMAH = (10.0, 15.0)
#: The cosmology of SMDPL, the simulation of the DiffmahPop kernels of
#: ``diffmah`` 0.7.3 (their :math:`t_0 = 13.79` Gyr), without massive neutrinos;
#: its amplitude is set by :data:`DIFFMAH_REFERENCE_SIGMA8`.
DIFFMAH_REFERENCE = {"Omega_m": 0.307115, "Omega_b": 0.048206, "h": 0.6777,
                     "n_s": 0.96, "sum_mnu": 0.0, "nu_hierarchy": "massless"}
#: :math:`\sigma_8` of SMDPL.
DIFFMAH_REFERENCE_SIGMA8 = 0.8228
#: Points of the grid in :math:`\ln a` on which the cosmology scaling of the
#: history is integrated.
N_SCALING_GRID = 48
#: Earliest redshift of that grid, inside the range of ``emu_pk`` (z <= 5) with
#: room for the difference step of the growth rate; before it the history keeps
#: the offset reached there.
Z_MAX_SCALING = 4.9
#: Proper Mpc in km.
_MPC_KM = C.MPC_CM / 1.0e5


def _diffmah():
    try:
        from diffmah.diffmahpop_kernels.bimod_censat_params import (
            DEFAULT_DIFFMAHPOP_PARAMS)
        from diffmah.diffmahpop_kernels.mc_bimod_cens import (
            predict_mah_moments_singlebin)
    except ImportError as err:                      # pragma: no cover
        raise ImportError(
            "the accretion history needs the optional dependency diffmah: "
            "pip install 'ggah_mod[history]'") from err
    return predict_mah_moments_singlebin, DEFAULT_DIFFMAHPOP_PARAMS


def mean_log10_history(log10_m0_vir, t_obs, t, t_today):
    r""":math:`\overline{\log M}(t) - \overline{\log M}(t_0)` of DiffmahPop's
    mean central history, shape ``(NM, Nt)``.

    Parameters
    ----------
    log10_m0_vir : array (NM,)
        Virial mass at ``t_obs`` [log10 Msun, physical].
    t_obs, t_today : float
        Cosmic time of the observation and today [Gyr].
    t : array (Nt,)
        Cosmic times [Gyr], at most ``t_obs``.
    """
    predict, params = _diffmah()
    lgm = jnp.clip(jnp.asarray(log10_m0_vir, dtype=float), *LOG10_M_DIFFMAH)
    tt = jnp.concatenate([jnp.atleast_1d(t), jnp.atleast_1d(t_obs)])
    key = jax.random.PRNGKey(0)
    lgt0 = jnp.log10(t_today)
    mean = jax.vmap(lambda m: predict(params, tt, m, t_obs, key, lgt0)[0])(lgm)
    return mean[:, :-1] - mean[:, -1:]


@sector_params
class HistoryParams(SectorParams):
    r"""The accretion history and the memory times of the gas."""

    growth_stretch: float = 0.0
    log10_t_ret: float = LOG10_T_FF
    log10_t_cool: float = 0.0

    _PARAMS = {
        "growth_stretch": Param(
            0.0, (-0.5, 0.5), Gaussian(0.0, 0.15), "",
            "s, a stretch of the logarithmic growth of DiffmahPop's mean "
            "history, which is calibrated at one cosmology. The fitting "
            "function of Bera & Diemer (2026), evaluated over the WP1 suite, "
            "changes the accretion rate of a 1e13 halo at z = 0.3 by -25 to "
            "+32 per cent, the prior's width. With "
            "AccretionHistory(cosmology_scaling=True) that dependence is "
            "computed, and s is a residual on top of it",
            "prior"),
        "log10_t_ret": Param(
            LOG10_T_FF, (-1.0, 2.0), Flat(), "log10(t_dyn)",
            "log10 of the time over which displaced gas stays displaced, in "
            "units of the dynamical time R/v at the observation. The default "
            "is the free-fall time from rest at R to the centre of M, "
            "(pi/2) sqrt(R^3/2GM) = 1.111 t_dyn, 2.88 Gyr at z = 0 for every "
            "mass in M_200m; sound at the virial temperature crosses the halo "
            "in 1.095 t_dyn, and the gas at R cools on more than a Hubble "
            "time. The closure's coupling refitted with this time free gives "
            "0.035 (chi2 0.35 for 15 masses; 0.42 at the free-fall time; "
            "ggah_cal scripts/144). The box runs from a tenth of t_dyn to "
            "beyond a Hubble time, where nothing falls back", "physical"),
        "log10_t_cool": Param(
            0.0, (-1.0, 1.5), Flat(), "log10(Gyr)",
            "log10 of the time over which heat kept by the gas is radiated: "
            "about 1 Gyr in group cores, longer than a Hubble time in the "
            "outskirts (Part 8.1 of the review)", "physical"),
    }


class HistoryTerms(NamedTuple):
    r"""Energies along the history [Msun/h (km/s)^2], shape ``(NM,)``."""

    #: :math:`\int\langle L_{\rm bol}\rangle{\rm d}t`, radiated by the central.
    e_rad: jnp.ndarray
    #: The radiative and kinetic energies coupled to the gas, binding-weighted
    #: (and retention-weighted in ``"memory"``), as the closure balances them.
    e_qso: jnp.ndarray
    e_kin: jnp.ndarray
    #: The coupled energy weighted by the cooling time, before ``f_th``.
    e_heat: jnp.ndarray


class AccretionHistory:
    r"""The AGN rates of a halo along its mean accretion history.

    Parameters
    ----------
    agn : AgnSector
    radio : RadioSector, optional
        Needed by ``kinetic="radio"``.
    n_t : int
        Gauss--Legendre nodes in :math:`\ln(1+z)`.
    z_max : float
        Earliest redshift of the integral.
    pk : LinearPowerSpectrum, optional
        A backend with its own redshift dependence; needed by
        ``cosmology_scaling``.
    cosmology_scaling : bool
        Carry the history from the cosmology of DiffmahPop
        (:data:`DIFFMAH_REFERENCE`) to the field's cosmology with the accretion
        rate of Bera & Diemer (2026); off by default, which leaves every output
        unchanged.
    """

    def __init__(self, agn, radio=None, *, n_t: int = 24, z_max: float = 8.0,
                 pk=None, cosmology_scaling: bool = False):
        self.agn, self.radio = agn, radio
        self.n_t, self.z_max = int(n_t), float(z_max)
        # Import diffmah here, outside any trace: imported first inside a jitted
        # function, its module-level arrays become tracers and leak into later calls.
        _diffmah()
        x, w = np.polynomial.legendre.leggauss(self.n_t)
        self._x, self._w = 0.5 * (x + 1.0), 0.5 * w
        self.pk, self.cosmology_scaling = pk, bool(cosmology_scaling)
        self.reference = None
        if self.cosmology_scaling:
            if pk is None:
                raise ValueError("cosmology_scaling needs a power-spectrum "
                                 "backend: AccretionHistory(..., pk=make_pk(...))")
            ref = Cosmology(**DIFFMAH_REFERENCE)
            self.reference = ref.replace(ln10A_s=ln10A_s_for_sigma8(
                DIFFMAH_REFERENCE_SIGMA8, ref, pk))

    def nodes(self, z_obs, cosmo):
        r"""``(z, t, dt)``: the redshifts, cosmic times [Gyr] and the weights
        :math:`|{\rm d}t|` [Gyr] of the integral, earliest first."""
        u0, u1 = jnp.log1p(z_obs), jnp.log1p(self.z_max)
        u = u1 - (u1 - u0) * jnp.asarray(self._x)
        z = jnp.expm1(u)
        dt = -dt_dz(z, cosmo) * (1.0 + z) * (u1 - u0) * jnp.asarray(self._w)
        return z, cosmic_time(z, cosmo), dt

    def log10_m(self, field, p: HistoryParams = None):
        r""":math:`\log_{10}M(z)` [Msun/h, the field's definition] at the
        nodes, shape ``(NM, Nt)``."""
        _, t, _ = self.nodes(field.z, field.cosmo)
        return self.log10_m_at(field, t, p)

    def log10_m_at(self, field, t, p: HistoryParams = None):
        r""":math:`\log_{10}M(t)` [Msun/h, the field's definition] at cosmic
        times ``t`` [Gyr], none later than the observation, shape ``(NM, Nt)``."""
        p = HistoryParams() if p is None else p
        cosmo, z0 = field.cosmo, field.z
        # DiffmahPop's histories are of virial masses: data of its calibration.
        m_vir, _, _ = translate_mass(field.m, field.conc, field.mdef, "vir",
                                     z0, cosmo)
        t0 = cosmic_time(z0, cosmo)[0]
        t_today = cosmic_time(0.0, cosmo)[0]
        lgm_vir = jnp.log10(m_vir / cosmo.h)
        dlg = mean_log10_history(lgm_vir, t0, t, t_today)
        if self.cosmology_scaling:
            dlg = dlg + self._scaling_offset(field, lgm_vir, t0, t_today, t)
        return jnp.log10(field.m)[:, None] + (1.0 + p.growth_stretch) * dlg

    def _scaling_offset(self, field, lgm_vir, t0, t_today, t):
        r"""The change of :math:`\log_{10}M(t)` from the reference cosmology to
        the field's, shape ``(NM, Nt)``; zero at the reference cosmology.

        The reference history is read as a function of redshift (at the
        reference cosmology's cosmic times); each of its steps in
        :math:`\log M` is multiplied by
        :math:`r = \Gamma_{\rm dyn}^{\rm field}/\Gamma_{\rm dyn}^{\rm ref}` at
        that mass and redshift, integrated back from the observation on a grid
        in :math:`\ln a`; the difference to the unscaled history (read at the
        field's cosmic times) is interpolated to the times ``t``.
        """
        cosmo, z0 = field.cosmo, field.z
        z_first = min(self.z_max, Z_MAX_SCALING)
        a = jnp.exp(jnp.linspace(-jnp.log1p(z_first), -jnp.log1p(z0),
                                 N_SCALING_GRID))
        z_g = 1.0 / a - 1.0
        t_g = cosmic_time(z_g, cosmo)
        # The unscaled history, at the field's times, and the reference
        # history at the same redshifts, at the reference cosmology's times:
        # the rate is per unit ln a, so the reference is read in redshift.
        d_plain = mean_log10_history(lgm_vir, t0, t_g, t_today)
        ref = self.reference
        d_ref = mean_log10_history(lgm_vir, cosmic_time(z0, ref)[0],
                                   cosmic_time(z_g, ref),
                                   cosmic_time(0.0, ref)[0])
        # The rate is calibrated on M_200m; along the track the ratio of the
        # field's mass to M_200m is held at its value at the observation.
        m200, _, _ = translate_mass(field.m, field.conc, field.mdef, "200m",
                                    z0, cosmo)
        m_track = m200[:, None] * jnp.power(10.0, d_ref)
        r = (accretion_rate_on_track(m_track, z_g, cosmo, self.pk)
             / accretion_rate_on_track(m_track, z_g, self.reference, self.pk))
        inc = 0.5 * (r[:, 1:] + r[:, :-1]) * jnp.diff(d_ref, axis=1)
        tail = jnp.cumsum(inc[:, ::-1], axis=1)[:, ::-1]
        d_cos = -jnp.concatenate([tail, jnp.zeros_like(tail[:, :1])], axis=1)
        diff = d_cos - d_plain
        return jax.vmap(lambda row: jnp.interp(jnp.atleast_1d(t), t_g, row))(diff)

    def mean_lbol(self, log10m, ap, galaxy_params, *, h, z, halo_offset=None):
        r""":math:`\langle L_{\rm bol}\rangle` [erg/s] of the central AGN of
        haloes of ``log10m`` [Msun/h] at ``z``, active fraction included."""
        agn = self.agn
        # The host term of stage 9 reads the field's mass function at the
        # observed redshift; along the history the halo is not on it.
        pl = agn.p_active_loglx_given_m(log10m, ap, galaxy_params, h=h, z=z,
                                        host=False, halo_offset=halo_offset)
        if agn.kbol == "duras20":
            lbol = agn._log10_lbol
        else:
            lbol = agn.loglx + jnp.log10(ap.k_bol)
        return jnp.trapezoid(pl * jnp.power(10.0, lbol)[None, :], agn.loglx,
                             axis=-1)

    def mean_pjet(self, log10m, rp, ap, galaxy_params, *, h, z):
        r""":math:`\langle P_{\rm jet}\rangle` [erg/s] of the central."""
        ms = self.agn.log10_mstar(log10m, galaxy_params, h=h, z=z)
        return self.radio.mean_jet_power_given_mstar(ms, rp, ap, z=z)

    def t_dyn(self, field):
        r""":math:`R_\Delta/v_\Delta` at the observation [Gyr], shape ``(NM,)``."""
        r = parse_mass_def(field.mdef).radius(field.m, field.z, field.cosmo)
        r_km = r / (1.0 + field.z) / field.cosmo.h * _MPC_KM
        v = jnp.sqrt(v_delta_squared(field.m, field.z, field.cosmo, field.mdef))
        return r_km / v / SEC_PER_GYR

    def soltan_ratio(self, field, ap, galaxy_params, energetics, p=None):
        r""":math:`\int\langle L_{\rm bol}\rangle{\rm d}t` along the history over
        :math:`\epsilon_r M_{\rm BH}c^2` of the central at the observation."""
        terms = self.terms(field, ap, galaxy_params, energetics, budget=None,
                           p=p)
        mbh = self.agn.mean_mbh(jnp.log10(field.m), ap, galaxy_params,
                                h=field.cosmo.h, z=field.z, field=field)
        from .energetics import C2_KMS2
        return terms.e_rad / (energetics.eps_radiative * mbh * field.cosmo.h
                              * C2_KMS2)

    def terms(self, field, ap, galaxy_params, energetics, *, budget,
              p: HistoryParams = None, radio_params=None,
              cumulative: bool = False) -> HistoryTerms:
        r"""The energies of :class:`HistoryTerms` for the channel ``budget``
        (:class:`~ggah_mod.sectors.budget.BudgetParams`; ``None`` reads the
        radiated energy only).

        ``cumulative=True`` returns the running sums instead, shape
        ``(NM, Nt)``, column :math:`i` the energy released up to node
        :math:`i` (earliest first), the last column the totals.  The memory
        weights are those of the observation, so a column is the share of the
        final energy released by then, not the energy a progenitor held."""
        p = HistoryParams() if p is None else p
        cosmo, h, z0 = field.cosmo, field.cosmo.h, field.z
        z, t, dt = self.nodes(z0, cosmo)
        lgm = self.log10_m(field, p)
        t0 = cosmic_time(z0, cosmo)[0]
        v0 = field.m * v_delta_squared(field.m, z0, cosmo, field.mdef)
        memory = budget is not None and budget.timing == "memory"
        t_ret = jnp.power(10.0, p.log10_t_ret) * self.t_dyn(field)
        t_cool = jnp.power(10.0, p.log10_t_cool)
        to_energy = SEC_PER_GYR * h / ERG_PER_MSUN_KMS2      # erg/s Gyr -> Msun/h (km/s)^2
        e_rad = e_qso = e_kin = e_heat = jnp.zeros_like(field.m)
        # A central's halo terms of the black hole and the break (log10_mbh_mh_slope,
        # log10_lstar_mh_slope) read its halo's offset from the mean halo of its
        # stellar mass; along the history the progenitor keeps its descendant's.
        from .agn import _lstar_mh_active, _mbh_mh_active
        offset = (self.agn.central_halo_offset(field, galaxy_params)
                  if _mbh_mh_active(ap) or _lstar_mh_active(ap) else None)
        steps = []
        for i in range(self.n_t):
            if cumulative and i:
                steps.append((e_rad, e_qso, e_kin, e_heat))
            zi, lg = z[i], lgm[:, i]
            mi = jnp.power(10.0, lg)
            lbol = self.mean_lbol(lg, ap, galaxy_params, h=h, z=zi, halo_offset=offset)
            w = dt[i] * to_energy
            e_rad = e_rad + lbol * w
            if budget is None:
                continue
            if budget.qso_coupling == "constant":
                p_qso = jnp.power(10.0, budget.log10_eps_qso) * lbol
            else:
                # the coupling at the node's redshift (its slope, 0 by default)
                p_qso = eps_agn_dpl(mi, coupling_at_redshift(
                                        energetics.log10_eps_agn_p,
                                        energetics.log10_eps_agn_p_zslope, zi,
                                        "log10_eps_agn_p"),
                                    energetics.log10_m_eps_p,
                                    energetics.a_eps_lo,
                                    energetics.a_eps_hi) * lbol
            if budget.kinetic == "radio":
                if self.radio is None:
                    raise ValueError("kinetic='radio' along a history needs "
                                     "AccretionHistory(agn, radio=...)")
                p_kin = budget.f_kin * self.mean_pjet(
                    lg, radio_params, ap, galaxy_params, h=h, z=zi)
            elif budget.kinetic == "efficiency":
                p_kin = (budget.f_kin * jnp.power(10.0, budget.log10_eps_kin)
                         / energetics.eps_radiative * lbol)
            else:
                p_kin = jnp.zeros_like(lbol)
            w_bind = v0 / (mi * v_delta_squared(mi, zi, cosmo, field.mdef))
            keep = jnp.exp(-(t0 - t[i]) / t_ret) if memory else 1.0
            e_qso = e_qso + p_qso * w_bind * keep * w
            e_kin = e_kin + p_kin * w_bind * keep * w
            e_heat = e_heat + (p_qso + p_kin) * jnp.exp(
                -(t0 - t[i]) / t_cool) * w
        if cumulative:
            steps.append((e_rad, e_qso, e_kin, e_heat))
            return HistoryTerms(*(jnp.stack([st[j] for st in steps], axis=1)
                                  for j in range(4)))
        return HistoryTerms(e_rad=e_rad, e_qso=e_qso, e_kin=e_kin,
                            e_heat=e_heat)
