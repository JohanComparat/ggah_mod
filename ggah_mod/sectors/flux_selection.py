r"""Galaxies selected by apparent magnitude and colour: the occupation of a flux-limited sample.

This module takes an observed band, a limiting apparent magnitude and, optionally, a window in an
observed colour, and returns the mean central and satellite occupation of the galaxies that pass
them at the redshift of a halo field (:meth:`FluxSelection.occupation`), their number density and
their surface density per unit redshift (:meth:`FluxSelection.surface_density`).

From flux to stellar mass
-------------------------

The light of a galaxy follows from its star-formation history
(:mod:`~ggah_mod.sectors.photometry`).
Two populations are tracked, as in the luminosity functions of Paper IV (Sect. 8.1): the
star-forming galaxies on the mean history of their halo, and the quenched galaxies on the same
history with the star formation stopped ``tau_q`` before the observation.
For each, DSPS gives the apparent magnitude in the observed band at the field's redshift
(``calc_obs_mag``, which includes the K-correction and the distance), and the apparent magnitude
of one solar mass of stars, :math:`m_1(\log M_*)`, along the track.
A galaxy of stellar mass :math:`M_*` then has :math:`m = m_1(\log M_*) - 2.5\log M_*`, which
decreases with :math:`M_*`, and the flux limit :math:`m < m_{\rm lim}` is the threshold

.. math::

    \log M_{*,{\rm lim}} :\quad m_1(\log M_{*,{\rm lim}}) - 2.5\log M_{*,{\rm lim}} = m_{\rm lim},

one per population.
A colour window :math:`c_{\rm lo} < m_a - m_b < c_{\rm hi}` keeps the stellar masses whose track
colour lies in it, taken as one interval: the colours of a track change monotonically with
stellar mass.
Each population's interval :math:`[\log M_{*,a}, \log M_{*,b})` is then the difference of two
threshold samples of the occupation of Zu & Mandelbaum (2016), red for the quenched and blue for
the star-forming galaxies:

.. math::

    \langle N\rangle = \sum_{p\,\in\,\{{\rm red},\,{\rm blue}\}}
        \left[\langle N_p(>M_{*,a})\rangle - \langle N_p(>M_{*,b})\rangle\right],

centrals and satellites separately.
A satellite takes the light of a central of the same stellar mass.

What it lacks
-------------

Every galaxy of a population and stellar mass has the light of the mean history: there is no
scatter in the mass-to-light ratio, so the selection is a step in stellar mass rather than a
smooth completeness.
By default the star-forming population is seen through
:data:`~ggah_mod.sectors.photometry.DUST_SCALE` (0.4) times the median attenuation of its stellar
mass (:func:`~ggah_mod.sectors.photometry.a_v_garn_best10`), the quenched one without dust; every
galaxy of a population and stellar mass has that one attenuation.
The stellar masses of the tracks are physical (:math:`M_\odot`), and the thresholds of the
occupation are in its own units, :math:`h^{-2}M_\odot`.
The central completeness of the occupation is one (:meth:`FluxSelection.occupation`).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .photometry import DUST_SCALE

__all__ = ["FluxSelection", "POPULATIONS"]

#: The two populations and the occupation each is drawn from.
POPULATIONS = {"red": "zumandelbaum16_red", "blue": "zumandelbaum16_blue"}
#: Stellar masses of the tracks [log10 Msun], wider than any flux-limited sample.
_LG_MSTAR_GRID = (7.0, 12.8, 241)
#: Halo masses of the tracks [log10 h^-1 Msun].
_LG_MHALO_TRACK = (10.3, 15.0, 41)


class FluxSelection:
    r"""The galaxies brighter than ``m_lim`` in ``band``, optionally within a colour window.

    Parameters
    ----------
    band : str
        A speclite filter, observed frame (``"sdss2010-r"``, ``"decam2014-z"``).
    m_lim : float
        The limiting apparent magnitude, AB.
    colour : tuple, optional
        ``(band_a, band_b, lo, hi)``: keep galaxies with ``lo < m_a - m_b < hi``.
    tau_q : float
        Time [Gyr] before the observation at which the quenched population stops forming stars.
    dust : {"garn_best10", None}
        ``"garn_best10"`` (the default) attenuates the star-forming population by ``dust_scale`` times
        :func:`~ggah_mod.sectors.photometry.a_v_garn_best10` of its surviving stellar mass, and leaves
        the quenched one without dust; ``None`` is no dust.
    dust_scale : float
        The factor on that attenuation, :data:`~ggah_mod.sectors.photometry.DUST_SCALE` (0.4) by
        default; one is the median of Garn & Best (2010), zero is no dust.
    pk : optional
        The linear power spectrum of the mean histories; :func:`make_pk` ``("emu_pk")`` by default.
    calibration : {"warn", "strict", "off"}
        The policy of the two galaxy sectors.
    """

    name = "flux_selection"

    def __init__(self, band: str, m_lim: float, *, colour=None, tau_q: float = 3.0, pk=None,
                 calibration: str = "warn", dust="garn_best10", dust_scale: float = DUST_SCALE):
        if dust not in (None, "garn_best10"):
            raise ValueError(f"dust must be None or 'garn_best10', not {dust!r}")
        if not float(dust_scale) >= 0.0:
            raise ValueError(f"dust_scale must be non-negative, not {dust_scale!r}")
        self.band = band
        self.m_lim = float(m_lim)
        self.colour = colour
        self.tau_q = float(tau_q)
        self.dust = dust
        self.dust_scale = float(dust_scale)
        self.pk = pk
        self.calibration = calibration
        self._sectors = None
        self._phot = None
        self._cache = {}

    # -------------------------------------------------------------- photometry
    def _galaxies(self):
        from .galaxies import GalaxySector

        if self._sectors is None:
            self._sectors = {p: GalaxySector(n, calibration=self.calibration)
                             for p, n in POPULATIONS.items()}
        return self._sectors

    def tracks(self, field):
        r"""``{population: (log M_*, m_1 per band)}`` at the field's redshift: the surviving stellar
        mass [log10 Msun] of each track and the apparent magnitude of one solar mass of its stars
        in each band used, ``(NM_track,)`` and ``(NM_track, N_band)``; cached per redshift."""
        key = round(float(field.z), 6)
        if key in self._cache:
            return self._cache[key]
        from dsps import calc_obs_mag

        from ..cosmology.power import make_pk
        from ..halos.field import make_field
        from .history import AccretionHistory
        from .photometry import CentralPhotometry, a_v_garn_best10, band
        from .sfh import RETURN_FRACTION, StarFormationHistory

        pk = make_pk("emu_pk") if self.pk is None else self.pk
        if self._phot is None:
            self._phot = CentralPhotometry()
        ph = self._phot
        cosmo = field.cosmo
        hf = make_field(cosmo, _backend(), pk, z=float(field.z),
                        m=jnp.logspace(*_LG_MHALO_TRACK), calibration="off")
        tr = StarFormationHistory(history=AccretionHistory(None, pk=pk, cosmology_scaling=True)).track(hf)
        cut = tr.t > tr.t[-1] - self.tau_q
        sfr_q = jnp.where(cut[None, :], 0.0, tr.sfr)
        steps = 0.5 * (sfr_q[:, 1:] + sfr_q[:, :-1]) * (jnp.diff(tr.t) * 1e9)[None, :]
        mf = jnp.concatenate([jnp.zeros_like(sfr_q[:, :1]), jnp.cumsum(steps, axis=1)], axis=1)
        tr_q = tr._replace(sfr=sfr_q, m_formed=mf, m_surv=(1.0 - RETURN_FRACTION) * mf)
        names = self._bands()
        out = {}
        for pop, t in (("blue", tr), ("red", tr_q)):
            lgm = jnp.log10(jnp.maximum(t.m_surv[:, -1], 1.0))
            a_v = (self.dust_scale * a_v_garn_best10(lgm)
                   if (self.dust == "garn_best10" and pop == "blue") else None)
            seds = ph.rest_seds(t, a_v)
            cols = []
            for nm in names:
                wave, trans = band(nm, 0.0)
                f = jax.vmap(lambda s: calc_obs_mag(ph.ssp.ssp_wave, s, jnp.asarray(wave),
                                                    jnp.asarray(trans), float(field.z), cosmo.Omega_m,
                                                    cosmo.w0, cosmo.wa, cosmo.h))
                cols.append(f(seds) + 2.5 * lgm)
            out[pop] = (lgm, jnp.stack(cols, axis=-1))
        self._cache[key] = out
        return out

    def _bands(self):
        names = [self.band]
        if self.colour is not None:
            for b in self.colour[:2]:
                if b not in names:
                    names.append(b)
        return names

    # ---------------------------------------------------------------- the cuts
    def intervals(self, field):
        r"""``{population: (lo, hi)}``: the stellar masses that pass, [log10 Msun, physical].

        ``hi`` is ``inf`` without a colour window, or when the window is open above.
        """
        names = self._bands()
        lg = jnp.linspace(*_LG_MSTAR_GRID)
        out = {}
        for pop, (lgm, m1) in self.tracks(field).items():
            order = jnp.argsort(lgm)
            lgm, m1 = lgm[order], m1[order]

            def mag(j):
                return jnp.interp(lg, lgm, m1[:, j]) - 2.5 * lg

            m = mag(0)
            ok = m < self.m_lim
            if self.colour is not None:
                ca, cb, lo, hi = self.colour
                c = mag(names.index(ca)) - mag(names.index(cb))
                ok = ok & (c > lo) & (c < hi)
            lo_m = jnp.min(jnp.where(ok, lg, jnp.inf))
            hi_m = jnp.max(jnp.where(ok, lg, -jnp.inf))
            hi_m = jnp.where(hi_m >= lg[-1], jnp.inf, hi_m + (lg[1] - lg[0]))
            out[pop] = (lo_m, hi_m)
        return out

    def occupation(self, field, params=None):
        r"""``(<N_cen>, <N_sat>)`` of the selected galaxies on the field's mass grid.

        ``params`` updates ``galaxy_defaults`` of each population (their stellar-mass
        threshold is set here).
        The central completeness ``fc`` is one unless ``params`` give it: the defaults carry
        that of the LS10 sample of the galaxy fit (0.726), and a flux-limited sample holds
        every galaxy that passes its cuts.
        """
        from .galaxies import galaxy_defaults

        offset = 2.0 * math.log10(float(field.cosmo.h))         # physical -> h^-2 Msun
        nc = ns = 0.0
        for pop, (lo, hi) in self.intervals(field).items():
            sec = self._galaxies()[pop]
            p = dict(galaxy_defaults(POPULATIONS[pop]))
            p["fc"] = 1.0
            if params is not None:
                p.update(params if isinstance(params, dict) else params.as_dict())
            if not bool(jnp.isfinite(lo)):
                continue
            p["log10m_star_thresh"] = lo + offset
            c0, s0 = sec.occupation(field, p)
            if bool(jnp.isfinite(hi)):
                p["log10m_star_thresh"] = hi + offset
                c1, s1 = sec.occupation(field, p)
                c0, s0 = c0 - c1, s0 - s1
            nc, ns = nc + c0, ns + s0
        return nc, ns

    def number_density(self, field, params=None):
        r""":math:`\bar n` [:math:`h^3\,{\rm Mpc^{-3}}`] of the selected galaxies."""
        nc, ns = self.occupation(field, params)
        return field.number_density(nc + ns)

    def surface_density(self, field, params=None):
        r""":math:`{\rm d}N/{\rm d}z\,{\rm d}\Omega` [:math:`{\rm deg^{-2}}` per unit redshift] at the field's redshift:
        :math:`\bar n\,\chi^2\,{\rm d}\chi/{\rm d}z` in comoving :math:`h^{-1}{\rm Mpc}`."""
        from ..cosmology.background import comoving_distance, hubble_e

        z = float(field.z)
        chi = float(jnp.asarray(comoving_distance(z, field.cosmo)).ravel()[0])
        e = float(jnp.asarray(hubble_e(z, field.cosmo)).ravel()[0])
        dchi_dz = 2997.92458 / e
        per_sr = float(self.number_density(field, params)) * chi ** 2 * dchi_dz
        return per_sr * (math.pi / 180.0) ** 2


def _backend():
    from .. import DIFFERENTIABLE

    return DIFFERENTIABLE
