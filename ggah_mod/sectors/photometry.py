r"""Optical and near-infrared magnitudes of centrals from their star-formation history.

This module takes the mean star-formation history of the central of each halo
(:class:`~ggah_mod.sectors.sfh.StarFormationHistory`, an
:class:`~ggah_mod.sectors.sfh.SfhTrack`) and returns its rest-frame AB absolute
magnitudes in any band, and its stellar mass-to-light ratio, at the
observation.
The spectrum is that of DSPS (Hearin et al. 2023, MNRAS 521, 1741): the stellar
populations formed along the track, with the FSPS single stellar populations of
its SSP file, a log-normal metallicity distribution of width ``met_scatter``
about the mass--metallicity relation of DSPS (``dsps.metallicity.mzr``, its
default parameters) at the surviving stellar mass.

**Dust** is an input: the methods of :class:`CentralPhotometry` see no dust
unless given a V-band attenuation :math:`A_V` of the stellar continuum.
The spectrum is then seen through a screen with the starburst curve of Calzetti
et al. (2000, ApJ 533, 682, Eqs. 2, 4 and 5),

.. math::

    L_\nu^{\rm obs}(\lambda) = L_\nu(\lambda)\,10^{-0.4 A_V k'(\lambda)/R'_V},

with :math:`R'_V = 4.05` and :math:`k'(\lambda)` their Eq. 4, extended beyond
0.12--2.2 µm with the same two expressions and the attenuation clipped at zero,
as DSPS does (:func:`calzetti00_k`, :func:`dust_transmission`).
:func:`a_v_garn_best10` gives the median :math:`A_V` of star-forming galaxies
from their stellar mass (Garn & Best 2010, MNRAS 409, 421).
The samples of :class:`~ggah_mod.sectors.flux_selection.FluxSelection` see
their star-forming population through :data:`DUST_SCALE` times it, and their
quenched population without dust.

**Bands** are ``speclite`` filters by name (``"sdss2010-r"``, ``"bessell-B"``,
``"twomass-Ks"``, ``"wise2010-W1"``, ...).
A band shifted to redshift :math:`z_s`, as Blanton et al. (2003) quote their
luminosity function in :math:`^{0.1}r`, is the filter's wavelengths divided by
:math:`1+z_s`, and the magnitude is the rest-frame AB magnitude in that filter:
a galaxy at :math:`z_s` then has :math:`m - {\rm DM} - M = -2.5\log_{10}(1+z_s)`
whatever its spectrum, the K-correction of their definition (:func:`band`).

**The SSP file** is not shipped (62 MB).
It is read from ``$GGAH_DSPS_SSP`` if set, else from
``~/.cache/ggah_mod/dsps/ssp_data_fsps_v3.2_lgmet_age.h5``
(:func:`ssp_path`), and :func:`load_ssp` raises with that location when it is
absent.
DSPS and ``speclite`` are optional dependencies.
"""

from __future__ import annotations

import functools
import os
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["ssp_path", "load_ssp", "band", "CentralPhotometry", "M_SUN_AB",
           "SSP_FILE", "log10_luminosity", "calzetti00_k", "dust_transmission",
           "a_v_garn_best10", "RV_CALZETTI00", "EBV_STARS_OVER_GAS", "GARN_BEST10_MASS",
           "LG_MSTAR_GARN_BEST10", "DUST_SCALE"]

#: The FSPS single stellar populations DSPS distributes, on its (age, metallicity) grid.
SSP_FILE = "ssp_data_fsps_v3.2_lgmet_age.h5"

#: AB absolute magnitude of the Sun (Willmer 2018, ApJS 236, 47, Table 3), by speclite name.
M_SUN_AB = {"sdss2010-u": 6.39, "sdss2010-g": 5.11, "sdss2010-r": 4.65, "sdss2010-i": 4.53,
            "sdss2010-z": 4.50, "bessell-B": 5.36, "bessell-V": 4.80, "twomass-Ks": 5.08}


#: :math:`R'_V` of the starburst attenuation curve (Calzetti et al. 2000, Eq. 5).
RV_CALZETTI00 = 4.05
#: Colour excess of the stellar continuum over that of the nebular lines (Calzetti et al. 2000, Eq. 3).
EBV_STARS_OVER_GAS = 0.44
#: :math:`A_{\rm H\alpha} = \sum_i B_i X^i` [mag], :math:`X = \log_{10}(M_*/10^{10}M_\odot)`, of
#: star-forming galaxies in SDSS DR7 (Garn & Best 2010, Eq. 5 and Table 4, row "Mass"; Kroupa IMF).
GARN_BEST10_MASS = (0.91, 0.77, 0.11, -0.09)
#: The stellar masses of their sample [log10 Msun]; :func:`a_v_garn_best10` holds its value outside.
LG_MSTAR_GARN_BEST10 = (8.5, 11.5)
#: Wavelength of H-alpha [micron].
_WAVE_HALPHA = 0.65628
#: Factor on :func:`a_v_garn_best10` for the star-forming galaxies of the flux-limited samples: the
#: value preferred by the 18 luminosity functions of Loveday et al. (2012, ugriz at z = 0.1), Faber et
#: al. (2007, B at z = 0.3 to 1.1) and Driver et al. (2012, u to K), against which ggah_cal compares
#: the light of the mean star-formation histories (scripts/157 and 164, fc = 1, tau_q = 3 Gyr).
#: Their mean rms log ratio is 0.141 dex without dust, 0.105 at 0.4 and 0.180 at 1, with a flat
#: minimum from 0.3 to 0.5, and 17 of the 18 are within 0.15 dex at 0.4 (15 without dust, 8 at 1).
#: The FUV and NUV functions of Driver et al. (2012) stay beyond 0.15 dex at every factor (0.27 and
#: 0.24 dex at 0.4).
DUST_SCALE = 0.4


def calzetti00_k(wave_micron):
    r""":math:`k'(\lambda)` of the starburst attenuation curve (Calzetti et al. 2000, Eq. 4) at ``wave_micron`` [µm].

    The expression of 0.12--0.63 µm holds below 0.63 µm and that of 0.63--2.2 µm above, outside
    the range of the fit too; :math:`k'(0.55\,\mu{\rm m}) = R'_V` to :math:`10^{-3}`.
    """
    y = 1.0 / jnp.asarray(wave_micron)
    k_blue = 2.659 * (-2.156 + 1.509 * y - 0.198 * y**2 + 0.011 * y**3) + RV_CALZETTI00
    k_red = 2.659 * (-1.857 + 1.040 * y) + RV_CALZETTI00
    return jnp.where(jnp.asarray(wave_micron) < 0.63, k_blue, k_red)


def dust_transmission(wave_angstrom, a_v):
    r"""The fraction :math:`10^{-0.4 A_V k'(\lambda)/R'_V}` of the light that crosses the screen, ``(..., N_wave)``.

    Parameters
    ----------
    wave_angstrom : array
        Rest-frame wavelengths [Å], ``(N_wave,)``.
    a_v : float or array
        V-band attenuation of the stellar continuum [mag], scalar or ``(NM,)``; zero is no dust.
    """
    k = calzetti00_k(jnp.asarray(wave_angstrom) * 1e-4)
    a_lam = jnp.maximum(jnp.asarray(a_v)[..., None] * k / RV_CALZETTI00, 0.0)
    return 10.0 ** (-0.4 * a_lam)


def a_v_garn_best10(log10_mstar):
    r"""Median V-band attenuation [mag] of the stellar continuum of star-forming galaxies of stellar mass ``log10_mstar``.

    The H-alpha attenuation of Garn & Best (2010, Eq. 5, Table 4, :data:`GARN_BEST10_MASS`), at the
    stellar mass [log10 physical Msun, Kroupa IMF] held within :data:`LG_MSTAR_GARN_BEST10`, is
    carried to the stellar continuum in V with the curve they used (:func:`calzetti00_k`) and the
    ratio of colour excesses of Calzetti et al. (2000, Eq. 3):

    .. math::

        A_V = 0.44\,\frac{R'_V}{k'({\rm H}\alpha)}\,A_{{\rm H}\alpha} = 0.535\,A_{{\rm H}\alpha}.

    It is 0.18, 0.49 and 0.91 mag at :math:`10^9`, :math:`10^{10}` and :math:`10^{11}\,M_\odot`,
    with a minimum of 0.16 mag at :math:`10^{8.67}\,M_\odot`.
    Garn & Best calibrated it at :math:`0.04 < z < 0.2` with a scatter of 0.28 mag; Sobral et al.
    (2012, MNRAS 420, 1926, Sect. 5.4.2) find it unchanged at :math:`z = 1.47`.
    """
    x = jnp.clip(jnp.asarray(log10_mstar), *LG_MSTAR_GARN_BEST10) - 10.0
    b0, b1, b2, b3 = GARN_BEST10_MASS
    a_halpha = jnp.maximum(b0 + x * (b1 + x * (b2 + x * b3)), 0.0)
    return EBV_STARS_OVER_GAS * RV_CALZETTI00 / calzetti00_k(_WAVE_HALPHA) * a_halpha


def ssp_path() -> pathlib.Path:
    """Where the SSP file is read: ``$GGAH_DSPS_SSP``, else the ggah_mod cache."""
    env = os.environ.get("GGAH_DSPS_SSP")
    if env:
        return pathlib.Path(env)
    xdg = os.environ.get("XDG_CACHE_HOME")
    root = pathlib.Path(xdg) if xdg else pathlib.Path.home() / ".cache"
    return root / "ggah_mod" / "dsps" / SSP_FILE


@functools.lru_cache(maxsize=2)
def load_ssp(path=None):
    """The DSPS SSP templates (``dsps.load_ssp_templates``), or a ``FileNotFoundError`` naming where to put them."""
    from dsps import load_ssp_templates

    p = pathlib.Path(path) if path is not None else ssp_path()
    if not p.exists():
        raise FileNotFoundError(
            f"the DSPS SSP file is not at {p}; download {SSP_FILE} (the DSPS documentation "
            f"links it) and put it there, or set $GGAH_DSPS_SSP")
    return load_ssp_templates(fn=str(p))


@functools.lru_cache(maxsize=64)
def band(name: str, z_shift: float = 0.0):
    """``(wavelength [Å], transmission)`` of the speclite filter ``name``, shifted to ``z_shift``."""
    import speclite.filters

    f = speclite.filters.load_filter(name)
    wave = np.asarray(f.wavelength, dtype=float) / (1.0 + float(z_shift))
    return wave, np.asarray(f.response, dtype=float)


def log10_luminosity(mag, name: str):
    r""":math:`\log_{10}(L/L_\odot)` of an AB absolute magnitude in band ``name`` (:data:`M_SUN_AB`)."""
    return -0.4 * (jnp.asarray(mag) - M_SUN_AB[name])


class CentralPhotometry:
    r"""Rest-frame magnitudes of the mean centrals of an :class:`~ggah_mod.sectors.sfh.SfhTrack`.

    Parameters
    ----------
    ssp : optional
        DSPS SSP templates; :func:`load_ssp` by default.
    met_scatter : float
        Width in dex of the log-normal metallicity distribution (0.1, the value DSPS uses).
    """

    def __init__(self, ssp=None, met_scatter: float = 0.1):
        self.ssp = load_ssp() if ssp is None else ssp
        self.met_scatter = float(met_scatter)

    def log10_metallicity(self, track):
        r"""The DSPS mass--metallicity relation at each central's surviving mass at the observation, ``(NM,)``."""
        from dsps.metallicity.mzr import DEFAULT_MET_PARAMS, mzr_model

        lgsm = jnp.log10(jnp.maximum(track.m_surv[:, -1], 1.0))
        return mzr_model(lgsm, track.t[-1], *DEFAULT_MET_PARAMS[:-1])

    def rest_seds(self, track, a_v=None):
        r"""The rest-frame spectra :math:`L_\nu` [:math:`L_\odot\,{\rm Hz}^{-1}`] at the observation, ``(NM, N_wave)``.

        ``a_v`` is the V-band attenuation of the stellar continuum [mag], scalar or ``(NM,)``, through
        the screen of :func:`dust_transmission`; ``None`` (the default) is no dust.
        """
        from dsps import calc_rest_sed_sfh_table_lognormal_mdf

        ssp = self.ssp
        lgmet = self.log10_metallicity(track)
        t_obs = track.t[-1]

        def one(sfr, lgz):
            return calc_rest_sed_sfh_table_lognormal_mdf(
                track.t, sfr, lgz, self.met_scatter, ssp.ssp_lgmet, ssp.ssp_lg_age_gyr,
                ssp.ssp_flux, t_obs).rest_sed

        seds = jax.vmap(one)(track.sfr, lgmet)
        if a_v is None:
            return seds
        return seds * dust_transmission(ssp.ssp_wave, a_v)

    def rest_magnitudes(self, track, bands, z_shift: float = 0.0, a_v=None):
        r"""AB absolute magnitudes ``(NM, len(bands))`` in the speclite filters ``bands`` (:func:`band`), through ``a_v`` of dust (:meth:`rest_seds`)."""
        from dsps import calc_rest_mag

        seds = self.rest_seds(track, a_v)
        cols = []
        for name in bands:
            wave, trans = band(name, z_shift)
            f = jax.vmap(lambda s: calc_rest_mag(self.ssp.ssp_wave, s, jnp.asarray(wave),
                                                  jnp.asarray(trans)))
            cols.append(f(seds))
        return jnp.stack(cols, axis=-1)

    def log10_mass_to_light(self, track, name: str, z_shift: float = 0.0, a_v=None):
        r""":math:`\log_{10}(M_*/L)` [:math:`M_\odot/L_\odot`] in band ``name``, the surviving mass over the luminosity, ``(NM,)``."""
        mag = self.rest_magnitudes(track, (name,), z_shift, a_v)[:, 0]
        lgl = log10_luminosity(mag, name)
        return jnp.log10(jnp.maximum(track.m_surv[:, -1], 1.0)) - lgl
