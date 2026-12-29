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
default parameters) at the surviving stellar mass, and no dust.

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
           "SSP_FILE", "log10_luminosity"]

#: The FSPS single stellar populations DSPS distributes, on its (age, metallicity) grid.
SSP_FILE = "ssp_data_fsps_v3.2_lgmet_age.h5"

#: AB absolute magnitude of the Sun (Willmer 2018, ApJS 236, 47, Table 3), by speclite name.
M_SUN_AB = {"sdss2010-u": 6.39, "sdss2010-g": 5.11, "sdss2010-r": 4.65, "sdss2010-i": 4.53,
            "sdss2010-z": 4.50, "bessell-B": 5.36, "bessell-V": 4.80, "twomass-Ks": 5.08}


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

    def rest_seds(self, track):
        r"""The rest-frame spectra :math:`L_\nu` [:math:`L_\odot\,{\rm Hz}^{-1}`] at the observation, ``(NM, N_wave)``."""
        from dsps import calc_rest_sed_sfh_table_lognormal_mdf

        ssp = self.ssp
        lgmet = self.log10_metallicity(track)
        t_obs = track.t[-1]

        def one(sfr, lgz):
            return calc_rest_sed_sfh_table_lognormal_mdf(
                track.t, sfr, lgz, self.met_scatter, ssp.ssp_lgmet, ssp.ssp_lg_age_gyr,
                ssp.ssp_flux, t_obs).rest_sed

        return jax.vmap(one)(track.sfr, lgmet)

    def rest_magnitudes(self, track, bands, z_shift: float = 0.0):
        r"""AB absolute magnitudes ``(NM, len(bands))`` in the speclite filters ``bands`` (:func:`band`)."""
        from dsps import calc_rest_mag

        seds = self.rest_seds(track)
        cols = []
        for name in bands:
            wave, trans = band(name, z_shift)
            f = jax.vmap(lambda s: calc_rest_mag(self.ssp.ssp_wave, s, jnp.asarray(wave),
                                                  jnp.asarray(trans)))
            cols.append(f(seds))
        return jnp.stack(cols, axis=-1)

    def log10_mass_to_light(self, track, name: str, z_shift: float = 0.0):
        r""":math:`\log_{10}(M_*/L)` [:math:`M_\odot/L_\odot`] in band ``name``, the surviving mass over the luminosity, ``(NM,)``."""
        mag = self.rest_magnitudes(track, (name,), z_shift)[:, 0]
        lgl = log10_luminosity(mag, name)
        return jnp.log10(jnp.maximum(track.m_surv[:, -1], 1.0)) - lgl
