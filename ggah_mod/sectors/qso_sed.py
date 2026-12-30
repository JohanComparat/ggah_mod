r"""The ultraviolet to near-infrared spectrum of a type-1 quasar: the model of Temple et al. (2021).

This module takes a redshift, the monochromatic luminosity :math:`\lambda L_\lambda` of the
continuum at 3000 Å (or a bolometric luminosity) and, optionally, a reddening :math:`E(B-V)`, and returns the
rest-frame spectrum :math:`L_\lambda` of the quasar from 890 Å to 3 µm
(:meth:`QsoSed.spectrum`), its apparent or absolute AB magnitude in any speclite band
(:meth:`QsoSed.magnitudes`) and its :math:`M_{1450}` (:meth:`QsoSed.m1450`).
It is a JAX port of ``qsogen`` (Temple, Hewett & Banerji 2021, MNRAS 508, 737; version of
2021 June 25, MIT licence, ``ggah_mod/data/qsogen/LICENSE_qsogen.md``), whose parameters
reproduce the median colours of the SDSS DR16Q quasars with UKIDSS and unWISE photometry.
For the same inputs the port returns the spectrum of ``qsogen`` to :math:`10^{-6}`
(``tests/test_qso_sed.py``).

The spectrum
------------

In :math:`f_\nu`, the continuum is a broken power law, :math:`\nu^{-\alpha_1}` below
``plbrk1`` = 3880 Å and :math:`\nu^{-\alpha_2}` above it, steepened by ``plstep`` below
``plbrk3`` = 1200 Å, plus a blackbody of temperature ``tbb`` for the hot dust, normalised
to ``bbnorm`` times the power law at 2 µm.
It is converted to :math:`L_\lambda` and normalised at 3000 Å, before the lines are added
(Fe II and Mg II then add 0.1 dex at 3000 Å).
The emission lines are four templates measured on the reference continuum: the median, the
strong and peaky, the weak and blueshifted, and the narrow lines.
Their mix, ``emline_type``, follows the Baldwin effect,
:math:`(M_i - {\rm benorm})\,{\rm beslope}`, with :math:`M_i` the absolute :math:`i`
magnitude at :math:`z = 2` of DR16Q; by default (as in ``qsogen``) :math:`M_i` is the median
of DR16Q quasars at :math:`18.6 < i < 19.1` at the redshift asked for, so the shape of the
spectrum at a given redshift does not depend on the luminosity.
A negative ``scal_emline`` keeps the equivalent widths of the lines.
Below 912 Å the flux is zero; below Ly :math:`\alpha`, Ly :math:`\beta` and Ly :math:`\gamma`
the intergalactic medium transmits :math:`\exp(-\tau)` with the effective optical depth of
Becker et al. (2013, MNRAS 430, 2067), and 0.16 and 0.056 times it.
Reddening multiplies the quasar (not the host) by :math:`10^{-0.4E(B-V)[k(\lambda)+3.1]}`,
the curve of ``qsogen``.

What it leaves out
------------------

The host galaxy of ``qsogen`` (an S0 template from the SWIRE library contributing ``fragal``
of the light at 4000-5000 Å for :math:`M_i = -23`) is off by default (``host=False``):
the host galaxies of ``ggah_mod`` have their own light (:mod:`~ggah_mod.sectors.photometry`).
Beyond 3 µm the torus is :mod:`~ggah_mod.sectors.torus`.
There is no Balmer-continuum component beyond the one the line templates carry (the default
of ``qsogen``).
The luminosity of :meth:`QsoSed.log10_l3000_from_lbol` comes from the bolometric correction
at 1450 Å of Shen et al. (2020), the one :mod:`~ggah_mod.sectors.agn_optical` uses, and the
ratio of :math:`\nu L_\nu` at 1450 Å to :math:`\lambda L_\lambda` at 3000 Å of this spectrum.
"""

from __future__ import annotations

import functools
import pathlib
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .params import Flat, Param, SectorParams, sector_params

__all__ = ["QsoSed", "QsoSedParams", "QsoSpectrum", "tau_eff_becker13", "DR16Q_MI_OF_Z"]

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "qsogen"
#: The rest-frame wavelengths of ``qsogen`` [Å]: 891 Å to 30.2 µm, 20001 points evenly in log.
WAVE = np.logspace(2.95, 4.48, 20001)
#: The median absolute :math:`M_i(z=2)` of the DR16Q quasars at :math:`18.6 < i < 19.1`
#: against redshift (``qsogen``'s ``zlum_lumval``).
DR16Q_MI_OF_Z = (np.array([0.23, 0.34, 0.6, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.3, 3.7, 4.13, 4.5]),
                 np.array([-21.76, -22.9, -24.1, -25.4, -26.0, -26.6, -27.1, -27.6, -27.9, -28.1,
                           -28.4, -28.6, -28.9]))
_C_A_S = 2.99792458e18                 # speed of light [Å/s]
_L_SUN = 3.828e33                      # erg/s (IAU 2015), as dsps
_HC_OVER_K = 1.43877735e8              # K Å


@sector_params
class QsoSedParams(SectorParams):
    r"""The continuum, hot dust, emission lines and host of the quasar spectrum of Temple et al. (2021)."""

    plslp1: float = -0.349
    plslp2: float = 0.593
    plstep: float = -1.0
    plbrk1: float = 3880.0
    plbrk3: float = 1200.0
    tbb: float = 1243.6
    bbnorm: float = 3.961
    scal_emline: float = -0.9936
    scal_halpha: float = 1.0
    scal_lya: float = 1.0
    scal_nlr: float = 1.0
    beslope: float = 0.183
    benorm: float = -27.0
    fragal: float = 0.244
    gplind: float = 0.684

    _PARAMS = {
        "plslp1": Param(-0.349, (-1.5, 1.0), Flat(), "",
                        "the slope of f_nu below plbrk1, as -alpha_1 in nu^-alpha_1 written "
                        "in wavelength (qsogen's sign). -0.349 is the fit of Temple et al. (2021, "
                        "Table 1) to the median DR16Q colours", "physical"),
        "plslp2": Param(0.593, (-0.5, 1.5), Flat(), "",
                        "the slope above plbrk1, as plslp1. 0.593 is Temple et al. (2021)",
                        "physical"),
        "plstep": Param(-1.0, (-2.0, 1.0), Flat(), "",
                        "the change of slope below plbrk3. -1 is qsogen's value, not fitted",
                        "physical"),
        "plbrk1": Param(3880.0, (3000.0, 5000.0), Flat(), "Å",
                        "the break of the power law. 3880 Å is Temple et al. (2021)", "physical"),
        "plbrk3": Param(1200.0, (912.0, 1500.0), Flat(), "Å",
                        "the far-ultraviolet break. 1200 Å is qsogen's, not fitted", "physical"),
        "tbb": Param(1243.6, (800.0, 2000.0), Flat(), "K",
                     "the temperature of the hot dust. 1243.6 K is Temple et al. (2021)",
                     "physical"),
        "bbnorm": Param(3.961, (0.0, 10.0), Flat(), "",
                        "the hot dust over the power law at 2 um; zero removes it. 3.961 is "
                        "Temple et al. (2021)", "physical"),
        "scal_emline": Param(-0.9936, (-3.0, 3.0), Flat(), "",
                             "the scaling of the emission lines: negative keeps their equivalent "
                             "widths, positive their fluxes; zero removes them. -0.9936 is "
                             "Temple et al. (2021)", "physical"),
        "scal_halpha": Param(1.0, (0.0, 3.0), Flat(), "",
                             "an extra scaling of the lines at 6000-7000 Å (H alpha). One is none",
                             "physical"),
        "scal_lya": Param(1.0, (0.0, 3.0), Flat(), "",
                          "an extra scaling of the lines below 1350 Å (Ly alpha). One is none",
                          "physical"),
        "scal_nlr": Param(1.0, (0.0, 3.0), Flat(), "",
                          "the scaling of the narrow lines ([O III], narrow H beta). One is the "
                          "median template", "physical"),
        "beslope": Param(0.183, (0.0, 1.0), Flat(), "",
                         "the Baldwin effect, emline_type per magnitude of M_i. Zero holds the "
                         "median lines at every luminosity. 0.183 is Temple et al. (2021)",
                         "physical"),
        "benorm": Param(-27.0, (-30.0, -20.0), Flat(), "mag",
                        "the M_i at which emline_type is zero (the median lines). -27 is qsogen's",
                        "definitional"),
        "fragal": Param(0.244, (0.0, 0.99), Flat(), "",
                        "the host's share of the light at 4000-5000 Å for M_i = -23, used only "
                        "with host=True. 0.244 is Temple et al. (2021)", "physical"),
        "gplind": Param(0.684, (0.0, 1.5), Flat(), "",
                        "the host luminosity goes as the quasar's to this power (host=True "
                        "only). 0.684 is Temple et al. (2021)", "physical"),
    }
    _STATIC = ()


class QsoSpectrum(NamedTuple):
    """A rest-frame spectrum: ``wave`` [Å], ``l_lambda`` of the quasar and ``host`` [erg/s/Å]."""

    wave: np.ndarray
    l_lambda: jnp.ndarray
    host: jnp.ndarray

    @property
    def total(self):
        return self.l_lambda + self.host

    def l_nu_lsun(self, with_host: bool = True):
        r""":math:`L_\nu` [:math:`L_\odot\,{\rm Hz^{-1}}`], the unit of DSPS."""
        lam = self.total if with_host else self.l_lambda
        return lam * jnp.asarray(self.wave) ** 2 / _C_A_S / _L_SUN


def tau_eff_becker13(z):
    r"""The Ly :math:`\alpha` effective optical depth of the IGM, Becker et al. (2013, Eq. 5), zero where negative."""
    t = 0.751 * ((1.0 + jnp.asarray(z)) / 4.5) ** 2.90 - 0.132
    return jnp.where(t < 0.0, 0.0, t)


@functools.lru_cache(maxsize=1)
def _templates():
    d = np.load(DATA / "temple21.npz")
    return {k: np.asarray(d[k]) for k in d.files}


def _bb(tbb, wav):
    return wav ** (-3) / (jnp.exp(_HC_OVER_K / (tbb * wav)) - 1.0)


def _index(wave, w):
    return int(np.argmin(np.abs(wave - w)))


class QsoSed:
    r"""The quasar spectrum of Temple et al. (2021) on the wavelengths of ``qsogen``.

    Parameters
    ----------
    params : QsoSedParams, optional
        The defaults are the fit of Temple et al. (2021).
    host : bool
        Add the S0 host of ``qsogen`` (False: the hosts of ``ggah_mod`` carry their own light).
    lyman_forest : bool
        The IGM absorption and the cut at 912 Å (True, as ``qsogen``).
    """

    name = "qso_sed_temple21"

    def __init__(self, params: QsoSedParams = None, *, host: bool = False, lyman_forest: bool = True):
        self.params = QsoSedParams() if params is None else params
        self.host = bool(host)
        self.lyman_forest = bool(lyman_forest)
        self.wave = WAVE
        t = _templates()
        w = self.wave
        #: the line templates on their own wavelengths, mixed there and then interpolated, as qsogen
        self._lw = jnp.asarray(t["emline_wave"])
        self._lines = {k: jnp.asarray(t[f"emline_{k}"]) for k in ("median", "peaky", "windy", "narrow")}
        self._con = jnp.asarray(np.interp(w, t["emline_wave"], t["emline_continuum"]))
        self._galaxy = jnp.asarray(np.interp(w, t["galaxy_wave"], t["galaxy_flambda"]))
        self._red = jnp.asarray(np.interp(w, t["reddening_wave"], t["reddening_elv_ebv"]))
        self._i = {n: _index(w, x) for n, x in (("5500", 5500.0), ("6000", 6000.0), ("7000", 7000.0),
                                                 ("1350", 1350.0), ("4000", 4000.0), ("5000", 5000.0),
                                                 ("912", 912.0))}

    # ------------------------------------------------------------------ pieces
    def _continuum(self, p):
        w = jnp.asarray(self.wave)
        sl1, sl2 = -p.plslp1, -p.plslp2
        c2 = 1.0 / 5500.0 ** sl2
        c1 = c2 * p.plbrk1 ** sl2 / p.plbrk1 ** sl1
        f = jnp.where(w < p.plbrk1, c1 * w ** sl1, c2 * w ** sl2)
        sl3 = sl1 - p.plstep
        c3 = c1 * p.plbrk3 ** sl1 / p.plbrk3 ** sl3
        f = jnp.where(w < p.plbrk3, c3 * w ** sl3, f)
        bb = jnp.where(p.bbnorm > 0, p.bbnorm / _bb(p.tbb, 20000.0) * _bb(p.tbb, w), 0.0)
        return f + bb

    def _line_mix(self, p, emline_type):
        L = self._lines
        nlr = (p.scal_nlr - 1.0) * L["narrow"]
        v_pos = jnp.minimum(emline_type, 3.0)
        v_neg = jnp.minimum(jnp.abs(emline_type), 2.0)
        lin = jnp.where(emline_type == 0.0, L["median"] + nlr,
                        jnp.where(emline_type > 0.0, v_pos * L["peaky"] + (1.0 - v_pos) * L["median"] + nlr,
                                  v_neg * L["windy"] + (1.0 - v_neg) * L["median"] + nlr))
        lw = self._lw
        bad = (((lw > 4930) & (lw < 5030)) | ((lw > 1150) & (lw < 1200))) & (lin < 0.0)
        return jnp.interp(jnp.asarray(self.wave), lw, jnp.where(bad, 0.0, lin))

    def m_i(self, z):
        """The :math:`M_i(z=2)` of ``qsogen``'s default at redshift ``z``."""
        return jnp.interp(jnp.asarray(z), *DR16Q_MI_OF_Z)

    # ---------------------------------------------------------------- spectrum
    def spectrum(self, z: float, log10_l3000, *, ebv=0.0, m_i=None, emline_type=None) -> QsoSpectrum:
        r"""The rest-frame :math:`L_\lambda` [erg/s/Å] at ``z`` whose continuum has
        :math:`\lambda L_\lambda(3000\,{\rm Å}) = 10^{\rm log10\_l3000}` erg/s (before the lines and the reddening).

        ``m_i`` (:math:`M_i(z=2)`) sets the Baldwin effect and the host; ``None`` is
        :meth:`m_i` at ``z``. ``emline_type`` overrides the Baldwin effect.
        """
        p = self.params
        z = max(float(z), 0.005)
        w = jnp.asarray(self.wave)
        mi = self.m_i(z) if m_i is None else jnp.asarray(m_i, dtype=float)
        f = self._continuum(p) * w ** (-2)
        f3000 = 10.0 ** jnp.asarray(log10_l3000, dtype=float) / 3000.0
        f = f * f3000 / jnp.interp(3000.0, w, f)
        et = jnp.where(p.beslope != 0, (mi - p.benorm) * p.beslope, 0.0) if emline_type is None \
            else jnp.asarray(emline_type, dtype=float)
        lin = self._line_mix(p, et)
        i = self._i
        sca = jnp.full(w.shape, jnp.abs(p.scal_emline))
        idx = jnp.arange(w.size)
        sca = jnp.where((idx >= i["6000"]) & (idx < i["7000"]), sca * jnp.abs(p.scal_halpha), sca)
        sca = jnp.where(idx < i["1350"], sca * jnp.abs(p.scal_lya), sca)
        con = self._con
        by_flux = sca * lin * f[i["5500"]] / con[i["5500"]]
        by_ew = sca * lin * f / con
        f = f + jnp.where(p.scal_emline >= 0, by_flux, by_ew)
        f = jnp.where(f < 0.0, 0.0, f)
        host = jnp.zeros_like(f)
        if self.host:
            fragal = jnp.clip(p.fragal, 0.0, 0.99)
            sl = slice(i["4000"], i["5000"])
            cscale = jnp.sum(f[sl]) / jnp.sum(self._galaxy[sl])
            tscale = (10.0 ** (-0.4 * (mi + 23.0))) ** (p.gplind - 1.0)
            host = cscale * fragal / (1.0 - fragal) * tscale * self._galaxy
        f = f * 10.0 ** (-0.4 * jnp.asarray(ebv) * (self._red + 3.1))
        if self.lyman_forest:
            cut = idx < i["912"]
            f, host = jnp.where(cut, 0.0, f), jnp.where(cut, 0.0, host)
            if float(tau_eff_becker13(z)) > 0.0:
                for wlim, frac in ((972.0, 0.056), (1026.0, 0.16), (1216.0, 1.0)):
                    zlook = (1.0 + z) * w / wlim - 1.0
                    tau = jnp.where(w < wlim, tau_eff_becker13(zlook), 0.0)
                    s = jnp.exp(-frac * tau)
                    f, host = s * f, s * host
        return QsoSpectrum(self.wave, f, host)

    # ------------------------------------------------------------- photometry
    def magnitudes(self, bands, z: float, log10_l3000, cosmo=None, *, ebv=0.0, m_i=None,
                   emline_type=None, absolute: bool = False):
        r"""AB magnitudes in each speclite band of ``bands``: apparent at ``z`` in ``cosmo``
        (K-correction included, ``dsps.calc_obs_mag``), or rest-frame absolute with
        ``absolute=True`` (``dsps.calc_rest_mag``); ``(..., N_band)``.

        Valid while each band, blueshifted to the rest frame, lies within 891 Å - 30 µm.
        """
        from dsps import calc_obs_mag, calc_rest_mag

        from .photometry import band as _band

        sp = self.spectrum(z, log10_l3000, ebv=ebv, m_i=m_i, emline_type=emline_type)
        lnu = sp.l_nu_lsun(with_host=self.host)
        w = jnp.asarray(sp.wave)
        out = []
        for name in bands:
            wf, tf = _band(name, 0.0)
            if absolute:
                out.append(calc_rest_mag(w, lnu, jnp.asarray(wf), jnp.asarray(tf)))
            else:
                out.append(calc_obs_mag(w, lnu, jnp.asarray(wf), jnp.asarray(tf), float(z),
                                        cosmo.Omega_m, cosmo.w0, cosmo.wa, cosmo.h))
        return jnp.stack(out, axis=-1)

    def log10_nu_l_nu(self, z: float, wavelength: float, log10_l3000=46.0, **kw):
        r""":math:`\log_{10}\lambda L_\lambda` [erg/s] of the spectrum, lines included, at ``wavelength`` [Å] (rest)."""
        sp = self.spectrum(z, log10_l3000, **kw)
        lam = sp.total if self.host else sp.l_lambda
        return jnp.log10(wavelength * jnp.interp(wavelength, jnp.asarray(sp.wave), lam))

    def m1450(self, z: float, log10_l3000, **kw):
        r""":math:`M_{1450}` (AB) of the quasar, from :math:`L_\nu` at 1450 Å
        (:func:`~ggah_mod.sectors.agn_optical.m1450_of_log10_l1450`)."""
        from .agn_optical import m1450_of_log10_l1450

        return m1450_of_log10_l1450(self.log10_nu_l_nu(z, 1450.0, log10_l3000, **kw))

    def log10_l3000_from_lbol(self, log10_lbol, z: float, **kw):
        r""":math:`\log_{10}\lambda L_\lambda(3000\,{\rm Å})` [erg/s] of the continuum of a quasar of
        :math:`\log_{10}L_{\rm bol}` [erg/s]: :math:`\nu L_\nu(1450)` from Shen et al. (2020,
        :func:`~ggah_mod.sectors.agn_optical.log10_lband_shen20`) and this spectrum's
        :math:`\nu L_\nu(1450)/\lambda L_\lambda(3000)` at ``z`` (unreddened)."""
        from .agn_optical import log10_lband_shen20

        ratio = self.log10_nu_l_nu(z, 1450.0, 0.0, m_i=kw.get("m_i"),
                                   emline_type=kw.get("emline_type"))
        return log10_lband_shen20(log10_lbol, "1450") - ratio

