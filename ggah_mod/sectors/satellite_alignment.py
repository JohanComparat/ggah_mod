r"""The one-halo intrinsic alignment of satellites: radial alignment inside haloes (Fortuna et al. 2021).

This module takes a halo field, a shape sample's occupation and the parameters
of a radial satellite alignment, and returns the one-halo spectra of the
intrinsic shear of the satellites: with the matter or any other tracer
(:meth:`SatelliteAlignment.cross`, :math:`P_{\delta I}^{1h}`, :math:`P_{gI}^{1h}`)
and with itself (:meth:`SatelliteAlignment.auto`, :math:`P_{II}^{1h}`).
They add to the two-halo spectra of the non-linear alignment model
(:mod:`~ggah_mod.sectors.alignments`), which describes the centrals; together
they are the halo model of intrinsic alignments of Fortuna et al. (2021,
Sect. 4, Eqs. 17--18).

The alignment
-------------

Each satellite is a stick pointing at its halo's centre (Schneider & Bridle
2010).
Its intrinsic shear on the sky is

.. math::

    \gamma^I(r, \theta, \phi) = \bar\gamma(r)\,A(\theta)\,e^{2i\phi},\qquad
    \bar\gamma(r) = \min\!\left[a_{1h}\left(\frac{L}{L_0}\right)^{\zeta}
        \left(\frac{\max(r, r_c)}{r_{\rm vir}}\right)^{b},\ \gamma_{\max}\right],

with :math:`\theta` the angle from the line of sight.
:math:`A(\theta) = \sin^b\theta` beyond the core :math:`r_c` and
:math:`\sin\theta` inside it.
This is Fortuna et al. (2021, Eqs. 20--21, App. C): the power law in the
projected separation of Georgiou et al. (2019), de-projected; the radial
function is held constant inside :math:`r_c` = 0.06 :math:`h^{-1}{\rm Mpc}`
and capped at :math:`\gamma_{\max}` = 0.3.
The cap applies to the radial function, as in that paper.
Misalignment of the stick with the radius is absorbed in :math:`a_{1h}`.

Its Fourier transform
---------------------

The density-weighted shear of one halo, normalised per satellite, is
:math:`\hat\gamma(k|M) = \int{\rm d}^3r\,\gamma^I(\mathbf r)\,u(r|M)\,
e^{i\mathbf k\cdot\mathbf r}`, with :math:`u` the NFW profile of the halo
normalised to one within :math:`r_{\rm vir}` (taken as the field's
:math:`r_\Delta`).
For :math:`\mathbf k` perpendicular to the line of sight (the Limber modes)
and along :math:`x`, its :math:`E` mode is

.. math::

    \hat\gamma_E(k|M) = \sum_{\ell = 2,4,\dots}^{\ell_{\max}} i^\ell(2\ell+1)
        \int_0^{r_{\rm vir}} r^2{\rm d}r\,j_\ell(kr)\,\bar\gamma(r)\,u(r|M)\,
        \Omega_\ell[A],\qquad
    \Omega_\ell[A] = \int{\rm d}\Omega\,P_\ell(\sin\theta\cos\phi)\,A(\theta)\cos2\phi,

from the plane-wave expansion (Fortuna et al. 2021, Eq. C1); the odd
multipoles vanish.
The sum stops at :math:`\ell_{\max} = 6`, as there; :math:`\ell = 2` dominates.
:math:`\hat\gamma_E` is negative for :math:`a_{1h} > 0`: a radial alignment
anticorrelates with the tangential lensing shear, the sign of the
non-linear alignment model at positive :math:`A_{\rm IA}`.
It vanishes as :math:`k^2` on large scales, so the term adds nothing to the
two-halo regime, where Fortuna et al. neglect the satellites as well.

The spectra
-----------

With :math:`N_s(M)` the satellites of the shape sample and :math:`\bar n` its
number density, the shape weight is :math:`W_I(k|M) = \sum_p a_p N_{s,p}
\hat\gamma_p/\bar n`, summed over the populations that align: under
``population="red"`` the red satellites (``zumandelbaum16_red``) with
:math:`a_{1h}` and the blue ones with :math:`a_{1h}^{\rm blue}`; under
``population="all"`` every satellite with :math:`a_{1h}`.
Then

.. math::

    P_{xI}^{1h}(k) = \int{\rm d}M\,\frac{{\rm d}n}{{\rm d}M}\,W_x(k|M)\,W_I(k|M),
    \qquad
    P_{II}^{1h}(k) = \int{\rm d}M\,\frac{{\rm d}n}{{\rm d}M}\,W_I(k|M)^2,

with :math:`W_x` the normalised weight of the other tracer (point plus
extended part, as layer 4 forms it).
For a galaxy sample :math:`W_x = (N_c + N_s u_s)/\bar n_x`; the product with
:math:`W_I` counts central--satellite and satellite--satellite pairs, and a
satellite paired with its own shape contributes nothing, because its shear
averages to zero about any direction of :math:`\mathbf k`.
:math:`P_{II}^{1h}` uses Poisson satellites, :math:`\langle N_s(N_s-1)\rangle
= N_s^2`.

Off by default
--------------

Both amplitudes are 0 by default, and every spectrum is then zero; the
non-linear alignment spectra are not touched in any case.
The best fits of Fortuna et al. (2021, Table 2, joint fit with
:math:`b = -2`) are :math:`a_{1h}` = 0.0009 for red and 0.0006 for blue
satellites.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from .params import Flat, Param, SectorParams, sector_params

__all__ = ["SatelliteAlignmentParams", "SatelliteAlignment", "angular_moment",
           "shear_transform", "spherical_jn", "L_MAX", "POPULATIONS"]

#: The highest multipole of the expansion (Fortuna et al. 2021, App. C).
L_MAX = 6
#: Which satellites align, as in :mod:`~ggah_mod.sectors.alignments`.
POPULATIONS = ("red", "all")

#: Gauss--Legendre nodes in cos(theta) and a uniform grid in phi for the
#: angular moments; the phi rule is exact for the trigonometric polynomials
#: of degree below 2 * _N_PHI that P_l(sin cos phi) cos 2 phi is.
_MU, _W_MU = (tuple(float(x) for x in a) for a in np.polynomial.legendre.leggauss(96))
_N_PHI = 32
#: Gauss--Legendre nodes in theta on (0, pi/2) and the ln z grid of the
#: tabulated angular kernel (:func:`angular_kernel`).
_THETA, _W_THETA = (tuple(float(v) for v in a) for a in
                    (np.pi / 4 * (1 + np.polynomial.legendre.leggauss(3072)[0]),
                     np.pi / 4 * np.polynomial.legendre.leggauss(3072)[1]))
#: The upper end of the table of the angular kernel, k r: k = 200 h/Mpc (the
#: grid's top) on r = 5.5 Mpc/h (the largest r_vir).
Z_MAX = 1100.0
_Z_TABLE = tuple(float(v) for v in np.concatenate(
    [np.geomspace(1e-3, 10.0, 900, endpoint=False), np.arange(10.0, Z_MAX + 0.02, 0.04)]))
#: The radial grid: points per region (core, outer) in ln r.
_N_R = 64
#: Below this fraction of r_vir the core integrand is dropped (it scales as r).
_X_MIN = 1e-4


@sector_params
class SatelliteAlignmentParams(SectorParams):
    r"""Amplitudes, radial slope, luminosity slope, core and cap of the radial satellite alignment."""

    a_1h: float = 0.0
    a_1h_blue: float = 0.0
    b_1h: float = -2.0
    zeta_1h: float = 0.0
    l_over_l0: float = 1.0
    r_core: float = 0.06
    gamma_max: float = 0.3

    _PARAMS = {
        "a_1h": Param(
            0.0, (-0.01, 0.01), Flat(), "",
            "the amplitude of the radial alignment of the red satellites (of every "
            "satellite under population='all') at r = r_vir. Zero is no satellite "
            "alignment and is the default, so the one-halo term is off. Fortuna et "
            "al. (2021, Table 2) fit 0.0009 +- 0.0001 to the red satellites of "
            "Georgiou et al. (2019) with b = -2; the box is ten times that either "
            "way, and admits a tangential alignment (negative)", "physical"),
        "a_1h_blue": Param(
            0.0, (-0.01, 0.01), Flat(), "",
            "the amplitude for the blue satellites under population='red'. Zero by "
            "default; Fortuna et al. (2021, Table 2) fit 0.0006 +- 0.0002. Unused "
            "under population='all'", "physical"),
        "b_1h": Param(
            -2.0, (-3.0, 0.0), Flat(), "",
            "the power-law slope of the alignment in r/r_vir. -2 is the slope of "
            "Georgiou et al. (2019), fixed by Fortuna et al. (2021); zero is an "
            "alignment the same at every radius. The box stops at -3, beyond which "
            "the de-projected factor sin^b(theta) makes the angular moments diverge "
            "along the line of sight", "physical"),
        "zeta_1h": Param(
            0.0, (-3.0, 3.0), Flat(), "",
            "luminosity slope of the amplitude, (L/L0)^zeta (Fortuna et al. 2021, "
            "Eq. 22). Zero is no luminosity dependence", "physical"),
        "l_over_l0": Param(
            1.0, (0.01, 100.0), Flat(), "",
            "the satellites' mean luminosity over the pivot; with zeta_1h = 0 it "
            "does nothing. A property of the selection", "validity"),
        "r_core": Param(
            0.06, (0.0, 0.5), Flat(), "Mpc/h",
            "the radius inside which the radial function is held constant, in the "
            "field's comoving units. 0.06 is Fortuna et al. (2021): the smallest "
            "separation from a central at which a ground-based survey measures a "
            "satellite's shape", "validity"),
        "gamma_max": Param(
            0.3, (0.0, 1.0), Flat(), "",
            "the cap on the radial function, a perfect alignment (Fortuna et al. "
            "2021)", "definitional"),
    }
    _STATIC = ()


def spherical_jn(ell: int, x):
    r""":math:`j_\ell(x)` for ``ell`` from 0 to 8, to :math:`10^{-10}` relative at every ``x >= 0``.

    The series in :math:`x^2` below :math:`x = 3`, where the closed form loses
    digits to cancellation, and the closed form above.
    """
    x = jnp.asarray(x, dtype=float)
    xs = jnp.minimum(x, 3.0)
    # series: x^l/(2l+1)!! sum_n (-x^2/2)^n / (n! prod_{i=1..n} (2l+2i+1))
    term = xs ** ell / float(math.prod(range(2 * ell + 1, 0, -2)))
    total = term
    for n in range(1, 16):
        term = term * (-0.5 * xs ** 2) / (n * (2 * ell + 2 * n + 1))
        total = total + term
    xl = jnp.maximum(x, 3.0)
    # closed form j_l = P(1/x) sin x + Q(1/x) cos x, from the recurrence on
    # (sin, cos) coefficients
    s, c = jnp.sin(xl), jnp.cos(xl)
    j_prev, j_cur = s / xl, s / xl ** 2 - c / xl
    if ell == 0:
        closed = j_prev
    else:
        for n in range(1, ell):
            j_prev, j_cur = j_cur, (2 * n + 1) / xl * j_cur - j_prev
        closed = j_cur
    return jnp.where(x < 3.0, total, closed)


def bessel_j2(z):
    r""":math:`J_2(z)` for :math:`z \ge 0`, absolute error below :math:`10^{-7}`.

    The power series below :math:`z = 3` and, above, :math:`J_2 = 2J_1/z - J_0`
    with the approximations of Abramowitz & Stegun (1972, Eqs. 9.4.3, 9.4.6).
    """
    z = jnp.asarray(z, dtype=float)
    zs = jnp.minimum(z, 3.0)
    term = zs ** 2 / 8.0
    total = term
    for n in range(1, 18):
        term = term * (-0.25 * zs ** 2) / (n * (n + 2))
        total = total + term
    zl = jnp.maximum(z, 3.0)
    t = 3.0 / zl
    f0 = (0.79788456 - 0.00000077 * t - 0.00552740 * t ** 2 - 0.00009512 * t ** 3
          + 0.00137237 * t ** 4 - 0.00072805 * t ** 5 + 0.00014476 * t ** 6)
    th0 = (zl - 0.78539816 - 0.04166397 * t - 0.00003954 * t ** 2 + 0.00262573 * t ** 3
           - 0.00054125 * t ** 4 - 0.00029333 * t ** 5 + 0.00013558 * t ** 6)
    f1 = (0.79788456 + 0.00000156 * t + 0.01659667 * t ** 2 + 0.00017105 * t ** 3
          - 0.00249511 * t ** 4 + 0.00113653 * t ** 5 - 0.00020033 * t ** 6)
    th1 = (zl - 2.35619449 + 0.12499612 * t + 0.00005650 * t ** 2 - 0.00637879 * t ** 3
           + 0.00074348 * t ** 4 + 0.00079824 * t ** 5 - 0.00029166 * t ** 6)
    j0 = f0 * jnp.cos(th0) / jnp.sqrt(zl)
    j1 = f1 * jnp.cos(th1) / jnp.sqrt(zl)
    return jnp.where(z < 3.0, total, 2.0 * j1 / zl - j0)


def _kernel_table(power):
    theta = jnp.asarray(_THETA)
    w = jnp.asarray(_W_THETA)
    sin_t = jnp.sin(theta)
    zg = jnp.asarray(_Z_TABLE)

    def row(z):
        return 2.0 * jnp.sum(w * sin_t ** (power + 1.0) * bessel_j2(z * sin_t))

    return jax.lax.map(row, zg, batch_size=512)


_TABLES = {}


def angular_kernel(power, z):
    r""":math:`\Theta_p(z) = \int_{-1}^{1}{\rm d}\mu\,(1-\mu^2)^{p/2}\,J_2\big(z\sqrt{1-\mu^2}\big)`.

    The angular part of :math:`\hat\gamma_E` for :math:`A = \sin^p\theta`,
    after the integral over :math:`\phi`,
    :math:`\int_0^{2\pi}e^{iz\cos\phi}\cos2\phi\,{\rm d}\phi = -2\pi J_2(z)`.
    Tabulated by Gauss--Legendre in :math:`\theta` on :math:`10^{-3} \le z \le`
    :data:`Z_MAX` (log-spaced to 10, then in steps of 0.04, which resolve the
    oscillation) and interpolated linearly; :math:`\propto z^2` below the
    table and zero above it.
    A table at a plain-number ``power`` is built once and kept.
    For :math:`p = 2`, :math:`\Theta_2 = 2j_2(z)` (Sonine's integral).
    """
    if isinstance(power, jax.core.Tracer):
        tab = _kernel_table(power)
    else:
        key = float(power)
        if key not in _TABLES:
            _TABLES[key] = _kernel_table(key)
        tab = _TABLES[key]
    z = jnp.asarray(z, dtype=float)
    z0 = _Z_TABLE[0]
    val = jnp.interp(z, jnp.asarray(_Z_TABLE), tab, right=0.0)
    return jnp.where(z < z0, tab[0] * (z / z0) ** 2, val)


def _legendre(ell: int, x):
    p0, p1 = jnp.ones_like(x), x
    if ell == 0:
        return p0
    for n in range(1, ell):
        p0, p1 = p1, ((2 * n + 1) * x * p1 - n * p0) / (n + 1)
    return p1


def angular_moment(ell: int, power):
    r""":math:`\Omega_\ell = \int{\rm d}\Omega\,P_\ell(\sin\theta\cos\phi)\,\sin^p\theta\cos2\phi`.

    Gauss--Legendre in :math:`\cos\theta` and the exact periodic rule in
    :math:`\phi`; :math:`p > -3`.
    For :math:`p = 2` the factor :math:`\sin^2\theta\cos2\phi` is a pure
    :math:`\ell = 2` harmonic, and :math:`\Omega_2 = 4\pi/5`, the others zero.
    """
    mu = jnp.asarray(_MU)
    w = jnp.asarray(_W_MU)
    phi = jnp.arange(_N_PHI) * (2.0 * math.pi / _N_PHI)
    sin_t = jnp.sqrt(1.0 - mu ** 2)
    arg = sin_t[:, None] * jnp.cos(phi)[None, :]
    f = _legendre(ell, arg) * jnp.cos(2.0 * phi)[None, :]
    inner = f.sum(axis=1) * (2.0 * math.pi / _N_PHI)
    return jnp.sum(w * sin_t ** power * inner)


def _nfw_density(r, r_s, conc):
    """The NFW profile normalised to one within r_s * conc."""
    y = r / r_s
    m_c = jnp.log1p(conc) - conc / (1.0 + conc)
    return 1.0 / (4.0 * math.pi * r_s ** 3 * m_c * y * (1.0 + y) ** 2)


def shear_transform(field, params: SatelliteAlignmentParams, amplitude, *,
                    method: str = "exact", l_max: int = L_MAX):
    r""":math:`\hat\gamma_E(k|M)` per satellite, shape ``(Nk, NM)``, at amplitude ``amplitude``.

    Parameters
    ----------
    field : HaloField
        One redshift; radii in comoving :math:`h^{-1}{\rm Mpc}`.
    params : SatelliteAlignmentParams
        Slope, luminosity term, core and cap.
    amplitude : float
        :math:`a_{1h}` of the population.
    method : {"exact", "multipole"}
        ``"exact"`` integrates the angles with :func:`angular_kernel`,
        :math:`\hat\gamma_E = -2\pi\int r^2{\rm d}r\,\bar\gamma\,u\,\Theta_A(kr)`;
        ``"multipole"`` is the sum of the module docstring to ``l_max``, the
        form of Fortuna et al. (2021).
    l_max : int
        Highest even multipole of ``"multipole"``, 2 to 8.
    """
    if method not in ("exact", "multipole"):
        raise ValueError(f"unknown method {method!r}; expected 'exact' or 'multipole'")
    if method == "multipole" and (l_max % 2 or not 2 <= l_max <= 8):
        raise ValueError("l_max must be even, from 2 to 8")
    p = params
    r_vir = jnp.asarray(field.r_delta)                       # (NM,)
    amp = amplitude * jnp.asarray(p.l_over_l0, dtype=float) ** p.zeta_1h
    x_c = jnp.clip(p.r_core / r_vir, _X_MIN, 1.0)            # core edge in r/r_vir
    s = jnp.linspace(0.0, 1.0, _N_R)
    ln_min = math.log(_X_MIN)

    def region(ln_lo, ln_hi):
        ln_x = ln_lo[None, :] + (ln_hi - ln_lo)[None, :] * s[:, None]    # (Nr, NM)
        return jnp.exp(ln_x) * r_vir[None, :], ln_x

    def weight(r):
        """r^3 gamma_bar(r) u(r), the integrand of d ln r without the angles."""
        x = jnp.maximum(r, p.r_core) / r_vir[None, :]
        g = jnp.clip(amp * x ** p.b_1h, -p.gamma_max, p.gamma_max)
        return r ** 3 * g * _nfw_density(r, jnp.asarray(field.r_s)[None, :],
                                         jnp.asarray(field.conc)[None, :])

    k = jnp.asarray(field.k)[:, None, None]                  # (Nk, 1, 1)
    out = 0.0
    for (r, ln_x), power in ((region(jnp.full_like(x_c, ln_min), jnp.log(x_c)), 1.0),
                             (region(jnp.log(x_c), jnp.zeros_like(x_c)), p.b_1h)):
        w = weight(r)[None]
        if method == "exact":
            f = -2.0 * math.pi * angular_kernel(power, k * r[None]) * w
        else:
            f = 0.0
            for ell in range(2, l_max + 1, 2):
                f = f + ((-1.0) ** (ell // 2) * (2 * ell + 1) * angular_moment(ell, power)
                         * spherical_jn(ell, k * r[None]) * w)
        out = out + jnp.trapezoid(f, ln_x[None], axis=1)
    return out


def _is_off(p: SatelliteAlignmentParams, population: str) -> bool:
    vals = [p.a_1h] + ([p.a_1h_blue] if population == "red" else [])
    return all(not isinstance(v, jax.core.Tracer) and float(v) == 0.0 for v in vals)


class SatelliteAlignment:
    """The one-halo intrinsic shear of a shape sample's satellites.

    Parameters
    ----------
    population : {"red", "all"}
        Red and blue satellites with their own amplitudes (the default), or
        every satellite with one.
    calibration : {"warn", "strict", "off"}
        The policy of the galaxy sectors that give the occupations.
    method, l_max : str, int
        How the angles are integrated (:func:`shear_transform`).
    """

    name = "satellite_alignments"

    def __init__(self, *, population: str = "red", calibration: str = "warn",
                 method: str = "exact", l_max: int = L_MAX):
        if population not in POPULATIONS:
            raise ValueError(f"unknown population {population!r}; expected one of {POPULATIONS}")
        self.population = population
        self.calibration = calibration
        self.method = method
        self.l_max = l_max
        self._red = self._every = None

    def occupations(self, field, sample=None):
        r"""``(N_s red, N_s all, n_bar)`` of the shape sample on ``field``.

        ``sample`` is the shape sample's galaxy parameters (mapping or
        :class:`~ggah_mod.sectors.galaxies.GalaxyParams`), over
        ``galaxy_defaults("zumandelbaum16_red")``, as in
        :meth:`~ggah_mod.sectors.alignments.IntrinsicAlignmentSector.red_sample`.
        """
        from .galaxies import GalaxySector, galaxy_defaults

        if self._red is None:
            self._red = GalaxySector("zumandelbaum16_red", calibration=self.calibration)
            self._every = GalaxySector("zumandelbaum15", calibration=self.calibration)
        p = dict(galaxy_defaults("zumandelbaum16_red"))
        if sample is not None:
            p.update(sample if isinstance(sample, dict) else sample.as_dict())
        _, ns_red = self._red.occupation(field, p)
        nc, ns = self._every.occupation(field, p)
        return ns_red, ns, field.number_density(nc + ns)

    def weight(self, field, params: SatelliteAlignmentParams, sample=None):
        r""":math:`W_I(k|M)`, shape ``(Nk, NM)``, or ``None`` when every amplitude is zero."""
        if _is_off(params, self.population):
            return None
        ns_red, ns, nbar = self.occupations(field, sample)
        if self.population == "all":
            w = ns[None, :] * shear_transform(field, params, params.a_1h, method=self.method, l_max=self.l_max)
        else:
            w = (ns_red[None, :] * shear_transform(field, params, params.a_1h, method=self.method, l_max=self.l_max)
                 + (ns - ns_red)[None, :]
                 * shear_transform(field, params, params.a_1h_blue, method=self.method, l_max=self.l_max))
        return w / nbar

    def cross(self, field, params: SatelliteAlignmentParams, other, sample=None):
        r""":math:`P_{xI}^{1h}(k)` with the tracer of weights ``other`` (a :class:`TracerWeights`).

        :math:`W_x = (w_{\rm point} + w_{\rm extended})/n`, broadcast to ``(Nk, NM)``, as layer 4
        forms it.  Zeros when every amplitude is zero.
        """
        w = self.weight(field, params, sample)
        if w is None:
            return jnp.zeros(field.n_k)
        parts = [jnp.asarray(x) for x in (other.w_point, other.w_extended) if x is not None]
        total = sum(jnp.broadcast_to(x if x.ndim == 2 else x[None, :], (field.n_k, field.n_m))
                    for x in parts) / other.norm
        return field.integrate(jnp.asarray(field.dndm)[None, :] * total * w, axis=-1)

    def auto(self, field, params: SatelliteAlignmentParams, sample=None):
        r""":math:`P_{II}^{1h}(k)` of the shape sample, Poisson satellites; zeros when off."""
        w = self.weight(field, params, sample)
        if w is None:
            return jnp.zeros(field.n_k)
        return field.integrate(jnp.asarray(field.dndm)[None, :] * w ** 2, axis=-1)
