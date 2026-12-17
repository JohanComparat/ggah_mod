r"""Redshift-space distortions of :math:`w_p` and of the multipoles :math:`\xi_\ell`.

This module takes a real-space spectrum and the redshift-space terms of
:mod:`~ggah_mod.spectra.redshift_space`, and returns the projected correlation
function measured in redshift space to a finite :math:`\pi_{\max}`, and the
Legendre multipoles of the redshift-space correlation function.
Both are options: :func:`~ggah_mod.observables.real_space.wp` without ``rsd``
does not reach this module.

Multipoles from one transform
-----------------------------

Every multipole of order :math:`\ell \le 4` follows from the order-zero
transform :math:`\xi = {\rm FT}_0[P]` and two of its volume averages
:cite:p:`Hamilton_1992ApJ...385L...5H`:

.. math::

    {\rm FT}_2[P] = \bar\xi - \xi, \qquad
    {\rm FT}_4[P] = \xi + \tfrac52\bar\xi - \tfrac72\bar{\bar\xi}, \qquad
    \bar\xi(r) = \frac{3}{r^3}\int_0^r\xi\,r'^2{\rm d}r', \quad
    \bar{\bar\xi}(r) = \frac{5}{r^5}\int_0^r\xi\,r'^4{\rm d}r',

with :math:`{\rm FT}_\ell[P] = (2\pi^2)^{-1}\int{\rm d}k\,k^2P\,j_\ell(kr)` and
:math:`\xi_\ell = i^\ell\,{\rm FT}_\ell[P_\ell]`.
So the flavour's own order-zero engine serves every multipole, and the volume
averages are cumulative integrals on the table :func:`~ggah_mod.observables.real_space.wp`
already builds.

Two Kaiser models
-----------------

``model="vdb13"`` is the recipe of van den Bosch et al. (2013, Eqs. 51--56),
with the linear correlation function replaced by the full one-halo plus
two-halo :math:`\xi_{ab}`, as their Sect. 2.3 prescribes:

.. math::

    \xi_0 = \Big[1 + \frac{\beta_a+\beta_b}{3} + \frac{\beta_a\beta_b}{5}\Big]\xi,\quad
    \xi_2 = \Big[\frac{2(\beta_a+\beta_b)}{3} + \frac{4\beta_a\beta_b}{7}\Big]
            (\xi - \bar\xi),\quad
    \xi_4 = \frac{8\beta_a\beta_b}{35}\big(\xi + \tfrac52\bar\xi - \tfrac72\bar{\bar\xi}\big),

with :math:`\beta_i = f/\bar b_i` and :math:`\bar b_i` the large-scale bias of
tracer :math:`i`.
An auto-correlation has :math:`\beta_a = \beta_b` and recovers the factors of
Kaiser (1987).

``model="halo"`` applies the Kaiser factor to the two-halo term only,
:math:`[\mathcal I_a(k)+f\mu^2][\mathcal I_b(k)+f\mu^2]P_{\rm L}`, and keeps the
one-halo term in real space:

.. math::

    \xi_0 = \xi[P_{ab}] + \tfrac{2f}{3}\xi[P_\times] + \tfrac{f^2}{5}\xi[P_{\rm L}],\quad
    \xi_2 = \tfrac{4f}{3}(\xi-\bar\xi)[P_\times] + \tfrac{4f^2}{7}(\xi-\bar\xi)[P_{\rm L}],\quad
    \xi_4 = \tfrac{8f^2}{35}\big(\xi+\tfrac52\bar\xi-\tfrac72\bar{\bar\xi}\big)[P_{\rm L}],

with :math:`P_\times = \tfrac12(\mathcal I_a+\mathcal I_b)P_{\rm L}`.

Fingers of God
--------------

With ``fog=True`` (halo model only), the one-halo pairs that contain a
satellite move along the line of sight by a Gaussian of dispersion
:math:`\sigma_\pi(M)` (central--satellite) or :math:`\sqrt2\sigma_\pi(M)`
(satellite--satellite); central galaxies are at rest in their halo.
For :math:`w_p` the displacement turns the sharp aperture into the window

.. math::

    W_s(y) = \tfrac12\Big[{\rm erf}\Big(\frac{\pi_{\max}-y}{\sqrt2 s}\Big)
             + {\rm erf}\Big(\frac{\pi_{\max}+y}{\sqrt2 s}\Big)\Big],

applied mass by mass to the one-halo correlation function.
For :math:`\xi_\ell` it multiplies each mass's one-halo spectrum by
:math:`D_\ell(k s) = (2\ell+1)\int_0^1 e^{-k^2s^2\mu^2/2}L_\ell(\mu)\,{\rm d}\mu`
(:func:`gaussian_damping_multipole`).
"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from ..backend import resolve_backend
from ..numerics import hermite, hermite_slopes, interp_cubic
from .transforms import fftlog, make_fftlog, pk_to_xi

__all__ = ["wp_redshift_space", "xi_multipoles", "volume_averages",
           "gaussian_damping_multipole", "MULTIPOLES"]

#: The multipoles a Kaiser spectrum has.
MULTIPOLES = (0, 2, 4)

#: Where :func:`gaussian_damping_multipole` switches from its series to the
#: closed form, in :math:`a = x^2/2`.
_A_SWITCH = 4.0
_N_SERIES = 48


# =========================================================================
# Volume averages and the multipole tables
# =========================================================================

def _slopes(x, g):
    r""":math:`{\rm d}g/{\rm d}x` on a uniform grid, fourth order everywhere.

    Five-point central differences inside, and the five-point one-sided
    formulas at the first two and last two nodes.  ``g`` may carry trailing
    axes; the grid needs at least five nodes.
    """
    h12 = 12.0 * (x[1] - x[0])
    inner = (g[:-4] - 8.0 * g[1:-3] + 8.0 * g[3:-1] - g[4:]) / h12
    m0 = (-25.0 * g[0] + 48.0 * g[1] - 36.0 * g[2] + 16.0 * g[3] - 3.0 * g[4]) / h12
    m1 = (-3.0 * g[0] - 10.0 * g[1] + 18.0 * g[2] - 6.0 * g[3] + g[4]) / h12
    m_2 = (3.0 * g[-1] + 10.0 * g[-2] - 18.0 * g[-3] + 6.0 * g[-4] - g[-5]) / h12
    m_1 = (25.0 * g[-1] - 48.0 * g[-2] + 36.0 * g[-3] - 16.0 * g[-4]
           + 3.0 * g[-5]) / h12
    return jnp.concatenate([m0[None], m1[None], inner, m_2[None], m_1[None]])


def _third(x, g):
    r""":math:`{\rm d}^3g/{\rm d}x^3` on a uniform grid, second order everywhere.

    Five-point central differences inside, five-point one-sided formulas at
    the first two and last two nodes.
    """
    h3 = 2.0 * (x[1] - x[0]) ** 3
    inner = (g[4:] - 2.0 * g[3:-1] + 2.0 * g[1:-3] - g[:-4]) / h3

    def fwd(a, b, c, d, e):
        return (-5.0 * a + 18.0 * b - 24.0 * c + 14.0 * d - 3.0 * e) / h3

    return jnp.concatenate([fwd(*g[0:5])[None], fwd(*g[1:6])[None], inner,
                            -fwd(*g[-2:-7:-1])[None], -fwd(*g[-1:-6:-1])[None]])


def _cumulative(x, g):
    r""":math:`\int_{x_0}^{x}g\,{\rm d}x'` at every node of the uniform grid ``x``.

    The cumulative trapezoid with its first two Euler--Maclaurin end
    corrections,

    .. math::  \int_{x_0}^{x_i}g\,{\rm d}x = T_i - \frac{h^2}{12}(g'_i - g'_0)
               + \frac{h^4}{720}(g^{(3)}_i - g^{(3)}_0) + O(h^6),

    with the derivatives of :func:`_slopes` and :func:`_third`.  ``g`` may
    carry trailing axes; the grid needs at least six nodes.
    """
    m = _slopes(x, g)
    t = _third(x, g)
    h = x[1] - x[0]
    seg = h * (g[:-1] + g[1:]) / 2.0
    zero = jnp.zeros((1,) + g.shape[1:], dtype=seg.dtype)
    trap = jnp.concatenate([zero, jnp.cumsum(seg, axis=0)])
    return trap - h ** 2 * (m - m[0]) / 12.0 + h ** 4 * (t - t[0]) / 720.0


def _moment(r, xi, n: int):
    r""":math:`\int_0^r\xi\,r'^{n-1}{\rm d}r'` on the table ``r``, shape ``xi.shape``.

    Integrated in :math:`\ln r`, where the table is uniform.  Below the first
    node, :math:`\xi` is continued as the power law of its first interval, so
    the head is :math:`\xi_0 r_0^n/(n+\gamma_0)` with :math:`\gamma_0` that
    logarithmic slope; where that slope is not usable (a non-positive
    :math:`\xi_0` or :math:`\xi_1`, or :math:`n+\gamma_0 \le 0.05`, where the
    integral would diverge at the origin) the head is :math:`\xi_0 r_0^n/n`,
    the flat continuation.
    """
    ln_r = jnp.log(r)
    shape = (-1,) + (1,) * (xi.ndim - 1)
    g = xi * (r ** n).reshape(shape)
    body = _cumulative(ln_r, g)
    x0, x1 = xi[0], xi[1]
    ok = (x0 > 0) & (x1 > 0)
    ratio = jnp.where(ok, x1 / jnp.where(ok, x0, 1.0), 1.0)
    gamma = jnp.log(ratio) / (ln_r[1] - ln_r[0])
    denom = jnp.where(n + gamma > 0.05, n + gamma, float(n))
    head = x0 * r[0] ** n / denom
    return body + head


def volume_averages(r, xi):
    r""":math:`(\bar\xi, \bar{\bar\xi})` on the log-spaced table ``r`` [Mpc/h].

    .. math::

        \bar\xi(r) = \frac{3}{r^3}\int_0^r\xi\,r'^2{\rm d}r',\qquad
        \bar{\bar\xi}(r) = \frac{5}{r^5}\int_0^r\xi\,r'^4{\rm d}r'

    (Hamilton 1992, Eqs. 8--9).  ``xi`` may carry trailing axes, one table per
    column.
    """
    r = jnp.asarray(r)
    xi = jnp.asarray(xi)
    shape = (-1,) + (1,) * (xi.ndim - 1)
    rr = r.reshape(shape)
    return (3.0 * _moment(r, xi, 3) / rr ** 3,
            5.0 * _moment(r, xi, 5) / rr ** 5)


def _ft_multipole(ell: int, xi, xi_bar, xi_bbar):
    r""":math:`i^\ell\,{\rm FT}_\ell[P]` from :math:`\xi = {\rm FT}_0[P]` and its averages."""
    if ell == 0:
        return xi
    if ell == 2:
        return xi - xi_bar
    if ell == 4:
        return xi + 2.5 * xi_bar - 3.5 * xi_bbar
    raise ValueError(f"multipole {ell} is not one of {MULTIPOLES}")


def _check_terms(rsd, n_k: int):
    from ..spectra.redshift_space import RedshiftSpaceTerms
    if not isinstance(rsd, RedshiftSpaceTerms):
        raise TypeError(
            f"`rsd` must be a RedshiftSpaceTerms, built by "
            f"`spectra.redshift_space_terms`; got {type(rsd).__name__}.")
    for name in ("p_cross", "p_lin"):
        arr = getattr(rsd, name)
        if arr is not None and int(jnp.shape(arr)[-1]) != n_k:
            raise ValueError(
                f"`rsd.{name}` has {int(jnp.shape(arr)[-1])} wavenumbers and "
                f"the spectrum {n_k}; both must come from one field.")


def _multipole_tables(r_tab, k, p, rsd, b):
    r"""The tables of :math:`\xi_0, \xi_2, \xi_4` on ``r_tab``, shape ``(Nr, 3)``,
    without fingers of God."""
    xi = pk_to_xi(r_tab, k, p, backend=b)
    if rsd.model == "vdb13":
        ba, bb = rsd.f / rsd.bias_a, rsd.f / rsd.bias_b
        xi_bar, xi_bbar = volume_averages(r_tab, xi)
        c0 = 1.0 + (ba + bb) / 3.0 + ba * bb / 5.0
        c2 = 2.0 * (ba + bb) / 3.0 + 4.0 * ba * bb / 7.0
        c4 = 8.0 * ba * bb / 35.0
        return jnp.stack([c0 * xi,
                          c2 * _ft_multipole(2, xi, xi_bar, xi_bbar),
                          c4 * _ft_multipole(4, xi, xi_bar, xi_bbar)], axis=-1)
    if rsd.model == "halo":
        f = rsd.f
        xi_x = pk_to_xi(r_tab, k, rsd.p_cross, backend=b)
        xi_l = pk_to_xi(r_tab, k, rsd.p_lin, backend=b)
        bar, bbar = volume_averages(r_tab, jnp.stack([xi_x, xi_l], axis=-1))
        x0 = xi + 2.0 * f / 3.0 * xi_x + f ** 2 / 5.0 * xi_l
        x2 = (4.0 * f / 3.0 * _ft_multipole(2, xi_x, bar[:, 0], bbar[:, 0])
              + 4.0 * f ** 2 / 7.0 * _ft_multipole(2, xi_l, bar[:, 1], bbar[:, 1]))
        x4 = 8.0 * f ** 2 / 35.0 * _ft_multipole(4, xi_l, bar[:, 1], bbar[:, 1])
        return jnp.stack([x0, x2, x4], axis=-1)
    raise ValueError(f"unknown redshift-space model {rsd.model!r}; expected "
                     f"'vdb13' or 'halo'")


def _interp_table(xq, x, table):
    r""":func:`~ggah_mod.numerics.interp_cubic` of every column of ``table`` at ``xq``.

    ``table`` is ``(Nx, ...)`` on the grid ``x``; the result is
    ``xq.shape + table.shape[1:]``.  One ``searchsorted`` serves every column.
    """
    x = jnp.asarray(x)
    table = jnp.asarray(table)
    m = hermite_slopes(x, table)
    i = jnp.clip(jnp.searchsorted(x, xq) - 1, 0, x.size - 2)
    h = jnp.diff(x)[i]
    t = (xq - x[i]) / h
    tail = (Ellipsis,) + (None,) * (table.ndim - 1)
    return hermite(t[tail], table[i], table[i + 1], m[i], m[i + 1], h[tail])


def _legendre(mu):
    """:math:`(L_0, L_2, L_4)(\\mu)`, stacked on the last axis."""
    mu2 = mu * mu
    return jnp.stack([jnp.ones_like(mu), 0.5 * (3.0 * mu2 - 1.0),
                      (35.0 * mu2 * mu2 - 30.0 * mu2 + 3.0) / 8.0], axis=-1)


def _los_multipoles(rp, r_tab, tables, pi_max: float, n: int):
    r""":math:`2\int_0^{\pi_{\max}}\sum_\ell\xi_\ell(s)L_\ell(\mu)\,{\rm d}\pi`, shape ``(Nrp,)``.

    On the grid of :func:`~ggah_mod.observables.real_space._los_integral`:
    uniform in :math:`u = {\rm asinh}(\pi/r_p)`, with :math:`s = r_p\cosh u`
    and :math:`\mu = \tanh u`.
    """
    u = jnp.arcsinh(pi_max / rp)[:, None] * jnp.linspace(0.0, 1.0, n)[None, :]
    s = rp[:, None] * jnp.cosh(u)                                # (Nrp, n)
    vals = _interp_table(jnp.log(s), jnp.log(r_tab), tables)    # (Nrp, n, 3)
    integrand = jnp.sum(vals * _legendre(jnp.tanh(u)), axis=-1)
    return 2.0 * jnp.trapezoid(integrand * s, u, axis=-1)


# =========================================================================
# Fingers of God
# =========================================================================

def _window_deficit(y, pi_max: float, s):
    r""":math:`W_s(y) - 1`, written with ``erfc`` so that it holds its digits.

    ``s`` [Mpc/h] broadcasts against ``y``; where ``s = 0`` the window is the
    sharp aperture and the deficit is zero, with a finite gradient.
    """
    from jax.scipy.special import erfc
    pos = s > 0
    s_safe = jnp.where(pos, s, 1.0)
    root2s = jnp.sqrt(2.0) * s_safe
    out = -0.5 * (erfc((pi_max - y) / root2s) + erfc((pi_max + y) / root2s))
    return jnp.where(pos, out, 0.0)


def _per_mass_xi(k, pairs, b):
    r""":math:`\xi^c_M` on FFTLog's own grid, shape ``(Ny, NM)``, and that grid.

    One FFTLog rule for every mass, mapped over the mass axis.
    """
    k_np = np.asarray(k)
    rule = make_fftlog(0.0, k_np, kind="spherical", power=3.0, backend=b)
    g = jax.vmap(lambda col: fftlog(rule, col))(jnp.asarray(pairs).T)
    return rule.y, g.T / (2.0 * jnp.pi ** 2)


def _fog_wp_correction(rp, k, rsd, pi_max: float, n: int, b):
    r""":math:`\Delta w_p(r_p)` from the fingers of God, shape ``(Nrp,)``.

    .. math::

        \Delta w_p = \sum_c\sum_M 2\int_0^{\pi_{\max}}
            \xi^c_M\big(\sqrt{r_p^2+y^2}\big)\,[W_{s_c(M)}(y) - 1]\,{\rm d}y

    on the line-of-sight grid of :func:`_los_multipoles`.  The upper limit is
    :math:`\pi_{\max}` because :math:`\xi^c_M` vanishes beyond twice the halo
    radius, which is below :math:`\pi_{\max}` for every halo and every
    aperture in use.
    """
    u = jnp.arcsinh(pi_max / rp)[:, None] * jnp.linspace(0.0, 1.0, n)[None, :]
    y = rp[:, None] * jnp.sinh(u)                                # (Nrp, n)
    r = rp[:, None] * jnp.cosh(u)
    total = jnp.zeros_like(rp)
    for pairs, factor in ((rsd.pair_pe, 1.0), (rsd.pair_ee, math.sqrt(2.0))):
        if pairs is None:
            continue
        grid, xi_m = _per_mass_xi(k, pairs, b)                   # (Ny, NM)
        vals = _interp_table(jnp.log(r), jnp.log(grid), xi_m)   # (Nrp, n, NM)
        deficit = _window_deficit(y[..., None], pi_max,
                                  factor * rsd.sigma_pi[None, None, :])
        integrand = jnp.sum(vals * deficit, axis=-1) * r         # d pi = r du
        total = total + 2.0 * jnp.trapezoid(integrand, u, axis=-1)
    return total


@lru_cache(maxsize=None)
def _series_coefficients():
    r""":math:`(2\ell+1)\int_0^1\mu^{2j}L_\ell\,{\rm d}\mu/j!`, exact, shape ``(3, N)``."""
    legendre = {0: {0: Fraction(1)},
                2: {2: Fraction(3, 2), 0: Fraction(-1, 2)},
                4: {4: Fraction(35, 8), 2: Fraction(-30, 8), 0: Fraction(3, 8)}}
    out = np.zeros((3, _N_SERIES))
    for row, ell in enumerate(MULTIPOLES):
        for j in range(_N_SERIES):
            mom = sum(c * Fraction(1, 2 * j + p + 1)
                      for p, c in legendre[ell].items())
            out[row, j] = float((2 * ell + 1) * mom / math.factorial(j))
    return out


def gaussian_damping_multipole(ell: int, x):
    r""":math:`D_\ell(x) = (2\ell+1)\int_0^1 e^{-x^2\mu^2/2}L_\ell(\mu)\,{\rm d}\mu`.

    The Legendre multipole of a Gaussian line-of-sight damping, for
    :math:`\ell \in \{0, 2, 4\}`; :math:`D_\ell(0) = \delta_{\ell0}`.
    With :math:`a = x^2/2` and
    :math:`I_n(a) = \int_0^1\mu^{2n}e^{-a\mu^2}{\rm d}\mu`,
    :math:`D_0 = I_0`, :math:`D_2 = \tfrac52(3I_1 - I_0)` and
    :math:`D_4 = \tfrac98(35I_2 - 30I_1 + 3I_0)`, where
    :math:`I_0 = \sqrt\pi\,{\rm erf}(\sqrt a)/2\sqrt a` and
    :math:`I_n = [(2n-1)I_{n-1} - e^{-a}]/2a`.
    Below :math:`a = 4` the recursion loses digits to cancellation, and the
    Taylor series in :math:`a` is summed instead.
    """
    from jax.scipy.special import erf
    if ell not in MULTIPOLES:
        raise ValueError(f"multipole {ell} is not one of {MULTIPOLES}")
    x = jnp.asarray(x)
    a = 0.5 * x * x
    small = a < _A_SWITCH

    # Series, on a clamped argument so the other branch never sees a large a.
    a_s = jnp.where(small, a, 0.0)
    coef = jnp.asarray(_series_coefficients()[MULTIPOLES.index(ell)])
    powers = (-a_s[..., None]) ** jnp.arange(_N_SERIES)
    series = jnp.sum(coef * powers, axis=-1)

    # Closed form, on a clamped argument so the series' region never divides
    # by a small a.
    a_c = jnp.where(small, _A_SWITCH, a)
    sq = jnp.sqrt(a_c)
    e = jnp.exp(-a_c)
    i0 = jnp.sqrt(jnp.pi) * erf(sq) / (2.0 * sq)
    i1 = (i0 - e) / (2.0 * a_c)
    i2 = (3.0 * i1 - e) / (2.0 * a_c)
    closed = {0: i0, 2: 2.5 * (3.0 * i1 - i0),
              4: 9.0 / 8.0 * (35.0 * i2 - 30.0 * i1 + 3.0 * i0)}[ell]
    return jnp.where(small, series, closed)


def _fog_multipole_spectra(k, rsd):
    r""":math:`\Delta P_\ell(k)` for :math:`\ell = 0, 2, 4`, shape ``(3, Nk)``.

    .. math::  \Delta P_\ell = \sum_c\sum_M {\rm pair}^c_M(k)
               \,[D_\ell(k s_c(M)) - \delta_{\ell0}]
    """
    k = jnp.asarray(k)
    out = []
    for ell in MULTIPOLES:
        total = jnp.zeros_like(k)
        for pairs, factor in ((rsd.pair_pe, 1.0), (rsd.pair_ee, math.sqrt(2.0))):
            if pairs is None:
                continue
            x = k[:, None] * factor * rsd.sigma_pi[None, :]
            d = gaussian_damping_multipole(ell, x) - (1.0 if ell == 0 else 0.0)
            total = total + jnp.sum(pairs * d, axis=-1)
        out.append(total)
    return jnp.stack(out)


#: The sign each :math:`\Delta P_\ell` takes, so that each is transformed as a
#: positive spectrum: damping removes power from the monopole and the
#: quadrupole and adds it to the hexadecapole.
_FOG_SIGN = (-1.0, -1.0, 1.0)


def _fog_multipole_tables(r_tab, k, rsd, b):
    r"""The fingers-of-God parts of :math:`\xi_0, \xi_2, \xi_4` on ``r_tab``,
    shape ``(Nr, 3)``."""
    dp = _fog_multipole_spectra(k, rsd)
    cols = []
    for row, ell in enumerate(MULTIPOLES):
        sign = _FOG_SIGN[row]
        xi = sign * pk_to_xi(r_tab, k, sign * dp[row], backend=b)
        if ell == 0:
            cols.append(xi)
            continue
        bar, bbar = volume_averages(r_tab, xi)
        cols.append(_ft_multipole(ell, xi, bar, bbar))
    return jnp.stack(cols, axis=-1)


# =========================================================================
# The two public entry points
# =========================================================================

def _r_table(b):
    return np.logspace(-3.0, 2.5, b.n_r_tab)


def wp_redshift_space(rp, pk, rsd, *, pi_max: float, backend=None):
    r""":math:`w_p(r_p;\pi_{\max})` in redshift space, in Mpc/h.

    .. math::

        w_p(r_p) = 2\int_0^{\pi_{\max}}\sum_{\ell=0,2,4}\xi_\ell(s)\,
                   L_\ell(\mu)\,{\rm d}\pi + \Delta w_p^{\rm FoG}(r_p),

    with :math:`s = \sqrt{r_p^2+\pi^2}` and :math:`\mu = \pi/s`
    (van den Bosch et al. 2013, Eqs. 45 and 51).
    :func:`~ggah_mod.observables.real_space.wp` calls this when it is given
    ``rsd``.

    Parameters
    ----------
    rp : array
        Projected separation [comoving Mpc/h].
    pk : PowerSpectrum or tuple
        The real-space spectrum of the pair, or ``(k, P)``.
    rsd : RedshiftSpaceTerms
        From :func:`~ggah_mod.spectra.redshift_space.redshift_space_terms`, for
        the same pair on the same field.
    pi_max : float
        Line-of-sight aperture [Mpc/h].
    """
    from .real_space import _spectrum
    b = resolve_backend(backend)
    k, p = _spectrum(pk)
    _check_terms(rsd, int(jnp.shape(p)[-1]))
    rp = jnp.atleast_1d(jnp.asarray(rp))
    r_tab = _r_table(b)
    tables = _multipole_tables(r_tab, k, p, rsd, b)
    out = _los_multipoles(rp, jnp.asarray(r_tab), tables, float(pi_max), b.n_pi)
    if rsd.fog:
        out = out + _fog_wp_correction(rp, k, rsd, float(pi_max), b.n_pi, b)
    return out


def xi_multipoles(s, pk, rsd, *, ells=MULTIPOLES, backend=None):
    r"""The redshift-space multipoles :math:`\xi_\ell(s)`, shape ``(len(ells), Ns)``.

    .. math::  \xi_\ell(s) = i^\ell\,\frac{1}{2\pi^2}\int{\rm d}k\,k^2
               P_\ell(k)\,j_\ell(ks)

    for :math:`\ell \in \{0, 2, 4\}`, from the Kaiser tables of the module
    docstring, plus the fingers of God when ``rsd.fog``.

    Parameters
    ----------
    s : array
        Redshift-space separation [comoving Mpc/h], inside
        :math:`10^{-3}`--:math:`10^{2.5}`.
    pk : PowerSpectrum or tuple
        The real-space spectrum of the pair, or ``(k, P)``.
    rsd : RedshiftSpaceTerms
    ells : tuple of int
        Static; each one of 0, 2 and 4.
    """
    from .real_space import _spectrum
    ells = tuple(int(e) for e in ells)
    for ell in ells:
        if ell not in MULTIPOLES:
            raise ValueError(
                f"multipole {ell} is not one of {MULTIPOLES}: a Kaiser spectrum "
                f"has no other, and the fingers of God are summed to these.")
    b = resolve_backend(backend)
    k, p = _spectrum(pk)
    _check_terms(rsd, int(jnp.shape(p)[-1]))
    s = jnp.atleast_1d(jnp.asarray(s))
    r_tab = _r_table(b)
    tables = _multipole_tables(r_tab, k, p, rsd, b)
    if rsd.fog:
        tables = tables + _fog_multipole_tables(r_tab, k, rsd, b)
    vals = _interp_table(jnp.log(s), jnp.log(jnp.asarray(r_tab)), tables)
    return jnp.stack([vals[:, MULTIPOLES.index(e)] for e in ells])
