r"""The non-Limber and Kaiser correction to the angular power spectrum of number counts.

This module takes two number-counts kernels, the large-scale bias, growth
factor and growth rate of each on the projection grid, and a linear spectrum,
and returns the difference between the exact angular power spectrum of the
linear, Kaiser-distorted two-halo term and its Limber approximation
:cite:p:`FangKrauseEifler_2020JCAP...05..010F`:

.. math::

    \Delta C_\ell = C_\ell^{\rm NL} - C_\ell^{\rm L},\qquad
    C_\ell^{\rm NL} = \frac{2}{\pi}\int{\rm d}k\,k^2P_{\rm L}(k)
        \,\Delta^a_\ell(k)\,\Delta^b_\ell(k),

.. math::

    \Delta_\ell(k) = \int{\rm d}\chi\,W(\chi)\,D(\chi)
        \big[b(\chi)\,j_\ell(k\chi) - f(\chi)\,j_\ell''(k\chi)\big],\qquad
    C_\ell^{\rm L} = \int{\rm d}\chi\,\frac{W_aW_b\,b_ab_b\,D^2}{\chi^2}
        P_{\rm L}\Big(\frac{\ell+1/2}{\chi}\Big),

with :math:`P_{\rm L}` at the reference redshift and :math:`D` the growth
relative to it.
Added to the Limber halo-model :math:`C_\ell` of
:func:`~ggah_mod.observables.limber.c_ell`, it replaces the Limber linear
two-halo term by the exact one, with the Kaiser term that Limber cancels.
Both terms are computed on one fine grid in :math:`\chi`, so the correction
tends to zero at high :math:`\ell`.

The transforms in :math:`\chi` are FFTLog with the kernels :math:`j_\ell`
and :math:`j_\ell''`, for any real :math:`\ell`, so band centres need not be
integers.  The kernel :math:`W bD` is the same for every :math:`\ell`, so one
forward FFT per tracer serves all multipoles.
The factorisation :math:`P(k,z_1,z_2) = P_{\rm L}(k)D_1D_2` assumes
scale-independent growth; with massive neutrinos the growth spreads by
:math:`1.4\times10^{-3}` (:func:`~ggah_mod.cosmology.growth.growth_scale_spread`).
"""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from ..numerics import interp_cubic
from .transforms import KERNELS, _log_interp_with_tail, _safe_log

__all__ = ["non_limber_correction", "c_ell_linear_nonlimber",
           "c_ell_linear_limber", "transfer", "fine_chi_grid",
           "NON_LIMBER_ELL_MAX", "DLN_CHI_NON_LIMBER"]

#: Above this multipole the correction is not computed and is zero.
NON_LIMBER_ELL_MAX = 1000.0

#: Spacing of the fine grid in :math:`\ln\chi`.  A redshift top hat is not
#: band-limited in :math:`\ln\chi`; at this spacing its transfer functions
#: agree with a direct quadrature to :math:`9\times10^{-7}` of their peak at
#: :math:`\ell = 20` and 300, and the :math:`C_\ell` correction changes by less
#: than :math:`10^{-5}` of :math:`C_\ell` when the spacing is divided by three.
#: Ten times coarser, a transfer function is off by :math:`10^{-2}` at
#: :math:`\ell = 300`.
DLN_CHI_NON_LIMBER = 3.0e-4


def _q(kind: str, ell: float) -> float:
    r"""The FFTLog bias, inside the strip where the kernel's Mellin transform
    converges: :math:`-\ell < q < 2` for :math:`j_\ell`, and
    :math:`2-\ell < q < 4` for :math:`j_\ell''`.

    :math:`q = 1/2` wherever the strip allows it: the output carries a factor
    :math:`k^{-q}`, and a larger :math:`q` amplifies the transform's error at
    small :math:`k`, by :math:`10^{-2}` of the peak at :math:`q = 3/2`.
    """
    if kind == "spherical_dd" and ell < 2.0:
        return 2.5 - ell
    return 0.5


def _fft_size(n: int) -> int:
    r"""The smallest :math:`2^a3^b5^c \ge n`, an FFT-friendly length."""
    best = 1 << int(np.ceil(np.log2(max(n, 2))))
    p2 = 1
    while p2 < best:
        p3 = p2
        while p3 < best:
            p5 = p3
            while p5 < best:
                if p5 >= n:
                    best = p5
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best


def fine_chi_grid(chi, ell_max: float = NON_LIMBER_ELL_MAX,
                  dln_chi: float = DLN_CHI_NON_LIMBER):
    r"""The fine logarithmic grid in :math:`\chi` [Mpc/h], as a NumPy array.

    FFTLog's output wavenumbers are reciprocal to the grid, from
    :math:`1/\chi_{\max}` to :math:`1/\chi_{\min}`, and the transfer
    function of multipole :math:`\ell` peaks at :math:`k \approx
    \ell/\chi`.  So the grid runs from :math:`\chi_{\rm lo}/3\ell_{\max}`
    to :math:`3\chi_{\rm hi}`, with :math:`\chi_{\rm lo}` and
    :math:`\chi_{\rm hi}` the smallest positive and the largest node of
    ``chi``, at the spacing ``dln_chi``, on an FFT-friendly number of nodes.
    ``chi`` must be concrete.
    """
    chi = np.asarray(chi, dtype=float)
    lo = np.min(chi[chi > 0]) / (3.0 * max(float(ell_max), 1.0))
    hi = 3.0 * np.max(chi)
    n = _fft_size(int(np.ceil(np.log(hi / lo) / dln_chi)) + 1)
    return np.exp(np.linspace(np.log(lo), np.log(hi), n))


@lru_cache(maxsize=32)
def _rules(ells: tuple, kind: str, q: float, n: int, delta: float, ln_x0: float):
    r"""FFTLog coefficients for every :math:`\ell` at one bias, stacked:
    ``(y, u, x_fac, y_fac)``.

    The output grid is the reciprocal one with :math:`\ln(k\chi) = 0`,
    :math:`y = e^{-\Delta}/x_{n-1-i}`, for every :math:`\ell` and both kernels,
    rather than the low-ringing offset of
    :func:`~ggah_mod.observables.transforms._fftlog_setup`, which differs from
    one :math:`\ell` to the next.  With one grid, the spectrum is interpolated
    once and the Kaiser term needs no interpolation at all; the kernels vanish
    over the grid's margins, so the transform does not ring.
    ``y`` and ``x_fac`` are ``(n,)``, ``y_fac`` is ``(n,)`` and ``u`` is
    ``(Nell, n//2+1)``.  Built in NumPy and memoised.
    """
    mk = KERNELS[kind]
    m = np.arange(n // 2 + 1, dtype=np.float64)
    z = q + 2j * np.pi * m / (n * delta)
    u = np.stack([mk(float(ell), z) for ell in ells])
    x = np.exp(ln_x0 + delta * np.arange(n))
    y = np.exp(-delta) / x[::-1]
    return (np.ascontiguousarray(y), u, np.ascontiguousarray(x ** (1.0 - q)),
            np.ascontiguousarray(y ** (-q)))


def _grid_params(chi_fine):
    ln = np.log(np.asarray(chi_fine, dtype=float))
    delta = float((ln[-1] - ln[0]) / (ln.size - 1))
    if np.max(np.abs(np.diff(ln) - delta)) > 1e-9 * max(1.0, abs(ln[0]), abs(ln[-1])):
        raise ValueError("the fine chi grid must be logarithmically uniform")
    return ln.size, delta, float(ln[0])


def transfer(ells, chi_fine, weight, kind: str = "spherical"):
    r""":math:`\int{\rm d}\chi\,F(\chi)\,K_\ell(k\chi)` for every :math:`\ell`, on
    FFTLog's grids.

    Parameters
    ----------
    ells : array (Nell,)
        Multipoles, :math:`\ell \ge 1`; static.
    chi_fine : array (n,)
        Logarithmically uniform grid [Mpc/h], from :func:`fine_chi_grid`;
        static.
    weight : array (n,)
        :math:`F(\chi)` on ``chi_fine`` [(Mpc/h)^-1 for a normalised kernel].
    kind : str
        ``"spherical"`` for :math:`K_\ell = j_\ell`, ``"spherical_dd"`` for
        :math:`j_\ell''`.

    Returns
    -------
    (k, T) : arrays (Nell, n)
        Each row's wavenumbers [h/Mpc], the same for every row, and transform.
    """
    ells = tuple(float(e) for e in np.atleast_1d(ells))
    if min(ells) < 1.0:
        raise ValueError(f"the transfer functions are computed for ell >= 1; "
                         f"got {min(ells)}")
    n, delta, ln_x0 = _grid_params(chi_fine)
    weight = jnp.asarray(weight)
    rows_t, order, y = [], [], None
    for q in sorted({_q(kind, e) for e in ells}):
        group = tuple(e for e in ells if _q(kind, e) == q)
        y, u, x_fac, y_fac = _rules(group, kind, q, n, delta, ln_x0)
        spec = jnp.fft.rfft(weight * x_fac)                         # (m,)
        g = jnp.fft.hfft(spec[None, :] * u, n=n, axis=-1) / n      # (Ng, n)
        rows_t.append(jnp.asarray(y_fac) * g)
        order.extend(i for i, e in enumerate(ells) if _q(kind, e) == q)
    t = jnp.concatenate(rows_t)
    back = np.argsort(np.asarray(order))
    return jnp.broadcast_to(jnp.asarray(y), t.shape), t[back]


def _on_fine(kernel, values, chi_fine):
    r"""Projection-grid values carried onto ``chi_fine``, zero outside the
    kernel's support, linearly."""
    chi = jnp.asarray(kernel.chi)
    return jnp.interp(jnp.asarray(chi_fine), chi, jnp.asarray(values),
                      left=0.0, right=0.0)


def _check_kernel(kernel):
    kind = getattr(kernel, "kind", "generic")
    if kind != "number_counts":
        raise ValueError(
            f"the non-Limber correction is implemented for number-counts "
            f"kernels, and {kernel.name!r} is of kind {kind!r}.  Lensing kernels "
            f"are broad, so the Limber error is small at the multipoles a "
            f"survey uses, and they carry no redshift-space distortion.")


def _transfers(ells, chi_fine, kernel, b, d, f):
    """``(k, Delta)`` of one tracer, Kaiser term included when ``f`` is given."""
    w = _on_fine(kernel, kernel.w, chi_fine)
    dd = _on_fine(kernel, d, chi_fine)
    k, dens = transfer(ells, chi_fine, w * dd * _on_fine(kernel, b, chi_fine))
    if f is None:
        return k, dens
    _, rsd = transfer(ells, chi_fine, w * dd * _on_fine(kernel, f, chi_fine),
                      kind="spherical_dd")
    return k, dens - rsd                    # one grid for both kernels


def _p_on(k_query, k, p_lin):
    log_p = _safe_log(jnp.asarray(p_lin))
    return jnp.exp(_log_interp_with_tail(jnp.log(k_query), jnp.log(jnp.asarray(k)),
                                         log_p, slope_cap=-3.0))


def c_ell_linear_nonlimber(ell, k, p_lin, kern_a, kern_b, *, b_a, b_b, d,
                           f=None, chi_grid=None):
    r""":math:`C_\ell^{\rm NL}` of the linear two-halo term, shape ``(Nell,)``.

    Parameters
    ----------
    ell : array (Nell,)
        Multipoles, :math:`\ell \ge 1`; static.
    k, p_lin : array (Nk,)
        Linear spectrum at the reference redshift [h/Mpc, (Mpc/h)^3].
    kern_a, kern_b : RadialKernel
        Number-counts kernels on one projection grid.
    b_a, b_b, d : array (Nz,)
        Large-scale bias of each tracer and growth relative to the reference
        redshift, on the projection grid.
    f : array (Nz,), optional
        Growth rate on the projection grid; ``None`` leaves out the Kaiser
        term.
    chi_grid : array, optional
        The fine grid of :func:`fine_chi_grid`; built from ``kern_a.chi`` when
        not given, which then has to be concrete.
    """
    for kern in (kern_a, kern_b):
        _check_kernel(kern)
    ell = np.atleast_1d(np.asarray(ell, dtype=float))
    chi_fine = (fine_chi_grid(kern_a.chi, ell_max=float(np.max(ell)))
                if chi_grid is None else np.asarray(chi_grid))
    k_a, t_a = _transfers(ell, chi_fine, kern_a, b_a, d, f)
    if kern_b is kern_a and b_b is b_a:
        t_b = t_a
    else:
        _, t_b = _transfers(ell, chi_fine, kern_b, b_b, d, f)
    k0 = k_a[0]                             # one grid for every multipole
    integrand = (k0 ** 3 * _p_on(k0, k, p_lin))[None, :] * t_a * t_b
    return 2.0 / jnp.pi * jnp.trapezoid(integrand, jnp.log(k0), axis=-1)


def c_ell_linear_limber(ell, k, p_lin, kern_a, kern_b, *, b_a, b_b, d,
                        chi_grid=None):
    r""":math:`C_\ell^{\rm L}` of the linear two-halo term on the fine grid,
    shape ``(Nell,)``, the term :func:`c_ell_linear_nonlimber` replaces."""
    ell = np.atleast_1d(np.asarray(ell, dtype=float))
    chi_fine = (fine_chi_grid(kern_a.chi, ell_max=float(np.max(ell)))
                if chi_grid is None else np.asarray(chi_grid))
    chi_fine = _within_kernels(chi_fine, kern_a, kern_b)
    chi = jnp.asarray(chi_fine)
    amp = (_on_fine(kern_a, kern_a.w * b_a, chi_fine)
           * _on_fine(kern_b, kern_b.w * b_b, chi_fine)
           * _on_fine(kern_a, d, chi_fine) ** 2)
    kq = (jnp.asarray(ell)[:, None] + 0.5) / chi[None, :]
    integrand = amp[None, :] * _p_on(kq, k, p_lin) / chi[None, :]   # d chi = chi d ln chi
    return jnp.trapezoid(integrand, jnp.log(chi), axis=-1)


def _within_kernels(chi_fine, kern_a, kern_b):
    r"""The nodes of ``chi_fine`` inside the two kernels' grids, where the
    Limber integrand can be non-zero; all of them when a grid is traced."""
    try:
        lo = max(float(np.min(np.asarray(k.chi))) for k in (kern_a, kern_b))
        hi = min(float(np.max(np.asarray(k.chi))) for k in (kern_a, kern_b))
    except (TypeError, jax.errors.TracerArrayConversionError,
            jax.errors.ConcretizationTypeError):
        return chi_fine
    keep = (chi_fine >= lo) & (chi_fine <= hi)
    i0, i1 = np.flatnonzero(keep)[[0, -1]]
    return chi_fine[max(i0 - 1, 0): i1 + 2]


def non_limber_correction(ell, k, p_lin, kern_a, kern_b, *, b_a, b_b, d,
                          f=None, ell_max: float = NON_LIMBER_ELL_MAX,
                          chi_grid=None):
    r""":math:`C_\ell^{\rm NL} - C_\ell^{\rm L}`, zero above ``ell_max``,
    shape ``(Nell,)``.

    The parameters are those of :func:`c_ell_linear_nonlimber`; ``ell_max`` is
    static.  Add the result to :func:`~ggah_mod.observables.limber.c_ell` of
    the same pair.
    """
    ell = np.atleast_1d(np.asarray(ell, dtype=float))
    keep = ell <= float(ell_max)
    out = jnp.zeros(ell.shape)
    if not np.any(keep):
        return out
    sub = ell[keep]
    chi_fine = (fine_chi_grid(kern_a.chi, ell_max=float(np.max(sub)))
                if chi_grid is None else np.asarray(chi_grid))
    nl = c_ell_linear_nonlimber(sub, k, p_lin, kern_a, kern_b, b_a=b_a, b_b=b_b,
                                d=d, f=f, chi_grid=chi_fine)
    lim = c_ell_linear_limber(sub, k, p_lin, kern_a, kern_b, b_a=b_a, b_b=b_b,
                              d=d, chi_grid=chi_fine)
    return out.at[np.flatnonzero(keep)].set(nl - lim)
