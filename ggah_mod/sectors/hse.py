r"""Heated hot gas in hydrostatic equilibrium: feedback heat as an entropy excess.

This module takes the hot-gas fraction the energy closure leaves in a halo and
the heat :math:`E_{\rm th}` kept by that gas
(:class:`~ggah_mod.sectors.budget.BudgetTerms`), and returns the gas density,
pressure, temperature and entropy within :math:`R_\Delta`.
The entropy is a gravitational baseline plus an excess, and the pressure
balances the gravity of the halo's NFW mass:

.. math::

    K(r) &= \frac{kT}{n_e^{2/3}} = K_{\rm grav}(r)
            \left(\frac{f_{\rm gas}}{f_b}\right)^{-a_K}
            + \Delta K_0 \left(\frac{r}{R_\Delta}\right)^{a_{\rm dep}},
    \qquad K_{\rm grav} = 1.32\,K_{200}\left(\frac{r}{R_{200}}\right)^{1.1}, \\
    \frac{dP_{\rm tot}}{dr} &= -\rho_g\frac{GM(<r)}{r^2},
    \qquad P_e = K n_e^{5/3},
    \qquad \frac{\mu_e}{\mu} P_e = (1-\alpha_{\rm nt})\,P_{\rm tot}.

With :math:`\mathcal{P} = P_e/(1-\alpha_{\rm nt})` the hydrostatic equation is
separable and one cumulative integral solves it:

.. math::

    \mathcal{P}(r)^{2/5} = \mathcal{P}_b^{2/5} + \frac{2}{5}\int_r^{R_\Delta}
        \left[\frac{1-\alpha_{\rm nt}}{K}\right]^{3/5}
        \frac{\mu m_p\,GM(<r')}{r'^2}\,dr'.

Two conditions fix the two constants of each halo.
The boundary pressure :math:`\mathcal{P}_b` sets the gas mass within
:math:`R_\Delta` to the closure's, and the entropy excess :math:`\Delta K_0`
holds the heat:

.. math::

    E_{\rm th} = \int_0^{R_\Delta}\frac{3}{2}\frac{\mu_e}{\mu}\,P_e\,
                 \frac{\Delta K}{K}\,4\pi r^2\,dr.

:math:`K_{\rm grav}` is the baseline of Voit, Kay & Bryan (2005, MNRAS 364,
909), with :math:`K_{200}` at :math:`f_{\rm gas} = f_b` in the critical
overdensity 200.

**Depletion.** Gas at fixed entropy cannot be thinned below the mass the
hydrostatic solution holds at zero boundary pressure, about :math:`0.09 M` for
a :math:`10^{13}\,h^{-1}M_\odot` halo, while the closure leaves
:math:`0.07 M`: at :math:`a_K = 0` the baseline has no solution in groups.
The default :math:`a_K = 2/3` is the relation of Pratt et al. (2010, A&A 511,
A85) between entropy and gas fraction.
It scales the density and the pressure of the unheated gas together, so
ejection leaves its temperature unchanged, as the shared amplitude of
:meth:`~ggah_mod.sectors.gas.HotGasDPM.amplitude_from_budget` does.

**In the gas sector.** ``HotGasDPM(feedback="closure",
budget=ChannelBudget(...), hse=HydrostaticGas())`` multiplies the fitted
profiles by the heated solution over the unheated one at the same gas mass.
The fitted profiles keep their calibration, and at ``f_th = 0`` both ratios are
exactly one.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..cosmology import constants as C
from ..cosmology.background import hubble_e
from ..halos.mass_definitions import parse_mass_def, translate_mass
from ..halos.profiles import g_nfw
from ..numerics import invert_monotone
from .energetics import C2_KMS2, G_MPC_KMS2_MSUN
from .gas import (MU_E, M_PROTON_G, M_SUN_G, _NE_INTEGRAL_TO_MSUN_H,
                  ShapedAmplitude)
from .params import Flat, Gaussian, Param, SectorParams, sector_params

__all__ = ["HseParams", "HseProfiles", "HydrostaticGas", "hot_fraction",
           "k_gravitational", "solve_hse", "MU_GAS"]

#: Mean molecular weight per particle of the plasma with :data:`~ggah_mod.sectors.gas.MU_E`:
#: :math:`X = 2/\mu_e - 1` and :math:`\mu = 4/(5X+3)`, 0.59.
MU_GAS = 4.0 / (5.0 * (2.0 / MU_E - 1.0) + 3.0)
#: Proton rest energy [keV].  CODATA 2018.
_MP_C2_KEV = 938272.08816
#: Critical density today [g cm^-3 h^-2], one pre-folded float so that single
#: precision holds it.
_RHO_CRIT0_CGS = C.RHO_CRIT0 * M_SUN_G / C.MPC_CM ** 3

#: Inner edge of the radial grid, in units of :math:`R_\Delta`.  The gas mass
#: inside it is below 1e-6 of the halo's.
_X_MIN = 1e-3
#: Brackets of the two root searches: :math:`\ln\mathcal P_b` in units of the
#: pressure scale, and :math:`\ln(1+\Delta K_0/K_{\rm grav}(R_\Delta))`.
_LN_PB = (-40.0, 30.0)
_U_MAX = 14.0


@sector_params
class HseParams(SectorParams):
    r"""The entropy baseline, the deposition of heat, and non-thermal support."""

    k_norm: float = 1.32
    k_slope: float = 1.1
    k_depletion: float = 2.0 / 3.0
    a_dep: float = 0.0
    alpha_nt: float = 0.0
    n_nt: float = 0.8
    log10_m_shock: float = 11.75
    w_shock: float = 0.3

    _PARAMS = {
        "k_norm": Param(
            1.32, (0.5, 3.0), Gaussian(1.32, 0.1), "",
            "the entropy baseline at R_200c in units of K_200: 1.32 in the "
            "non-radiative SPH simulations of Voit, Kay & Bryan (2005), 1.41 "
            "in their AMR runs, whose difference is the prior's width",
            "prior"),
        "k_slope": Param(
            1.1, (0.5, 2.0), Gaussian(1.1, 0.1), "",
            "logarithmic slope of the entropy baseline (Voit, Kay & Bryan "
            "2005). Below 0.5 the atmosphere is close to isentropic, above "
            "2 it is steeper than any simulated halo", "physical"),
        "k_depletion": Param(
            2.0 / 3.0, (0.0, 1.5), Gaussian(2.0 / 3.0, 0.2), "",
            "a_K, the power of f_b/f_gas that raises the baseline when gas is "
            "ejected. 2/3 (Pratt et al. 2010) leaves the temperature "
            "unchanged; zero keeps the entropy of the undepleted halo and has "
            "no hydrostatic solution at the closure's gas fractions of groups",
            "physical"),
        "a_dep": Param(
            0.0, (-1.0, 1.1), Flat(), "",
            "radial power of the entropy excess, (r/R_Delta)^a_dep. Zero is a "
            "uniform entropy floor; -1 puts the heat in the core, and 1.1 "
            "makes the excess proportional to the baseline", "physical"),
        "alpha_nt": Param(
            0.0, (0.0, 0.6), Flat(), "",
            "non-thermal share of the total pressure at R_Delta. Zero is "
            "thermal support only. Shaw et al. (2010, Sect. 2.2.5) find "
            "0.18 +- 0.06 at R_500c at z = 0, which their radial power "
            "makes about 0.25 at R_200c", "physical"),
        "n_nt": Param(
            0.8, (0.0, 2.0), Flat(), "",
            "radial power of the non-thermal share, alpha_nt (r/R_Delta)^n_nt: "
            "0.8 +- 0.25 (Shaw et al. 2010, Eq. 16)", "physical"),
        "log10_m_shock": Param(
            11.75, (11.0, 12.5), Gaussian(11.75, 0.25), "log10(Msun)",
            "halo mass above which the accretion shock is stable, 10^11.5 to "
            "10^12 Msun (Birnboim & Dekel 2003; Dekel & Birnboim 2006). Read "
            "by hot_fraction only", "prior"),
        "w_shock": Param(
            0.3, (0.05, 1.0), Flat(), "dex",
            "half-width of that transition in log10 mass. Read by "
            "hot_fraction only", "physical"),
    }


class HseProfiles(NamedTuple):
    r"""The hydrostatic solution of each halo: radial profiles are ``(NM, Nx)``."""

    #: :math:`r/R_\Delta`, shape ``(Nx,)``.
    x: jnp.ndarray
    n_e: jnp.ndarray            #: [cm^-3]
    p_e: jnp.ndarray            #: electron pressure [keV cm^-3]
    kt: jnp.ndarray             #: [keV]
    k: jnp.ndarray              #: entropy [keV cm^2]
    #: The entropy excess at :math:`R_\Delta` [keV cm^2].
    delta_k0: jnp.ndarray
    #: :math:`\mathcal P_b` [keV cm^-3], the pressure at :math:`R_\Delta`
    #: before the non-thermal share is taken off.
    p_b: jnp.ndarray
    #: Gas mass and thermal energy within :math:`R_\Delta`, over the halo mass
    #: (dimensionless) and in Msun/h (km/s)^2.
    f_gas: jnp.ndarray
    e_thermal: jnp.ndarray
    #: The heat the excess holds [Msun/h (km/s)^2].
    e_th: jnp.ndarray


def hot_fraction(m, cosmo, p: HseParams = None):
    r"""Share of accreting gas shock-heated to the virial temperature.

    :math:`f_{\rm hot} = \frac12[1 + \tanh((\lg M - \lg M_{\rm shock})/w_s)]`,
    with ``m`` in Msun/h and :math:`M_{\rm shock}` in Msun.
    A diagnostic: no prediction of the gas sector reads it.
    """
    p = HseParams() if p is None else p
    lg = jnp.log10(jnp.asarray(m) / cosmo.h)
    return 0.5 * (1.0 + jnp.tanh((lg - p.log10_m_shock) / p.w_shock))


def k_gravitational(r, m, z, cosmo, conc, f_b, p: HseParams = None, mdef=None):
    r"""The entropy of gas heated by gravity alone [keV cm^2], ``(NM, n)``.

    :math:`K_{\rm grav} = 1.32\,K_{200}(r/R_{200})^{1.1}` (Voit, Kay & Bryan
    2005), with :math:`kT_{200} = \mu m_p GM_{200}/(2R_{200})` and
    :math:`n_{e,200} = 200 f_b\rho_c(z)/(\mu_e m_p)`.

    Parameters
    ----------
    r : array (NM, n)
        Comoving radius [Mpc/h].
    m, conc : array (NM,)
        Halo mass [Msun/h] and NFW concentration in ``mdef``, from which the
        mass and radius at 200c follow.
    f_b : float
        Cosmic baryon fraction.
    """
    p = HseParams() if p is None else p
    if mdef is None:
        from ..backend import ACCURATE
        mdef = ACCURATE.mdef
    m200, r200, _ = translate_mass(m, conc, mdef, "200c", z, cosmo)
    m200, r200 = jnp.atleast_1d(m200), jnp.atleast_1d(r200)
    kt200 = (0.5 * MU_GAS * _MP_C2_KEV / C2_KMS2
             * G_MPC_KMS2_MSUN * m200 * (1.0 + z) / r200)
    n200 = (200.0 * f_b * _RHO_CRIT0_CGS / (MU_E * M_PROTON_G)
            * cosmo.h ** 2 * hubble_e(z, cosmo) ** 2)
    k200 = kt200 / n200 ** (2.0 / 3.0)
    return (p.k_norm * k200[:, None]
            * (jnp.asarray(r) / r200[:, None]) ** p.k_slope)


def _setup(m, z, cosmo, conc, f_gas, f_b, p, mdef, n_x):
    """The per-halo arrays the solution is built from, as one tuple."""
    ln_x = jnp.linspace(jnp.log(_X_MIN), 0.0, n_x)
    x = jnp.exp(ln_x)
    r = parse_mass_def(mdef).radius(m, z, cosmo)[:, None] * x
    kb = (k_gravitational(r, m, z, cosmo, conc, f_b, p, mdef)
          * ((f_gas / f_b) ** (-p.k_depletion))[:, None])
    m_r = m[:, None] * g_nfw(conc[:, None] * x) / g_nfw(conc)[:, None]
    w = (MU_GAS * _MP_C2_KEV / C2_KMS2
         * G_MPC_KMS2_MSUN * m_r * (1.0 + z) / r)          # keV
    alpha = p.alpha_nt * x ** p.n_nt
    vol = (4.0 * jnp.pi * _NE_INTEGRAL_TO_MSUN_H * r ** 3
           / (cosmo.h ** 2 * (1.0 + z) ** 3) / m[:, None])
    # A pressure scale per halo: the gas at K(R_Delta) and at the mean density
    # of its own mass.
    n_mean = f_gas * 3.0 / vol[:, -1]
    p_scale = kb[:, -1] * n_mean ** (5.0 / 3.0)
    return x, ln_x[1] - ln_x[0], kb, x ** p.a_dep, w, alpha, vol, p_scale


def _trapz(y, dl):
    return dl * jnp.sum(0.5 * (y[:, 1:] + y[:, :-1]), axis=-1)


def _entropy(s, u):
    _, _, kb, g, *_ = s
    dk0 = kb[:, -1] * jnp.expm1(u)
    return kb + dk0[:, None] * g, dk0


def _gravity_integral(s, u):
    r""":math:`\frac25\int_r^{R_\Delta}[(1-\alpha)/K]^{3/5}(W/r)\,dr`."""
    _, dl, _, _, w, alpha, _, _ = s
    k, _ = _entropy(s, u)
    f = ((1.0 - alpha) / k) ** 0.6 * w
    seg = 0.5 * (f[:, 1:] + f[:, :-1]) * dl
    cum = jnp.cumsum(seg[:, ::-1], axis=-1)[:, ::-1]
    return 0.4 * jnp.concatenate([cum, jnp.zeros_like(cum[:, :1])], axis=-1)


def _gas(s, u, y, integral):
    """``(n_e, P_e, K)`` at boundary pressure ``p_scale e^y``."""
    _, _, _, _, _, alpha, _, p_scale = s
    k, _ = _entropy(s, u)
    q = ((p_scale * jnp.exp(y)) ** 0.4)[:, None] + integral
    p_e = q ** 2.5 * (1.0 - alpha)
    return (p_e / k) ** 0.6, p_e, k


def _bisect(f, lo, hi, n):
    """The root of an increasing ``f``, elementwise, with no gradient: ``f``
    is built on stopped inputs, and :func:`_newton` supplies the derivative."""
    return jax.lax.stop_gradient(invert_monotone(f, jnp.zeros_like(lo), lo,
                                                 hi, n))


def _newton(f, x0):
    """One Newton step: the derivative the bisection lacks (implicit function)."""
    df = jax.lax.stop_gradient(jax.grad(lambda v: jnp.sum(f(v)))(x0))
    safe = jnp.where(jnp.abs(df) > 1e-12, df, 1.0)
    return x0 - jnp.where(jnp.abs(df) > 1e-12, f(x0) / safe, 0.0)


def _boundary(s, u, ln_f, n_bisect):
    r"""The :math:`y` at which the gas holds its mass, for an excess ``u``."""
    _, dl, _, _, _, _, vol, _ = s

    def resid(s_, u_, ln_f_, integral):
        return lambda y: jnp.log(
            _trapz(_gas(s_, u_, y, integral)[0] * s_[6], dl)) - ln_f_

    st = jax.lax.stop_gradient((s, u, ln_f))
    f0 = resid(*st, _gravity_integral(st[0], st[1]))
    shape = jnp.shape(ln_f)
    y0 = _bisect(f0, jnp.full(shape, _LN_PB[0]), jnp.full(shape, _LN_PB[1]),
                 n_bisect)
    return _newton(resid(s, u, ln_f, _gravity_integral(s, u)), y0)


def _heat(s, u, y):
    r""":math:`\frac{3}{2}\frac{\mu_e}{\mu}\int P_e\,(\Delta K/K)\,dV` over the
    halo mass [(km/s)^2], and the thermal energy in the same unit."""
    _, dl, kb, _, _, _, vol, _ = s
    _, p_e, k = _gas(s, u, y, _gravity_integral(s, u))
    c = 1.5 / MU_GAS * C2_KMS2 / _MP_C2_KEV
    return (c * _trapz(p_e * (k - kb) / k * vol, dl),
            c * _trapz(p_e * vol, dl))


def _profiles(s, u, y, m):
    x, dl, _, _, _, _, vol, p_scale = s
    n_e, p_e, k = _gas(s, u, y, _gravity_integral(s, u))
    heat, thermal = _heat(s, u, y)
    return HseProfiles(x=x, n_e=n_e, p_e=p_e, kt=p_e / n_e, k=k,
                       delta_k0=_entropy(s, u)[1], p_b=p_scale * jnp.exp(y),
                       f_gas=_trapz(n_e * vol, dl), e_thermal=thermal * m,
                       e_th=heat * m)


def solve_hse(m, z, cosmo, conc, f_gas, f_b, e_th=None, p: HseParams = None,
              mdef=None, n_x: int = 192, n_bisect: int = 48) -> HseProfiles:
    r"""The hydrostatic gas of each halo at a given gas mass and heat.

    Parameters
    ----------
    m, conc : array (NM,)
        Halo mass [Msun/h] and NFW concentration in ``mdef`` (the accurate
        flavour's when ``None``).
    f_gas : array (NM,)
        Hot-gas mass within :math:`R_\Delta` over ``m``, positive.
    f_b : float
        Cosmic baryon fraction.
    e_th : array (NM,), optional
        Heat kept by the gas [Msun/h (km/s)^2]; ``None`` or zero is unheated.
    n_x, n_bisect : int
        Radial nodes, log-spaced, and bisections of each root search.

    Notes
    -----
    Each root is bracketed under ``stop_gradient`` and followed by one Newton
    step, whose derivative is the implicit-function one.
    A gas fraction below the one held at zero boundary pressure has no
    solution, which the default ``k_depletion`` never reaches at the shipped
    concentrations: the returned ``f_gas`` then exceeds the one asked for.
    """
    p = HseParams() if p is None else p
    if mdef is None:
        from ..backend import ACCURATE
        mdef = ACCURATE.mdef
    m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
    conc = jnp.broadcast_to(jnp.asarray(conc, dtype=float), m.shape)
    f_gas = jnp.broadcast_to(jnp.asarray(f_gas, dtype=float), m.shape)
    s = _setup(m, z, cosmo, conc, f_gas, f_b, p, mdef, n_x)
    ln_f = jnp.log(f_gas)
    u = jnp.zeros_like(m)
    if e_th is not None:
        target = jnp.broadcast_to(jnp.asarray(e_th, dtype=float), m.shape) / m

        def resid(s_, ln_f_, target_):
            # The residual is the heat itself, not its log: zero heat is a
            # root at u = 0 with a finite derivative there.
            return lambda v: (_heat(s_, v, _boundary(s_, v, ln_f_, n_bisect))[0]
                              - target_)

        f0 = resid(*jax.lax.stop_gradient((s, ln_f, target)))
        u0 = _bisect(f0, jnp.zeros_like(m), jnp.full(m.shape, _U_MAX), n_bisect)
        # Zero heat returns u = 0 itself, so the null setting is exact.
        u0 = jnp.where(jax.lax.stop_gradient(target) > 0.0, u0, 0.0)
        u = _newton(resid(s, ln_f, target), u0)
    return _profiles(s, u, _boundary(s, u, ln_f, n_bisect), m)


class HydrostaticGas:
    r"""The thermalisation of feedback heat, a peer of
    :class:`~ggah_mod.sectors.gas.HotGasDPM`.

    ``HotGasDPM(feedback="closure", budget=ChannelBudget(...),
    hse=HydrostaticGas())`` heats the fitted profiles by the budget's
    :math:`E_{\rm th}`.

    Parameters
    ----------
    params : HseParams
    n_x, n_bisect : int
        As :func:`solve_hse`.
    """

    def __init__(self, params: HseParams = None, *, n_x: int = 192,
                 n_bisect: int = 48):
        self.params = HseParams() if params is None else params
        self.n_x, self.n_bisect = int(n_x), int(n_bisect)

    def profiles(self, field, f_gas, e_th=None) -> HseProfiles:
        """:func:`solve_hse` on a halo field."""
        from .matter import cosmic_baryon_fraction
        return solve_hse(field.m, field.z, field.cosmo, field.conc, f_gas,
                         cosmic_baryon_fraction(field.cosmo), e_th,
                         self.params, field.mdef, self.n_x, self.n_bisect)

    def amplitude(self, field, a, f_gas, e_th) -> ShapedAmplitude:
        r"""``a`` with the heated-over-unheated shapes of the two profiles."""
        hot = self.profiles(field, f_gas, e_th)
        ref = self.profiles(field, f_gas)
        return ShapedAmplitude(
            a=a, ln_x=jnp.log(hot.x), lg_n=jnp.log10(hot.n_e / ref.n_e),
            lg_p=jnp.log10(hot.p_e / ref.p_e),
            r_delta=parse_mass_def(field.mdef).radius(field.m, field.z,
                                                      field.cosmo))
