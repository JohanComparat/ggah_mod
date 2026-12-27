"""The ejection radius as a function of halo mass (``EnergeticsParams.eta_ej_mslope``)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors import energetics as E
from ggah_mod.sectors.matter import cosmic_baryon_fraction

F_B = float(cosmic_baryon_fraction(PLANCK18))
M = jnp.logspace(11.0, 15.0, 17)                 # M_200m [Msun/h], the default definition


def _inputs(m):
    m_star = 0.02 * m * (m / 1e12) ** -0.4
    m_bh = 1e-3 * m_star / PLANCK18.h
    return m_star, m_bh


def _retained(params):
    m_star, m_bh = _inputs(M)
    return E.f_retained_energy(M, 0.0, PLANCK18, m_star, F_B, m_bh=m_bh, params=params,
                               mdef="200m")


def test_zero_slope_returns_the_radius_itself():
    """At the default the radius is the float, not an array equal to it."""
    assert E.eta_ej_of_mass(M, 2.3) == 2.3
    assert E.eta_ej_of_mass(M, 2.3, 0.0) == 2.3
    assert E.EnergeticsParams().eta_ej_mslope == 0.0


def test_the_form_and_its_pivot():
    eta = np.asarray(E.eta_ej_of_mass(M, 2.5, -0.5))
    x = np.asarray(M) / 1e13
    np.testing.assert_allclose(eta, 1.0 + 1.5 * x ** -0.5, rtol=1e-14)
    assert eta[np.argmin(np.abs(np.log10(np.asarray(M)) - 13.0))] == pytest.approx(2.5, rel=1e-14)
    assert np.all(eta > 1.0)


def test_the_closure_is_unchanged_at_zero_slope():
    ref = np.asarray(_retained(E.EnergeticsParams()))
    out = np.asarray(_retained(E.EnergeticsParams(eta_ej_mslope=0.0)))
    np.testing.assert_array_equal(out, ref)


def test_a_slope_moves_the_retained_gas_away_from_the_pivot_only():
    """Below the pivot a negative slope puts the gas further out, so expelling it costs
    more and more gas stays; at the pivot nothing changes."""
    p0 = E.EnergeticsParams(eta_ej=2.0)
    ref = np.asarray(_retained(p0))
    out = np.asarray(_retained(p0.replace(eta_ej_mslope=-0.5)))
    lm = np.log10(np.asarray(M))
    assert out[lm == 13.0] == pytest.approx(ref[lm == 13.0], rel=1e-12)
    below = (lm < 12.9) & (ref < F_B * 0.99)
    assert np.all(out[below] >= ref[below])
    assert np.any(out[below] > ref[below] * (1.0 + 1e-6))


def test_the_slope_is_differentiable():
    m_star, m_bh = _inputs(M)

    def total(s):
        p = E.EnergeticsParams(eta_ej=2.0).replace(eta_ej_mslope=s)
        return jnp.sum(E.f_retained_energy(M, 0.0, PLANCK18, m_star, F_B, m_bh=m_bh,
                                           params=p, mdef="200m"))
    g = jax.grad(total)(-0.3)
    assert np.isfinite(float(g)) and float(g) != 0.0


def test_the_field_radius_and_the_ejecta_split(stub_field):
    """``eta_ej_field`` is the float at zero slope and an array otherwise; the ejecta
    sector, which draws one radius, refuses a closure whose radius depends on mass."""
    from ggah_mod import DIFFERENTIABLE
    from ggah_mod.sectors import HotGasDPM
    from ggah_mod.sectors.ejecta import EjectaSector
    from ggah_mod.sectors.gas import DpmParams

    assert E.eta_ej_field(stub_field, E.EnergeticsParams(eta_ej=3.0)) == 3.0
    eta = E.eta_ej_field(stub_field, E.EnergeticsParams(eta_ej=3.0, eta_ej_mslope=0.4))
    assert np.shape(eta) == np.shape(stub_field.m)
    gas = HotGasDPM(backend=DIFFERENTIABLE, feedback="closure",
                    energetics=E.EnergeticsParams(eta_ej_mslope=0.4))
    with pytest.raises(NotImplementedError, match="eta_ej_mslope"):
        EjectaSector.split_from_gas(stub_field, gas, DpmParams())
