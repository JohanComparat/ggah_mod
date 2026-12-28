"""The slopes in redshift of the closure's couplings (``EnergeticsParams.eps_sn_zslope``,
``log10_eps_agn_p_zslope``)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors import energetics as E
from ggah_mod.sectors.matter import cosmic_baryon_fraction

F_B = float(cosmic_baryon_fraction(PLANCK18))
M = jnp.logspace(11.0, 15.0, 17)                 # M_200m [Msun/h], the default definition
LOG2 = float(np.log10(2.0))


def _inputs(m):
    m_star = 0.02 * m * (m / 1e12) ** -0.4
    m_bh = 1e-3 * m_star / PLANCK18.h
    return m_star, m_bh


def _retained(params, z):
    m_star, m_bh = _inputs(M)
    return np.asarray(E.f_retained_energy(M, z, PLANCK18, m_star, F_B, m_bh=m_bh,
                                          params=params, mdef="200m"))


def test_defaults_are_zero_and_return_the_value_itself():
    p = E.EnergeticsParams()
    assert p.eps_sn_zslope == 0.0 and p.log10_eps_agn_p_zslope == 0.0
    assert E.coupling_at_redshift(0.0286, 0.0, 1.0, "eps_sn") == 0.0286
    for name in ("eps_sn_zslope", "log10_eps_agn_p_zslope"):
        assert E.EnergeticsParams._PARAMS[name].bounds == (-3.0, 3.0)


@pytest.mark.parametrize("z", [0.0, 1.0])
def test_the_closure_is_unchanged_at_zero_slope(z):
    ref = _retained(E.EnergeticsParams(), z)
    out = _retained(E.EnergeticsParams(eps_sn_zslope=0.0, log10_eps_agn_p_zslope=0.0), z)
    np.testing.assert_array_equal(out, ref)


def test_a_slope_changes_nothing_at_z0():
    ref = _retained(E.EnergeticsParams(), 0.0)
    out = _retained(E.EnergeticsParams(eps_sn_zslope=-0.5, log10_eps_agn_p_zslope=0.7), 0.0)
    np.testing.assert_allclose(out, ref, rtol=1e-14, atol=0.0)


def test_the_supernova_slope_is_the_coupling_moved_at_z():
    """At z = 1 a slope s equals eps_sn + s log10 2 with no slope."""
    p = E.EnergeticsParams(eps_sn=0.1)
    out = _retained(p.replace(eps_sn_zslope=-0.2), 1.0)
    ref = _retained(p.replace(eps_sn=0.1 - 0.2 * LOG2), 1.0)
    np.testing.assert_allclose(out, ref, rtol=1e-13)
    assert not np.allclose(out, _retained(p, 1.0), rtol=1e-6)


def test_the_agn_slope_is_the_coupling_moved_at_z():
    p = E.EnergeticsParams()
    out = _retained(p.replace(log10_eps_agn_p_zslope=0.6), 1.0)
    ref = _retained(p.replace(log10_eps_agn_p=p.log10_eps_agn_p + 0.6 * LOG2), 1.0)
    np.testing.assert_allclose(out, ref, rtol=1e-13)
    assert not np.allclose(out, _retained(p, 1.0), rtol=1e-6)


def test_the_slope_is_held_in_the_box():
    """eps_sn cannot go below zero: a steep negative slope at z = 2 is eps_sn = 0."""
    p = E.EnergeticsParams(eps_sn=0.1)
    out = _retained(p.replace(eps_sn_zslope=-3.0), 2.0)
    ref = _retained(p.replace(eps_sn=0.0), 2.0)
    np.testing.assert_allclose(out, ref, rtol=1e-13)


def test_the_slopes_are_differentiable():
    m_star, m_bh = _inputs(M)

    def total(s_sn, s_agn):
        p = E.EnergeticsParams(eps_sn=0.1).replace(eps_sn_zslope=s_sn,
                                                   log10_eps_agn_p_zslope=s_agn)
        return jnp.sum(E.f_retained_energy(M, 1.0, PLANCK18, m_star, F_B, m_bh=m_bh,
                                           params=p, mdef="200m"))
    g = jax.grad(total, argnums=(0, 1))(-0.3, 0.4)
    assert all(np.isfinite(float(x)) and float(x) != 0.0 for x in g)
