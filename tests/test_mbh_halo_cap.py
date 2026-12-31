r"""``AgnParams.log10_mbh_mh_dmax``: the halo term of a central's black hole, bounded.

The contract: zero is the unbounded term bit for bit; a bound D > 0 keeps
the term below D at every halo mass and leaves it unchanged where it is small; the
mean black-hole mass of cluster haloes falls with it; the gradient is finite under jit,
also at a traced D of zero.  The default is the run-165a2 bound, 2 dex (the top of its box), so the
unbounded model is ``UNBOUND``, the defaults with D = 0.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod.sectors import AgnParams
from ggah_mod.sectors.agn import _mbh_halo_term
from ggah_mod.sectors.galaxies import galaxy_defaults

import _stage9_outputs as S9

#: the AGN defaults without the bound
UNBOUND = AgnParams(log10_mbh_mh_dmax=0.0)


@pytest.fixture(scope="module")
def chain():
    return S9.setup()


def _term(field, agn, p, gp):
    lgm = jnp.log10(field.m)
    kw = dict(h=field.cosmo.h, z=field.z)
    mean = agn.mean_log10_mbh(lgm, p, gp, **kw, field=field)
    base = agn.mean_log10_mbh(lgm, dataclasses.replace(p, log10_mbh_mh_slope=0.0), gp, **kw, field=field)
    return np.asarray(mean - base), np.asarray(lgm)


def test_zero_is_the_unbounded_term_bit_for_bit(chain):
    field, s = chain
    agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
    p = UNBOUND
    assert AgnParams().log10_mbh_mh_dmax == 2.0
    off = agn.central_halo_offset(field, gp)
    np.testing.assert_array_equal(_mbh_halo_term(p, off), p.log10_mbh_mh_slope * off)
    lgm = jnp.log10(field.m)
    kw = dict(h=field.cosmo.h, z=field.z)
    np.testing.assert_array_equal(
        agn.mean_log10_mbh(lgm, p, gp, **kw, field=field),
        agn._mbh(agn.log10_mstar(lgm, gp, **kw), p, field.z) + p.log10_mbh_mh_slope * off)


@pytest.mark.parametrize("d", [0.5, 1.0])
def test_a_bound_holds_everywhere_and_keeps_small_terms(chain, d):
    field, s = chain
    agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
    free, lgm = _term(field, agn, UNBOUND, gp)
    cap, _ = _term(field, agn, AgnParams(log10_mbh_mh_dmax=d), gp)
    assert np.all(np.abs(cap) <= d + 1e-12)
    small = np.abs(free) < 0.1 * d
    assert small.any()
    np.testing.assert_allclose(cap[small], free[small], rtol=5e-3, atol=1e-12)
    assert cap[lgm > 15.0].max() < free[lgm > 15.0].max() - 1.0


def test_the_bound_lowers_the_black_holes_of_clusters_and_their_density(chain):
    field, s = chain
    agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
    lgm = jnp.log10(field.m)
    kw = dict(h=field.cosmo.h, z=field.z, field=field)
    free = np.asarray(agn.mean_log10_mbh(lgm, UNBOUND, gp, **kw))
    cap = np.asarray(agn.mean_log10_mbh(lgm, AgnParams(log10_mbh_mh_dmax=1.0), gp, **kw))
    at15 = lambda y: float(np.interp(15.0, np.asarray(lgm), y))   # noqa: E731
    assert at15(free) > 10.5 > at15(cap)
    assert float(agn.omega_bh(field, AgnParams(log10_mbh_mh_dmax=1.0), gp)) < float(
        agn.omega_bh(field, UNBOUND, gp))


def test_the_gradient_is_finite_under_jit_also_at_zero(chain):
    field, s = chain
    agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
    lgm = jnp.log10(field.m)

    @jax.jit
    def f(d, slope):
        p = dataclasses.replace(AgnParams(), log10_mbh_mh_dmax=d, log10_mbh_mh_slope=slope)
        return jnp.sum(agn.mean_log10_mbh(lgm, p, gp, h=field.cosmo.h, z=field.z, field=field))

    for d in (0.0, 0.7):
        g = jax.grad(f, argnums=(0, 1))(jnp.asarray(d), jnp.asarray(1.365))
        assert all(np.isfinite(np.asarray(x)) for x in g)
    assert float(jax.grad(f)(jnp.asarray(0.7), jnp.asarray(1.365))) > 0
