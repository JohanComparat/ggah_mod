"""Host-dependent Eddington-ratio distributions: the bright-end slope tilted with stellar mass
(AgnParams.delta2_mslope) and a second population weighted by the host (lo_frac)."""
from agn_pre137n import agn_params_pre137n
import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field
from ggah_mod.sectors import agn as A
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults

GAL = GalaxySector("zumandelbaum15")
GP = galaxy_defaults("zumandelbaum15")
LM = jnp.asarray(np.linspace(11.0, 15.0, 9))
MS = jnp.asarray(np.linspace(9.5, 11.8, 6))


@pytest.fixture(scope="module", params=["shifted", "absolute"])
def sector(request):
    return A.AgnSector(GAL, erdf_window=request.param, loglx_min=36.0, n_lx=550)


def cen(sector, p):
    return np.asarray(sector.p_loglx_given_m(LM, p, GP, h=PLANCK18.h))


def sat(sector, p):
    return np.asarray(sector.p_loglx_given_mstar(MS, p))


def test_zero_is_bit_for_bit(sector):
    p = agn_params_pre137n()
    q = dataclasses.replace(p, delta2_mslope=0.0, lo_frac=0.0, lo_dlstar=1.0, lo_delta2=3.0)
    assert np.array_equal(cen(sector, p), cen(sector, q))
    assert np.array_equal(sat(sector, p), sat(sector, q))


def test_tilt_matches_a_constant_slope_at_the_pivot(sector):
    """A satellite at the pivot stellar mass has delta2 itself, whatever the tilt."""
    p = agn_params_pre137n()
    q = dataclasses.replace(p, delta2_mslope=-1.0)
    a = np.asarray(sector.p_loglx_given_mstar(jnp.asarray([10.5]), p))
    b = np.asarray(sector.p_loglx_given_mstar(jnp.asarray([10.5]), q))
    np.testing.assert_allclose(b, a, rtol=1e-6, atol=1e-12)


def test_negative_tilt_raises_the_bright_tail_of_massive_hosts(sector):
    p = agn_params_pre137n()
    q = dataclasses.replace(p, delta2_mslope=-1.0)
    lx = np.asarray(sector.loglx)
    hi = lx > 45.0
    a, b = sat(sector, p), sat(sector, q)
    assert b[-1, hi].sum() > a[-1, hi].sum()
    assert b[0, hi].sum() <= a[0, hi].sum()


def test_identical_second_population_changes_nothing(sector):
    p = agn_params_pre137n()
    q = dataclasses.replace(p, lo_frac=0.7, lo_dlstar=0.0, lo_delta2=p.delta2)
    np.testing.assert_allclose(cen(sector, q), cen(sector, p), rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(sat(sector, q), sat(sector, p), rtol=1e-6, atol=1e-12)


def test_mixture_weight_follows_the_halo(sector):
    p = agn_params_pre137n()
    lo = dataclasses.replace(p, log10_lstar=p.log10_lstar + 1.0, delta2=2.5)
    q = dataclasses.replace(p, lo_frac=0.9, lo_dlstar=1.0, lo_delta2=2.5, lo_lg_mh_pivot=13.0)
    a, b, c = cen(sector, p), cen(sector, lo), cen(sector, q)
    w = 0.9 / (1.0 + np.exp(-(np.asarray(LM) - 13.0) / 0.25))
    np.testing.assert_allclose(c, (1 - w)[:, None] * a + w[:, None] * b, rtol=1e-6, atol=1e-12)


def test_single_erdf_methods_refuse():
    s = A.AgnSector(GAL)
    q = dataclasses.replace(agn_params_pre137n(), lo_frac=0.5)
    with pytest.raises(NotImplementedError):
        s.joint_mbh_lx(jnp.asarray([10.5]), q)
