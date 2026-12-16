r"""Verification: the high-mass slope change ``delta_hi`` of the Zu & Mandelbaum SHMR.

At its neutral value the model is the published one, bit for bit; away from it
only the haloes whose central lies above the pivot change.
"""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field
from ggah_mod.sectors import occupation as O
from ggah_mod.sectors import sham as SH
from ggah_mod.sectors.galaxies import GalaxyParams, GalaxySector, galaxy_defaults

jax.config.update("jax_enable_x64", True)

LOG10M = jnp.asarray(np.linspace(10.5, 15.5, 41))
P = {k: v for k, v in O.DEFAULTS["zumandelbaum15"].items()}
SAT = ("bsat", "beta_sat", "bcut", "beta_cut", "alpha_sat")


def _cen(p, thresh, **kw):
    a = {k: p[k] for k in ("lg_m1h", "lg_m0star", "beta", "delta", "gamma",
                           "sigma_lnmstar", "eta", "fc")}
    return O.n_cen_zu15(LOG10M, thresh, **a, **kw)


def _sat(p, thresh, **kw):
    a = {k: p[k] for k in ("lg_m1h", "lg_m0star", "beta", "delta", "gamma",
                           "sigma_lnmstar", "eta", "fc") + SAT}
    return O.n_sat_zu15(LOG10M, thresh, **a, **kw)


def test_the_declared_default_is_neutral():
    gp = GalaxyParams()
    assert gp.delta_hi == 0.0
    prm = GalaxyParams._PARAMS["delta_hi"]
    assert prm.default == 0.0 and prm.bounds[0] < 0.0 < prm.bounds[1]
    assert prm.why


@pytest.mark.parametrize("thresh", [10.0, 10.8, 11.3])
def test_zero_is_the_published_relation_bit_for_bit(thresh):
    np.testing.assert_array_equal(np.asarray(_cen(P, thresh)),
                                  np.asarray(_cen(P, thresh, delta_hi=0.0)))
    np.testing.assert_array_equal(np.asarray(_sat(P, thresh)),
                                  np.asarray(_sat(P, thresh, delta_hi=0.0)))
    ms = np.linspace(9.0, 12.0, 31)
    a = (P["lg_m1h"], P["lg_m0star"], P["beta"], P["delta"], P["gamma"])
    np.testing.assert_array_equal(np.asarray(SH.mh_from_mstar_zu15(ms, *a)),
                                  np.asarray(SH.mh_from_mstar_zu15(ms, *a, 0.0)))


def test_only_centrals_above_the_pivot_move():
    a = (P["lg_m1h"], P["lg_m0star"], P["beta"], P["delta"], P["gamma"])
    ms0 = np.asarray(SH.mstar_from_mh_zu15(LOG10M, *a))
    ms1 = np.asarray(SH.mstar_from_mh_zu15(LOG10M, *a, delta_hi=0.5))
    low, high = ms0 < SH.LG_MSTAR_HI - 1e-6, ms0 > SH.LG_MSTAR_HI + 0.05
    assert low.any() and high.any()
    np.testing.assert_allclose(ms1[low], ms0[low], rtol=0, atol=1e-10)
    assert np.all(ms1[high] < ms0[high])        # more halo mass per unit stellar mass


def test_the_high_mass_occupation_changes_and_the_low_mass_one_does_not():
    """A threshold below the pivot: haloes whose mean central is far below it keep
    their occupation; the most massive haloes keep N_cen at f_c either way, while a
    threshold above the pivot loses centrals."""
    n0, n1 = np.asarray(_cen(P, 10.3)), np.asarray(_cen(P, 10.3, delta_hi=0.5))
    a = (P["lg_m1h"], P["lg_m0star"], P["beta"], P["delta"], P["gamma"])
    ms0 = np.asarray(SH.mstar_from_mh_zu15(LOG10M, *a))
    far = ms0 < SH.LG_MSTAR_HI - 1.0
    assert far.any()
    np.testing.assert_allclose(n1[far], n0[far], rtol=0, atol=1e-8)
    h0, h1 = np.asarray(_cen(P, 11.4)), np.asarray(_cen(P, 11.4, delta_hi=0.5))
    assert np.all(h1 <= h0 + 1e-12) and np.max(h0 - h1) > 1e-3


def test_the_gradient_reaches_delta_hi():
    f = lambda d: jnp.sum(_cen(P, 11.4, delta_hi=d))  # noqa: E731
    g = float(jax.grad(f)(0.0))
    h = 1e-4
    fd = (float(f(h)) - float(f(-h))) / (2 * h)
    assert np.isfinite(g) and g < 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-4)


def test_the_sector_forwards_delta_hi():
    pk = make_pk("emu_pk")
    field = make_field(PLANCK18, DIFFERENTIABLE, pk, z=0.1)
    g = GalaxySector("zumandelbaum15", backend=DIFFERENTIABLE)
    p0 = dict(galaxy_defaults("zumandelbaum15"))
    c0, s0 = (np.asarray(x) for x in g.occupation(field, p0))
    c1, s1 = (np.asarray(x) for x in g.occupation(field, {**p0, "delta_hi": 0.0}))
    np.testing.assert_array_equal(c0, c1)
    np.testing.assert_array_equal(s0, s1)
    p2 = {**p0, "log10m_star_thresh": 11.4, "delta_hi": 0.5}
    c2 = np.asarray(g.occupation(field, p2)[0])
    c3 = np.asarray(g.occupation(field, {**p2, "delta_hi": 0.0})[0])
    assert np.max(np.abs(c2 - c3)) > 1e-3
    small = np.log10(np.asarray(field.m)) < 12.0
    np.testing.assert_allclose(c2[small], c3[small], rtol=0, atol=1e-8)
