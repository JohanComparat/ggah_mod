r"""Verification: the second scatter slope ``eta_hi`` of the Zu & Mandelbaum iHOD.

At its neutral value the model is the published one, bit for bit; away from it
only the scatter in haloes above the pivot changes.
"""
import numpy as np

import jax
import jax.numpy as jnp

from ggah_mod.sectors import occupation as O
from ggah_mod.sectors import sham as SH
from ggah_mod.sectors.galaxies import GalaxyParams

jax.config.update("jax_enable_x64", True)

LOG10M = jnp.asarray(np.linspace(10.5, 15.5, 41))
P = dict(O.DEFAULTS["zumandelbaum15"])
CEN = ("lg_m1h", "lg_m0star", "beta", "delta", "gamma", "sigma_lnmstar", "eta", "fc")
SAT = ("bsat", "beta_sat", "bcut", "beta_cut", "alpha_sat")


def _cen(thresh, **kw):
    return O.n_cen_zu15(LOG10M, thresh, **{k: P[k] for k in CEN}, **kw)


def _sat(thresh, **kw):
    return O.n_sat_zu15(LOG10M, thresh, **{k: P[k] for k in CEN + SAT}, **kw)


def _sig(**kw):
    return SH.scatter_zu15(LOG10M, P["sigma_lnmstar"], P["eta"], P["lg_m1h"], **kw)


def test_the_declared_default_is_neutral_and_the_box_holds_the_wanted_value():
    assert GalaxyParams().eta_hi == 0.0
    prm = GalaxyParams._PARAMS["eta_hi"]
    assert prm.default == 0.0 and prm.bounds[0] < 0.0 and prm.bounds[1] > 0.5
    assert prm.why


def test_zero_is_the_published_scatter_bit_for_bit():
    np.testing.assert_array_equal(np.asarray(_sig()), np.asarray(_sig(eta_hi=0.0)))
    for t in (10.0, 11.0, 11.5):
        np.testing.assert_array_equal(np.asarray(_cen(t)), np.asarray(_cen(t, eta_hi=0.0)))
        np.testing.assert_array_equal(np.asarray(_sat(t)), np.asarray(_sat(t, eta_hi=0.0)))


def test_only_the_scatter_above_the_pivot_moves():
    s0, s1 = np.asarray(_sig()), np.asarray(_sig(eta_hi=0.5))
    lm = np.asarray(LOG10M)
    below, above = lm <= SH.LG_MH_ETA_HI, lm > SH.LG_MH_ETA_HI
    np.testing.assert_array_equal(s1[below], s0[below])
    np.testing.assert_allclose(s1[above] - s0[above], 0.5 * (lm[above] - SH.LG_MH_ETA_HI))
    n0, n1 = np.asarray(_cen(11.4)), np.asarray(_cen(11.4, eta_hi=0.5))
    np.testing.assert_array_equal(n1[below], n0[below])
    assert np.max(np.abs(n1[above] - n0[above])) > 1e-3


def test_the_gradient_reaches_eta_hi():
    f = lambda e: jnp.sum(_cen(11.4, eta_hi=e))  # noqa: E731
    g = float(jax.grad(f)(0.1))
    h = 1e-5
    fd = (float(f(0.1 + h)) - float(f(0.1 - h))) / (2 * h)
    assert np.isfinite(g) and g != 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-4)
