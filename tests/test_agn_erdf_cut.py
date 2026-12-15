"""The exponential cutoff of the ERDF (AgnParams.erdf_cut)."""
import dataclasses

import jax.numpy as jnp
import numpy as np

from ggah_mod.sectors.agn import AgnParams, erdf, erdf_agn


def test_zero_is_the_broken_power_law_bit_for_bit():
    p = AgnParams()
    g = jnp.linspace(-4.0, 1.5, 200)
    assert np.array_equal(erdf_agn(g, -2.0, p), erdf(g, -2.0, p.delta1, p.delta2))


def test_cutoff_suppresses_only_above_the_break():
    p = dataclasses.replace(AgnParams(), erdf_cut=1.0)
    g = jnp.array([-4.0, -2.0, 0.0])
    r = np.asarray(erdf_agn(g, -2.0, p) / erdf(g, -2.0, p.delta1, p.delta2))
    np.testing.assert_allclose(r, np.exp(-10.0 ** (np.array([-4.0, -2.0, 0.0]) + 2.0)))
    assert r[0] > 0.98 and r[2] < 1e-40
