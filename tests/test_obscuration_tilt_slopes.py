r"""The redshift and luminosity slopes of the obscured fraction's halo-mass tilt.

``ObscurationParams.l_blend_m_zslope`` and ``l_blend_m_lslope`` are 0 by default; at 0
the tilt is ``l_blend_m_amp`` at every redshift and luminosity, bit for bit.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import erf

from ggah_mod.sectors import agn as A

jax.config.update("jax_enable_x64", True)

LX = jnp.linspace(40.0, 46.5, 27)
LM = jnp.array([11.5, 12.5, 13.0, 14.0, 15.0])


@jax.jit
def _constant_tilt(log10lx, z, p, log10m):
    """The form before the slopes: the transition tilted by l_blend_m_amp alone."""
    log10lx, z = jnp.broadcast_arrays(jnp.asarray(log10lx), jnp.asarray(z))
    f_ct = A.compton_thick_fraction(log10lx, z, p.f_thick)
    f_faint = p.f_faint_norm * jnp.sqrt(p.l_faint_pivot / jnp.maximum(log10lx, 1.0))
    f_bright = f_ct + p.f_bright_floor + erf(z / p.z_bright_scale) * p.f_bright_amp
    ll = p.l_blend_0 + erf(z) * p.l_blend_z_amp
    ll = ll[None, :] + p.l_blend_m_amp * (log10m - 13.0)[:, None]
    blend = 0.5 + 0.5 * erf((ll - log10lx[None, :]) / p.l_blend_width)
    return A._smooth_min(f_bright[None, :] + (f_faint - f_bright)[None, :] * blend, 1.0,
                         A.F_OBS_CEILING_SHARPNESS)


@pytest.mark.parametrize("z", [0.0, 0.25, 1.0, 3.0])
def test_zero_slopes_are_the_constant_tilt(z):
    p = A.ObscurationParams().replace(l_blend_m_zslope=0.0, l_blend_m_lslope=0.0)
    np.testing.assert_array_equal(np.asarray(A.obscured_fraction(LX, z, p, log10m=LM)),
                                  np.asarray(_constant_tilt(LX, z, p, LM)))


def test_the_redshift_slope_moves_only_away_from_z0():
    p = A.ObscurationParams().replace(l_blend_m_zslope=0.0, l_blend_m_lslope=0.0)
    q = p.replace(l_blend_m_zslope=-4.0)
    f = lambda pp, z: np.asarray(A.obscured_fraction(LX, z, pp, log10m=LM))  # noqa: E731
    np.testing.assert_array_equal(f(q, 0.0), f(p, 0.0))
    assert np.max(np.abs(f(q, 1.0) - f(p, 1.0))) > 1e-2
    # the tilt at z equals a constant tilt of l_blend_m_amp + s log10(1 + z)
    z = 1.0
    r = p.replace(l_blend_m_amp=p.l_blend_m_amp - 4.0 * np.log10(1.0 + z))
    np.testing.assert_allclose(f(q, z), f(r, z), rtol=1e-12, atol=1e-14)


def test_the_luminosity_slope_pivots_at_1e44():
    p = A.ObscurationParams()
    q = p.replace(l_blend_m_lslope=0.7)
    lx = jnp.array([A.L_BLEND_M_LX_PIVOT])
    np.testing.assert_allclose(np.asarray(A.obscured_fraction(lx, 0.5, q, log10m=LM)),
                               np.asarray(A.obscured_fraction(lx, 0.5, p, log10m=LM)),
                               rtol=0, atol=1e-15)
    a = np.asarray(A.obscured_fraction(LX, 0.5, q, log10m=LM))
    b = np.asarray(A.obscured_fraction(LX, 0.5, p, log10m=LM))
    assert np.max(np.abs(a - b)) > 1e-2


def test_without_a_halo_the_slopes_do_nothing():
    p = A.ObscurationParams()
    q = p.replace(l_blend_m_zslope=3.0, l_blend_m_lslope=1.0)
    np.testing.assert_array_equal(np.asarray(A.obscured_fraction(LX, 1.0, q)),
                                  np.asarray(A.obscured_fraction(LX, 1.0, p)))


def test_the_gradients_are_finite():
    p = A.ObscurationParams()

    def total(zs, ls):
        q = p.replace(l_blend_m_zslope=zs, l_blend_m_lslope=ls)
        return jnp.sum(A.obscured_fraction(LX, 0.8, q, log10m=LM))
    g = jax.grad(total, argnums=(0, 1))(0.0, 0.0)
    assert np.all(np.isfinite(np.asarray(g))) and abs(float(g[0])) > 0 and abs(float(g[1])) > 0
