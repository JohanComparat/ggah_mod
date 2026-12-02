"""The mass-dependent DPM slopes stay inside their boxes, so the gNFW shape and its derivatives
stay finite where alpha + alpha_var lg M12 would cross zero (the _v2 it 40 slopes of the WP3
feasibility fit: alpha_tr_n = 0 at lg M12 = -1.765)."""

import jax
import jax.numpy as jnp
import numpy as np

from ggah_mod.sectors.gas import DpmParams, _slope

jax.config.update("jax_enable_x64", True)


def test_slope_clipped_to_box():
    p = DpmParams(alpha_tr_n=0.79215, alpha_tr_n_var=0.44872)
    lm = jnp.linspace(-3.0, 4.0, 71)
    a = _slope(p, "alpha_tr_n", "alpha_tr_n_var", lm)
    lo, hi = DpmParams._PARAMS["alpha_tr_n"].bounds
    assert float(a.min()) == lo and float(a.max()) <= hi


def test_shape_derivative_finite_at_zero_crossing():
    from ggah_mod.halos.profiles import gnfw_shape

    x = jnp.logspace(-3, 1.5, 200)
    lm = -0.79215 / 0.44872  # the zero of the unclipped transition slope

    def f(v):
        p = DpmParams(alpha_in_n=v[0], alpha_tr_n=v[1], alpha_out_n=v[2],
                      alpha_in_n_var=v[3], alpha_tr_n_var=v[4], alpha_out_n_var=v[5])
        a = [_slope(p, f"alpha_{s}_n", f"alpha_{s}_n_var", lm) for s in ("in", "tr", "out")]
        return gnfw_shape(x, *a) / gnfw_shape(1.5, *a)

    v = jnp.array([0.40775, 0.79215, 1.28828, 0.37222, 0.44872, -0.03789])
    assert np.all(np.isfinite(f(v)))
    assert np.all(np.isfinite(jax.jacfwd(f)(v)))
