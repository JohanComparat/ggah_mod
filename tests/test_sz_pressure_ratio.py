"""The pressure the SZ effect sees over the thermal pressure (fallback R3): DpmParams.log10_y_ratio."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ggah_mod.sectors as S
from ggah_mod import DIFFERENTIABLE as B
from ggah_mod.cosmology import PLANCK18
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field
from ggah_mod.sectors.gas import sz_ratio_is_off

P = S.DpmParams()
ON = P.replace(log10_y_ratio=-0.1, y_ratio_mslope=0.2)


@pytest.fixture(scope="module")
def field():
    return make_field(PLANCK18, B, make_pk("emu_pk"), z=0.3, calibration="off")


@pytest.fixture(scope="module")
def gas():
    return S.HotGasDPM(backend=B)


def _w(gas, field, p, view):
    w = gas.weights(field, p, view)
    return np.asarray(w.w_extended)


def test_off_by_default():
    assert P.log10_y_ratio == 0.0 and P.y_ratio_mslope == 0.0
    assert sz_ratio_is_off(P) and not sz_ratio_is_off(P.replace(y_ratio_mslope=1e-4))


def test_off_is_bit_for_bit(gas, field):
    """Zeros written explicitly give the shipped weights exactly."""
    zero = P.replace(log10_y_ratio=0.0, y_ratio_mslope=0.0)
    assert np.array_equal(_w(gas, field, zero, "pressure"), _w(gas, field, P, "pressure"))


def test_only_the_pressure_view_moves(gas, field):
    m = np.asarray(field.m)
    want = 10.0 ** (-0.1 + 0.2 * np.log10(m / 1e14))
    ratio = _w(gas, field, ON, "pressure") / _w(gas, field, P, "pressure")
    np.testing.assert_allclose(ratio, np.broadcast_to(want, ratio.shape), rtol=1e-12)
    for view in ("xray", "mass", "density"):
        assert np.array_equal(_w(gas, field, ON, view), _w(gas, field, P, view)), view
    r = jnp.array([[0.05, 0.3, 1.0]] * field.n_m)
    kw = dict(conc=field.conc[:, None], mdef=field.mdef)
    t0 = gas.temperature(r, field.m[:, None], field.z, PLANCK18, P, **kw)
    t1 = gas.temperature(r, field.m[:, None], field.z, PLANCK18, ON, **kw)
    assert np.array_equal(np.asarray(t0), np.asarray(t1))


def test_differentiable_at_zero(gas, field):
    i = int(np.argmin(np.abs(np.log10(np.asarray(field.m)) - 15.0)))

    def y(a, s):
        p = P.replace(log10_y_ratio=a, y_ratio_mslope=s)
        return jnp.log(gas.y_amplitude(field.m, field.z, PLANCK18, p, mdef=field.mdef,
                                       conc=field.conc)[i])

    ga, gs = jax.grad(y, argnums=(0, 1))(0.0, 0.0)
    assert float(ga) == pytest.approx(np.log(10.0), rel=1e-12)
    assert float(gs) == pytest.approx(np.log(10.0) * np.log10(float(field.m[i]) / 1e14), rel=1e-10)
