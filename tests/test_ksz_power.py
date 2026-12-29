"""The kinetic SZ window: the linear velocity dispersion and the kernel against the ``electrons`` tracer."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod.cosmology import PLANCK18, background
from ggah_mod.cosmology import constants as C
from ggah_mod.cosmology.growth import growth_rate
from ggah_mod.cosmology.power import make_pk
from ggah_mod.observables import kernels as K

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def pk():
    return make_pk("emu_pk")


def test_velocity_rms_is_the_integral_it_names(pk):
    z = 0.7
    k = np.geomspace(1e-4, 10.0, 4000)
    p = np.asarray(pk.pk(jnp.asarray(k), z, PLANCK18)).ravel()
    integral = np.trapezoid(p * k, np.log(k)) / (2 * np.pi ** 2)
    f = float(np.ravel(growth_rate(z, PLANCK18, pk))[0])
    a_h = 100.0 * float(background.hubble_e(z, PLANCK18)) / (1 + z)
    want = a_h * f * np.sqrt(integral)
    got = float(K.velocity_rms(z, PLANCK18, pk)[0])
    assert got == pytest.approx(want, rel=1e-4)


def test_velocity_rms_today(pk):
    """534 km/s in three dimensions at z = 0, falling with redshift."""
    v = np.asarray(K.velocity_rms(jnp.array([0.0, 1.0, 3.0]), PLANCK18, pk))
    assert 500.0 < v[0] < 570.0
    assert v[0] > v[1] > v[2]


def test_the_electron_conversion_is_the_mean_density():
    rho_b = PLANCK18.Omega_b * C.RHO_CRIT0
    assert float(K.electrons_per_mass_density(PLANCK18) * rho_b) == pytest.approx(
        float(K.mean_electron_density(PLANCK18, 1.0)), rel=1e-12)


def test_the_window(pk):
    z = jnp.array([0.2, 1.0, 2.0])
    chi = background.comoving_distance(z, PLANCK18)
    w = np.asarray(K.kinetic_sz(z, chi, PLANCK18, pk).w)
    v = np.asarray(K.velocity_rms(z, PLANCK18, pk))
    from ggah_mod.sectors.gas import SIGMA_T_CM2
    want = (SIGMA_T_CM2 * float(K.electrons_per_mass_density(PLANCK18)) * (1 + np.asarray(z)) ** 2
            * np.exp(-K.TAU_REION) * C.MPC_CM / PLANCK18.h * v / C.C_KM_S / np.sqrt(3.0))
    np.testing.assert_allclose(w, want, rtol=1e-12)
    no_tau = np.asarray(K.kinetic_sz(z, chi, PLANCK18, pk, tau_reion=0.0).w)
    np.testing.assert_allclose(no_tau / w, np.exp(K.TAU_REION), rtol=1e-12)


def test_differentiable_in_the_cosmology(pk):
    def v(om):
        return K.velocity_rms(0.5, dataclasses.replace(PLANCK18, Omega_m=om), pk)[0]
    g = float(jax.grad(v)(float(PLANCK18.Omega_m)))
    assert np.isfinite(g) and g != 0.0
