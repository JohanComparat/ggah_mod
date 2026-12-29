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


def test_the_window_turns_the_tracer_into_electron_numbers(pk):
    """At k = 0.1 h/Mpc, W_DM^2 P_ee is the square of the mean electron number density times
    P_mm, up to the electrons the stars and cold gas took (f_e^2 between 0.8 and 1)."""
    import ggah_mod.spectra as SP
    from ggah_mod import DIFFERENTIABLE
    from ggah_mod.halos.field import make_field
    from ggah_mod.sectors import DpmParams, EjectaSector, HotGasDPM, MatterField
    from ggah_mod.sectors import sham as SH

    field = make_field(PLANCK18, DIFFERENTIABLE, pk, z=0.0)
    lm = jnp.log10(field.m)
    fstar = jnp.power(10.0, SH.mstar_from_mh_zu15(lm, 12.10, 10.31, 0.33, 0.42, 1.21)) / field.m
    gas = HotGasDPM(backend=DIFFERENTIABLE)
    split = EjectaSector.split_from_gas(field, gas, DpmParams(), f_star_cen=fstar)
    sectors = {"gas": gas, "ejecta": EjectaSector(), "matter": MatterField()}
    params = {"gas": DpmParams(), "ejecta": {"split": split}, "matter": {"split": split}}
    opts = SP.PkOptions(two_halo_spectrum="cb", two_halo_consistency="linear_deficit")
    ee = np.asarray(SP.spectrum(field, "electrons", "electrons", sectors, params, options=opts).total)
    mm = np.asarray(SP.spectrum(field, "matter", "matter", sectors, params, options=opts).total)
    i = int(np.argmin(np.abs(np.asarray(field.k) - 0.1)))
    w = float(K.dispersion_measure(jnp.array([0.0]), jnp.array([1.0]), PLANCK18).w[0])
    want = float(K.mean_electron_density(PLANCK18, 1.0)) * C.MPC_CM / PLANCK18.h / K.PC_CM
    f_e2 = w ** 2 * ee[i] / (want ** 2 * mm[i])
    assert 0.8 < f_e2 < 1.0
