"""The one-halo alignment of satellites (Fortuna et al. 2021): sectors.satellite_alignment."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, special

import ggah_mod.sectors as S
from ggah_mod import DIFFERENTIABLE as B
from ggah_mod.cosmology import PLANCK18
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field
from ggah_mod.sectors import satellite_alignment as SA

FORTUNA_RED = SA.SatelliteAlignmentParams(a_1h=0.0009, a_1h_blue=0.0006)


@pytest.fixture(scope="module")
def field():
    return make_field(PLANCK18, B, make_pk("emu_pk"), z=0.3, calibration="off")


@pytest.fixture(scope="module")
def gamma(field):
    return np.asarray(SA.shear_transform(field, FORTUNA_RED, 0.0009))


@pytest.fixture(scope="module")
def matter_weights(field):
    split = S.BaryonSplit.from_hot(S.cosmic_baryon_fraction(PLANCK18), jnp.full(field.n_m, 0.1))
    return S.MatterField().weights(field, {"split": split})


def _at(field, lg_m, k):
    return (int(np.argmin(np.abs(np.asarray(field.k) - k))),
            int(np.argmin(np.abs(np.log10(np.asarray(field.m)) - lg_m))))


class TestSpecialFunctions:
    def test_the_bessel_functions_are_scipys(self):
        z = np.geomspace(1e-4, 3000.0, 2000)
        np.testing.assert_allclose(SA.bessel_j2(z), special.jv(2, z), atol=1e-7)
        for ell in (0, 2, 4, 6, 8):
            np.testing.assert_allclose(SA.spherical_jn(ell, z), special.spherical_jn(ell, z),
                                       rtol=1e-8, atol=1e-15)

    def test_a_pure_quadrupole_has_one_moment(self):
        """sin^2(theta) cos(2 phi) is the l = 2 harmonic: Omega_2 = 4 pi / 5, Theta_2 = 2 j_2."""
        assert float(SA.angular_moment(2, 2.0)) == pytest.approx(4 * math.pi / 5, rel=1e-12)
        for ell in (4, 6, 8):
            assert abs(float(SA.angular_moment(ell, 2.0))) < 1e-12
        z = np.array([1e-3, 0.3, 2.0, 9.0, 60.0, 700.0])
        np.testing.assert_allclose(SA.angular_kernel(2.0, z), 2 * special.spherical_jn(2, z),
                                   atol=3e-4, rtol=1e-3)

    @pytest.mark.parametrize("power", [1.0, -2.0])
    def test_the_angular_kernel_is_the_quadrature_of_its_definition(self, power):
        z = np.array([0.05, 1.0, 5.0, 40.0, 400.0])
        want = [integrate.quad(lambda mu: (1 - mu * mu) ** (power / 2)
                               * special.jv(2, x * np.sqrt(1 - mu * mu)), -1, 1, limit=2000)[0]
                for x in z]
        np.testing.assert_allclose(SA.angular_kernel(power, z), want, atol=3e-4, rtol=1e-3)


class TestTransform:
    def test_it_is_the_three_dimensional_integral(self, field, gamma):
        """A direct quadrature of the halo's density-weighted shear, at one mass and two k."""
        j = _at(field, 14.0, 1.0)[1]
        rv, rs, c = (float(np.asarray(a)[j]) for a in (field.r_delta, field.r_s, field.conc))
        mc = np.log1p(c) - c / (1 + c)

        def integrand(r, kv):
            u = 1 / (4 * np.pi * rs ** 3 * mc * (r / rs) * (1 + r / rs) ** 2)
            g = min(0.0009 * (max(r, 0.06) / rv) ** -2, 0.3)
            power = -2.0 if r > 0.06 else 1.0
            th = integrate.quad(lambda mu: (1 - mu * mu) ** (power / 2)
                                * special.jv(2, kv * r * np.sqrt(1 - mu * mu)), -1, 1,
                                limit=400)[0]
            return -2 * np.pi * r * r * g * u * th

        for kq in (1.0, 10.0):
            i = _at(field, 14.0, kq)[0]
            kv = float(np.asarray(field.k)[i])
            want = (integrate.quad(integrand, 1e-4 * rv, 0.06, args=(kv,), limit=400)[0]
                    + integrate.quad(integrand, 0.06, rv, args=(kv,), limit=800)[0])
            assert gamma[i, j] == pytest.approx(want, rel=1e-3)

    def test_the_multipole_sum_converges_to_it_on_large_scales(self, field, gamma):
        g8 = np.asarray(SA.shear_transform(field, FORTUNA_RED, 0.0009, method="multipole", l_max=8))
        small = np.asarray(field.k)[:, None] * np.asarray(field.r_delta)[None, :] < 3.0
        np.testing.assert_allclose(g8[small], gamma[small], rtol=2e-3, atol=1e-12)

    def test_radial_alignment_anticorrelates_and_vanishes_as_k_squared(self, field, gamma):
        assert np.all(gamma[np.asarray(field.k) < 50.0] <= 0.0)
        i1, j = _at(field, 13.0, 0.002)
        i2, _ = _at(field, 13.0, 0.004)
        k = np.asarray(field.k)
        assert gamma[i2, j] / gamma[i1, j] == pytest.approx((k[i2] / k[i1]) ** 2, rel=1e-3)


class TestSpectra:
    def test_off_by_default(self, field, matter_weights):
        sat = SA.SatelliteAlignment()
        p = SA.SatelliteAlignmentParams()
        assert sat.weight(field, p) is None
        assert np.array_equal(np.asarray(sat.cross(field, p, matter_weights)), np.zeros(field.n_k))
        assert np.array_equal(np.asarray(sat.auto(field, p)), np.zeros(field.n_k))

    def test_signs_and_scales(self, field, matter_weights):
        sat = SA.SatelliteAlignment()
        p_mi = np.asarray(sat.cross(field, FORTUNA_RED, matter_weights))
        p_ii = np.asarray(sat.auto(field, FORTUNA_RED))
        k = np.asarray(field.k)
        band = (k > 0.1) & (k < 30.0)
        assert np.all(p_mi[band] < 0.0) and np.all(p_ii[band] > 0.0)
        assert abs(p_mi[np.argmin(np.abs(k - 0.01))]) < 1e-3 * abs(p_mi[np.argmin(np.abs(k - 3.0))])

    def test_the_red_and_blue_amplitudes_add(self, field, matter_weights):
        """Below the cap the weight is linear in each amplitude."""
        sat = SA.SatelliteAlignment()
        red, blue = (SA.SatelliteAlignmentParams(a_1h=1e-6),
                     SA.SatelliteAlignmentParams(a_1h_blue=1e-6))
        both = SA.SatelliteAlignmentParams(a_1h=1e-6, a_1h_blue=1e-6)
        every = SA.SatelliteAlignment(population="all")
        np.testing.assert_allclose(
            np.asarray(sat.cross(field, red, matter_weights) + sat.cross(field, blue, matter_weights)),
            np.asarray(every.cross(field, SA.SatelliteAlignmentParams(a_1h=1e-6), matter_weights)),
            rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(np.asarray(sat.cross(field, both, matter_weights)),
                                   np.asarray(every.cross(field, SA.SatelliteAlignmentParams(a_1h=1e-6),
                                                          matter_weights)), rtol=1e-10)

    def test_differentiable_in_the_amplitude_at_zero(self, field, matter_weights):
        sat = SA.SatelliteAlignment(population="all")
        i = int(np.argmin(np.abs(np.asarray(field.k) - 3.0)))

        def f(a):
            return sat.cross(field, SA.SatelliteAlignmentParams(a_1h=a), matter_weights)[i]

        g = float(jax.grad(f)(0.0))
        fd = float(f(1e-7) - f(-1e-7)) / 2e-7
        assert g < 0.0 and g == pytest.approx(fd, rel=1e-5)
