r"""The radio sector (:mod:`ggah_mod.sectors.radio`): R1--R5 of the plan."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors import agn as A
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults
from ggah_mod.sectors.radio import (RadioParams, RadioSector,
                                    log10_l14_of_l150, radio_loud_duty)

MS = jnp.array([10.0, 10.5, 11.0, 11.5, 12.0])


@pytest.fixture(scope="module")
def sectors():
    gal = GalaxySector("zumandelbaum15")
    gp = galaxy_defaults("zumandelbaum15")
    agn = A.AgnSector(gal, calibration="off")
    wide = jnp.linspace(10.0, 34.0, 961)
    return (RadioSector(agn), RadioSector(agn, log10_l150=wide), agn,
            A.AgnParams(), gp)


@pytest.fixture(scope="module")
def field(analytic_pk):
    from ggah_mod.halos.field import make_field
    return make_field(PLANCK18, DIFFERENTIABLE, analytic_pk, z=0.0,
                      cm_model="duffy08")


class TestPerStellarMass:

    def test_the_radio_loud_fraction_is_capped_and_rises(self):
        f = np.asarray(radio_loud_duty(jnp.linspace(9, 13, 41), RadioParams()))
        assert np.all(f <= 1.0) and np.all(np.diff(f) >= 0.0)

    def test_the_jet_distribution_integrates_to_the_duty_cycle(self, sectors):
        _, wide, _, ap, _ = sectors
        rp = RadioParams()
        pdf = wide.p_log10_l150_jet(MS, rp, ap, z=0.1)
        tot = np.asarray(jnp.trapezoid(pdf, wide.log10_l150, axis=-1))
        np.testing.assert_allclose(tot, np.asarray(wide.f_rl(MS, rp, 0.1)),
                                   rtol=2e-3)

    def test_the_fraction_above_is_the_tail_of_the_distribution(self, sectors):
        _, wide, _, ap, _ = sectors
        rp = RadioParams()
        pdf = np.asarray(wide.p_log10_l150_jet(MS, rp, ap, z=0.1))
        ll = np.asarray(wide.log10_l150)
        sel = ll >= 23.0
        tail = np.trapezoid(pdf[:, sel], ll[sel], axis=-1)
        frac = np.asarray(wide.jet_fraction_above(MS, 23.0, rp, ap, z=0.1))
        np.testing.assert_allclose(frac, tail, rtol=5e-3)

    def test_the_cavity_normalisation_translates_the_luminosities(self, sectors):
        """R3: raising the normalisation by d moves every jet's luminosity by
        -d/slope at fixed jet power."""
        r, _, _, ap, _ = sectors
        rp = RadioParams()
        d = rp.cav_slope * 0.1                     # two nodes of the grid
        a = np.asarray(r.p_log10_l150_jet(MS, rp, ap, z=0.1))
        b = np.asarray(r.p_log10_l150_jet(
            MS, rp.replace(cav_norm=rp.cav_norm + d), ap, z=0.1))
        np.testing.assert_allclose(b[:, :-2], a[:, 2:], rtol=1e-9, atol=1e-300)

    def test_the_mean_jet_power_is_the_closed_form(self, sectors):
        r, _, agn, ap, _ = sectors
        rp = RadioParams()
        mu = agn._mbh(MS, ap, 0.1)
        sig = agn._sigma_bh_at_fixed_mstar(ap)
        expect = (radio_loud_duty(MS, rp, 0.1) * r.mean_lamj(rp) * 1.26e38
                  * 10 ** mu * np.exp(0.5 * (math.log(10) * sig) ** 2))
        np.testing.assert_allclose(
            np.asarray(r.mean_jet_power_given_mstar(MS, rp, ap, z=0.1)),
            np.asarray(expect), rtol=1e-12)

    def test_cores_integrate_to_the_x_ray_duty_cycle(self, sectors):
        _, wide, agn, ap, _ = sectors
        pdf = wide.p_log10_l150_core(MS, RadioParams(), ap, z=0.1)
        tot = np.asarray(jnp.trapezoid(pdf, wide.log10_l150, axis=-1))
        # the ERDF is cut at the sector's grid edges, a step the luminosity
        # quadrature resolves to a few per cent
        np.testing.assert_allclose(tot, np.asarray(agn._duty_above_cut(MS, ap)),
                                   rtol=3e-2)

    def test_star_formation_is_the_smith21_relation(self, sectors):
        r, _, _, ap, _ = sectors
        pdf = np.asarray(r.p_log10_l150_sf(MS, RadioParams(), z=0.1))
        ll = np.asarray(r.log10_l150)
        np.testing.assert_allclose(np.trapezoid(pdf, ll, axis=-1), 1.0,
                                   rtol=1e-6)
        from ggah_mod.sectors.xrb import log10_sfr_main_sequence
        mean = np.trapezoid(pdf * ll, ll, axis=-1)
        expect = (0.90 * np.asarray(log10_sfr_main_sequence(MS, 0.1))
                  + 0.33 * (np.asarray(MS) - 10.0) + 22.22)
        np.testing.assert_allclose(mean, expect, atol=1e-6)

    def test_the_frequency_conversion(self):
        # 1e24 W/Hz at 150 MHz, alpha = -0.7 -> L_nu(1.4 GHz) = 1e24 (1400/150)^-0.7
        lnu14 = 1e24 * (1400 / 150) ** -0.7
        np.testing.assert_allclose(float(log10_l14_of_l150(24.0, -0.7)),
                                   math.log10(lnu14 * 1e7 * 1.4e9), rtol=1e-14)

    def test_unknown_components_are_refused(self, sectors):
        r, _, _, ap, _ = sectors
        with pytest.raises(ValueError, match="radio component"):
            r.p_log10_l150(MS, RadioParams(), ap, component="maser")


class TestPerHalo:

    def test_the_jet_power_rises_with_halo_mass(self, sectors, field):
        r, _, _, ap, gp = sectors
        p = np.asarray(r.mean_jet_power(field, RadioParams(), ap, gp))
        assert np.all(np.isfinite(p)) and np.all(p >= 0.0)
        big = np.asarray(field.m) > 1e12
        assert np.all(np.diff(np.log10(p[big])) > 0.0)

    def test_occupation_and_luminosity_function(self, sectors, field):
        r, _, _, ap, gp = sectors
        rp = RadioParams()
        n = np.asarray(r.occupation(field, rp, ap, gp, 23.0))
        _, dn = r.stellar_mass_distribution(field, gp)
        n_gal = np.asarray(jnp.trapezoid(dn, r.lg_ms, axis=-1))
        assert np.all(n >= 0.0) and np.all(n <= n_gal + 1e-12)
        for comp in ("jet", "core", "sf", "total"):
            phi = np.asarray(r.luminosity_function(field, rp, ap, gp,
                                                   component=comp))
            assert np.all(np.isfinite(phi)) and np.all(phi >= 0.0)
        phi = np.asarray(r.luminosity_function(field, rp, ap, gp))
        ll = np.asarray(r.log10_l150)
        bright = ll > 25.0
        assert np.all(np.diff(phi[bright]) < 0.0)

    def test_the_halo_quantities_are_differentiable(self, sectors, field):
        r, _, _, ap, gp = sectors

        def f(rp, ap):
            return (jnp.sum(jnp.log(r.mean_jet_power(field, rp, ap, gp)))
                    + jnp.sum(r.occupation(field, rp, ap, gp, 23.0)))

        g_r, g_a = jax.grad(f, argnums=(0, 1))(RadioParams(), ap)
        for leaf in jax.tree_util.tree_leaves((g_r, g_a)):
            assert np.all(np.isfinite(np.asarray(leaf)))
        assert float(g_r.log10_f_rl0) > 0.0
        assert float(g_a.mu_bh) > 0.0


class TestSmoothInTheParameters:
    """The jet and core distributions integrate the scatter over fixed log lambda grids, so the
    truncation of the ERDFs at the grids' ends cannot make them jump: their gradients match
    central differences in every parameter that places the scatter."""

    @staticmethod
    def _check(fun, x0, rtol=2e-3):
        g = float(jax.grad(fun)(x0))
        for h in (1e-3, 1e-4):
            fd = (float(fun(x0 + h)) - float(fun(x0 - h))) / (2 * h)
            assert abs(fd - g) <= rtol * max(abs(g), 1e-3), (h, fd, g)

    @pytest.mark.parametrize("name", ["cav_norm", "cav_slope", "sig_cav"])
    def test_the_bright_jet_density_has_its_gradient(self, sectors, name):
        r, _, _, ap, _ = sectors
        rp = RadioParams()
        ll = jnp.linspace(24.0, 28.0, 41)

        def fun(v):
            pdf = r.p_log10_l150_jet(MS, rp.replace(**{name: v}), ap, z=0.1, log10_l150=ll)
            return jnp.sum(jnp.log(pdf + 1e-300))

        self._check(fun, float(getattr(rp, name)))

    @pytest.mark.parametrize("name", ["mu_bh", "al_bh", "sig_bh"])
    def test_the_jet_and_core_densities_have_their_black_hole_gradients(self, sectors, name):
        r, _, _, ap, _ = sectors
        rp = RadioParams()
        ll = jnp.linspace(21.0, 28.0, 36)

        def fun(v):
            a = ap.replace(**{name: v})
            jet = r.p_log10_l150_jet(MS, rp, a, z=0.1, log10_l150=ll)
            core = r.p_log10_l150_core(MS, rp, a, z=0.1, log10_l150=ll)
            frac = r.jet_fraction_above(MS, 25.0, rp, a, z=0.1)
            return (jnp.sum(jnp.log(jet + 1e-300)) + jnp.sum(jnp.log(core + 1e-300))
                    + jnp.sum(jnp.log(frac)))

        self._check(fun, float(getattr(ap, name)))
