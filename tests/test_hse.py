r"""Heated gas in hydrostatic equilibrium (:mod:`ggah_mod.sectors.hse`).

The contract: the solution obeys the hydrostatic equation and holds the gas
mass and the heat it was given; at zero heat the gas sector is unchanged bit
for bit; and every gradient is finite and matches finite differences.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors import agn as A
from ggah_mod.sectors import budget as B
from ggah_mod.sectors import gas as G
from ggah_mod.sectors import hse as H
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults
from ggah_mod.sectors.matter import cosmic_baryon_fraction

M = jnp.array([1e12, 1e13, 1e14, 1e15])
CONC = jnp.array([8.3, 7.4, 6.5, 5.6])
F_GAS = jnp.array([0.054, 0.073, 0.092, 0.113])
#: a heat of a tenth to a third of the thermal energy of each halo
E_TH = jnp.array([6e14, 3e16, 1e18, 3e19]) * 0.3
F_B = float(cosmic_baryon_fraction(PLANCK18))
Z = 0.2


def solve(e_th=None, p=None, f_gas=F_GAS, **kw):
    return H.solve_hse(M, Z, PLANCK18, CONC, f_gas, F_B, e_th, p, "200m", **kw)


@pytest.fixture(scope="module")
def sectors():
    gal = GalaxySector("zumandelbaum15")
    return (A.AgnSector(gal, calibration="off"), gal, A.AgnParams(),
            galaxy_defaults("zumandelbaum15"))


@pytest.fixture(scope="module")
def field():
    from ggah_mod.cosmology.power import make_pk
    from ggah_mod.halos.field import make_field
    return make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=Z)


def _gas(sectors, f_th=None, hse=None):
    agn, gal, _, _ = sectors
    budget = None if f_th is None else B.ChannelBudget(
        B.BudgetParams().replace(f_th=f_th))
    return G.HotGasDPM(backend=DIFFERENTIABLE, feedback="closure", agn=agn,
                       galaxies=gal, budget=budget, hse=hse)


class TestTheSolution:

    def test_the_molecular_weight_is_the_gas_sectors(self):
        assert H.MU_GAS == pytest.approx(0.59, abs=0.005)

    @pytest.mark.parametrize("e_th", [None, E_TH])
    def test_it_holds_the_mass_and_the_heat(self, e_th):
        s = solve(e_th)
        np.testing.assert_allclose(s.f_gas, F_GAS, rtol=1e-9)
        want = np.zeros(4) if e_th is None else np.asarray(e_th)
        np.testing.assert_allclose(s.e_th, want, rtol=1e-8, atol=1e-30)

    @pytest.mark.parametrize("alpha_nt", [0.0, 0.3])
    def test_it_is_hydrostatic(self, alpha_nt):
        r"""d ln P_tot/d ln r = -mu m_p GM/r (1 - alpha)/kT, by differences."""
        from ggah_mod.halos.mass_definitions import parse_mass_def
        from ggah_mod.halos.profiles import g_nfw
        s = solve(E_TH, H.HseParams(alpha_nt=alpha_nt), n_x=800)
        x = np.asarray(s.x)
        alpha = alpha_nt * x ** 0.8
        lnp = np.log(np.asarray(s.p_e) / (1.0 - alpha))
        got = np.gradient(lnp, np.log(x), axis=1)[:, 5:-5]
        r = np.asarray(parse_mass_def("200m").radius(M, Z, PLANCK18))[:, None] * x
        m_r = np.asarray(M[:, None] * g_nfw(CONC[:, None] * x)
                         / g_nfw(CONC)[:, None])
        v2 = 4.30091e-9 * m_r / (r / (1 + Z))
        want = -(H.MU_GAS * 938272.088 * v2 / 8.98755e10
                 * (1 - alpha) / np.asarray(s.kt))[:, 5:-5]
        np.testing.assert_allclose(got, want, rtol=2e-3)

    def test_the_heat_is_the_integral_it_claims(self):
        """E_th/E_thermal = <Delta K/K>, weighted by the pressure."""
        s = solve(E_TH)
        dk = np.asarray(s.delta_k0)[:, None]         # a_dep = 0: a floor
        x, p, k = (np.asarray(v) for v in (s.x, s.p_e, s.k))
        w = p * x ** 3
        share = (np.trapezoid(w * dk / k, np.log(x), axis=1)
                 / np.trapezoid(w, np.log(x), axis=1))
        np.testing.assert_allclose(share, s.e_th / s.e_thermal, rtol=1e-6)

    def test_the_entropy_is_the_baseline_plus_a_floor(self):
        ref, hot = solve(), solve(E_TH)
        slope = np.gradient(np.log(np.asarray(ref.k)), np.log(np.asarray(ref.x)),
                            axis=1)
        np.testing.assert_allclose(slope, 1.1, rtol=1e-6)
        np.testing.assert_allclose(
            np.asarray(hot.k - ref.k),
            np.asarray(hot.delta_k0)[:, None] * np.ones(hot.x.size), rtol=1e-7)

    def test_the_baseline_is_voit05(self):
        """1.32 K_200 at R_200c, with K_200 formed by hand."""
        from ggah_mod.cosmology.background import hubble_e
        r200 = (3e14 / (4 * np.pi * 200 * 2.77536627e11
                        * float(hubble_e(0.0, PLANCK18)) ** 2)) ** (1 / 3)
        kt = 0.5 * H.MU_GAS * 938272.088 * 4.30091e-9 * 1e14 / r200 / 8.98755e10
        rho = 1.87834e-29 * PLANCK18.h ** 2               # critical, g/cm^3
        n = 200 * F_B * rho / (1.14 * 1.67262e-24)
        got = H.k_gravitational(jnp.array([[r200]]), jnp.array([1e14]), 0.0,
                                PLANCK18, jnp.array([6.0]), F_B, mdef="200c")
        assert float(got[0, 0]) == pytest.approx(1.32 * kt / n ** (2 / 3),
                                                 rel=1e-3)

    def test_ejection_alone_leaves_the_temperature(self):
        """k_depletion = 2/3: n_e and P_e scale together with f_gas."""
        a, b = solve(), solve(f_gas=0.5 * F_GAS)
        np.testing.assert_allclose(a.kt, b.kt, rtol=1e-8)
        np.testing.assert_allclose(b.n_e, 0.5 * a.n_e, rtol=1e-8)

    def test_without_depletion_groups_have_no_solution(self):
        """Why k_depletion is not zero: at 1e13 the undepleted entropy holds
        more gas than the closure leaves, whatever the boundary pressure."""
        s = solve(p=H.HseParams(k_depletion=0.0))
        assert float(s.f_gas[1]) > 1.1 * float(F_GAS[1])

    def test_the_grid_is_converged(self):
        a, b = solve(E_TH), solve(E_TH, n_x=1536)
        np.testing.assert_allclose(a.delta_k0, b.delta_k0, rtol=2e-3)
        np.testing.assert_allclose(a.e_thermal, b.e_thermal, rtol=1e-3)

    def test_heat_raises_the_temperature_and_flattens_the_core(self):
        ref, hot = solve(), solve(E_TH)
        assert np.all(hot.e_thermal > ref.e_thermal)
        assert np.all(hot.kt[:, 0] > ref.kt[:, 0])
        assert np.all(hot.n_e[:, 0] < ref.n_e[:, 0])
        assert np.all(hot.n_e[:, -1] > ref.n_e[:, -1])

    def test_the_hot_fraction(self):
        m = PLANCK18.h * 10 ** jnp.array([9.0, 11.75, 14.0])
        np.testing.assert_allclose(H.hot_fraction(m, PLANCK18), [0, 0.5, 1],
                                   atol=1e-6)


class TestGradients:

    @pytest.mark.parametrize("name", ["k_norm", "k_slope", "k_depletion",
                                      "a_dep", "alpha_nt", "n_nt"])
    def test_every_parameter_against_differences(self, name):
        def f(v):
            p = H.HseParams(alpha_nt=0.2, a_dep=0.1).replace(**{name: v})
            s = solve(E_TH, p)
            return jnp.sum(jnp.log(s.p_e[:, ::40])) + jnp.sum(jnp.log(s.kt[:, 60]))
        v0 = float(getattr(H.HseParams(alpha_nt=0.2, a_dep=0.1), name))
        g, h = float(jax.grad(f)(v0)), 1e-4
        fd = float(f(v0 + h) - f(v0 - h)) / (2 * h)
        assert g == pytest.approx(fd, rel=1e-5)

    def test_the_heat_and_the_gas_fraction(self):
        def f(a):
            s = solve(E_TH * a[0], f_gas=F_GAS * a[1])
            return jnp.sum(jnp.log(s.p_e[:, ::40]))
        g = np.asarray(jax.grad(f)(jnp.array([1.0, 1.0])))
        h = 1e-4
        fd = [float(f(jnp.array([1 + h, 1.0])) - f(jnp.array([1 - h, 1.0]))),
              float(f(jnp.array([1.0, 1 + h])) - f(jnp.array([1.0, 1 - h])))]
        np.testing.assert_allclose(g, np.array(fd) / (2 * h), rtol=1e-5)

    def test_at_zero_heat(self):
        """The null point has the one-sided derivative, finite and not zero."""
        def f(a):
            return jnp.sum(jnp.log(solve(E_TH * a).kt[:, 60]))
        g = float(jax.grad(f)(0.0))
        assert g == pytest.approx(float(f(1e-5) - f(0.0)) / 1e-5, rel=1e-3)
        assert g > 0.0


class TestTheGasSector:

    @pytest.mark.parametrize("view", ["pressure", "xray", "mass", "density"])
    def test_no_heat_is_the_closure_bit_for_bit(self, field, sectors, view):
        _, _, ap, gp = sectors
        kw = dict(agn_params=ap, galaxies_params=gp)
        ref = _gas(sectors).weights(field, G.DpmParams(), view, **kw)
        new = _gas(sectors, 0.0, H.HydrostaticGas()).weights(
            field, G.DpmParams(), view, **kw)
        np.testing.assert_array_equal(np.asarray(new.w_extended),
                                      np.asarray(ref.w_extended))

    def test_heat_moves_the_profiles_and_keeps_the_gas(self, field, sectors):
        _, _, ap, gp = sectors
        kw = dict(agn_params=ap, galaxies_params=gp)
        cold = _gas(sectors, 0.3)
        hot = _gas(sectors, 0.3, H.HydrostaticGas())
        p = G.DpmParams()
        a = cold._feedback_amplitude(field, p, ap, gp)
        b = hot._feedback_amplitude(field, p, ap, gp)
        geo = (field.m, field.z, field.cosmo, p)
        at = dict(mdef=field.mdef, conc=field.conc)
        np.testing.assert_allclose(
            np.asarray(hot.gas_mass(*geo, amplitude=b, **at)),
            np.asarray(cold.gas_mass(*geo, amplitude=a, **at)), rtol=1e-10)
        r = 0.3 * hot._r_delta(field.m, field.z, field.cosmo,
                               field.mdef)[:, None] * jnp.ones((1, 3))
        assert np.all(hot.temperature(r, *geo, amplitude=b, **at)
                      > cold.temperature(r, *geo, amplitude=a, **at))
        w = hot.weights(field, p, "pressure", **kw).w_extended
        assert np.all(np.isfinite(np.asarray(w)))

    def test_the_gradient_in_f_th_matches_differences(self, field, sectors):
        _, _, ap, gp = sectors

        def f(f_th):
            g = _gas(sectors, f_th, H.HydrostaticGas())
            a = g._feedback_amplitude(field, G.DpmParams(), ap, gp)
            return jnp.sum(jnp.log(g.y_amplitude(
                field.m, field.z, field.cosmo, G.DpmParams(), field.mdef,
                conc=field.conc, amplitude=a)))
        g, h = float(jax.grad(f)(0.3)), 1e-4
        assert g == pytest.approx(float(f(0.3 + h) - f(0.3 - h)) / (2 * h),
                                  rel=1e-4)

    def test_it_needs_a_budget(self, sectors):
        with pytest.raises(ValueError, match="channel budget"):
            _gas(sectors, hse=H.HydrostaticGas())
        with pytest.raises(ValueError, match="channel budget"):
            G.HotGasDPM(backend=DIFFERENTIABLE, hse=H.HydrostaticGas(),
                        budget=B.ChannelBudget())
