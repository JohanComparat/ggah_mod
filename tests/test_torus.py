r"""The mid-IR torus (:mod:`ggah_mod.sectors.torus`) and the free
Compton-thick fraction: I1 and I2 of the plan."""

from agn_pre137n import agn_params_pre137n, obscuration_params_pre137n, torus_params_pre137n
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors import agn as A
from ggah_mod.sectors import torus as T
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults


@pytest.fixture(scope="module")
def sectors():
    gal = GalaxySector("zumandelbaum15")
    agn = A.AgnSector(gal, calibration="off")
    return T.TorusSector(agn), agn, agn_params_pre137n(), galaxy_defaults("zumandelbaum15")


@pytest.fixture(scope="module")
def field(analytic_pk):
    from ggah_mod.halos.field import make_field
    return make_field(PLANCK18, DIFFERENTIABLE, analytic_pk, z=0.0,
                      cm_model="duffy08")


class TestStalevski16:

    @pytest.mark.parametrize("tau", [3, 5, 10])
    @pytest.mark.parametrize("view", T.TORUS_VIEWS)
    def test_the_inverse_inverts(self, tau, view):
        _, r_max = T.STALEVSKI16[(tau, view)]
        r = jnp.linspace(0.05, 0.8 * r_max, 9)
        c = T.covering_factor_stalevski16(r, tau, view)
        np.testing.assert_allclose(
            np.asarray(T.torus_ratio_stalevski16(c, tau, view)), np.asarray(r),
            rtol=2e-3)

    def test_type2_sees_less_torus_light_at_a_given_covering(self):
        """The anisotropy Stalevski et al. correct for: the edge-on torus
        hides its own hot inner face."""
        c = jnp.array([0.3, 0.5, 0.7])
        assert np.all(np.asarray(T.torus_ratio_stalevski16(c, 5, "type2"))
                      < np.asarray(T.torus_ratio_stalevski16(c, 5, "type1")))

    def test_the_published_curve(self):
        # Table 1, tau = 5, type 1, at R = 0.4
        assert float(T.covering_factor_stalevski16(0.4, 5, "type1")) == \
            pytest.approx(-0.0601471 * 0.4 ** 4 + 0.47493 * 0.4 ** 3
                          - 1.04546 * 0.16 + 1.20218 * 0.4 + 0.195615)


class TestTheFreeComptonThickFraction:

    def test_the_default_is_the_run_137n_v51d_fit(self):
        """Comparat et al. (2019)'s 0.3 stays the module constant; the default
        is the run-137n_v51d MAP, and it is the thick share at every luminosity."""
        assert A.F_THICK == 0.3
        assert A.ObscurationParams().f_thick == 0.521
        br = A.obscuration_branches(jnp.linspace(40, 46, 13), 0.5)
        np.testing.assert_allclose(np.asarray(br["thick"]), 0.521, atol=1e-6)

    def test_it_moves_agn_between_thin_and_thick(self):
        """Below the changeover the obscured fraction is the faint branch, so
        f_thick only moves AGN between the thin and thick classes; above it
        the bright branch carries f_thick, as in Comparat et al. (2019)."""
        lx = jnp.linspace(40, 42.5, 6)
        br = A.obscuration_branches(lx, 0.5, obscuration_params_pre137n(f_thick=0.1))
        ref = A.obscuration_branches(lx, 0.5, obscuration_params_pre137n())
        np.testing.assert_allclose(np.asarray(br["thick"]), 0.1, atol=1e-6)
        np.testing.assert_allclose(np.asarray(br["thin"] + br["thick"]),
                                   np.asarray(ref["thin"] + ref["thick"]),
                                   rtol=1e-9)


class TestTheTorus:

    def test_i2_the_stern15_check_is_finite_and_bounded(self, sectors):
        t, _, ap, _ = sectors
        res = np.asarray(t.stern15_residual(jnp.linspace(42, 45.5, 8), 0.1, ap))
        assert np.all(np.isfinite(res)) and np.all(np.abs(res) < 1.0)

    def test_the_6um_function_counts_every_agn(self, sectors, field):
        """Number conservation: the 6 micron function integrates to the
        intrinsic X-ray function, Compton-thick AGN included."""
        t, agn, ap, gp = sectors
        grid = jnp.linspace(36.0, 50.0, 561)
        g, phi6 = t.luminosity_function_6um(field, ap, gp, log10_l6=grid)
        lx, phix = agn.xlf(field, ap, gp)
        n6 = float(jnp.trapezoid(phi6, g))
        nx = float(jnp.trapezoid(phix, lx))
        assert n6 == pytest.approx(nx, rel=2e-3)

    def test_the_thick_branch_follows_f_thick(self, sectors, field):
        t, _, ap, gp = sectors

        def n_thick(op):
            g, phi = t.luminosity_function_6um(field, ap, gp, op=op,
                                               branches=("thick",))
            return jnp.trapezoid(phi, g)

        lo = float(n_thick(obscuration_params_pre137n(f_thick=0.1)))
        hi = float(n_thick(obscuration_params_pre137n(f_thick=0.5)))
        assert hi > 3.0 * lo
        g = jax.grad(n_thick)(obscuration_params_pre137n())
        assert np.isfinite(float(g.f_thick)) and float(g.f_thick) > 0.0

    def test_the_gradient_reaches_the_torus_and_the_agn(self, sectors, field):
        t, _, ap, gp = sectors

        def total(tp, ap):
            g, phi = t.luminosity_function_6um(field, ap, gp, tp)
            return jnp.sum(phi * jnp.power(10.0, g - 44.0))

        g_t, g_a = jax.grad(total, argnums=(0, 1))(torus_params_pre137n(), ap)
        assert float(g_t.log10_f6) > 0.0
        for leaf in jax.tree_util.tree_leaves((g_t, g_a)):
            assert np.all(np.isfinite(np.asarray(leaf)))

    def test_unknown_views_are_refused(self, sectors):
        t, _, ap, _ = sectors
        with pytest.raises(ValueError, match="view"):
            t.log10_l6(43.0, 0.1, ap, view="sideways")


class TestTheWiseSelection:

    def test_a_power_law_has_the_textbook_colour(self, sectors):
        t = sectors[0]
        for a in (0.5, 1.0, 1.5, 2.0):
            a1, a2 = t.agn_lnu(44.0, torus_params_pre137n(alpha_mir=a))
            assert float(t.w1_w2(a1, a2)) == pytest.approx(
                2.5 * a * np.log10(T.WISE_W2_UM / T.WISE_W1_UM)
                + T.WISE_VEGA_W1_W2, abs=1e-10)

    def test_a_host_alone_is_blue_and_an_agn_alone_is_red(self, sectors):
        t = sectors[0]
        h1, h2 = t.host_lnu(jnp.array([10.0, 10.5, 11.0, 11.5]), 0.1)
        c = np.asarray(t.w1_w2(h1, h2))
        assert np.all(c < 0.5) and np.all(c > -0.2)
        a1, a2 = t.agn_lnu(44.0)
        assert float(t.w1_w2(a1, a2)) > T.STERN12_CUT

    def test_the_selection_favours_bright_agn_in_small_hosts(self, sectors):
        t, _, ap, _ = sectors
        lx = jnp.linspace(41.0, 46.0, 11)
        f = np.asarray(t.wise_selected_fraction(lx[:, None],
                                                jnp.array([10.0, 11.5])[None, :],
                                                0.1, ap))
        assert np.all((f >= 0.0) & (f <= 1.0))
        assert np.all(np.diff(f[6:, :], axis=0) >= -1e-12)   # above the step
        assert np.all(f[:, 0] >= f[:, 1] - 1e-12)
        assert f[-1, 0] > 0.9 and f[0, 1] < 0.05

    def test_an_unreachable_cut_selects_nothing(self, sectors):
        t, _, ap, _ = sectors
        f = t.wise_selected_fraction(45.0, 10.0, 0.1, ap,
                                     torus_params_pre137n(alpha_mir=0.2))
        assert float(f) == 0.0

    def test_the_wise_occupation(self, sectors, field):
        t, agn, ap, gp = sectors
        n = np.asarray(t.wise_occupation(field, ap, gp))
        assert np.all(np.isfinite(n)) and np.all(n >= 0.0)
        # never more than every active AGN of the halo
        log10m, dens, sat = t._branch_densities(field, ap, gp, None)
        n_all = sum(np.trapezoid(np.asarray(dens[b]), np.asarray(agn.loglx),
                                 axis=-1) for b in dens)
        assert np.all(n <= n_all * (1 + 1e-9) + 1e-300 + _sat_total(t, field, ap, gp))
        # a redder cut keeps fewer
        n_red = np.asarray(t.wise_occupation(field, ap, gp, cut=1.0))
        assert np.all(n_red <= n + 1e-15) and np.any(n_red < n)
        g = jax.grad(lambda tp: jnp.sum(t.wise_occupation(field, ap, gp, tp)))(
            torus_params_pre137n())
        for leaf in jax.tree_util.tree_leaves(g):
            assert np.all(np.isfinite(np.asarray(leaf)))
        assert float(g.log10_f6) > 0.0 and float(g.log10_l34_per_msun) < 0.0


def _sat_total(t, field, ap, gp):
    """Every active satellite AGN per halo, the satellites' ceiling."""
    agn = t.agn
    if not agn.has_satellites(ap):
        return 0.0
    lg_ms, dn, prob_s = agn._satellite_kernel(field, ap, gp)
    per = np.trapezoid(np.asarray(prob_s), np.asarray(agn.loglx), axis=-1)
    return np.asarray(agn._satellite_duty(ap)) * np.trapezoid(
        np.asarray(dn) * per[:, None], np.asarray(lg_ms), axis=0)
