r"""The optical AGN (:mod:`ggah_mod.sectors.agn_optical`): bands, types,
[O III], host dilution and the occupation (O1--O3)."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors import agn as A
from ggah_mod.sectors import agn_optical as O
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults

L_SUN = 3.828e33
PC_CM = 3.0856775814913673e18


@pytest.fixture(scope="module")
def sectors():
    gal = GalaxySector("zumandelbaum15")
    agn = A.AgnSector(gal, calibration="off")
    return (O.OpticalAgnSector(agn), agn, A.AgnParams(),
            galaxy_defaults("zumandelbaum15"))


@pytest.fixture(scope="module")
def field(analytic_pk):
    from ggah_mod.halos.field import make_field
    return make_field(PLANCK18, DIFFERENTIABLE, analytic_pk, z=0.0,
                      cm_model="duffy08")


class TestBands:

    @pytest.mark.parametrize("log10_lbol", [45.0, 47.0])
    def test_shen20_corrections_by_hand(self, log10_lbol):
        x = 10.0 ** log10_lbol / (1e10 * L_SUN)
        bc_uv = 1.862 * x ** -0.361 + 4.870 * x ** -0.0063
        bc_b = 3.759 * x ** -0.361 + 9.830 * x ** -0.0063
        assert float(O.log10_lband_shen20(log10_lbol, "1450")) == \
            pytest.approx(log10_lbol - math.log10(bc_uv), abs=1e-12)
        assert float(O.log10_lband_shen20(log10_lbol, "B")) == \
            pytest.approx(log10_lbol - math.log10(bc_b), abs=1e-12)

    def test_the_corrections_at_1e45(self):
        # x = 1e45 / 3.828e43 = 26.12, x^-0.361 = 0.3079, x^-0.0063 = 0.9797:
        # L_bol/L_1450 = 0.573 + 4.771 = 5.344, L_bol/L_B = 1.157 + 9.630 = 10.788
        assert 10 ** (45.0 - float(O.log10_lband_shen20(45.0, "1450"))) == \
            pytest.approx(5.344, abs=2e-3)
        assert 10 ** (45.0 - float(O.log10_lband_shen20(45.0, "B"))) == \
            pytest.approx(10.788, abs=2e-3)

    def test_m1450_by_hand(self):
        log10_nulnu = 46.0
        lnu = 10.0 ** log10_nulnu / (2.99792458e18 / 1450.0)
        m = -2.5 * math.log10(lnu / (4 * math.pi * (10 * PC_CM) ** 2)) - 48.6
        assert float(O.m1450_of_log10_l1450(log10_nulnu)) == \
            pytest.approx(m, abs=1e-10)
        assert m == pytest.approx(-25.117, abs=1e-3)

    def test_the_richards06_ratios(self):
        # Table 3 "All": 45.31-45.32 at r, 45.42-45.44 at B
        assert O.RICHARDS06_TO_B["r"] == pytest.approx(-0.121, abs=1e-3)
        assert O.RICHARDS06_TO_B["K"] == pytest.approx(-0.088, abs=1e-3)
        assert O.A_V_TYPE2 == pytest.approx(4.52, abs=0.01)

    def test_the_temple21_mode_scales_r_and_k_from_its_spectrum(self, sectors):
        s, agn, ap, _ = sectors
        lx = jnp.linspace(42, 46, 5)
        t = O.temple21_to_b()
        assert t["r"] == pytest.approx(-0.249, abs=2e-3)
        assert t["K"] == pytest.approx(-0.060, abs=2e-3)
        assert t["3.4um"] == O.RICHARDS06_TO_B["3.4um"]
        opp = O.OpticalAgnParams(sed="temple21")
        np.testing.assert_allclose(np.asarray(s.log10_band(lx, ap, "r", opp)),
                                   np.asarray(s.log10_band(lx, ap, "B")) + t["r"])
        # 1450 A and B do not depend on the SED mode
        np.testing.assert_array_equal(np.asarray(s.log10_band(lx, ap, "1450", opp)),
                                      np.asarray(s.log10_band(lx, ap, "1450")))

    def test_the_sector_reads_the_agn_bolometric_correction(self, sectors):
        s, agn, ap, _ = sectors
        lx = jnp.linspace(42, 46, 5)
        np.testing.assert_allclose(
            np.asarray(s.log10_l1450(lx, ap)),
            np.asarray(O.log10_lband_shen20(A.log10_lbol_of_lx_duras20(lx))))
        np.testing.assert_allclose(
            np.asarray(s.log10_band(lx, ap, "r")),
            np.asarray(s.log10_band(lx, ap, "B")) + O.RICHARDS06_TO_B["r"])


class TestNumberConservation:

    def test_the_types_add_to_every_agn(self, sectors, field):
        s, agn, ap, gp = sectors
        grid = jnp.linspace(-40.0, -4.0, 721)
        _, p1 = s.luminosity_function_1450(field, ap, gp, m1450=grid)
        _, p2 = s.luminosity_function_1450(field, ap, gp, m1450=grid,
                                           population="type2")
        _, pa = s.luminosity_function_1450(field, ap, gp, m1450=grid,
                                           population="all")
        np.testing.assert_allclose(np.asarray(p1 + p2), np.asarray(pa),
                                   rtol=1e-9, atol=1e-30)
        lx, phix = agn.xlf(field, ap, gp)
        nx = float(jnp.trapezoid(phix, lx))
        assert float(jnp.trapezoid(pa, grid)) == pytest.approx(nx, rel=2e-3)
        assert 0.0 < float(jnp.trapezoid(p1, grid)) < nx

    def test_the_oiii_function_counts_every_agn(self, sectors, field):
        s, agn, ap, gp = sectors
        grid = jnp.linspace(30.0, 50.0, 801)
        _, phi = s.luminosity_function_oiii(field, ap, gp, log10_l_oiii=grid)
        lx, phix = agn.xlf(field, ap, gp)
        assert float(jnp.trapezoid(phi, grid)) == pytest.approx(
            float(jnp.trapezoid(phix, lx)), rel=2e-3)


class TestOiii:

    def test_the_mean_is_lbol_over_3500_with_the_lognormal_factor(self, sectors):
        s, _, ap, _ = sectors
        lx = jnp.linspace(42, 46, 5)
        lbol = 10.0 ** np.asarray(A.log10_lbol_of_lx_duras20(lx))
        sig = O.OpticalAgnParams().sig_oiii
        expect = lbol / 3500.0 * np.exp(0.5 * (sig * np.log(10.0)) ** 2)
        np.testing.assert_allclose(np.asarray(s.mean_l_oiii(lx, ap)), expect,
                                   rtol=2e-4)

    def test_the_function_carries_that_mean(self, sectors, field):
        """The first moment of the [O III] function is the X-ray function
        weighted by the mean line luminosity."""
        s, agn, ap, gp = sectors
        grid = jnp.linspace(30.0, 50.0, 2001)
        _, phi = s.luminosity_function_oiii(field, ap, gp, log10_l_oiii=grid)
        lx, phix = agn.xlf(field, ap, gp)
        lhs = float(jnp.trapezoid(phi * jnp.power(10.0, grid - 40.0), grid))
        rhs = float(jnp.trapezoid(phix * s.mean_l_oiii(lx, ap) / 1e40, lx))
        assert lhs == pytest.approx(rhs, rel=2e-3)


class TestHostAndOccupation:

    def test_bright_agn_outshine_small_hosts(self, sectors):
        s, _, ap, _ = sectors
        f = np.asarray(s.outshine_fraction(jnp.array([42.0, 46.0])[:, None],
                                           jnp.array([10.0, 11.5])[None, :],
                                           ap))
        assert f[1, 0] > 0.99 and f[0, 1] < 1e-3
        assert np.all(f[:, 0] >= f[:, 1])

    def test_dilution_removes_agn(self, sectors, field):
        s, _, ap, gp = sectors
        grid = jnp.linspace(-26.0, -16.0, 11)
        _, p = s.luminosity_function_1450(field, ap, gp, m1450=grid)
        _, pd = s.luminosity_function_1450(field, ap, gp, m1450=grid,
                                           dilution=True)
        assert np.all(np.asarray(pd) <= np.asarray(p) * (1 + 1e-12))
        assert float(pd[-1]) < 0.5 * float(p[-1])
        fr = float(s.outshine_fraction_centrals(field, ap, gp))
        assert 0.0 < fr < 1.0

    def test_the_occupation_integrates_to_the_function(self, sectors, field):
        """n_cen + n_sat over the mass function is the number of type-1 AGN
        brighter than the cut."""
        s, _, ap, gp = sectors
        cut = -20.0
        n_cen, n_sat = s.occupation(field, ap, gp, m1450_max=cut)
        assert n_cen.shape == field.m.shape == n_sat.shape
        assert np.all(np.asarray(n_cen) >= 0) and np.all(np.asarray(n_cen) <= 1)
        lm = jnp.log10(field.m)
        dn = field.dndm * field.m * np.log(10.0)
        n_tot = float(jnp.trapezoid(dn * n_cen, lm)
                      + field.integrate(field.dndm * n_sat))
        grid = jnp.linspace(-40.0, cut, 1201)
        _, phi = s.luminosity_function_1450(field, ap, gp, m1450=grid)
        # the cut is smooth in the occupation (sig_uv), sharp in the
        # integral of the function, which carries the same scatter
        assert n_tot == pytest.approx(float(jnp.trapezoid(phi, grid)),
                                      rel=5e-3)
        n_b, _ = s.occupation(field, ap, gp, m1450_max=-24.0)
        assert np.all(np.asarray(n_b) <= np.asarray(n_cen))
        n_o, _ = s.occupation(field, ap, gp, log10_l_oiii_min=41.0)
        assert np.all(np.isfinite(np.asarray(n_o)))


class TestGradients:

    def _fd(self, f, x, eps):
        return (f(x + eps) - f(x - eps)) / (2 * eps)

    def test_gradients_match_finite_differences(self, sectors, field):
        s, _, ap, gp = sectors
        lm = jnp.log10(field.m)
        dn = field.dndm * field.m * np.log(10.0)

        def n_bright(opp, ap):
            n_cen, _ = s.occupation(field, ap, gp, opp, m1450_max=-21.0,
                                    dilution=True)
            return jnp.trapezoid(dn * n_cen, lm)

        def n_oiii(opp, ap):
            g, phi = s.luminosity_function_oiii(field, ap, gp, opp)
            return jnp.sum(phi * (g > 41.5))

        opp0 = O.OpticalAgnParams()
        g_o, g_a = jax.grad(n_bright, argnums=(0, 1))(opp0, ap)
        g_oiii = jax.grad(n_oiii)(opp0, ap)
        for leaf in jax.tree_util.tree_leaves((g_o, g_a, g_oiii)):
            assert np.all(np.isfinite(np.asarray(leaf)))
        checks = [
            (lambda v: n_bright(opp0.replace(sig_uv=v), ap), opp0.sig_uv,
             g_o.sig_uv, 1e-4),
            (lambda v: n_bright(opp0.replace(host_gr_red=v), ap),
             opp0.host_gr_red, g_o.host_gr_red, 1e-4),
            (lambda v: n_oiii(opp0.replace(log10_kbol_oiii=v), ap),
             opp0.log10_kbol_oiii, g_oiii.log10_kbol_oiii, 1e-4),
            (lambda v: n_bright(opp0, ap.replace(mu_bh=v)), ap.mu_bh,
             g_a.mu_bh, 1e-4),
        ]
        for f, x, g, eps in checks:
            fd = float(self._fd(f, x, eps))
            assert float(g) == pytest.approx(fd, rel=2e-3, abs=1e-14)
        assert float(g_a.mu_bh) > 0.0 and float(g_oiii.log10_kbol_oiii) < 0.0


class TestRefusals:

    def test_unknown_static_modes_are_refused(self, sectors, field):
        s, _, ap, gp = sectors
        with pytest.raises(ValueError, match="sed"):
            s.log10_l1450(44.0, ap, O.OpticalAgnParams(sed="shen20"))
        with pytest.raises(ValueError, match="band"):
            s.log10_band(44.0, ap, "U")
        with pytest.raises(ValueError, match="population"):
            s.luminosity_function_1450(field, ap, gp, population="type3")
        with pytest.raises(ValueError, match="exactly one"):
            s.occupation(field, ap, gp)
        with pytest.raises(ValueError, match="exactly one"):
            s.occupation(field, ap, gp, m1450_max=-22.0,
                         log10_l_oiii_min=41.0)


@pytest.mark.slow
class TestAgainstKulkarni19:
    r"""Sanity check of the type-1 function at the defaults against Kulkarni
    et al. (2019, MNRAS 488, 1035) Model 3 (Table 3, Chebyshev polynomials in
    1 + z), at h = 0.7 in cMpc^-3 mag^-1, converted to the model's h.

    Not a fit: the numbers are recorded, not tuned.  At the defaults (run
    165a2, whose data include Kulkarni et al. 2019) the model is 0.39 dex
    above Model 3 at M_1450 = -26 and z = 0.5, and at z = 1 it is 0.05 dex
    below at M_1450 = -24 and 0.14 dex above at -26.  Each window is 0.4 dex
    wide around the recorded value.
    """

    M3 = {"phi": (-6.942, 0.629, -0.086),
          "mstar": (-15.038, -7.046, 0.772, -0.030),
          "alpha": (-2.888, -0.383), "beta": (-1.602, -0.082)}

    def k19(self, m, z):
        ch = np.polynomial.chebyshev.chebval
        lp, ms, al, be = (ch(1 + z, self.M3[k])
                          for k in ("phi", "mstar", "alpha", "beta"))
        return 10 ** lp / (10 ** (0.4 * (al + 1) * (m - ms))
                           + 10 ** (0.4 * (be + 1) * (m - ms)))

    @pytest.mark.parametrize("z,expect", [
        (1.0, {-24.0: (-0.25, 0.15), -26.0: (-0.06, 0.34)}),
        (0.5, {-26.0: (0.19, 0.59)}),
    ])
    def test_the_type1_function(self, sectors, z, expect):
        from ggah_mod.cosmology.power import make_pk
        from ggah_mod.halos.field import make_field
        try:
            pk = make_pk("emu_pk")
        except Exception as exc:          # pragma: no cover - optional backend
            pytest.skip(f"emu_pk unavailable: {exc}")
        s, _, ap, gp = sectors
        f = make_field(PLANCK18, DIFFERENTIABLE.with_(m_min=1e10, m_max=1e16),
                       pk, z=z)
        m = np.array(sorted(expect))
        _, phi = s.luminosity_function_1450(f, ap, gp, m1450=jnp.asarray(m))
        h = PLANCK18.h
        ref = self.k19(m + 5 * np.log10(0.7 / h), z) / 0.7 ** 3
        resid = np.log10(np.asarray(phi) / ref)
        print(f"z = {z}: log10(model / Kulkarni+19 M3) at {m.tolist()}:",
              np.round(resid, 3).tolist())
        for mi, r in zip(m, resid):
            lo, hi = expect[mi]
            assert lo < r < hi
