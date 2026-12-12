r"""Stage 9: each wavelength selects its own centrals and satellites.

The contract: the quenched fractions of the galaxy sector reproduce its own
colour occupations; every new AGN and radio freedom is null at its default, bit
for bit; the host term conserves the number of AGN at fixed stellar mass; the
satellite tilts move the satellite fractions the way they say; and the
gradients agree with finite differences.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults
from ggah_mod.sectors.occupation import colour_bin_occupation, n_cen_zu15, n_sat_zu15

import _stage9_outputs as S9


@pytest.fixture(scope="module")
def pk():
    from ggah_mod.cosmology.power import make_pk
    return make_pk("emu_pk")


@pytest.fixture(scope="module")
def field(pk):
    from ggah_mod.halos.field import make_field
    return make_field(PLANCK18, DIFFERENTIABLE, pk, z=0.3)


@pytest.fixture(scope="module")
def gal():
    """zu15 with the zu16 quenching parameters of :class:`GalaxyParams`,
    which ``galaxy_defaults("zumandelbaum15")`` does not carry."""
    from ggah_mod.sectors.galaxies import GalaxyParams
    q = {k: GalaxyParams._PARAMS[k].default
         for k in ("lg_mh_qc", "mu_c", "lg_mh_qs", "mu_s")}
    return (GalaxySector("zumandelbaum15"),
            {**galaxy_defaults("zumandelbaum15"), **q})


class TestTheRedFraction:

    def test_it_is_the_colour_occupations_ratio(self, field, gal):
        """At 200m, zu16's red occupation over zu15's is the red fraction."""
        g, gp = gal
        red = GalaxySector("zumandelbaum16_red")
        n_c, n_s = red.occupation(field, galaxy_defaults("zumandelbaum16_red"))
        n_c0, n_s0 = g.occupation(field, gp)
        ok = np.asarray(n_s0) > 1e-30
        np.testing.assert_allclose(n_c / n_c0, g.red_fraction(field, gp, "cen"),
                                   rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(np.asarray(n_s / n_s0)[ok],
                                   np.asarray(g.red_fraction(field, gp, "sat"))[ok],
                                   rtol=1e-12, atol=1e-15)

    @pytest.mark.parametrize("form", ["hybrid", "separable"])
    def test_the_separable_forms_match_colour_bin_occupation(self, field, form):
        """In a 0.02 dex bin the ratio is the fraction at the bin centre."""
        g = GalaxySector("zumandelbaum16_red", quenching=form)
        p = dict(galaxy_defaults("zumandelbaum16_red"))
        h = field.cosmo.h
        lo = 10.6                                     # h^-2 Msun, zu15 units
        lgm = jnp.log10(field.m)
        zu = {k: p[k] for k in ("lg_m1h", "lg_m0star", "beta", "delta",
                                 "gamma", "sigma_lnmstar", "eta", "fc")}
        sat = {k: p[k] for k in ("bsat", "beta_sat", "bcut", "beta_cut",
                                 "alpha_sat")}
        from ggah_mod.sectors.occupation import (SEPARABLE_QUENCHING_DEFAULTS,
                                                 separable_env_fractions)
        q = {**p, **SEPARABLE_QUENCHING_DEFAULTS}
        f_c, f_s = separable_env_fractions(lgm, q, form)
        kw = dict(lg_ms_q=q["lg_ms_q"], mu_ms=q["mu_ms"], a_mq=q["a_mq"],
                  dlg=0.02)
        args = (lambda t: n_cen_zu15(lgm, t, **zu),
                lambda t: n_sat_zu15(lgm, t, **zu, **sat), lo, lo + 0.02,
                f_c, f_s)
        rc, rs = colour_bin_occupation(*args, colour="red", **kw)
        bc, bs = colour_bin_occupation(*args, colour="blue", **kw)
        mid = lo + 0.01 - 2.0 * np.log10(h)          # physical Msun
        ms = jnp.full(lgm.shape, mid)
        ok = np.asarray(rs + bs) > 1e-20
        okc = np.asarray(rc + bc) > 1e-20
        np.testing.assert_allclose(
            np.asarray(rc / (rc + bc))[okc],
            np.asarray(g.red_fraction(field, p, "cen", log10_mstar=ms))[okc],
            rtol=1e-10)
        np.testing.assert_allclose(
            np.asarray(rs / (rs + bs))[ok],
            np.asarray(g.red_fraction(field, p, "sat", log10_mstar=ms))[ok],
            rtol=1e-10)

    def test_the_masses_are_translated_to_200m(self, pk, gal):
        from ggah_mod.halos.field import make_field
        from ggah_mod.halos.mass_definitions import translate_mass
        from ggah_mod.sectors.occupation import quenched_fraction_zu16
        g, gp = gal
        f_c = make_field(PLANCK18, DIFFERENTIABLE, pk, z=0.3, mdef="200c")
        m200m, _, _ = translate_mass(f_c.m, f_c.conc, "200c", "200m", 0.3,
                                     f_c.cosmo)
        want = quenched_fraction_zu16(jnp.log10(m200m), gp["lg_mh_qc"],
                                      gp["mu_c"])
        got = g.red_fraction(f_c, gp, "cen")
        np.testing.assert_allclose(got, want, rtol=1e-14)
        assert np.all(np.asarray(m200m) > np.asarray(f_c.m))

    def test_the_population_mean_is_the_red_stellar_mass_function(self, field,
                                                                  gal):
        """f_bar(M*) = (Phi_red,cen + Phi_red,sat) / (Phi_cen + Phi_sat)."""
        g, gp = gal
        red = GalaxySector("zumandelbaum16_red")
        lg, pc, ps = g.stellar_mass_function(field, gp, msun=True)
        _, rc, rs = red.stellar_mass_function(
            field, galaxy_defaults("zumandelbaum16_red"), msun=True)
        sel = slice(20, 200, 15)
        want = ((rc + rs) / (pc + ps))[sel]
        np.testing.assert_allclose(g.mean_red_fraction(field, gp, lg[sel]),
                                   want, rtol=1e-10)
        fb = np.asarray(g.mean_red_fraction(field, gp, jnp.linspace(9, 12, 7)))
        assert np.all(np.diff(fb) > 0) and fb[0] > 0 and fb[-1] < 1

    def test_the_gradient_reaches_the_quenching_masses(self, field, gal):
        g, gp = gal
        lg = jnp.array([10.0, 10.8, 11.4])

        def fbar(x):
            return jnp.sum(g.mean_red_fraction(field, {**gp, "lg_mh_qs": x}, lg))

        x0, eps = float(gp["lg_mh_qs"]), 1e-4
        fd = (fbar(x0 + eps) - fbar(x0 - eps)) / (2 * eps)
        ad = jax.grad(fbar)(x0)
        assert float(ad) < 0.0
        np.testing.assert_allclose(ad, fd, rtol=1e-6)
