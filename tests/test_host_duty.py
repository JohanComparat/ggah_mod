r"""Stage 9: each wavelength selects its own centrals and satellites.

The contract: the quenched fractions of the galaxy sector reproduce its own
colour occupations; every new AGN and radio freedom is null at its default, bit
for bit; the host term conserves the number of AGN at fixed stellar mass; the
satellite tilts move the satellite fractions the way they say; and the
gradients agree with finite differences.
"""

from agn_pre137n import agn_params_pre137n, radio_params_pre137n, torus_params_pre137n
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


# -- the AGN chain -------------------------------------------------------------

@pytest.fixture(scope="module")
def chain():
    return S9.setup()


@pytest.fixture(scope="module")
def golden():
    return dict(np.load(S9.GOLDEN))


def _sat_fraction(field, agn, ap, gp):
    n_cen, _ = agn.occupation(field, ap, gp)
    n_sat = agn.satellite_occupation(field, ap, gp)
    nd = field.number_density
    return nd(n_sat) / nd(n_cen + n_sat), field.effective_bias(n_cen + n_sat)


class TestTheNullSettingIsUnchanged:
    """Every stage-9 parameter at its default gives the outputs of 33459cc."""

    def test_the_defaults_reproduce_the_goldens_bit_for_bit(self, chain,
                                                            golden):
        out = S9.compute(*chain)
        for k, v in golden.items():
            np.testing.assert_array_equal(out[k], v, err_msg=k)

    def test_the_host_terms_are_exactly_one_when_evaluated(self, chain, golden,
                                                           monkeypatch):
        """The path a traced fit takes, forced at the null: still bit for bit."""
        import ggah_mod.sectors.agn as A
        import ggah_mod.sectors.radio as R
        for mod in (A, R):
            if hasattr(mod, "_is_active"):
                monkeypatch.setattr(mod, "_is_active", lambda v: True)
        out = S9.compute(*chain)
        for k, v in golden.items():
            np.testing.assert_array_equal(out[k], v, err_msg=k)


class TestTheQuenchedHostTerm:

    @pytest.mark.parametrize("log10_a", [-1.0, -0.5, 0.5])
    def test_it_conserves_the_number_at_fixed_stellar_mass(self, chain,
                                                           log10_a):
        """sum over hosts of n(M*, host) D(host) = n(M*), for any A_q."""
        from ggah_mod.sectors.agn import host_duty_ratio
        field, s = chain
        agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
        lg, dn_c, dn_s, f_bar = agn.host_population(field, gp)
        gal = agn.galaxies
        f_c = gal.red_fraction(field, gp, "cen", log10_mstar=lg[:, None])
        f_s = gal.red_fraction(field, gp, "sat", log10_mstar=lg[:, None])
        d_c = host_duty_ratio(f_c, f_bar[:, None], log10_a)
        d_s = host_duty_ratio(f_s, f_bar[:, None], log10_a)
        w = field.dndm[None, :]
        n = field.integrate(w * (dn_c + dn_s), axis=-1)
        n_d = field.integrate(w * (dn_c * d_c + dn_s * d_s), axis=-1)
        ok = np.asarray(n) > 1e-12 * float(np.max(n))
        np.testing.assert_allclose(np.asarray(n_d)[ok], np.asarray(n)[ok],
                                   rtol=1e-12)
        assert not np.allclose(d_s, 1.0)

    def test_suppressing_quenched_hosts_lowers_the_bias(self, chain):
        """At the fallback quenching parameters (Zu & Mandelbaum's published
        ones) the bias and the satellite fraction fall.  At the LS10 colour
        fit (GalaxyParams) the bias falls but the satellite fraction rises:
        there the centrals of 1e11 Msun, where the AGN are, are more often
        quenched (0.93) than the satellites of that stellar mass (0.84)."""
        from ggah_mod.sectors import AgnParams
        from ggah_mod.sectors.galaxies import GalaxyParams
        field, s = chain
        gp = galaxy_defaults("zumandelbaum15")
        f0, b0 = _sat_fraction(field, s["agn"], agn_params_pre137n(), gp)
        f1, b1 = _sat_fraction(field, s["agn"], agn_params_pre137n(log10_a_q=-0.5), gp)
        assert float(b1) < float(b0) and float(f1) < float(f0)
        ls10 = {**gp, **{k: GalaxyParams._PARAMS[k].default
                         for k in ("lg_mh_qc", "mu_c", "lg_mh_qs", "mu_s")}}
        f2, b2 = _sat_fraction(field, s["agn"], agn_params_pre137n(log10_a_q=-0.5),
                               ls10)
        assert float(b2) < float(b0) and float(f2) > float(f0)

    @pytest.mark.parametrize("slope", [-1.0, 1.5])
    def test_the_mass_tilt_conserves_the_number_at_fixed_stellar_mass(
            self, chain, slope):
        """log10 A_q(M*) = log10_a_q + slope (log10 M* - 11): the normalisation is per
        stellar mass, so the tilt keeps n(M*) too, and it moves the satellites."""
        from ggah_mod.sectors import AgnParams
        from ggah_mod.sectors.agn import _log10_a_q, host_duty_ratio
        field, s = chain
        agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
        p = agn_params_pre137n(log10_a_q=-0.5, log10_a_q_mslope=slope)
        lg, dn_c, dn_s, f_bar = agn.host_population(field, gp)
        gal = agn.galaxies
        a = _log10_a_q(p, lg[:, None])
        d_c = host_duty_ratio(gal.red_fraction(field, gp, "cen", log10_mstar=lg[:, None]),
                              f_bar[:, None], a)
        d_s = host_duty_ratio(gal.red_fraction(field, gp, "sat", log10_mstar=lg[:, None]),
                              f_bar[:, None], a)
        w = field.dndm[None, :]
        n = field.integrate(w * (dn_c + dn_s), axis=-1)
        n_d = field.integrate(w * (dn_c * d_c + dn_s * d_s), axis=-1)
        ok = np.asarray(n) > 1e-12 * float(np.max(n))
        np.testing.assert_allclose(np.asarray(n_d)[ok], np.asarray(n)[ok], rtol=1e-12)
        n0 = agn.satellite_occupation(field, agn_params_pre137n(log10_a_q=-0.5), gp)
        n1 = agn.satellite_occupation(field, p, gp)
        assert not np.allclose(np.asarray(n0), np.asarray(n1))

    def test_a_host_term_needs_the_field(self, chain):
        from ggah_mod.sectors import AgnParams
        field, s = chain
        lgm = jnp.log10(field.m)
        gp = galaxy_defaults("zumandelbaum15")
        with pytest.raises(ValueError, match="field"):
            s["agn"].p_active_loglx_given_m(lgm, agn_params_pre137n(log10_a_q=-0.5), gp,
                                            h=field.cosmo.h, z=field.z)

    def test_the_gradient_matches_finite_differences(self, chain):
        from ggah_mod.sectors import AgnParams
        field, s = chain
        agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")

        def n_sat(x):
            return field.number_density(
                agn.satellite_occupation(field, agn_params_pre137n(log10_a_q=x), gp))

        x0, eps = -0.5, 1e-4
        fd = (n_sat(x0 + eps) - n_sat(x0 - eps)) / (2 * eps)
        np.testing.assert_allclose(jax.grad(n_sat)(x0), fd, rtol=1e-6)
        assert np.isfinite(float(jax.grad(n_sat)(0.0)))

        def n_sat_tilt(x):
            return field.number_density(agn.satellite_occupation(
                field, agn_params_pre137n(log10_a_q=-0.5, log10_a_q_mslope=x), gp))

        fd = (n_sat_tilt(-1.0 + eps) - n_sat_tilt(-1.0 - eps)) / (2 * eps)
        np.testing.assert_allclose(jax.grad(n_sat_tilt)(-1.0), fd, rtol=1e-6)
        assert np.isfinite(float(jax.grad(n_sat_tilt)(0.0)))


class TestTheSatelliteHaloMassTilt:

    def test_the_suppression_is_one_sided_and_exactly_one_at_zero(self):
        from ggah_mod.sectors.agn import halo_mass_suppression
        lgm = jnp.linspace(10.0, 16.0, 61)
        for pivot in (12.0, 13.0, 14.5):
            assert np.all(np.asarray(halo_mass_suppression(lgm, 0.0, pivot))
                          == 1.0)
        s = np.asarray(halo_mass_suppression(lgm, 0.5, 13.0))
        assert np.all(np.diff(s) < 0.0) and np.all(s <= 1.0)
        np.testing.assert_allclose(s[0], 1.0, rtol=1e-3)      # 1e10: 3 dex below
        np.testing.assert_allclose(s[-1], 10.0 ** -1.5, rtol=1e-3)  # 1e16: (M/M_p)^-0.5

    def test_the_capped_boost_is_exactly_one_without_boost(self):
        from ggah_mod.sectors.agn import capped_boost
        for f in (0.0, 0.046, 0.5, 1.0, 1.05, 2.0):
            assert float(capped_boost(1.0, f)) == 1.0
        f = jnp.linspace(0.01, 1.0, 50)
        ft = f * capped_boost(30.0, f)
        assert float(jnp.max(ft)) <= 1.0 / (1.0 - np.log(2.0) / 64.0) + 1e-12

    def test_the_satellite_duty_falls_with_host_mass(self, chain):
        """Per host, the satellite AGN are the null's times the suppression;
        the satellite fraction and the bias fall monotonically with
        gamma_sat."""
        from ggah_mod.sectors import AgnParams
        from ggah_mod.sectors.agn import halo_mass_suppression
        field, s = chain
        agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
        n0 = agn.satellite_occupation(field, agn_params_pre137n(), gp)
        n1 = agn.satellite_occupation(field, agn_params_pre137n(gamma_sat=0.5), gp)
        t = halo_mass_suppression(jnp.log10(field.m), 0.5, 13.0)
        ok = np.asarray(n0) > 1e-30
        np.testing.assert_allclose(np.asarray(n1)[ok],
                                   np.asarray(n0 * t)[ok], rtol=1e-12)
        fb = [_sat_fraction(field, agn, agn_params_pre137n(gamma_sat=g), gp)
              for g in (0.0, 0.5, 1.0)]
        f, b = [float(x[0]) for x in fb], [float(x[1]) for x in fb]
        assert f[0] > f[1] > f[2] and b[0] > b[1] > b[2]
        # A higher pivot suppresses less.
        f_hi = float(_sat_fraction(field, agn, agn_params_pre137n(
            gamma_sat=0.5, lg_mh_sat_pivot=14.0), gp)[0])
        assert f[1] < f_hi < f[0]

    def test_the_optical_and_mid_ir_satellites_inherit_both_terms(self, chain):
        from ggah_mod.sectors import AgnParams, OpticalAgnParams, TorusParams
        field, s = chain
        gp = galaxy_defaults("zumandelbaum15")
        o, t = s["agn_optical"], s["torus"]
        nd = field.number_density

        def sats(ap):
            _, n_o = o.occupation(field, ap, gp, OpticalAgnParams(),
                                  m1450_max=-22.0)
            n_t = (t.wise_occupation(field, ap, gp, torus_params_pre137n())
                   - t.wise_occupation(field, ap, gp, torus_params_pre137n(),
                                       satellites=False))
            return float(nd(n_o)), float(nd(n_t))

        base = sats(agn_params_pre137n())
        for ap in (agn_params_pre137n(gamma_sat=0.5), agn_params_pre137n(log10_a_q=-0.5)):
            moved = sats(ap)
            assert moved[0] != base[0] and moved[1] != base[1]
        # The tilt depends on the host alone, so per host it is exact.
        from ggah_mod.sectors.agn import halo_mass_suppression
        _, n0 = o.occupation(field, agn_params_pre137n(), gp, OpticalAgnParams(),
                             m1450_max=-22.0)
        _, n1 = o.occupation(field, agn_params_pre137n(gamma_sat=0.5), gp,
                             OpticalAgnParams(), m1450_max=-22.0)
        t = halo_mass_suppression(jnp.log10(field.m), 0.5, 13.0)
        ok = np.asarray(n0) > 1e-30
        np.testing.assert_allclose(np.asarray(n1)[ok], np.asarray(n0 * t)[ok],
                                   rtol=1e-12)

    def test_the_gradient_matches_finite_differences(self, chain):
        from ggah_mod.sectors import AgnParams
        field, s = chain
        gp = galaxy_defaults("zumandelbaum15")

        def n_sat(x):
            return field.number_density(s["agn"].satellite_occupation(
                field, agn_params_pre137n(gamma_sat=x), gp))

        def n_sat_pivot(x):
            return field.number_density(s["agn"].satellite_occupation(
                field, agn_params_pre137n(gamma_sat=0.5, lg_mh_sat_pivot=x), gp))

        eps = 1e-4
        fd = (n_sat_pivot(13.0 + eps) - n_sat_pivot(13.0 - eps)) / (2 * eps)
        g = jax.grad(n_sat_pivot)(13.0)
        assert float(g) > 0.0
        np.testing.assert_allclose(g, fd, rtol=1e-6)
        x0 = 0.5
        fd = (n_sat(x0 + eps) - n_sat(x0 - eps)) / (2 * eps)
        np.testing.assert_allclose(jax.grad(n_sat)(x0), fd, rtol=1e-6)


# -- the jet mode -------------------------------------------------------------

def _radio(field, s, rp, gp):
    r = s["radio"]
    from ggah_mod.sectors import AgnParams
    ap = agn_params_pre137n()
    n_all = r.occupation(field, rp, ap, gp, r.log10_l150_min)
    n_cen = r.occupation(field, rp, ap, gp, r.log10_l150_min, satellites=False)
    nd = field.number_density
    return float(nd(n_all - n_cen) / nd(n_all)), float(field.effective_bias(n_all))


class TestTheJetHostTerms:

    def test_fewer_satellite_jets_lower_the_satellite_fraction_and_bias(
            self, chain):
        from ggah_mod.sectors import RadioParams
        field, s = chain
        gp = galaxy_defaults("zumandelbaum15")
        f0, b0 = _radio(field, s, radio_params_pre137n(), gp)
        f1, b1 = _radio(field, s, radio_params_pre137n(f_sat_rl=0.3), gp)
        f2, _ = _radio(field, s, radio_params_pre137n(gamma_sat_rl=0.5), gp)
        assert f1 < f0 and b1 < b0 and f2 < f0

    def test_kappa_puts_jets_at_the_centres_of_massive_haloes(self, chain):
        """The boost acts above the pivot only: the central jets of light
        haloes are kept and those of massive haloes added, so the satellite
        fraction falls.  The bias barely moves (1.462 to 1.457 at kappa_rl =
        0.5): at the stage-8 defaults f_RL is already one above 10^11.4 Msun
        at z = 0.3, so the jets added are those of group centrals."""
        from ggah_mod.sectors import AgnParams, RadioParams
        field, s = chain
        gp = galaxy_defaults("zumandelbaum15")
        f0, b0 = _radio(field, s, radio_params_pre137n(), gp)
        f1, b1 = _radio(field, s, radio_params_pre137n(kappa_rl=0.5), gp)
        assert f1 < f0
        r = s["radio"]
        c0 = r.occupation(field, radio_params_pre137n(), agn_params_pre137n(), gp, 23.0,
                          satellites=False)
        c1 = r.occupation(field, radio_params_pre137n(kappa_rl=0.5), agn_params_pre137n(), gp,
                          23.0, satellites=False)
        lgm = np.log10(np.asarray(field.m))
        ratio = np.asarray(c1 / c0)
        ok = np.asarray(c0) > 1e-30
        assert np.all(ratio[ok & (lgm > 13.5)] > 1.0)
        assert np.all(ratio[ok] >= 1.0)

    def test_the_central_jet_duty_stays_below_one(self, chain):
        from ggah_mod.sectors import RadioParams
        from ggah_mod.sectors.agn import capped_boost, halo_mass_suppression
        field, s = chain
        r, p = s["radio"], radio_params_pre137n(kappa_rl=2.0)
        f_rl = r.f_rl(r.lg_ms, p, field.z)
        lgm = jnp.log10(field.m)
        boost = halo_mass_suppression(lgm, -p.kappa_rl, p.lg_mh_rl_pivot)
        ft = f_rl[None, :] * capped_boost(boost[:, None], f_rl[None, :])
        # The smooth cap overshoots one by at most 1/(1 - ln 2/64) - 1.
        assert float(jnp.max(ft)) <= 1.0 / (1.0 - np.log(2.0) / 64.0) + 1e-12

    @pytest.mark.parametrize("kw", [dict(log10_a_sf_rl=-0.4), dict(log10_a_sf_rl=0.5),
                                    dict(log10_a_sf_rl=-0.4, log10_a_sf_rl_mslope=-1.4),
                                    dict(log10_a_sf_rl_mslope=1.0)])
    def test_the_star_forming_term_conserves_jets_at_fixed_mstar(self, chain, kw):
        from ggah_mod.sectors import RadioParams
        field, s = chain
        r, gp = s["radio"], galaxy_defaults("zumandelbaum15")
        _, dn = r.stellar_mass_distribution(field, gp)
        _, dn_j = r.jet_distribution(field, radio_params_pre137n(**kw), gp)
        w = field.dndm[None, :]
        n = np.asarray(field.integrate(w * dn.T, axis=-1))
        n_j = np.asarray(field.integrate(w * dn_j.T, axis=-1))
        ok = n > 1e-12 * n.max()
        np.testing.assert_allclose(n_j[ok], n[ok], rtol=1e-12)
        assert not np.allclose(dn_j, dn)

    @pytest.mark.parametrize("name,x0", [("kappa_rl", 0.3), ("f_sat_rl", 0.5),
                                         ("log10_a_sf_rl", -0.4),
                                         ("log10_a_sf_rl_mslope", -1.4),
                                         ("gamma_sat_rl", 0.5)])
    def test_the_gradient_matches_finite_differences(self, chain, name, x0):
        from ggah_mod.sectors import AgnParams, RadioParams
        field, s = chain
        r, gp = s["radio"], galaxy_defaults("zumandelbaum15")

        def bias(x):
            occ = r.occupation(field, radio_params_pre137n(**{name: x}), agn_params_pre137n(), gp,
                               r.log10_l150_min)
            return field.effective_bias(occ)

        eps = 1e-4
        fd = (bias(x0 + eps) - bias(x0 - eps)) / (2 * eps)
        np.testing.assert_allclose(jax.grad(bias)(x0), fd, rtol=1e-5,
                                   atol=1e-10)
