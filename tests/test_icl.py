"""The intracluster light (``sectors.icl``): its fraction, its profile, the seventh
fraction of the split, and the closure that books it."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod.sectors import icl as I
from ggah_mod.sectors import matter as MT

F_B = 0.157
P = I.IclParams(f_icl=0.013, f_icl_mslope=-0.06, log10_c_icl_ratio=1.0)


def _parts(field):
    m = np.asarray(field.m)
    f_cen = 0.01 * (m / 1e12) ** -0.3
    f_sat = 0.004 * (m / 1e13) ** 0.2
    f_ret = 0.12 * np.ones_like(m)
    return f_ret, f_cen, f_sat


class TestTheFraction:
    def test_the_default_is_off(self):
        assert I.IclParams().f_icl == 0.0
        assert I.icl_is_off(None) and I.icl_is_off(I.IclParams())
        assert not I.icl_is_off(P)

    def test_a_traced_amplitude_is_never_off(self):
        seen = []

        def f(a):
            seen.append(I.icl_is_off(I.IclParams(f_icl=a)))
            return a
        jax.grad(f)(0.0)
        assert seen == [False]

    def test_the_form(self, stub_field):
        f = np.asarray(I.icl_fraction(stub_field, P))
        lg = np.log10(np.asarray(stub_field.m))
        want = (0.013 * 10.0 ** (-0.06 * (lg - 13.0))
                / (1.0 + np.exp(-(lg - 12.0) / 0.25)))
        np.testing.assert_allclose(f, want, rtol=1e-12)
        assert np.all(f[lg < 11.0] < 0.025 * 0.013 * 10.0 ** (0.06 * 2.0))

    def test_it_is_differentiable_in_its_parameters(self, stub_field):
        def total(theta):
            p = I.IclParams(f_icl=theta[0], f_icl_mslope=theta[1])
            return jnp.sum(I.icl_fraction(stub_field, p))
        g = np.asarray(jax.grad(total)(jnp.array([0.013, -0.06])))
        assert np.all(np.isfinite(g)) and np.all(g != 0.0)


class TestTheProfile:
    def test_a_ratio_of_one_is_the_dark_matter(self, stub_field):
        u = I.icl_uk(stub_field, I.IclParams())
        np.testing.assert_array_equal(np.asarray(u), np.asarray(stub_field.u_nfw()))

    def test_a_larger_ratio_is_more_concentrated(self, stub_field):
        u0 = np.asarray(stub_field.u_nfw())
        u2 = np.asarray(I.icl_uk(stub_field, I.IclParams(log10_c_icl_ratio=2.0)))
        np.testing.assert_allclose(u2[0], 1.0, atol=1e-4)
        k = np.asarray(stub_field.k)
        hi = k > 3.0
        assert np.all(u2[hi] >= u0[hi] - 1e-12)
        assert np.any(u2[hi] > u0[hi] + 1e-3)


class TestTheSeventhFraction:
    def test_without_light_the_split_is_the_six_part_one(self, stub_field):
        f_ret, f_cen, f_sat = _parts(stub_field)
        a = MT.BaryonSplit.from_retained(F_B, f_ret, f_cen, f_sat)
        b = MT.BaryonSplit.from_retained(F_B, f_ret, f_cen, f_sat, f_icl=None)
        assert a.f_icl is None
        for n in ("f_collisionless", "f_hot", "f_star_cen", "f_star_sat",
                  "f_cold", "f_ejected"):
            np.testing.assert_array_equal(np.asarray(getattr(a, n)),
                                          np.asarray(getattr(b, n)))

    def test_the_light_comes_out_of_the_hot_gas(self, stub_field):
        f_ret, f_cen, f_sat = _parts(stub_field)
        f_icl = I.icl_fraction(stub_field, P)
        a = MT.BaryonSplit.from_retained(F_B, f_ret, f_cen, f_sat)
        b = MT.BaryonSplit.from_retained(F_B, f_ret, f_cen, f_sat, f_icl=f_icl)
        np.testing.assert_allclose(np.asarray(a.f_hot - b.f_hot), np.asarray(f_icl),
                                   rtol=1e-10, atol=1e-16)
        np.testing.assert_array_equal(np.asarray(a.f_ejected), np.asarray(b.f_ejected))
        np.testing.assert_allclose(np.asarray(b.f_retained), f_ret, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(b.f_baryon), F_B, rtol=1e-12)
        assert float(jnp.max(jnp.abs(b.residual()))) < 1e-12

    def test_from_hot_adds_it_to_the_retained_baryons(self, stub_field):
        _, f_cen, f_sat = _parts(stub_field)
        f_icl = I.icl_fraction(stub_field, P)
        f_hot = 0.08 * np.ones_like(f_cen)
        a = MT.BaryonSplit.from_hot(F_B, f_hot, f_cen, f_sat)
        b = MT.BaryonSplit.from_hot(F_B, f_hot, f_cen, f_sat, f_icl=f_icl)
        np.testing.assert_allclose(np.asarray(a.f_ejected - b.f_ejected),
                                   np.asarray(f_icl), rtol=1e-10, atol=1e-16)
        assert float(jnp.max(jnp.abs(b.residual()))) < 1e-12

    def test_it_is_a_pytree_leaf(self, stub_field):
        f_ret, f_cen, f_sat = _parts(stub_field)
        s = MT.BaryonSplit.from_retained(F_B, f_ret, f_cen, f_sat,
                                         f_icl=I.icl_fraction(stub_field, P))
        assert len(jax.tree_util.tree_leaves(s)) == 7
        out = jax.jit(lambda x: x.f_icl * 2.0)(s)
        np.testing.assert_allclose(np.asarray(out), 2.0 * np.asarray(s.f_icl))


class TestTheMatterWeights:
    def test_without_light_they_are_bit_for_bit(self, stub_field):
        f_ret, f_cen, f_sat = _parts(stub_field)
        s = MT.BaryonSplit.from_retained(F_B, f_ret, f_cen, f_sat)
        a = MT.matter_weights(stub_field, s)
        b = MT.matter_weights(stub_field, s, u_icl=I.icl_uk(stub_field, P))
        np.testing.assert_array_equal(np.asarray(a.w_extended), np.asarray(b.w_extended))

    def test_the_mass_is_conserved(self, stub_field):
        f_ret, f_cen, f_sat = _parts(stub_field)
        s = MT.BaryonSplit.from_retained(F_B, f_ret, f_cen, f_sat,
                                         f_icl=I.icl_fraction(stub_field, P))
        w = MT.MatterField().weights(stub_field,
                                     {"split": s, "u_icl": I.icl_uk(stub_field, P)})
        r = MT.MatterField.mass_conservation_residual(stub_field, w)
        assert float(jnp.max(jnp.abs(r))) < 1e-4

    def test_concentrated_light_raises_the_small_scale_weight(self, stub_field):
        """At fixed retained baryons, light on a concentrated profile instead of hot
        gas on the dark matter's adds weight above k ~ 1 h/Mpc in groups."""
        f_ret, f_cen, f_sat = _parts(stub_field)
        f_icl = I.icl_fraction(stub_field, P)
        a = MT.matter_weights(stub_field,
                              MT.BaryonSplit.from_retained(F_B, f_ret, f_cen, f_sat))
        b = MT.matter_weights(stub_field,
                              MT.BaryonSplit.from_retained(F_B, f_ret, f_cen, f_sat,
                                                           f_icl=f_icl),
                              u_icl=I.icl_uk(stub_field, P))
        k = np.asarray(stub_field.k)
        lg = np.log10(np.asarray(stub_field.m))
        j = np.argmin(np.abs(lg - 14.0))
        hi = (k > 2.0) & (k < 30.0)
        assert np.all(np.asarray(b.w_extended)[hi, j] > np.asarray(a.w_extended)[hi, j])

    def test_the_default_profile_is_the_satellites(self, stub_field):
        f_ret, f_cen, f_sat = _parts(stub_field)
        s = MT.BaryonSplit.from_retained(F_B, f_ret, f_cen, f_sat,
                                         f_icl=I.icl_fraction(stub_field, P))
        u_sat = I.icl_uk(stub_field, I.IclParams(log10_c_icl_ratio=0.5))
        a = MT.matter_weights(stub_field, s, u_sat=u_sat)
        b = MT.matter_weights(stub_field, s, u_sat=u_sat, u_icl=u_sat)
        np.testing.assert_array_equal(np.asarray(a.w_extended), np.asarray(b.w_extended))


def test_the_light_needs_the_closure():
    from ggah_mod.sectors import HotGasDPM
    with pytest.raises(ValueError, match="feedback='closure'"):
        HotGasDPM(icl=P)


@pytest.mark.slow
class TestTheClosureBooksTheLight:
    """``HotGasDPM(feedback="closure", icl=...)``: the light releases no energy,
    cannot be expelled, and comes out of the hot gas, in the budget and in the
    split."""

    @pytest.fixture(scope="class")
    def setup(self):
        from ggah_mod import DIFFERENTIABLE
        from ggah_mod.cosmology import PLANCK18
        from ggah_mod.cosmology.power import make_pk
        from ggah_mod.halos.field import make_field
        from ggah_mod.sectors import (AgnParams, AgnSector, GalaxySector, HotGasDPM,
                                      galaxy_defaults)
        fld = make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=0.0)
        gal = GalaxySector("zumandelbaum15")
        agn = AgnSector(gal)

        def gas(icl):
            return HotGasDPM(backend=DIFFERENTIABLE, feedback="closure", agn=agn,
                             galaxies=gal, icl=icl)
        return fld, gas, AgnParams(), galaxy_defaults("zumandelbaum15")

    def _split(self, setup, icl):
        from ggah_mod.sectors import DpmParams, EjectaSector
        fld, gas, ap, gp = setup
        g = gas(icl)
        return g, EjectaSector.split_from_gas(fld, g, DpmParams(), agn_params=ap,
                                              galaxies_params=gp)

    def test_a_zero_amplitude_is_bit_for_bit(self, setup):
        from ggah_mod.sectors import DpmParams
        fld, gas, ap, gp = setup
        g0, s0 = self._split(setup, None)
        g1, s1 = self._split(setup, I.IclParams())
        assert s1.f_icl is None
        for n in ("f_hot", "f_star_cen", "f_star_sat", "f_ejected"):
            np.testing.assert_array_equal(np.asarray(getattr(s0, n)),
                                          np.asarray(getattr(s1, n)))
        np.testing.assert_array_equal(
            np.asarray(g0.feedback_budget(fld, DpmParams(), ap, gp)),
            np.asarray(g1.feedback_budget(fld, DpmParams(), ap, gp)))

    def test_the_light_comes_out_of_the_hot_gas(self, setup):
        """At the default coupling the closure sits near its cap at 1e13-1e14, so
        the light also lowers what it expels; the hot gas stays above the floor."""
        from ggah_mod.cosmology import PLANCK18
        from ggah_mod.sectors import DpmParams
        fld, gas, ap, gp = setup
        g0, s0 = self._split(setup, None)
        g, s = self._split(setup, P)
        f_icl = np.asarray(I.icl_fraction(fld, P))
        np.testing.assert_allclose(np.asarray(s.f_icl), f_icl, rtol=1e-12)
        # no energy, so the same ratio q; a lower cap, so no less retained
        q0 = np.asarray(g0._closure(fld, ap, gp)[3])
        np.testing.assert_array_equal(np.asarray(g._closure(fld, ap, gp)[3]), q0)
        d_ret = np.asarray(s.f_retained - s0.f_retained)
        assert np.all(d_ret >= -1e-15) and np.all(d_ret <= f_icl * (1.0 + 1e-9))
        floor = g.energetics.f_retained_min
        assert float(jnp.min(s.f_hot)) > floor
        np.testing.assert_allclose(np.asarray(s.f_baryon),
                                   float(MT.cosmic_baryon_fraction(PLANCK18)), atol=1e-7)
        # the DPM's budget and its mass view hold the split's hot gas
        np.testing.assert_allclose(
            np.asarray(s.f_hot),
            np.asarray(g.feedback_budget(fld, DpmParams(), ap, gp)), rtol=1e-6)
        w = g.weights(fld, DpmParams(), view="mass", agn_params=ap, galaxies_params=gp)
        np.testing.assert_allclose(np.asarray(w.at_large_scales()),
                                   np.asarray(s.f_hot * fld.m), rtol=1e-5)
