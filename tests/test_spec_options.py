r"""The 1.8.0 options in a specification: off by default, refused where they do
not apply, and equal to the direct calls where they do."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod.observables.spec import (
    Cl, ObservableSpec, Statistic, WTheta, Wp, Xi, XiMultipole, make_model,
)


class TestDefaultsAreOff:
    def test_a_wp_without_options_is_the_177_statistic(self):
        s = Wp("wp", "galaxies", "galaxies", [1.0], pi_max=60.0, z=0.25)
        assert (s.rsd, s.fog, s.multipole, s.non_limber,
                s.non_limber_ell_max) == (None, False, None, False, None)
        assert not s.needs_growth_rate

    def test_a_cl_without_options_is_the_177_statistic(self):
        s = Cl("cl", "galaxies", "galaxies", [100.0], kernel_a="c", kernel_b="c")
        assert not s.non_limber and s.rsd is None

    def test_positional_construction_is_unchanged(self):
        s = Statistic("x", "xi", "galaxies", "galaxies", (1.0,), 0.3)
        assert s == Xi("x", "galaxies", "galaxies", [1.0], z=0.3)


class TestRefusals:
    def test_kaiser_on_wp(self):
        with pytest.raises(ValueError, match="does not take"):
            Wp("wp", "g", "g", [1.0], pi_max=60.0, z=0.25, rsd="kaiser")

    def test_fog_without_the_halo_model(self):
        with pytest.raises(ValueError, match="fingers of God"):
            Wp("wp", "g", "g", [1.0], pi_max=60.0, z=0.25, rsd="vdb13", fog=True)
        with pytest.raises(ValueError, match="fingers of God"):
            Wp("wp", "g", "g", [1.0], pi_max=60.0, z=0.25, fog=True)

    def test_a_multipole_needs_rsd(self):
        with pytest.raises(ValueError, match="needs rsd"):
            XiMultipole("x", "g", "g", [1.0], z=0.3, ell=2, rsd=None)

    def test_a_multipole_kaiser_does_not_have(self):
        with pytest.raises(ValueError, match="0, 2 or 4"):
            XiMultipole("x", "g", "g", [1.0], z=0.3, ell=1, rsd="vdb13")

    def test_angular_kaiser_needs_non_limber(self):
        with pytest.raises(ValueError, match="non_limber=True"):
            Cl("cl", "g", "g", [100.0], kernel_a="c", kernel_b="c", rsd="kaiser")

    def test_non_limber_on_a_real_space_statistic(self):
        with pytest.raises(ValueError, match="only 'cl' and 'wtheta'"):
            Statistic("w", "wp", "g", "g", (1.0,), 0.3, 60.0, non_limber=True)

    def test_a_multipole_on_another_kind(self):
        with pytest.raises(ValueError, match="only kind 'xi_ell'"):
            Statistic("x", "xi", "g", "g", (1.0,), 0.3, multipole=2)

    def test_wtheta_takes_the_same_options_as_cl(self):
        s = WTheta("w", "g", "g", [0.01], kernel_a="c", kernel_b="c",
                   non_limber=True, rsd="kaiser")
        assert s.needs_growth_rate


def _dummy_model(spec, **kw):
    return make_model(spec, fields_at=lambda zz: (), sectors={}, kernels={},
                      cosmo=None, **kw)


class TestTheGrowthRateArgument:
    def test_it_is_required_with_rsd(self):
        spec = ObservableSpec((Wp("wp", "g", "g", [1.0], pi_max=60.0, z=0.25,
                                  rsd="vdb13"),))
        with pytest.raises(ValueError, match="growth_rate"):
            _dummy_model(spec)

    def test_it_is_refused_without(self):
        spec = ObservableSpec((Wp("wp", "g", "g", [1.0], pi_max=60.0, z=0.25),))
        with pytest.raises(ValueError, match="never read"):
            _dummy_model(spec, growth_rate=lambda zz, c: jnp.ones(len(zz)))


@pytest.mark.slow
class TestThroughTheModel:
    """The options through ``make_model`` equal the direct calls."""

    @pytest.fixture(scope="class")
    def setup(self):
        import ggah_mod.observables as OB
        import ggah_mod.sectors as S
        import ggah_mod.spectra as SP
        from ggah_mod import DIFFERENTIABLE as B
        from ggah_mod.cosmology import PLANCK18, make_pk
        from ggah_mod.cosmology.growth import growth_rate
        from ggah_mod.halos.field import make_field, make_fields

        pk = make_pk("emu_pk")
        field = make_field(PLANCK18, B, pk, z=0.25)
        k = np.asarray(field.k)
        sectors = {"galaxies": S.GalaxySector("zheng07", backend=B)}
        params = {"galaxies": S.galaxy_defaults("zheng07")}
        z, chi = OB.limber_grid(PLANCK18, z_max=1.0, n=24, backend=B)
        counts = OB.number_counts(z, chi, jnp.exp(-0.5 * ((z - 0.4) / 0.08) ** 2))
        rp, ell = np.logspace(-1, 1.5, 6), np.array([20.0, 50.0, 200.0, 2000.0])
        spec = ObservableSpec((
            Wp("wp_real", "galaxies", "galaxies", rp, pi_max=40.0, z=0.25),
            Wp("wp_vdb", "galaxies", "galaxies", rp, pi_max=40.0, z=0.25,
               rsd="vdb13"),
            Wp("wp_fog", "galaxies", "galaxies", rp, pi_max=40.0, z=0.25,
               rsd="halo", fog=True),
            XiMultipole("xi2", "galaxies", "galaxies", [5.0, 20.0], z=0.25,
                        ell=2, rsd="halo"),
            Cl("cl", "galaxies", "galaxies", ell, kernel_a="counts",
               kernel_b="counts"),
            Cl("cl_nl", "galaxies", "galaxies", ell, kernel_a="counts",
               kernel_b="counts", non_limber=True, rsd="kaiser"),
        ))

        def gr(zz, c):
            return growth_rate(np.asarray(zz), c, pk, variant="cold")

        model = make_model(spec, fields_at=lambda zz: make_fields(PLANCK18, B, pk, zz),
                           sectors=sectors, kernels={"counts": counts},
                           cosmo=PLANCK18, backend=B, z_proj=np.asarray(z), k=k,
                           growth_rate=gr)
        out, vec = jax.jit(model)(params)
        return dict(OB=OB, SP=SP, B=B, field=field, k=k, sectors=sectors,
                    params=params, rp=rp, ell=ell, out=out, vec=vec, gr=gr,
                    pk=pk, z=np.asarray(z), counts=counts, model=model)

    def test_the_real_space_wp_is_untouched(self, setup):
        s = setup
        p = s["SP"].spectrum(s["field"], "galaxies", "galaxies", s["sectors"],
                             s["params"])
        direct = s["OB"].wp(s["rp"], (s["k"], p.total), pi_max=40.0, backend=s["B"])
        assert np.allclose(np.asarray(s["out"]["wp_real"]), np.asarray(direct),
                           rtol=1e-12)

    @pytest.mark.parametrize("name, model, fog", [("wp_vdb", "vdb13", False),
                                                  ("wp_fog", "halo", True)])
    def test_wp_equals_the_direct_call(self, setup, name, model, fog):
        s = setup
        p = s["SP"].spectrum(s["field"], "galaxies", "galaxies", s["sectors"],
                             s["params"])
        from ggah_mod.cosmology import PLANCK18
        f = s["gr"]((0.25,), PLANCK18)[0]
        t = s["SP"].redshift_space_terms(s["field"], "galaxies", "galaxies",
                                         s["sectors"], s["params"], f=f,
                                         model=model, fog=fog)
        direct = s["OB"].wp(s["rp"], (s["k"], p.total), pi_max=40.0, rsd=t,
                            backend=s["B"])
        assert np.allclose(np.asarray(s["out"][name]), np.asarray(direct),
                           rtol=1e-10)

    def test_the_options_change_the_large_scales(self, setup):
        out = setup["out"]
        ratio = np.asarray(out["wp_vdb"] / out["wp_real"])
        assert np.all(ratio > 1.0) and ratio[-1] > 1.3
        assert np.all(np.diff(ratio) > 0)

    def test_the_angular_correction_is_zero_above_ell_max(self, setup):
        out = setup["out"]
        ratio = np.asarray(out["cl_nl"] / out["cl"])
        assert ratio[-1] == 1.0 and abs(ratio[0] - 1.0) > 1e-2

    def test_the_data_vector_follows_the_spec(self, setup):
        s = setup
        parts = [np.asarray(s["out"][name]) for name, _, _ in s["model"].plan.slices]
        assert np.array_equal(np.concatenate(parts), np.asarray(s["vec"]))
