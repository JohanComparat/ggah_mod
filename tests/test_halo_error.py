"""The emulator error of the halo quantities (fallback R1): sectors.halo_error."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ggah_mod.sectors as S
import ggah_mod.spectra as SP
from ggah_mod import DIFFERENTIABLE as B
from ggah_mod.cosmology import PLANCK18
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field
from ggah_mod.sectors import halo_error as H

ON = H.HaloErrorParams(ln_dndm_amp=0.04, ln_dndm_tilt=-0.03, ln_bias_amp=-0.05,
                       ln_bias_tilt=0.02, ln_conc_amp=0.08, ln_conc_tilt=-0.05)
OPTS = SP.PkOptions(bnl=False, two_halo_spectrum="cb", two_halo_consistency="linear_deficit")


@pytest.fixture(scope="module")
def field():
    return make_field(PLANCK18, B, make_pk("emu_pk"), z=0.5, calibration="off")


def test_off_returns_the_field(field):
    assert H.halo_error_is_off(None) and H.halo_error_is_off(H.HaloErrorParams())
    assert H.perturb_field(field, H.HaloErrorParams()) is field
    assert not H.halo_error_is_off(H.HaloErrorParams(ln_conc_tilt=1e-3))


def test_the_factors(field):
    f = H.perturb_field(field, ON)
    x = np.log10(np.asarray(field.m)) - H.LOG10_M_PIVOT
    for q, (a, t) in {"dndm": (0.04, -0.03), "bias": (-0.05, 0.02), "conc": (0.08, -0.05)}.items():
        np.testing.assert_allclose(np.asarray(getattr(f, q)) / np.asarray(getattr(field, q)),
                                   np.exp(a + t * x), rtol=1e-13, err_msg=q)
    np.testing.assert_allclose(np.asarray(f.r_s), np.asarray(f.r_delta / f.conc), rtol=1e-14)
    for q in ("m", "sigma", "nu", "r_delta", "pk_cb"):
        assert np.array_equal(np.asarray(getattr(f, q)), np.asarray(getattr(field, q))), q


def test_the_two_halo_term_keeps_its_large_scale_limit(field):
    """The counterterm books what the perturbed dn/dM and b move off the grid,
    so the two-halo matter term still tends to the linear spectrum."""
    split = S.BaryonSplit.from_hot(S.cosmic_baryon_fraction(PLANCK18), jnp.full(field.n_m, 0.1))

    def pmm(fl):
        return SP.spectrum(fl, "matter", "matter", {"matter": S.MatterField()},
                           {"matter": {"split": split}}, options=OPTS)

    p0, p1 = pmm(field), pmm(H.perturb_field(field, ON))
    k = np.asarray(field.k)
    large = k < 0.01
    np.testing.assert_allclose(np.asarray(p1.two_halo)[large] / np.asarray(p0.two_halo)[large],
                               1.0, rtol=1e-6)
    t0, t1 = np.asarray(p0.total), np.asarray(p1.total)
    assert np.max(np.abs(t1[k > 1.0] / t0[k > 1.0] - 1.0)) > 0.01


def test_differentiable_at_zero(field):
    def n_tot(a):
        f = H.perturb_field(field, H.HaloErrorParams(ln_dndm_amp=a))
        return jnp.trapezoid(f.dndm * f.m, jnp.log(f.m))

    g = float(jax.grad(n_tot)(0.0))
    assert g == pytest.approx(float(n_tot(0.0)), rel=1e-12)
