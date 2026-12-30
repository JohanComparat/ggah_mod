"""The free response of the matter field (fallback R2): sectors.response."""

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
from ggah_mod.sectors import response as R

OPTS = SP.PkOptions(bnl=False)
#: A response of a few per cent at every knot, different at each, with a redshift term.
COEF = dict(dlns_a0=0.01, dlns_a1=-0.03, dlns_a2=-0.06, dlns_a3=-0.10, dlns_a4=-0.08,
            dlns_a5=-0.04, dlns_b0=0.0, dlns_b1=0.02, dlns_b2=0.03, dlns_b3=0.05,
            dlns_b4=0.02, dlns_b5=-0.01)


@pytest.fixture(scope="module")
def field():
    return make_field(PLANCK18, B, make_pk("emu_pk"), z=0.7, calibration="off")


@pytest.fixture(scope="module")
def split(field):
    """Hot gas holding 0.1 of each halo's mass, stars as in test_fast_sectors_spectra."""
    return S.BaryonSplit.from_hot(S.cosmic_baryon_fraction(PLANCK18), jnp.full(field.n_m, 0.1))


def _pmm(field, split, response=None, other=None):
    p = {"split": split}
    if response is not None:
        p["response"] = response
    return np.asarray(SP.spectrum(field, "matter", other or "matter", {"matter": S.MatterField()},
                                  {"matter": p}, options=OPTS).total)


class TestBasis:
    def test_the_hats_sum_to_one_above_the_first_knot_and_vanish_below_the_zero(self):
        k = np.geomspace(1e-3, 100.0, 400)
        b = np.asarray(R.response_basis(k))
        assert b.shape == (6, k.size)
        assert np.all(b[:, k <= R.K_ZERO] == 0.0)
        np.testing.assert_allclose(b[:, k >= R.KNOTS[0]].sum(axis=0), 1.0, rtol=1e-14)
        for j, kj in enumerate(R.KNOTS):
            row = np.asarray(R.response_basis(np.array([kj])))[:, 0]
            np.testing.assert_allclose(row, np.eye(6)[j], atol=1e-14)

    def test_the_form_is_that_of_the_feasibility_study(self):
        """Linear in z about the pivot, at each knot: a_j + b_j (z - 0.35)."""
        p = R.MatterResponseParams(**COEF)
        k = np.array(R.KNOTS)
        for z in (0.0, 0.35, 1.5):
            want = [COEF[f"dlns_a{j}"] + COEF[f"dlns_b{j}"] * (z - R.Z_PIVOT) for j in range(6)]
            np.testing.assert_allclose(np.asarray(R.delta_ln_s(k, z, p)), want, atol=1e-14)

    def test_defaults_are_off_and_carry_the_prior_of_the_proposal(self):
        p = R.MatterResponseParams()
        assert R.response_is_off(p) and R.response_is_off(None)
        assert not R.response_is_off(p.replace(dlns_b3=1e-3))
        for name, par in R.MatterResponseParams._PARAMS.items():
            assert par.default == 0.0 and par.prior.sigma == 0.1, name


class TestOnTheMatterField:
    def test_off_is_bit_for_bit(self, field, split):
        base = _pmm(field, split)
        assert np.array_equal(_pmm(field, split, R.MatterResponseParams()), base)

    def test_the_auto_spectrum_takes_the_response_and_the_cross_its_square_root(self, field, split):
        p = R.MatterResponseParams(**COEF)
        dl = np.asarray(R.delta_ln_s(field.k, field.z, p))
        base, on = _pmm(field, split), _pmm(field, split, p)
        np.testing.assert_allclose(on / base, np.exp(dl), rtol=1e-12)

    def test_the_suppression_takes_the_response(self, field, split):
        """The reference without baryons carries none, so S becomes S e^dlnS."""
        p = R.MatterResponseParams(**COEF)
        sectors = {"matter": S.MatterField()}
        _, s0 = SP.matter_suppression(field, sectors, {"matter": {"split": split}}, options=OPTS)
        _, s1 = SP.matter_suppression(field, sectors, {"matter": {"split": split, "response": p}},
                                      options=OPTS)
        dl = np.asarray(R.delta_ln_s(field.k, field.z, p))
        np.testing.assert_allclose(np.asarray(s1) / np.asarray(s0), np.exp(dl), rtol=1e-12)
        large = np.asarray(field.k) <= R.K_ZERO
        np.testing.assert_array_equal(np.asarray(s1)[large], np.asarray(s0)[large])

    def test_a_cross_spectrum_with_the_gas_takes_half(self, field, split):
        p = R.MatterResponseParams(**COEF)
        sectors = {"matter": S.MatterField(), "gas": S.HotGasDPM(backend=B)}

        def cross(resp):
            mp = {"split": split} if resp is None else {"split": split, "response": resp}
            return np.asarray(SP.spectrum(field, "matter", "gas", sectors,
                                          {"matter": mp, "gas": S.DpmParams()}, options=OPTS).total)

        dl = np.asarray(R.delta_ln_s(field.k, field.z, p))
        np.testing.assert_allclose(cross(p) / cross(None), np.exp(0.5 * dl), rtol=1e-12)

    def test_differentiable_at_zero(self, field, split):
        i = int(np.argmin(np.abs(np.asarray(field.k) - 2.5)))

        def f(a3):
            p = R.MatterResponseParams(dlns_a3=a3)
            return jnp.log(SP.spectrum(field, "matter", "matter", {"matter": S.MatterField()},
                                       {"matter": {"split": split, "response": p}},
                                       options=OPTS).total[i])

        g = float(jax.grad(f)(0.0))
        want = float(R.response_basis(field.k)[3, i])   # d ln P / d a_3 = B_3(k), 1 at the knot
        assert want > 0.9 and g == pytest.approx(want, rel=1e-10)
