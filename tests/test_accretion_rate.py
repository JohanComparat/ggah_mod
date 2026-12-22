"""The mean accretion rate of Bera & Diemer (2026), against Colossus 1.4.0."""

import jax
import numpy as np
import pytest

from ggah_mod.cosmology import Cosmology
from ggah_mod.cosmology.amplitude import sigma8
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.accretion import accretion_rate_bera26, gamma_dyn_bera26

colossus = pytest.importorskip("colossus")
from colossus.cosmology import cosmology as cc  # noqa: E402
from colossus.halo import accretion_history as ah  # noqa: E402
from colossus.lss import peaks  # noqa: E402

M = np.logspace(10.5, 15.0, 8)
ZS = (0.0, 0.3, 1.0, 2.0)
#: Colossus's critical overdensity (``collapseOverdensity``, no corrections).
DELTA_C_COLOSSUS = 1.686470199841145


def _set_colossus(cosmo, s8):
    cc.setCosmology("ggah_test", flat=True, H0=100.0 * cosmo.h,
                    Om0=cosmo.Omega_m, Ob0=cosmo.Omega_b, sigma8=s8,
                    ns=cosmo.n_s, persistence="")


@pytest.fixture(scope="module")
def massless():
    return Cosmology(sum_mnu=0.0, nu_hierarchy="massless")


@pytest.fixture(scope="module")
def emu():
    return make_pk("emu_pk")


def test_formula_equals_colossus(massless):
    """Given Colossus's peak height, slope and growth exponent, the rate is Colossus's to rounding."""
    _set_colossus(massless, 0.81)
    co = cc.getCurrent()
    for z in ZS:
        nu = peaks.peakHeight(M, z)
        neff = peaks.powerSpectrumSlope(nu, z, slope_type="sigma")
        alpha = -co.growthFactor(z, derivative=1) * (1.0 + z) / co.growthFactor(z)
        ours = np.asarray(gamma_dyn_bera26(nu, neff, alpha))
        np.testing.assert_allclose(ours, ah.marModelBera26(M, z), rtol=1e-12)


def test_end_to_end_against_colossus(massless, emu):
    """With the same cosmology and sigma8, the rate is within 2 per cent of Colossus.

    The residual is the linear spectrum: ``emu_pk`` (CLASS) against the
    Eisenstein & Hu (1998) spectrum Colossus uses by default; CLASS itself
    gives 0.84 to 0.95 per cent at these masses and redshifts.
    """
    k = np.logspace(-4, 2, 512)
    s8 = float(sigma8(np.asarray(emu.pk_cb(k, 0.0, massless)), k))
    _set_colossus(massless, s8)
    ref = np.array([ah.marModelBera26(M, z) for z in ZS])
    ours = np.asarray(accretion_rate_bera26(M, np.array(ZS), massless, emu,
                                            delta_c=DELTA_C_COLOSSUS))
    assert ours.shape == (len(ZS), M.size)
    np.testing.assert_allclose(ours, ref, rtol=0.02)


def test_scalar_redshift_shape(massless, emu):
    out = accretion_rate_bera26(M, 0.3, massless, emu)
    assert out.shape == (M.size,)
    assert np.all(np.isfinite(np.asarray(out))) and np.all(np.asarray(out) > 0)


@pytest.mark.parametrize("name", ["Omega_m", "ln10A_s", "n_s"])
def test_gradient_in_cosmology(name, emu):
    """The rate of a 1e13 Msun/h halo at z = 0.3 has a finite derivative in the cosmology."""
    base = Cosmology()

    def rate(x):
        return accretion_rate_bera26(np.array([1e13]), 0.3,
                                     base.replace(**{name: x}), emu)[0]

    g = jax.grad(rate)(getattr(base, name))
    assert np.isfinite(float(g)) and float(g) != 0.0
