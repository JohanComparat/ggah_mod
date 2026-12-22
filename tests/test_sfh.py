r"""The mean star-formation history of centrals (:mod:`ggah_mod.sectors.sfh`).

The contract: the efficiencies are those of Emerge and Diffstar; the mass formed
integrates the rate; the supernova energy is that of the energetics module; the
rate scales with the baryon fraction of the cosmology; the cosmic rate density
is differentiable in the efficiency.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field

diffmah = pytest.importorskip("diffmah", reason="the history extra is absent")
from ggah_mod.sectors import energetics as E  # noqa: E402
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults  # noqa: E402
from ggah_mod.sectors.history import AccretionHistory  # noqa: E402
from ggah_mod.sectors.sfh import (SfhParams, StarFormationHistory,  # noqa: E402
                                  efficiency_emerge, madau_dickinson14,
                                  sfr_efficiency_diffstar)


@pytest.fixture(scope="module")
def field():
    return make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=0.5,
                      m=jnp.logspace(10.0, 15.0, 12))


@pytest.fixture(scope="module")
def sfh():
    return StarFormationHistory(history=AccretionHistory(None, n_t=16), n_t=80)


def test_emerge_efficiency_peaks_at_its_normalisation():
    p = SfhParams()
    for z in (0.0, 1.0):
        a = z / (1.0 + z)
        lgm1 = p.m1_0 + p.m1_z * a
        assert float(efficiency_emerge(lgm1, z, p)) == pytest.approx(
            p.eps_0 + p.eps_z * a, rel=1e-12)


def test_diffstar_efficiency_is_diffstars():
    from diffstar.kernels.main_sequence_kernels import _sfr_eff_plaw
    p = SfhParams()
    lgm = jnp.linspace(10.0, 15.0, 11)
    ref = _sfr_eff_plaw(lgm, p.lgmcrit, p.lgy_at_mcrit, p.indx_lo, p.indx_hi)
    np.testing.assert_allclose(np.asarray(sfr_efficiency_diffstar(lgm, p)),
                               np.asarray(ref), rtol=1e-12)


def test_madau_dickinson_today():
    psi0 = 0.015 / (1.0 + (1.0 / 2.9) ** 5.6)       # their Eq. (15) at z = 0
    assert float(madau_dickinson14(0.0)) == pytest.approx(0.63 * psi0, rel=1e-12)
    assert float(madau_dickinson14(0.0, h=0.6736, imf="salpeter")) == pytest.approx(
        psi0 * 0.6736 / 0.7, rel=1e-12)


def test_the_track_integrates_the_rate(field, sfh):
    tr = sfh.track(field)
    nm, nt = field.m.size, sfh.n_t
    assert tr.sfr.shape == tr.m_formed.shape == (nm, nt)
    assert float(tr.z[-1]) == pytest.approx(0.5)
    assert np.all(np.diff(np.asarray(tr.m_formed), axis=1) >= 0.0)
    np.testing.assert_allclose(np.asarray(tr.m_surv),
                               (1.0 - E.RETURN_FRACTION) * np.asarray(tr.m_formed))
    np.testing.assert_allclose(np.asarray(sfh.e_supernova(tr, 0.3)),
                               np.asarray(E.e_supernova(tr.m_surv, 0.3)))


def test_the_rate_scales_with_the_baryon_fraction(field, sfh):
    """Only f_b reads Omega_b in the rate of Emerge, at a fixed history."""
    lo = field.replace(cosmo=field.cosmo.replace(Omega_b=0.045))
    hi = field.replace(cosmo=field.cosmo.replace(Omega_b=0.055))
    ratio = np.asarray(sfh.track(hi).sfr) / np.asarray(sfh.track(lo).sfr)
    np.testing.assert_allclose(ratio, 0.055 / 0.045, rtol=1e-10)


def test_diffstar_form_with_quenching(field):
    gal = GalaxySector("zumandelbaum15")
    s = StarFormationHistory(gal, AccretionHistory(None, n_t=16), n_t=40,
                             form="diffstar")
    tr = s.track(field, galaxy_params=galaxy_defaults("zumandelbaum15"))
    fq = np.asarray(tr.f_q)
    assert np.all((fq >= 0.0) & (fq <= 1.0)) and fq.max() > 0.5
    with pytest.raises(ValueError):
        StarFormationHistory(form="other")


def test_sfrd_gradient_in_the_efficiency(field, sfh):
    def rho(eps0):
        return sfh.sfrd(field, sfh.track(field, SfhParams().replace(eps_0=eps0)))

    g = jax.grad(rho)(0.05)
    assert np.isfinite(float(g)) and float(g) > 0.0
