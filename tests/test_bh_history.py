r"""The black hole grown along the mean accretion history (:mod:`ggah_mod.sectors.bh_history`).

The contract: the grown mass starts at the relation's and only grows; the
radiated energy is the time integral of the luminosity; a halo offset passed
by hand equals the field's; the accreted density integrates the luminosity
density exactly for a constant one.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18, cosmic_time
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field

diffmah = pytest.importorskip("diffmah", reason="the history extra is absent")
from ggah_mod.sectors import agn as A  # noqa: E402
from ggah_mod.sectors.bh_history import (ERG_PER_MSUN_C2,  # noqa: E402
                                         BlackHoleHistory, accreted_density)
from ggah_mod.sectors.energetics import EnergeticsParams  # noqa: E402
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults  # noqa: E402
from ggah_mod.sectors.history import AccretionHistory  # noqa: E402


@pytest.fixture(scope="module")
def chain():
    field = make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=0.1,
                       m=jnp.logspace(11.5, 14.5, 5))
    gal = GalaxySector("zumandelbaum15")
    agn = A.AgnSector(gal, calibration="off")
    bh = BlackHoleHistory(AccretionHistory(agn, n_t=12))
    return field, agn, bh, A.AgnParams(), galaxy_defaults("zumandelbaum15")


def test_needs_an_agn_sector():
    with pytest.raises(ValueError):
        BlackHoleHistory(AccretionHistory(None))


def test_the_grown_mass(chain):
    field, _, bh, ap, gp = chain
    tr = bh.track(field, ap, gp, EnergeticsParams())
    r = np.asarray(bh.growth_ratio(tr))
    np.testing.assert_allclose(r[:, 0], 1.0, rtol=1e-12)
    assert np.all(np.diff(np.asarray(tr.mbh_grown), axis=1) >= 0.0)
    assert np.all(np.diff(np.asarray(tr.e_rad), axis=1) >= 0.0)
    assert np.all(np.isfinite(r)) and np.all(r > 0.0)


def test_a_halo_offset_by_hand_is_the_fields(chain):
    field, agn, _, ap, gp = chain
    lgm, h = jnp.log10(field.m), field.cosmo.h
    off = agn.central_halo_offset(field, gp)
    a = agn.mean_mbh(lgm, ap, gp, h=h, z=field.z, field=field)
    b = agn.mean_mbh(lgm, ap, gp, h=h, z=field.z, halo_offset=off)
    np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-12)


def test_accreted_density_of_a_constant_luminosity_density():
    z = np.linspace(0.0, 3.0, 400)
    rho_l, eps = 1e41, 0.1
    got = float(accreted_density(z, np.full_like(z, rho_l), PLANCK18, eps)[0])
    dt_s = float(cosmic_time(0.0, PLANCK18)[0] - cosmic_time(3.0, PLANCK18)[0]) * 3.15576e16
    want = (1.0 - eps) / eps * rho_l * dt_s / ERG_PER_MSUN_C2
    assert got == pytest.approx(want, rel=1e-4)


def test_luminosity_density_is_positive(chain):
    field, _, bh, ap, gp = chain
    assert float(bh.luminosity_density(field, ap, gp)) > 0.0
