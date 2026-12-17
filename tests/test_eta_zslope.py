"""``GalaxyParams.eta_zslope``: the iHOD scatter slope eta evolves as
eta + eta_zslope log10(1+z), inside eta's box.  Zero is the redshift-independent
model bit for bit; a slope leaves z = 0 unchanged and moves every reader of the
scatter at z > 0 as the hand-evolved eta does."""

import dataclasses

import numpy as np
import pytest

from ggah_mod.sectors.galaxies import GalaxyParams, GalaxySector
from ggah_mod.sectors.evolution import evolve_in_redshift
from ggah_mod.sectors import agn as A

GAL = GalaxySector("zumandelbaum15")
LOG10M = np.linspace(11.0, 15.0, 9)
S = 2.5


def _params(**kw):
    return dataclasses.replace(GalaxyParams(), **kw)


def _eta_at(p, z):
    return float(evolve_in_redshift(p.eta, p.eta_zslope, z, GalaxyParams._PARAMS["eta"].bounds))


def test_agn_reexports_the_shared_function():
    assert A.evolve_in_redshift is evolve_in_redshift


def test_zero_slope_is_bit_for_bit():
    p0, ps = GalaxyParams(), _params(eta_zslope=0.0)
    for z in (None, 0.0, 0.3, 1.0):
        assert np.all(np.asarray(GAL.log10_mstar_scatter(LOG10M, p0, h=0.7, z=z))
                      == np.asarray(GAL.log10_mstar_scatter(LOG10M, ps, h=0.7)))


def test_a_slope_leaves_z0_and_moves_the_scatter_as_eta_does():
    p = _params(eta_zslope=S)
    base = np.asarray(GAL.log10_mstar_scatter(LOG10M, p, h=0.7, z=0.0))
    assert np.all(base == np.asarray(GAL.log10_mstar_scatter(LOG10M, GalaxyParams(), h=0.7)))
    for z in (0.15, 0.3):
        got = np.asarray(GAL.log10_mstar_scatter(LOG10M, p, h=0.7, z=z))
        want = np.asarray(GAL.log10_mstar_scatter(
            LOG10M, _params(eta=_eta_at(p, z)), h=0.7))
        np.testing.assert_allclose(got, want, rtol=1e-14)
        assert not np.allclose(got, base)


def test_the_evolved_eta_stays_in_its_box():
    lo, hi = GalaxyParams._PARAMS["eta"].bounds
    assert _eta_at(_params(eta_zslope=8.0), 3.0) == pytest.approx(hi)
    assert _eta_at(_params(eta_zslope=-8.0), 3.0) == pytest.approx(lo)


def test_the_resolver_drops_the_slope_and_is_idempotent():
    p = GAL._as_dict(_params(eta_zslope=S), 0.3)
    assert "eta_zslope" not in p
    assert GAL._as_dict(p, 0.3) == p


def test_the_agn_scatter_reads_the_redshift():
    sec = A.AgnSector(GAL)
    p = _params(eta_zslope=S)
    got = np.asarray(sec.sigma_mstar(LOG10M, p, h=0.7, z=0.3))
    want = np.asarray(sec.sigma_mstar(LOG10M, _params(eta=_eta_at(p, 0.3)), h=0.7))
    np.testing.assert_allclose(got, want, rtol=1e-14)
