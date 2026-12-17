"""``delta2_zslope`` reaches every place that builds the radiative ERDF:
:func:`erdf_agn` (cutoff and stellar-mass tilt) and the node kernels of
``delta2_mslope``, each equal to the same call with ``delta2`` evolved by hand,
and unchanged at z = 0."""

from agn_pre137n import agn_params_pre137n
import numpy as np
import pytest

from ggah_mod.sectors import agn as A
from ggah_mod.sectors.galaxies import GalaxySector

Z, S = 0.5, -0.6


def _by_hand(p, z):
    return p.replace(delta2=float(A.delta2_at(p, z)), delta2_zslope=0.0)


def test_delta2_at_is_the_slope_and_neutral_without_z():
    p = agn_params_pre137n(delta2_zslope=S)
    assert A.delta2_at(p) == p.delta2
    assert float(A.delta2_at(p, 0.0)) == p.delta2
    assert float(A.delta2_at(p, Z)) == pytest.approx(p.delta2 + S * np.log10(1 + Z), rel=1e-14)


@pytest.mark.parametrize("extra", [{}, {"erdf_cut": 0.3}, {"delta2_mslope": 0.4}])
def test_erdf_agn_reads_the_evolved_slope(extra):
    p = agn_params_pre137n(delta2_zslope=S, **extra)
    ll = np.linspace(-4.0, 1.0, 51)[None, :]
    ls = np.array([-1.0, -0.5])[:, None]
    ms = np.array([10.0, 11.0])[:, None]
    np.testing.assert_allclose(np.asarray(A.erdf_agn(ll, ls, p, ms, z=Z)),
                               np.asarray(A.erdf_agn(ll, ls, _by_hand(p, Z), ms)),
                               rtol=1e-12)
    assert np.all(np.asarray(A.erdf_agn(ll, ls, p, ms, z=0.0))
                  == np.asarray(A.erdf_agn(ll, ls, p.replace(delta2_zslope=0.0), ms, z=0.0)))


def test_node_kernels_read_the_evolved_slope():
    s = A.AgnSector(GalaxySector("zumandelbaum15"))
    p = agn_params_pre137n(delta2_zslope=S, delta2_mslope=0.4)
    ms, sig = np.array([9.5, 10.5, 11.5]), 0.3
    got = np.asarray(s._kernel_rows(p, sig, ms, z=Z)[1])
    want = np.asarray(s._kernel_rows(_by_hand(p, Z), sig, ms, z=Z)[1])
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14 * want.max())
