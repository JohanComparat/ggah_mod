"""``AgnSector(erdf_window="absolute")``: the Eddington-ratio distribution
normalised over -3 <= log lambda <= 1.5 at every stellar mass (Paper II, Eq. 17)."""

from agn_pre137n import agn_params_pre137n
import numpy as np
import pytest

from ggah_mod.sectors import agn as A
from ggah_mod.sectors.galaxies import GalaxySector

GAL = GalaxySector("zumandelbaum15")
# the WP3 feasibility MAP at iterate 8 (_v3full), the AGN parameters that set the ERDF
IT8 = dict(log10_lstar=-0.5605324210058652, log10_lstar_mslope=-2.3222227573604717,
           delta1=0.37428898414609885, delta2=2.357140602880905)


@pytest.fixture(scope="module")
def sectors():
    return A.AgnSector(GAL), A.AgnSector(GAL, erdf_window="absolute")


def test_default_is_shifted(sectors):
    assert sectors[0].erdf_window == "shifted"
    with pytest.raises(ValueError):
        A.AgnSector(GAL, erdf_window="sliding")


def test_absolute_equals_shifted_without_slope(sectors):
    p = agn_params_pre137n(log10_lstar_mslope=0.0)
    ms = np.array([9.0, 10.0, 10.5, 11.5])
    a = np.asarray(sectors[0].p_loglx_given_mstar(ms, p, z=0.15))
    b = np.asarray(sectors[1].p_loglx_given_mstar(ms, p, z=0.15))
    np.testing.assert_allclose(b, a, rtol=1e-10, atol=1e-14 * a.max())


def test_normalised_at_every_mass(sectors):
    s, p = sectors[1], agn_params_pre137n(**IT8)
    ms = np.array([9.0, 9.5, 10.5, 11.5, 12.0])
    t, k = s._kernel_absolute(p, np.full(ms.size, 0.3), ms, z=0.15)
    np.testing.assert_allclose(np.asarray(k).sum(-1) * s.dlam, 1.0, rtol=1e-10)


@pytest.mark.parametrize("lgms, want", [(9.0, 0.0558), (9.5, 0.0546), (10.5, 0.00102)])
def test_t28_super_eddington_fraction(sectors, lgms, want):
    """The fraction of active black holes with lambda > 1 under Eq. 17 at iterate 8
    (cog-prop-wp3-feasibilty T28: 0.0558, 0.0546 and 0.00102), from the kernel at
    a width below the grid spacing."""
    s, p = sectors[1], agn_params_pre137n(**IT8)
    t, k = s._kernel_absolute(p, np.array([1e-3]), np.array([lgms]), z=0.15)
    t, k = np.asarray(t), np.asarray(k)[0]
    f = k[t > 0].sum() / k.sum()
    assert f == pytest.approx(want, rel=0.05, abs=1e-4)


def test_shifted_window_admits_more(sectors):
    """At 10^9.5 the shifted window [-0.68, 3.82] puts about half the active black
    holes above lambda = 1 (T28: 0.49); Eq. 17 an order of magnitude fewer."""
    s, p = sectors[0], agn_params_pre137n(**IT8)
    t, k = s._kernel(p, 1e-3, z=0.15)
    tilt = float(A._lstar_tilt(9.5, p))
    t, k = np.asarray(t) + tilt, np.asarray(k)
    assert k[t > 0].sum() / k.sum() > 0.4


def test_bh_mass_methods_refuse(sectors):
    with pytest.raises(NotImplementedError):
        sectors[1].joint_mbh_lx(10.5, agn_params_pre137n())


def test_absolute_kernel_reads_the_evolving_bright_end(sectors):
    """``delta2_zslope`` moves the absolute-window kernel as the evolved
    ``delta2`` does, and leaves it unchanged at z = 0."""
    s, z = sectors[1], 0.5
    ms, sig = np.array([9.5, 10.5, 11.5]), np.full(3, 0.3)
    p = agn_params_pre137n(**IT8, delta2_zslope=-0.6)
    d2 = IT8["delta2"] - 0.6 * np.log10(1.0 + z)
    moved = np.asarray(s._kernel_absolute(p, sig, ms, z=z)[1])
    direct = np.asarray(s._kernel_absolute(
        agn_params_pre137n(**dict(IT8, delta2=d2)), sig, ms, z=z)[1])
    np.testing.assert_allclose(moved, direct, rtol=1e-12, atol=1e-14 * direct.max())
    assert np.all(np.asarray(s._kernel_absolute(p, sig, ms, z=0.0)[1])
                  == np.asarray(s._kernel_absolute(agn_params_pre137n(**IT8), sig, ms, z=0.0)[1]))
