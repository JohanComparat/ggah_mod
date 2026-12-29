"""The photon emissivity folded with an effective area (``cooling.ResponseCooling``) and the band sets."""

import jax
import numpy as np
import pytest

from ggah_mod.sectors import cooling as CL

jax.config.update("jax_enable_x64", True)

E_AREA = np.linspace(0.1, 12.0, 600)


def _flat(a0=1.0):
    return E_AREA, np.full_like(E_AREA, a0)


@pytest.fixture(scope="module")
def table():
    """The band table, or a skip saying how to build it (see ``test_cooling.band``)."""
    try:
        return CL.load_band()
    except FileNotFoundError as exc:
        pytest.skip(str(exc).splitlines()[0])


def test_band_sets():
    soft = CL.band_set("erass_soft_15")
    assert len(soft) == 15 and soft[0] == (0.5, 0.6) and soft[-1] == (1.9, 2.0)
    assert all(abs(a[1] - b[0]) < 1e-12 for a, b in zip(soft[:-1], soft[1:]))
    hard = CL.band_set("archive_hard_4")
    assert hard[0][0] == 2.0 and hard[-1][1] == 10.0
    with pytest.raises(ValueError):
        CL.band_set("nope")


def test_registered(table):
    assert CL.COOLING["apec_response"] is CL.ResponseCooling
    rc = CL.make_cooling("apec_response", area=_flat(), table=table)
    assert isinstance(rc, CL.ResponseCooling) and rc.observer_frame


def test_area_is_checked(table):
    with pytest.raises(ValueError):
        CL.ResponseCooling((E_AREA[::-1], np.ones_like(E_AREA)), table=table)


@pytest.mark.parametrize("z", [0.0, 0.3, 1.0])
def test_flat_area_is_the_photon_count_of_soxs(table, z):
    """With A = 1 cm^2, Lambda_c is the rest-frame photon emissivity in [E1, E2](1+z)."""
    soxs = pytest.importorskip("soxs")
    kt, zm = 3.0, 0.3
    lam = float(CL.ResponseCooling(_flat(), table=table, band=(0.5, 2.0), z_obs=z)(kt, zm))
    g = soxs.ApecGenerator(0.05, 50.0, 200000, binscale="log", broadening=False)
    sp = g.get_spectrum(kt, zm, redshift=0.0, norm=1.0)
    eb = np.asarray(sp.ebins.value)
    ec = np.sqrt(eb[1:] * eb[:-1])
    ph = np.asarray(sp.flux.value) * np.diff(eb) / 1e14
    m = (ec >= 0.5 * (1 + z)) & (ec <= 2.0 * (1 + z))
    assert lam == pytest.approx(CL.NH_OVER_NE * ph[m].sum(), rel=2e-3)


def test_area_and_xcal_scale_it(table):
    a = CL.ResponseCooling(_flat(1.0), table=table, band=(0.5, 2.0), z_obs=0.2)
    b = CL.ResponseCooling(_flat(250.0), table=table, band=(0.5, 2.0), z_obs=0.2, xcal=1.1)
    assert float(b(2.0, 0.3)) == pytest.approx(250.0 * 1.1 * float(a(2.0, 0.3)), rel=1e-12)
    assert float(a(2.0, 0.3, xcal=0.9)) == pytest.approx(0.9 * float(a(2.0, 0.3)), rel=1e-12)


def test_the_soft_bands_add_up(table):
    rc = CL.ResponseCooling(_flat(), table=table, z_obs=0.1)
    whole = float(rc(1.5, 0.3, band=(0.5, 2.0)))
    parts = sum(float(rc(1.5, 0.3, band=b)) for b in CL.band_set("erass_soft_15"))
    assert parts == pytest.approx(whole, rel=2e-4)


def test_no_area_no_counts(table):
    """The area is zero outside its energies: a band beyond them gives (almost) nothing."""
    e = np.linspace(0.2, 1.0, 50)
    rc = CL.ResponseCooling((e, np.ones_like(e)), table=table, z_obs=0.0)
    assert float(rc(2.0, 0.3, band=(3.0, 5.0))) < 1e-250


def test_differentiable(table):
    rc = CL.ResponseCooling(_flat(), table=table, band=(0.5, 2.0), z_obs=0.3)
    grads = [jax.grad(lambda z: rc(3.0, 0.3, z_obs=z))(0.3),
             jax.grad(lambda x: rc(3.0, 0.3, xcal=x))(1.0),
             jax.grad(lambda t: rc(t, 0.3))(3.0),
             jax.grad(lambda e: rc(3.0, 0.3, band=(e, 2.0)))(0.55)]
    assert all(np.isfinite(float(g)) and float(g) != 0.0 for g in grads)


def test_band_cooling_unchanged_by_the_hook(table):
    """BandCooling reads its nodes through ``_nodes``; the result is that of ``_band_nodes``."""
    bc = CL.BandCooling(table=table, band=(0.5, 2.0), z_obs=0.4)
    import jax.numpy as jnp
    lo, hi = jnp.log10(0.5 * 1.4), jnp.log10(2.0 * 1.4)
    np.testing.assert_array_equal(np.asarray(bc._nodes(lo, hi, 1.4, 0.4)), np.asarray(bc._band_nodes(lo, hi)))


def test_the_cached_and_traced_routes_agree(table):
    """At a concrete redshift the cumulative sum is cached in numpy; traced, it is formed in JAX."""
    rc = CL.ResponseCooling(_flat(300.0), table=table, z_obs=0.45)
    kt = np.array([0.7, 2.0, 6.0])
    concrete = np.asarray(rc(kt, 0.3, band=(0.7, 1.3)))
    traced = np.asarray(jax.jit(lambda z: rc(kt, 0.3, band=(0.7, 1.3), z_obs=z))(0.45))
    np.testing.assert_allclose(concrete, traced, rtol=1e-10)
    assert 0.45 in rc._cum_cache
