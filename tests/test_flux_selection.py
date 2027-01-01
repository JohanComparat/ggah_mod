"""Galaxies selected by apparent magnitude and colour: sectors.flux_selection."""

import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE as B
from ggah_mod.cosmology import PLANCK18
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field
from ggah_mod.sectors import GalaxySector, galaxy_defaults
from ggah_mod.sectors.flux_selection import POPULATIONS, FluxSelection
from ggah_mod.sectors.photometry import DUST_SCALE


@pytest.fixture(scope="module")
def pk():
    return make_pk("emu_pk")


@pytest.fixture(scope="module")
def field(pk):
    return make_field(PLANCK18, B, pk, z=0.1, calibration="off")


@pytest.fixture(scope="module")
def sdss(pk):
    return FluxSelection("sdss2010-r", 17.77, pk=pk, calibration="off")


def test_the_flux_limit_is_a_threshold_in_stellar_mass(field, sdss, pk):
    iv = sdss.intervals(field)
    for pop in POPULATIONS:
        lo, hi = (float(x) for x in iv[pop])
        assert 9.5 < lo < 11.5 and np.isinf(hi)
    # the quenched population is fainter per unit mass, so its threshold is higher
    assert float(iv["red"][0]) > float(iv["blue"][0])
    deeper = FluxSelection("sdss2010-r", 19.8, pk=pk, calibration="off").intervals(field)
    assert all(float(deeper[p][0]) < float(iv[p][0]) for p in POPULATIONS)


def test_the_occupation_is_the_sum_of_the_two_populations(field, sdss):
    nc, ns = sdss.occupation(field)
    offset = 2.0 * np.log10(PLANCK18.h)
    want_c = want_s = 0.0
    for pop, (lo, _) in sdss.intervals(field).items():
        p = dict(galaxy_defaults(POPULATIONS[pop]), log10m_star_thresh=float(lo) + offset, fc=1.0)
        c, s = GalaxySector(POPULATIONS[pop], calibration="off").occupation(field, p)
        want_c, want_s = want_c + c, want_s + s
    np.testing.assert_allclose(nc, want_c, rtol=1e-12)
    np.testing.assert_allclose(ns, want_s, rtol=1e-12)


def test_a_red_colour_window_keeps_the_quenched_galaxies(field, pk, sdss):
    """g - r of the quenched track is ~0.9 at z = 0.1 and of the star-forming ~0.5."""
    red = FluxSelection("sdss2010-r", 17.77, colour=("sdss2010-g", "sdss2010-r", 0.75, 2.0), pk=pk,
                        calibration="off")
    iv = red.intervals(field)
    assert np.isfinite(float(iv["red"][0])) and not np.isfinite(float(iv["blue"][0]))
    n_all, n_red = float(sdss.number_density(field)), float(red.number_density(field))
    assert 0.0 < n_red < n_all


def test_nothing_is_brighter_than_the_brightest_galaxy(field, pk):
    none = FluxSelection("sdss2010-r", 5.0, pk=pk, calibration="off")
    assert float(none.number_density(field)) == 0.0


def test_the_surface_density_is_number_density_times_volume(field, sdss):
    from ggah_mod.cosmology.background import comoving_distance, hubble_e

    chi = float(jnp.asarray(comoving_distance(0.1, PLANCK18)).ravel()[0])
    e = float(jnp.asarray(hubble_e(0.1, PLANCK18)).ravel()[0])
    want = float(sdss.number_density(field)) * chi ** 2 * 2997.92458 / e * (np.pi / 180) ** 2
    assert sdss.surface_density(field) == pytest.approx(want, rel=1e-12)


@pytest.fixture(scope="module")
def clear(pk):
    return FluxSelection("sdss2010-r", 17.77, pk=pk, calibration="off", dust=None)


def test_dust_raises_the_threshold_of_the_star_forming_galaxies(field, sdss, clear, pk):
    """The default dims the star-forming galaxies by DUST_SCALE of Garn & Best (2010), the quenched ones not at all."""
    assert sdss.dust == "garn_best10" and sdss.dust_scale == DUST_SCALE == 0.4
    full = FluxSelection("sdss2010-r", 17.77, pk=pk, calibration="off", dust_scale=1.0)
    blue = [float(s.intervals(field)["blue"][0]) for s in (clear, sdss, full)]
    assert blue[0] < blue[1] < blue[2]
    assert len({float(s.intervals(field)["red"][0]) for s in (clear, sdss, full)}) == 1
    with pytest.raises(ValueError, match="garn_best10"):
        FluxSelection("sdss2010-r", 17.77, pk=pk, dust="calzetti")
    with pytest.raises(ValueError, match="dust_scale"):
        FluxSelection("sdss2010-r", 17.77, pk=pk, dust_scale=-0.1)


def test_a_dust_scale_of_zero_is_no_dust(field, clear, pk):
    zero = FluxSelection("sdss2010-r", 17.77, pk=pk, calibration="off", dust_scale=0.0)
    for pop in POPULATIONS:
        np.testing.assert_array_equal(zero.tracks(field)[pop][1], clear.tracks(field)[pop][1])


def test_the_sample_is_complete_in_centrals(field, sdss):
    """fc is one; the completeness of the LS10 fit scales centrals and satellites alike."""
    fc = galaxy_defaults(POPULATIONS["red"])["fc"]
    nc, ns = (np.asarray(x) for x in sdss.occupation(field))
    nc0, ns0 = (np.asarray(x) for x in sdss.occupation(field, {"fc": fc}))
    np.testing.assert_allclose(nc0, fc * nc, rtol=1e-10)
    np.testing.assert_allclose(ns0, fc * ns, rtol=1e-10)
