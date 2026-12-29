"""Magnitudes of centrals from their star-formation history (``sectors.photometry``, DSPS)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

pytest.importorskip("dsps")
pytest.importorskip("speclite")

from ggah_mod.sectors import photometry as PH  # noqa: E402
from ggah_mod.sectors.sfh import RETURN_FRACTION, SfhTrack  # noqa: E402


@pytest.fixture(scope="module")
def phot():
    try:
        return PH.CentralPhotometry()
    except FileNotFoundError as exc:
        pytest.skip(str(exc).splitlines()[0])


def _track(scale=(1.0, 3.0), quench_gyr=None):
    """Two constant-rate centrals from 0.5 Gyr to 13 Gyr, the second three times the first."""
    t = jnp.linspace(0.5, 13.0, 120)
    sfr = jnp.stack([jnp.full_like(t, s) for s in scale])
    if quench_gyr is not None:
        sfr = jnp.where(t[None, :] > t[-1] - quench_gyr, 0.0, sfr)
    steps = 0.5 * (sfr[:, 1:] + sfr[:, :-1]) * (jnp.diff(t) * 1e9)[None, :]
    mf = jnp.concatenate([jnp.zeros_like(sfr[:, :1]), jnp.cumsum(steps, axis=1)], axis=1)
    z = jnp.zeros_like(t)
    return SfhTrack(t=t, z=z, log10_mvir=jnp.zeros_like(sfr), f_q=jnp.zeros_like(sfr), sfr=sfr,
                    m_formed=mf, m_surv=(1.0 - RETURN_FRACTION) * mf)


def test_the_shifted_band():
    w0, t0 = PH.band("sdss2010-r")
    w1, t1 = PH.band("sdss2010-r", 0.1)
    np.testing.assert_allclose(w1, w0 / 1.1, rtol=1e-14)
    np.testing.assert_array_equal(t0, t1)


def test_the_luminosity_round_trip():
    assert float(PH.log10_luminosity(PH.M_SUN_AB["sdss2010-r"], "sdss2010-r")) == 0.0
    assert float(PH.log10_luminosity(PH.M_SUN_AB["sdss2010-r"] - 2.5, "sdss2010-r")) == pytest.approx(1.0)


def test_the_spectrum_is_linear_in_the_rate(phot):
    """At fixed metallicity three times the rate is three times the light, 2.5 log10 3 mag brighter."""
    tr = _track()
    tr = tr._replace(m_surv=jnp.stack([tr.m_surv[0], tr.m_surv[0]]))   # same metallicity
    mags = np.asarray(phot.rest_magnitudes(tr, ("sdss2010-r",)))
    assert mags[0, 0] - mags[1, 0] == pytest.approx(2.5 * np.log10(3.0), abs=1e-6)


def test_a_quenched_galaxy_is_redder_and_has_a_higher_mass_to_light(phot):
    sf, q = _track(), _track(quench_gyr=3.0)
    gr = [np.asarray(phot.rest_magnitudes(t, ("sdss2010-g", "sdss2010-r"))) for t in (sf, q)]
    assert np.all(gr[1][:, 0] - gr[1][:, 1] > gr[0][:, 0] - gr[0][:, 1] + 0.2)
    ml = [np.asarray(phot.log10_mass_to_light(t, "sdss2010-r")) for t in (sf, q)]
    assert np.all(ml[1] > ml[0])
    assert np.all((ml[0] > -0.6) & (ml[0] < 0.6)) and np.all((ml[1] > -0.3) & (ml[1] < 1.0))


def test_a_missing_ssp_file_names_where_it_goes(tmp_path):
    PH.load_ssp.cache_clear()
    with pytest.raises(FileNotFoundError, match="GGAH_DSPS_SSP"):
        PH.load_ssp(tmp_path / "absent.h5")
