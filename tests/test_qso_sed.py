"""The quasar spectrum of Temple et al. (2021): sectors.qso_sed against qsogen."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors.qso_sed import QsoSed, QsoSedParams

#: Rest-frame wavelengths [A] of the reference values.
WAVE = np.array([1000.0, 1215.7, 1450.0, 1549.0, 2500.0, 3000.0, 4861.0, 5100.0, 6563.0, 9000.0, 15000.0, 22000.0, 29000.0])
#: qsogen v20210625 (Temple, Hewett & Banerji 2021), run 2026-12-30 with its config.py: the observed
#: f_lambda times its own 4 pi d_L^2 (1 + z), i.e. the rest-frame L_lambda [erg/s/A], quasar plus
#: host (total) and host alone, at WAVE.
QSOGEN = {
 "z2": {
  "kw": {
   "z": 2.0,
   "LogL3000": 46.0
  },
  "total": [
   1.754545362662e+43,
   5.120925394121e+43,
   1.109277616913e+43,
   2.280966803862e+43,
   5.820641080079e+42,
   4.187524402375e+42,
   2.605270621311e+42,
   1.263558139627e+42,
   3.590454068434e+42,
   4.697556777677e+41,
   3.352394103927e+41,
   3.511708475802e+41,
   2.798699595747e+41
  ],
  "host": [
   2.056773388658e+40,
   8.798501954485e+39,
   3.247815232272e+40,
   2.519319376777e+40,
   1.67022385943e+40,
   3.855498928796e+40,
   2.061889489021e+41,
   2.039838790876e+41,
   2.277172176586e+41,
   2.188983898836e+41,
   1.193037777922e+41,
   4.874498083985e+40,
   1.591388590051e+40
  ]
 },
 "z05_ebv": {
  "kw": {
   "z": 0.5,
   "LogL3000": 45.0,
   "ebv": 0.2
  },
  "total": [
   8.617757146018e+40,
   4.778298111116e+41,
   1.156149600111e+41,
   2.934164974033e+41,
   1.456789478671e+41,
   1.430257485925e+41,
   1.830535950672e+41,
   1.100032802468e+41,
   2.949566079079e+41,
   7.476099884196e+40,
   4.889965323832e+40,
   3.9511152466e+40,
   2.798815487507e+40
  ],
  "host": [
   5.379017403216e+39,
   2.508357117494e+39,
   8.381720609637e+39,
   6.501672549834e+39,
   4.310389829505e+39,
   9.949985612119e+39,
   5.321171430319e+40,
   5.264264624395e+40,
   5.876757019467e+40,
   5.649167254569e+40,
   3.078903390786e+40,
   1.257974303655e+40,
   4.106937614748e+39
  ]
 },
 "z4_mi": {
  "kw": {
   "z": 4.0,
   "LogL3000": 46.5,
   "M_i": -26.0
  },
  "total": [
   3.150513590535e+43,
   7.74362225437e+43,
   3.503242011622e+43,
   7.510459116205e+43,
   1.842970351301e+43,
   1.330983948077e+43,
   8.515417011232e+42,
   4.187879778925e+42,
   1.189529747537e+43,
   1.684428711078e+42,
   1.168498425052e+42,
   1.15446778239e+42,
   8.993808732473e+41
  ],
  "host": [
   4.760036118386e+40,
   1.627654203951e+40,
   1.320002845421e+41,
   1.023921777577e+41,
   6.788256379338e+40,
   1.5669824767e+41,
   8.380094918599e+41,
   8.290474720979e+41,
   9.255063904927e+41,
   8.896642106772e+41,
   4.848838831421e+41,
   1.981132201403e+41,
   6.467847820173e+40
  ]
 },
 "z1_nohost": {
  "kw": {
   "z": 1.0,
   "LogL3000": 45.5,
   "gflag": False
  },
  "total": [
   5.585845479561e+42,
   1.94276911665e+43,
   3.48472573599e+42,
   7.708551417283e+42,
   1.836757728555e+42,
   1.31763986063e+42,
   7.741533501814e+41,
   3.364595337485e+41,
   1.120688529522e+42,
   7.958121025423e+40,
   6.841553289002e+40,
   9.563545622502e+40,
   8.347023950455e+40
  ],
  "host": [
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0
  ]
 },
 "z03_type": {
  "kw": {
   "z": 0.3,
   "LogL3000": 44.5,
   "emline_type": 1.5
  },
  "total": [
   5.472765589337e+41,
   2.645304348924e+42,
   3.464091316571e+41,
   1.002839286283e+42,
   1.862533450857e+41,
   1.388100947668e+41,
   1.084728626421e+41,
   5.803000289976e+40,
   1.646500322206e+41,
   3.356027057371e+40,
   2.079189307545e+40,
   1.523906426021e+40,
   1.019992356126e+40
  ],
  "host": [
   2.426815351937e+39,
   1.13167872579e+39,
   3.781524900618e+39,
   2.933316175511e+39,
   1.944689787548e+39,
   4.48906854635e+39,
   2.400717370736e+40,
   2.375043107224e+40,
   2.651377209882e+40,
   2.54869705587e+40,
   1.389088276871e+40,
   5.675518637712e+39,
   1.852899610803e+39
  ]
 }
}


@pytest.mark.parametrize("case", sorted(QSOGEN))
def test_the_port_reproduces_qsogen(case):
    c = QSOGEN[case]
    kw = dict(c["kw"])
    q = QsoSed(host=kw.pop("gflag", True))
    sp = q.spectrum(kw.pop("z"), kw.pop("LogL3000"), ebv=kw.pop("ebv", 0.0), m_i=kw.pop("M_i", None),
                    emline_type=kw.pop("emline_type", None))
    assert not kw
    tot = np.interp(WAVE, sp.wave, np.asarray(sp.total))
    host = np.interp(WAVE, sp.wave, np.asarray(sp.host))
    np.testing.assert_allclose(tot, c["total"], rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(host, c["host"], rtol=1e-9, atol=0.0)


def test_the_spectrum_scales_with_the_luminosity_and_its_continuum_is_normalised_at_3000():
    q = QsoSed()
    a, b = q.spectrum(1.0, 45.0), q.spectrum(1.0, 46.0)
    np.testing.assert_allclose(np.asarray(b.l_lambda), 10.0 * np.asarray(a.l_lambda), rtol=1e-12)
    bare = QsoSed(QsoSedParams().replace(scal_emline=0.0))
    assert float(bare.log10_nu_l_nu(1.0, 3000.0, 45.0)) == pytest.approx(45.0, abs=1e-6)
    # Fe II and Mg II add to the continuum at 3000 A
    assert 0.05 < float(q.log10_nu_l_nu(1.0, 3000.0, 45.0)) - 45.0 < 0.2


def test_reddening_dims_the_blue_more_and_leaves_the_host():
    q = QsoSed(host=True)
    a, b = q.spectrum(0.5, 45.0), q.spectrum(0.5, 45.0, ebv=0.1)
    w = np.asarray(a.wave)
    r = np.asarray(b.l_lambda) / np.where(np.asarray(a.l_lambda) > 0, np.asarray(a.l_lambda), np.nan)
    assert np.interp(1500.0, w, r) < np.interp(5000.0, w, r) < 1.0
    np.testing.assert_allclose(np.asarray(b.host), np.asarray(a.host), rtol=1e-12)


def test_the_lyman_forest_reddens_u_minus_g_at_high_redshift():
    q = QsoSed()
    bands = ["sdss2010-u", "sdss2010-g"]
    ug = [float(-jnp.diff(q.magnitudes(bands, z, 46.0, PLANCK18))[0]) for z in (2.0, 3.0)]
    assert ug[1] - ug[0] > 1.0


def test_magnitudes_shift_by_the_luminosity_and_have_gradients():
    q = QsoSed()
    m45 = np.asarray(q.magnitudes(["sdss2010-r"], 1.0, 45.0, PLANCK18))
    m46 = np.asarray(q.magnitudes(["sdss2010-r"], 1.0, 46.0, PLANCK18))
    np.testing.assert_allclose(m45 - m46, 2.5, rtol=1e-9)
    g = jax.grad(lambda e: q.magnitudes(["sdss2010-r"], 1.0, 46.0, PLANCK18, ebv=e)[0])(0.1)
    assert np.isfinite(float(g)) and float(g) > 0.0
    absolute = np.asarray(q.magnitudes(["sdss2010-r"], 1.0, 46.0, absolute=True))
    assert absolute[0] < -25.0


def test_the_bolometric_route_is_shen20_at_1450():
    from ggah_mod.sectors.agn_optical import log10_lband_shen20

    q = QsoSed()
    l3000 = q.log10_l3000_from_lbol(46.5, 2.0)
    assert float(q.log10_nu_l_nu(2.0, 1450.0, l3000)) == pytest.approx(
        float(log10_lband_shen20(46.5, "1450")), abs=1e-9)


def test_the_params_hold_the_fit_of_temple21():
    p = QsoSedParams()
    assert (p.plslp1, p.plslp2, p.tbb, p.bbnorm, p.beslope) == (-0.349, 0.593, 1243.6, 3.961, 0.183)
