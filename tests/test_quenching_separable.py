r"""The separable (Peng et al. 2010) quenching forms: an option of the zumandelbaum16 colours.

What is checked: the default ("halo") is the registry's occupation, unchanged; every
separable form reduces to its environmental term when the mass term is switched off
(``a_mq = 0``), so "hybrid" is nested in halo quenching; red and blue add up to the
colourless occupation; the sub-bin sum converges; and a gradient reaches every new
parameter.
"""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

from ggah_mod.sectors import occupation as O
from ggah_mod.sectors.galaxies import GalaxySector

LOG10M = jnp.asarray(np.linspace(10.5, 15.5, 41))
P16 = dict(O.DEFAULTS["zumandelbaum16_red"])
ZU15 = ("lg_m1h", "lg_m0star", "beta", "delta", "gamma", "sigma_lnmstar", "eta", "fc")
SAT = ("bsat", "beta_sat", "bcut", "beta_cut", "alpha_sat")


def _field():
    """The least a field needs here: halo masses and h."""
    from types import SimpleNamespace
    return SimpleNamespace(m=jnp.power(10.0, LOG10M), cosmo=SimpleNamespace(h=0.674))


def _above(p):
    a15 = {k: p[k] for k in ZU15}
    s = {k: p[k] for k in SAT}
    return (lambda t: O.n_cen_zu15(LOG10M, t, **a15),
            lambda t: O.n_sat_zu15(LOG10M, t, **a15, **s))


def _bin(p, lo, hi, colour, quenching, a_mq=1.0, dlg=O.SEPARABLE_DLG, **q):
    pp = {**P16, **O.SEPARABLE_QUENCHING_DEFAULTS, **p, **q}
    fc, fs = O.separable_env_fractions(LOG10M, pp, quenching)
    nca, nsa = _above(pp)
    return O.colour_bin_occupation(nca, nsa, lo, hi, fc, fs, colour=colour,
                                   lg_ms_q=pp["lg_ms_q"], mu_ms=pp["mu_ms"], a_mq=a_mq, dlg=dlg)


def test_mass_term_limits():
    lm = jnp.asarray([8.0, 11.57, 14.0])
    f = O.quenched_fraction_mstar(lm, 11.57, 1.42)
    assert float(f[0]) < 1e-4 and abs(float(f[1]) - (1 - np.exp(-1))) < 1e-12 and float(f[2]) > 1 - 1e-12
    assert np.allclose(O.separable_red_fraction(0.3, 0.6, 0.0), 0.3)
    assert np.allclose(O.separable_red_fraction(0.3, 0.6, 1.0), 1 - 0.7 * 0.4)


@pytest.mark.parametrize("colour", ["red", "blue"])
def test_hybrid_without_mass_term_is_halo_quenching(colour):
    """a_mq = 0: the bin is zu16's own, f_q(M_h) times the difference of two thresholds."""
    lo, hi = 10.5, 11.0
    nc, ns = _bin({}, lo, hi, colour, "hybrid", a_mq=0.0)
    args = {k: P16[k] for k in ZU15}
    sat = {k: P16[k] for k in SAT}
    if colour == "red":
        rc = O.n_cen_zu16_red(LOG10M, lo, **args, lg_mh_qc=P16["lg_mh_qc"], mu_c=P16["mu_c"]) \
            - O.n_cen_zu16_red(LOG10M, hi, **args, lg_mh_qc=P16["lg_mh_qc"], mu_c=P16["mu_c"])
        rs = O.n_sat_zu16_red(LOG10M, lo, **args, **sat, lg_mh_qs=P16["lg_mh_qs"], mu_s=P16["mu_s"]) \
            - O.n_sat_zu16_red(LOG10M, hi, **args, **sat, lg_mh_qs=P16["lg_mh_qs"], mu_s=P16["mu_s"])
    else:
        rc = O.n_cen_zu16_blue(LOG10M, lo, **args, lg_mh_qc=P16["lg_mh_qc"], mu_c=P16["mu_c"]) \
            - O.n_cen_zu16_blue(LOG10M, hi, **args, lg_mh_qc=P16["lg_mh_qc"], mu_c=P16["mu_c"])
        rs = O.n_sat_zu16_blue(LOG10M, lo, **args, **sat, lg_mh_qs=P16["lg_mh_qs"], mu_s=P16["mu_s"]) \
            - O.n_sat_zu16_blue(LOG10M, hi, **args, **sat, lg_mh_qs=P16["lg_mh_qs"], mu_s=P16["mu_s"])
    scale_c, scale_s = float(jnp.max(jnp.abs(rc))), float(jnp.max(jnp.abs(rs)))
    assert float(jnp.max(jnp.abs(nc - rc))) < 1e-12 * scale_c
    assert float(jnp.max(jnp.abs(ns - rs))) < 1e-12 * scale_s


@pytest.mark.parametrize("quenching", ["hybrid", "separable", "mstar"])
def test_red_plus_blue_is_the_bin(quenching):
    nca, nsa = _above({**P16, **O.SEPARABLE_QUENCHING_DEFAULTS})
    tc, ts = nca(10.0) - nca(10.5), nsa(10.0) - nsa(10.5)
    rc, rs = _bin({}, 10.0, 10.5, "red", quenching)
    bc, bs = _bin({}, 10.0, 10.5, "blue", quenching)
    assert np.allclose(rc + bc, tc, rtol=1e-12, atol=1e-14)
    assert np.allclose(rs + bs, ts, rtol=1e-12, atol=1e-14)
    assert float(jnp.min(rc)) >= 0 and float(jnp.min(bc)) >= 0


def test_mass_term_reddens_massive_bins():
    """The mass term only adds red: hybrid >= halo in every bin."""
    for lo, hi in ((10.0, 10.5), (11.0, 11.5)):
        h = _bin({}, lo, hi, "red", "hybrid", a_mq=0.0)
        m = _bin({}, lo, hi, "red", "hybrid", a_mq=1.0)
        assert float(jnp.min(m[0] - h[0])) >= -1e-15 and float(jnp.min(m[1] - h[1])) >= -1e-15


def test_sub_bins_converge():
    """0.05-dex sub-bins against 0.005-dex: below 1e-3 of the bin's peak occupation."""
    a = _bin({}, 10.5, 11.0, "red", "separable", dlg=0.05)
    b = _bin({}, 10.5, 11.0, "red", "separable", dlg=0.005)
    for x, y in zip(a, b):
        assert float(jnp.max(jnp.abs(x - y))) < 1e-3 * float(jnp.max(y))


def test_separable_satellites_are_constant_efficiency():
    """With the mass term off, the satellites' red fraction is eps_s at every halo mass."""
    nc, ns = _bin({}, 10.0, 10.5, "red", "separable", a_mq=0.0, eps_s=0.4)
    nca, nsa = _above({**P16, **O.SEPARABLE_QUENCHING_DEFAULTS})
    tot = nsa(10.0) - nsa(10.5)
    ok = tot > 1e-8 * float(jnp.max(tot))
    assert np.allclose(np.asarray(ns)[ok] / np.asarray(tot)[ok], 0.4, rtol=1e-12)
    # and "mstar" has no central quenching without the mass term
    nc0, _ = _bin({}, 10.0, 10.5, "red", "mstar", a_mq=0.0)
    assert float(jnp.max(jnp.abs(nc0))) == 0.0


@pytest.mark.parametrize("name", list(O.SEPARABLE_QUENCHING_PARAMS))
def test_gradient_reaches_every_new_parameter(name):
    p0 = dict(O.SEPARABLE_QUENCHING_DEFAULTS, a_mq=0.6)

    def f(v):
        q = dict(p0, **{name: v})
        nc, ns = _bin({}, 10.5, 11.0, "red", "separable", a_mq=q.pop("a_mq"), **q)
        return jnp.sum(nc + 3.0 * ns)

    x = float(p0[name])
    g = float(jax.grad(f)(x))
    h = 1e-5
    fd = (float(f(x + h)) - float(f(x - h))) / (2 * h)
    assert g != 0.0 and abs(g - fd) <= 1e-5 * abs(fd) + 1e-10


class TestGalaxySectorOption:
    @pytest.mark.parametrize("model", ["zumandelbaum16_red", "zumandelbaum16_blue"])
    def test_default_is_the_registry_occupation(self, model):
        from ggah_mod.sectors.galaxies import galaxy_defaults

        F = _field()
        a = GalaxySector(model, calibration="off")
        assert a.quenching == "halo"
        p = galaxy_defaults(model)
        nc, ns = a.occupation(F, p)
        log10m = a._native_log10m(F)
        cen, sat = O.OCCUPATION[model]
        import inspect
        kc = {k: p[k] for k in inspect.signature(cen).parameters if k in p}
        ks = {k: p[k] for k in inspect.signature(sat).parameters if k in p}
        assert np.array_equal(np.asarray(nc), np.asarray(cen(log10m, **kc)))
        assert np.array_equal(np.asarray(ns), np.asarray(sat(log10m, **ks)))

    def test_threshold_hybrid_without_mass_term_is_halo(self):
        from ggah_mod.sectors.galaxies import galaxy_defaults

        F = _field()
        p = dict(galaxy_defaults("zumandelbaum16_red"), a_mq=0.0)
        h = GalaxySector("zumandelbaum16_red", calibration="off").occupation(F, p)
        s = GalaxySector("zumandelbaum16_red", calibration="off", quenching="hybrid").occupation(F, p)
        for x, y in zip(h, s):
            assert np.allclose(x, y, rtol=1e-10, atol=1e-14)

    def test_threshold_red_plus_blue(self):
        from ggah_mod.sectors.galaxies import galaxy_defaults

        F = _field()
        p = dict(galaxy_defaults("zumandelbaum16_red"))
        r = GalaxySector("zumandelbaum16_red", calibration="off", quenching="separable").occupation(F, p)
        b = GalaxySector("zumandelbaum16_blue", calibration="off", quenching="separable").occupation(F, p)
        t = GalaxySector("zumandelbaum15", calibration="off").occupation(F, p)
        for x, y, z in zip(r, b, t):
            assert np.allclose(x + y, z, rtol=1e-10, atol=1e-14)

    def test_refusals(self):
        with pytest.raises(ValueError):
            GalaxySector("zumandelbaum15", quenching="separable")
        with pytest.raises(ValueError):
            GalaxySector("zumandelbaum16_red", quenching="peng")
