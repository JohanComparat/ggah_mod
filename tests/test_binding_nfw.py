"""The binding energy of the closure in an NFW halo (``EnergeticsParams.binding``)."""

import numpy as np
import pytest

import jax.numpy as jnp
from scipy.integrate import quad

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field
from ggah_mod.sectors import energetics as E
from ggah_mod.sectors import gas as G
from ggah_mod.sectors.matter import cosmic_baryon_fraction


def _mu(c):
    return np.log1p(c) - c / (1.0 + c)


def _phi_nfw(x, c):
    """The untruncated NFW potential in units of G M_Delta / R_Delta."""
    return -c * np.log1p(x) / (x * _mu(c))


def _phi_truncated(x, c):
    """The NFW halo cut at R_Delta: the point mass outside, the NFW shells inside."""
    if x >= c:
        return -c / x
    outer = quad(lambda y: (1.0 / (1.0 + y) ** 2), x, c)[0] / _mu(c) * c
    return -c * _mu(x) / (x * _mu(c)) - outer


@pytest.mark.parametrize("c", [2.0, 5.0, 9.0])
@pytest.mark.parametrize("eta", [1.2, 2.3, 5.0, None])
def test_the_brackets_are_the_integrals(c, eta):
    """Each closed form against the quadrature of its definition."""
    far = 0.0 if eta is None else _phi_nfw(eta * c, c)
    shell = far - _phi_nfw(c, c)
    w = lambda x: x / (1.0 + x) ** 2                                   # noqa: E731
    nfw = quad(lambda x: w(x) * (far - _phi_nfw(x, c)), 0.0, c)[0] / _mu(c)
    assert float(E.binding_bracket(c, eta, "nfw_shell")) == pytest.approx(shell, rel=1e-12)
    assert float(E.binding_bracket(c, eta, "nfw")) == pytest.approx(nfw, rel=1e-10)


@pytest.mark.parametrize("c", [2.0, 5.0, 9.0])
@pytest.mark.parametrize("eta", [1.2, 2.3, 5.0])
def test_the_point_mass_limit(c, eta):
    """Without the mass beyond R_Delta, the gas at R_Delta costs the point-mass bracket."""
    trunc = _phi_truncated(eta * c, c) - _phi_truncated(c, c)
    assert trunc == pytest.approx(float(E.binding_bracket(c, eta, "point")), rel=1e-12)
    assert float(E.binding_bracket(c, eta, "point")) == 1.0 - 1.0 / eta


def test_point_is_the_default_bit_for_bit():
    """``binding="point"`` and no ``conc`` give the 1.7.6 binding energy and closure."""
    m = jnp.logspace(11, 15, 9)
    ref = (m * E.v_delta_squared(m, 0.2, PLANCK18) * (1.0 - 1.0 / 2.3))
    out = E.binding_energy(m, 0.2, PLANCK18, 1.0, 2.3)
    assert np.array_equal(np.asarray(out), np.asarray(ref))
    assert E.EnergeticsParams().binding == "point"
    f_b = float(cosmic_baryon_fraction(PLANCK18))
    kw = dict(m_bh=1e-3 * m / 0.7, eta_ej=2.3)
    a = E.f_retained_energy(m, 0.2, PLANCK18, 0.01 * m, f_b, **kw)
    b = E.f_retained_energy(m, 0.2, PLANCK18, 0.01 * m, f_b, conc=jnp.full(9, 5.0),
                            params=E.EnergeticsParams(binding="point"), **kw)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_nfw_needs_a_concentration_and_costs_more():
    m = jnp.logspace(11, 15, 9)
    f_b = float(cosmic_baryon_fraction(PLANCK18))
    p = E.EnergeticsParams(binding="nfw")
    with pytest.raises(ValueError, match="needs conc"):
        E.f_retained_energy(m, 0.2, PLANCK18, 0.01 * m, f_b, m_bh=1e-3 * m, params=p)
    kw = dict(m_bh=1e-4 * m, eta_ej=2.3)
    pt = E.f_retained_energy(m, 0.2, PLANCK18, 0.01 * m, f_b, **kw)
    nf = E.f_retained_energy(m, 0.2, PLANCK18, 0.01 * m, f_b, conc=jnp.full(9, 5.0),
                             params=p, **kw)
    assert np.all(np.asarray(nf) > np.asarray(pt))
    with pytest.raises(ValueError, match="not one of"):
        E.binding_bracket(5.0, 2.0, "nfw_full")


def test_the_closure_reads_the_field_concentration():
    """``HotGasDPM.feedback_budget`` passes ``field.conc``: the NFW closure keeps more gas."""
    from ggah_mod.sectors import agn as A
    from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults

    gal = GalaxySector("zumandelbaum15", calibration="off")
    agn = A.AgnSector(gal, calibration="off")
    fl = make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=0.2)
    out = {}
    for b in ("point", "nfw"):
        g = G.HotGasDPM(backend=DIFFERENTIABLE, feedback="closure", agn=agn, galaxies=gal,
                        energetics=E.EnergeticsParams(binding=b))
        out[b] = np.asarray(g.feedback_budget(fl, G.DpmParams(), A.AgnParams(),
                                              galaxy_defaults("zumandelbaum15")))
    assert np.all(out["nfw"] >= out["point"] - 1e-15)
    assert np.any(out["nfw"] > out["point"] * (1 + 1e-3))
