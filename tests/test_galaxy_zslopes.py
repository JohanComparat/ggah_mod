"""The redshift slopes of every evolving galaxy parameter
(``GalaxyParams.<name>_zslope``, :data:`GALAXY_ZSLOPE_PARAMS`).

The contract: each slope defaults to 0 and leaves every reader unchanged bit for
bit; a slope leaves z = 0 unchanged and, at z > 0, gives exactly the model with
the parameter evolved by hand; the quenching slopes reach the red fraction and,
through it, the AGN host terms."""

import dataclasses

import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors import agn as A
from ggah_mod.sectors.evolution import evolve_in_redshift
from ggah_mod.sectors.galaxies import (GALAXY_ZSLOPE_PARAMS, GalaxyParams,
                                       GalaxySector)

GAL = GalaxySector("zumandelbaum15")
LOG10M = np.linspace(11.0, 15.0, 9)
SLOPES = [f"{n}_zslope" for n in GALAXY_ZSLOPE_PARAMS]


@pytest.fixture(scope="module")
def pk():
    from ggah_mod.cosmology.power import make_pk
    return make_pk("emu_pk")


@pytest.fixture(scope="module")
def fields(pk):
    from ggah_mod.halos.field import make_field
    return {z: make_field(PLANCK18, DIFFERENTIABLE, pk, z=z) for z in (0.0, 0.5)}


def _params(**kw):
    return dataclasses.replace(GalaxyParams(), **kw)


def _by_hand(name, s, z):
    """The parameters with ``name`` evolved to ``z`` by hand, no slope."""
    p = GalaxyParams()
    v = evolve_in_redshift(getattr(p, name), s, z, GalaxyParams._PARAMS[name].bounds)
    return _params(**{name: float(v)})


def _readers(p, field):
    z, h = field.z, field.cosmo.h
    n_c, n_s = GAL.occupation(field, p)
    return dict(
        n_cen=n_c, n_sat=n_s,
        mstar=GAL.log10_mstar_msun(LOG10M, p, h=h, z=z),
        scatter=GAL.log10_mstar_scatter(LOG10M, p, h=h, z=z),
        f_star=GAL.stellar_fraction(field, p),
        red_cen=GAL.red_fraction(field, p, "cen"),
        red_sat=GAL.red_fraction(field, p, "sat"),
    )


def test_every_slope_is_declared_zero_and_symmetric():
    p = GalaxyParams()
    for k in SLOPES:
        assert getattr(p, k) == 0.0
        par = GalaxyParams._PARAMS[k]
        assert par.default == 0.0
        lo, hi = par.bounds
        assert lo == -hi and hi > 0.0


def test_the_resolver_drops_every_slope_and_is_idempotent():
    p = GAL._as_dict(_params(lg_m1h_zslope=1.0, mu_c_zslope=-0.5), 0.3)
    assert not any(k in p for k in SLOPES)
    assert GAL._as_dict(p, 0.3) == p


def test_without_a_redshift_the_parameters_are_as_given():
    p = GAL._as_dict(_params(lg_m1h_zslope=1.0), None)
    assert p["lg_m1h_zslope"] == 1.0 and p["lg_m1h"] == GalaxyParams().lg_m1h


def test_zero_slopes_are_bit_for_bit(fields):
    """All slopes at 0 against a mapping with no slope at all."""
    bare = {k: v for k, v in GalaxyParams().as_dict().items() if k not in SLOPES}
    for field in fields.values():
        got, want = _readers(GalaxyParams(), field), _readers(bare, field)
        for k in got:
            np.testing.assert_array_equal(np.asarray(got[k]), np.asarray(want[k]),
                                          err_msg=k)


@pytest.mark.parametrize("name,s", [("lg_m1h", 0.8), ("delta", -0.6),
                                    ("sigma_lnmstar", 0.5), ("bsat", 3.0),
                                    ("lg_mh_qc", 0.4), ("mu_s", 0.7)])
def test_a_slope_is_the_parameter_evolved_by_hand(fields, name, s):
    p = _params(**{f"{name}_zslope": s})
    base = _readers(GalaxyParams(), fields[0.0])
    at0 = _readers(p, fields[0.0])
    for k in base:
        np.testing.assert_array_equal(np.asarray(at0[k]), np.asarray(base[k]),
                                      err_msg=f"{name} at z = 0: {k}")
    f = fields[0.5]
    got, want = _readers(p, f), _readers(_by_hand(name, s, f.z), f)
    moved = False
    for k in got:
        np.testing.assert_allclose(np.asarray(got[k]), np.asarray(want[k]),
                                   rtol=1e-13, atol=1e-300, err_msg=f"{name}: {k}")
        moved |= not np.allclose(np.asarray(got[k]),
                                 np.asarray(_readers(GalaxyParams(), f)[k]))
    assert moved, f"{name}_zslope moved nothing at z = 0.5"


def test_a_slope_stays_in_its_parameters_box():
    for name in GALAXY_ZSLOPE_PARAMS:
        lo, hi = GalaxyParams._PARAMS[name].bounds
        s_hi = GalaxyParams._PARAMS[f"{name}_zslope"].bounds[1]
        v = getattr(GalaxyParams(), name)
        assert float(evolve_in_redshift(v, s_hi, 3.0, (lo, hi))) == pytest.approx(max(hi, v))
        assert float(evolve_in_redshift(v, -s_hi, 3.0, (lo, hi))) == pytest.approx(min(lo, v))


def test_a_quenching_slope_reaches_the_agn_host_terms(fields):
    """The AGN chain reads the red fraction at its field's redshift; with the
    default log10_a_q the host term is active."""
    agn = A.AgnSector(GAL)
    ap = A.AgnParams()
    p = _params(lg_mh_qc_zslope=1.0)
    for z, field in fields.items():
        n0, _ = agn.occupation(field, ap, GalaxyParams())
        n1, _ = agn.occupation(field, ap, p)
        if z == 0.0:
            np.testing.assert_array_equal(np.asarray(n1), np.asarray(n0))
        else:
            assert not np.allclose(np.asarray(n1), np.asarray(n0))
