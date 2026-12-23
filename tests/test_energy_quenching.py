r"""Quenching of centrals by the AGN energy along the history (:mod:`ggah_mod.sectors.energy_quenching`).

The contract: the form is that of Zu & Mandelbaum in the energy ratio; the
energy ratio is the history's coupled energy over the binding energy and only
grows along the history; the equivalent halo-mass form crosses 1 - 1/e where
the energy form does, with the same slope; the galaxy parameters it returns
carry that form to the galaxy sector's red fraction; derivatives are finite.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field
from ggah_mod.halos.mass_definitions import translate_mass

diffmah = pytest.importorskip("diffmah", reason="the history extra is absent")
from ggah_mod.sectors import agn as A  # noqa: E402
from ggah_mod.sectors.budget import BudgetParams  # noqa: E402
from ggah_mod.sectors.energetics import EnergeticsParams  # noqa: E402
from ggah_mod.sectors.energy_quenching import (EnergyQuenching,  # noqa: E402
                                               EnergyQuenchingParams,
                                               quenched_fraction_energy)
from ggah_mod.sectors.galaxies import (GalaxyParams, GalaxySector,  # noqa: E402
                                       galaxy_defaults)
from ggah_mod.sectors.history import AccretionHistory  # noqa: E402
from ggah_mod.sectors.occupation import (ZU16_MASS_DEFINITION,  # noqa: E402
                                         quenched_fraction_zu16)


@pytest.fixture(scope="module")
def chain():
    field = make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=0.1,
                       m=jnp.logspace(11.0, 14.5, 15))
    gal = GalaxySector("zumandelbaum15")
    agn = A.AgnSector(gal, calibration="off")
    eq = EnergyQuenching(AccretionHistory(agn, n_t=12))
    return (field, gal, eq, A.AgnParams(), galaxy_defaults("zumandelbaum15"),
            EnergeticsParams(), BudgetParams())


def test_needs_an_agn_sector():
    with pytest.raises(ValueError):
        EnergyQuenching(AccretionHistory(None))


def test_the_form_is_zu16_in_the_energy_ratio():
    r = jnp.logspace(-5.0, 0.0, 11)
    np.testing.assert_allclose(
        np.asarray(quenched_fraction_energy(r, -2.0, 0.3)),
        np.asarray(quenched_fraction_zu16(jnp.log10(r), -2.0, 0.3)), rtol=1e-12)
    assert float(quenched_fraction_energy(1e-2, -2.0, 0.3)) == pytest.approx(
        1.0 - np.exp(-1.0), rel=1e-12)


def test_the_energy_ratio(chain):
    field, _, eq, ap, gp, ep, bp = chain
    r = np.asarray(eq.energy_ratio(field, ap, gp, ep, bp))
    rc = np.asarray(eq.energy_ratio(field, ap, gp, ep, bp, cumulative=True))
    assert np.all(r > 0.0) and np.all(np.isfinite(r))
    np.testing.assert_allclose(rc[:, -1], r, rtol=1e-12)
    assert np.all(np.diff(rc, axis=1) >= 0.0)
    with pytest.raises(ValueError):
        eq.energy_ratio(field, ap, gp, ep, None)


def test_the_equivalent_halo_mass_form(chain):
    """At the equivalent threshold the energy form is 1 - 1/e, with the zu16 slope."""
    field, gal, eq, ap, gp, ep, bp = chain
    qp = EnergyQuenchingParams()
    lg_q, mu = eq.equivalent_zu16(field, qp, ap, gp, ep, bp)
    assert 11.0 < float(lg_q) < 14.5 and float(mu) > 0.0
    f = np.asarray(eq.red_fraction(field, qp, ap, gp, ep, bp))
    m200, _, _ = translate_mass(field.m, field.conc, field.mdef, ZU16_MASS_DEFINITION,
                                field.z, field.cosmo)
    lgm = np.log10(np.asarray(m200))
    assert np.interp(float(lg_q), lgm, f) == pytest.approx(1.0 - np.exp(-1.0), abs=0.02)
    # d f / d lg M at the threshold: mu ln10 / e for the halo-mass form.
    g = np.interp(float(lg_q), lgm, np.gradient(f, lgm))
    assert g == pytest.approx(float(mu) * np.log(10.0) / np.e, rel=0.1)
    out = eq.galaxy_params(field, qp, ap, gp, ep, bp)
    assert isinstance(out, dict) and float(out["lg_mh_qc"]) == float(lg_q)
    f_gal = np.asarray(gal.red_fraction(field, out, "cen"))
    np.testing.assert_allclose(f_gal, np.asarray(quenched_fraction_zu16(lgm, lg_q, mu)),
                               rtol=1e-10)


def test_galaxy_params_drop_the_threshold_slopes(chain):
    field, _, eq, ap, gp, ep, bp = chain
    qp = EnergyQuenchingParams()
    p = GalaxyParams().replace(lg_mh_qc_zslope=0.2, mu_c_zslope=0.1)
    out = eq.galaxy_params(field, qp, ap, gp, ep, bp)
    assert "lg_mh_qc_zslope" not in out or out["lg_mh_qc_zslope"] == 0.0
    out2 = eq.galaxy_params(field, qp, ap, p, ep, bp)
    assert isinstance(out2, GalaxyParams)
    assert out2.lg_mh_qc_zslope == 0.0 and out2.mu_c_zslope == 0.0
    assert out2.mu_s == p.mu_s


def test_gradient_in_the_threshold(chain):
    field, _, eq, ap, gp, ep, bp = chain

    def mean_f(lr):
        qp = EnergyQuenchingParams().replace(log10_r_q=lr)
        return jnp.mean(eq.red_fraction(field, qp, ap, gp, ep, bp))

    g = float(jax.grad(mean_f)(-2.0))
    assert np.isfinite(g) and g < 0.0
