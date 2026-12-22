r"""The accretion history carried to the field's cosmology
(``AccretionHistory(cosmology_scaling=True)``, Bera & Diemer 2026).

The contract: off by default and bit for bit; at the reference cosmology of
DiffmahPop the scaled history is the unscaled one; a cosmology that forms its
haloes earlier gives an earlier half-mass time; the history is differentiable
in the cosmology.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field

diffmah = pytest.importorskip("diffmah", reason="the history extra is absent")
from ggah_mod.sectors.history import AccretionHistory  # noqa: E402

Z = 0.3
M = jnp.logspace(11.5, 14.5, 4)


@pytest.fixture(scope="module")
def pk():
    return make_pk("emu_pk")


@pytest.fixture(scope="module")
def scaled(pk):
    return AccretionHistory(None, n_t=16, pk=pk, cosmology_scaling=True)


def _field(cosmo, pk):
    return make_field(cosmo, DIFFERENTIABLE, pk, z=Z, m=M)


def _half_mass_redshift(hist, field):
    z, _, _ = hist.nodes(field.z, field.cosmo)
    lgm = np.asarray(hist.log10_m(field))
    target = np.log10(np.asarray(field.m)) - np.log10(2.0)
    # Earliest node first: log M rises with the node index.
    return np.array([np.interp(t, row, np.asarray(z)) for t, row in zip(target, lgm)])


def test_off_by_default(pk):
    assert AccretionHistory(None).cosmology_scaling is False
    with pytest.raises(ValueError):
        AccretionHistory(None, cosmology_scaling=True)


def test_reference_cosmology_is_unchanged(scaled, pk):
    """At the cosmology of DiffmahPop the ratio of the rates is one, exactly."""
    field = _field(scaled.reference, pk)
    plain = AccretionHistory(None, n_t=16)
    np.testing.assert_array_equal(np.asarray(scaled.log10_m(field)),
                                  np.asarray(plain.log10_m(field)))


@pytest.mark.parametrize("name, lo, hi", [("Omega_m", 0.26, 0.36),
                                          ("ln10A_s", 2.9, 3.2)])
def test_earlier_formation_where_structure_grows_earlier(scaled, pk, name, lo, hi):
    """More matter or a larger amplitude forms haloes of fixed mass earlier.

    The shift of the half-mass redshift is compared with that of the formation
    redshift of Bera & Diemer (2026) in Colossus, a separate fit (an extended
    Press--Schechter inversion with :math:`C(n_{\rm eff})`): the integrated
    rate shifts it 1.3--1.5 times as much in Omega_m and 1.1--1.25 times in
    the amplitude, within the factor two tested.
    """
    colossus = pytest.importorskip("colossus")
    from colossus.cosmology import cosmology as cc
    from colossus.halo import accretion_history as ah
    from ggah_mod.cosmology.amplitude import sigma8

    k = np.logspace(-4, 2, 512)
    ref = scaled.reference
    ours, theirs = [], []
    for v in (lo, hi):
        c = ref.replace(**{name: v})
        ours.append(_half_mass_redshift(scaled, _field(c, pk)))
        s8 = float(sigma8(np.asarray(pk.pk_cb(k, 0.0, c)), k))
        cc.setCosmology("ggah_test", flat=True, H0=100.0 * c.h, Om0=c.Omega_m,
                        Ob0=c.Omega_b, sigma8=s8, ns=c.n_s, persistence="")
        theirs.append(ah.formationRedshift(np.asarray(M), z0=Z, model="bera26"))
    d_ours, d_theirs = ours[1] - ours[0], theirs[1] - theirs[0]
    assert np.all(d_ours > 0.0)
    assert np.all((d_ours / d_theirs > 0.5) & (d_ours / d_theirs < 2.0))


def test_gradient_in_omega_m(scaled, pk):
    ref = scaled.reference

    def lgm_early(om):
        field = _field(ref.replace(Omega_m=om), pk)
        return scaled.log10_m(field)[1, 0]

    g = jax.grad(lgm_early)(0.31)
    assert np.isfinite(float(g)) and float(g) != 0.0
