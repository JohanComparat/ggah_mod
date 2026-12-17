r"""``AgnParams.log10_mbh_mh_slope``: a central's black hole reads its halo.

The contract: the halo offset is near zero where the stellar-to-halo relation is
steep and positive above it; the slope at zero is the stellar-mass relation bit for
bit (the golden test of ``test_host_duty`` covers the forced-active path); a positive
slope raises the black-hole mass of massive haloes and the bias of luminous AGN; a
slope without the field is refused; the gradient agrees with finite differences.
"""

from agn_pre137n import agn_params_pre137n
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod.sectors.galaxies import galaxy_defaults

import _stage9_outputs as S9


@pytest.fixture(scope="module")
def chain():
    return S9.setup()


def _bright(field, agn, ap, gp, lx=43.5):
    """Centrals and satellites above ``lx`` (intrinsic 2-10 keV)."""
    import dataclasses
    q = dataclasses.replace(ap, log10lx_min=lx)
    n_cen, _ = agn.occupation(field, q, gp)
    return n_cen + agn.satellite_occupation(field, q, gp)


class TestTheHaloOffset:

    def test_it_is_small_below_the_knee_and_positive_above(self, chain):
        field, s = chain
        gp = galaxy_defaults("zumandelbaum15")
        d = np.asarray(s["agn"].central_halo_offset(field, gp))
        lgm = np.log10(np.asarray(field.m))
        assert np.all(np.abs(d[lgm < 11.5]) < 0.15)
        assert np.all(d[lgm > 13.5] > 0.3)
        assert np.all(np.diff(d[lgm > 12.5]) > 0)


class TestTheSlope:

    def test_zero_is_the_stellar_mass_relation(self, chain):
        from ggah_mod.sectors import AgnParams
        field, s = chain
        agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
        lgm = jnp.log10(field.m)
        kw = dict(h=field.cosmo.h, z=field.z)
        np.testing.assert_array_equal(
            agn.mean_log10_mbh(lgm, agn_params_pre137n(), gp, **kw),
            agn.mean_log10_mbh(lgm, agn_params_pre137n(log10_mbh_mh_slope=0.0), gp, **kw,
                               field=field))

    def test_a_positive_slope_heavies_massive_haloes_and_raises_the_bias(self, chain):
        from ggah_mod.sectors import AgnParams
        field, s = chain
        agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
        lgm = jnp.log10(field.m)
        kw = dict(h=field.cosmo.h, z=field.z, field=field)
        m0 = np.asarray(agn.mean_log10_mbh(lgm, agn_params_pre137n(), gp, **kw))
        m1 = np.asarray(agn.mean_log10_mbh(lgm, agn_params_pre137n(log10_mbh_mh_slope=1.0), gp, **kw))
        d = np.asarray(agn.central_halo_offset(field, gp))
        np.testing.assert_allclose(m1 - m0, d, atol=1e-12)
        b0 = float(field.effective_bias(_bright(field, agn, agn_params_pre137n(), gp)))
        b1 = float(field.effective_bias(
            _bright(field, agn, agn_params_pre137n(log10_mbh_mh_slope=1.0), gp)))
        assert b1 > b0 + 0.02

    def test_it_needs_the_field(self, chain):
        from ggah_mod.sectors import AgnParams
        field, s = chain
        agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
        with pytest.raises(ValueError, match="field"):
            agn.mean_log10_mbh(jnp.log10(field.m), agn_params_pre137n(log10_mbh_mh_slope=0.5),
                               gp, h=field.cosmo.h, z=field.z)

    def test_the_gradient_matches_finite_differences(self, chain):
        from ggah_mod.sectors import AgnParams
        field, s = chain
        agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")

        def n(beta):
            return field.number_density(
                _bright(field, agn, agn_params_pre137n(log10_mbh_mh_slope=beta), gp, lx=44.0))
        x0, e = 0.5, 1e-4
        fd = (n(x0 + e) - n(x0 - e)) / (2 * e)
        # the kernel is moved by linear interpolation on its luminosity grid, so the
        # finite difference carries a few 1e-5 of truncation
        np.testing.assert_allclose(jax.grad(n)(x0), fd, rtol=1e-4)


class TestTheBreakTwin:
    """``log10_lstar_mh_slope`` moves the luminosities as ``log10_mbh_mh_slope`` does,
    and leaves the black-hole masses alone."""

    def test_its_luminosities_equal_the_black_hole_term(self, chain):
        from ggah_mod.sectors import AgnParams
        field, s = chain
        agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
        nb = field.number_density(_bright(field, agn, agn_params_pre137n(log10_mbh_mh_slope=0.8), gp))
        nl = field.number_density(_bright(field, agn, agn_params_pre137n(log10_lstar_mh_slope=0.8), gp))
        np.testing.assert_allclose(nl, nb, rtol=1e-12)

    def test_it_leaves_the_black_hole_masses(self, chain):
        from ggah_mod.sectors import AgnParams
        field, s = chain
        agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
        kw = dict(h=field.cosmo.h, z=field.z, field=field)
        lgm = jnp.log10(field.m)
        np.testing.assert_array_equal(
            agn.mean_log10_mbh(lgm, agn_params_pre137n(), gp, **kw),
            agn.mean_log10_mbh(lgm, agn_params_pre137n(log10_lstar_mh_slope=0.8), gp, **kw))


def test_an_explicit_offset_is_the_fields(chain):
    """The accretion history passes its descendant's offset: on the field's own grid
    that is the offset the field gives."""
    from ggah_mod.sectors import AgnParams
    field, s = chain
    agn, gp = s["agn"], galaxy_defaults("zumandelbaum15")
    lgm = jnp.log10(field.m)
    kw = dict(h=field.cosmo.h, z=field.z, host=False)
    for ap in (agn_params_pre137n(log10_mbh_mh_slope=0.7), agn_params_pre137n(log10_lstar_mh_slope=0.7)):
        a = agn.p_active_loglx_given_m(lgm, ap, gp, field=field, **kw)
        b = agn.p_active_loglx_given_m(lgm, ap, gp,
                                       halo_offset=agn.central_halo_offset(field, gp), **kw)
        np.testing.assert_array_equal(a, b)
