"""The galaxy model read along the mean accretion history
(:mod:`ggah_mod.sectors.stellar_history`).

The contract: the track ends on the galaxy sector's own stellar mass at the
observation; the growth rate converges in its step; the accreted share scales
the implied rate; the redshift slopes reach the track; the quenching redshift
is where the red fraction crosses one half."""

import dataclasses

import numpy as np
import pytest

pytest.importorskip("diffmah")

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors.galaxies import GalaxyParams, GalaxySector
from ggah_mod.sectors.stellar_history import (StellarHistory,
                                              StellarHistoryParams, StellarTrack)

GAL = GalaxySector("zumandelbaum15")


@pytest.fixture(scope="module")
def field():
    from ggah_mod.cosmology.power import make_pk
    from ggah_mod.halos.field import make_field
    return make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=0.1)


@pytest.fixture(scope="module")
def sh():
    return StellarHistory(GAL)


@pytest.fixture(scope="module")
def track(sh, field):
    return sh.track(field, GalaxyParams())


def test_the_track_ends_on_the_sectors_stellar_mass(field, track):
    lgm = np.log10(np.asarray(field.m))
    np.testing.assert_allclose(np.asarray(track.log10_m[:, -1]), lgm, atol=1e-12)
    want = GAL.log10_mstar_msun(lgm, GalaxyParams(), h=field.cosmo.h, z=field.z)
    np.testing.assert_allclose(np.asarray(track.mu[:, -1]), np.asarray(want), atol=1e-10)
    assert float(track.z[-1]) == pytest.approx(field.z)
    assert np.all(np.diff(np.asarray(track.t)) > 0.0)


def test_the_growth_rate_converges_in_its_step(field, track):
    fine = StellarHistory(GAL, dt_gyr=0.025).track(field, GalaxyParams())
    lg = np.log10(np.asarray(field.m))
    ok = (lg > 11.0) & (lg < 14.5)
    np.testing.assert_allclose(np.asarray(fine.mdot)[ok, -1],
                               np.asarray(track.mdot)[ok, -1], rtol=0.05)
    assert np.all(np.asarray(track.mdot)[ok] > 0.0)


def test_the_accreted_share_scales_the_in_situ_rate(sh, track):
    a = np.asarray(sh.implied_sfr(track))
    b = np.asarray(sh.implied_sfr(track, StellarHistoryParams(f_ex=0.6)))
    np.testing.assert_allclose(b, 0.4 * a, rtol=1e-12)


def test_the_slopes_reach_the_track(sh, field, track):
    p = dataclasses.replace(GalaxyParams(), lg_m1h_zslope=0.5, lg_mh_qc_zslope=0.5)
    moved = sh.track(field, p)
    early = np.asarray(track.z) > 1.0
    assert not np.allclose(np.asarray(moved.mu)[:, early], np.asarray(track.mu)[:, early])
    assert not np.allclose(np.asarray(moved.f_q)[:, early], np.asarray(track.f_q)[:, early])


def test_the_sfr_ratio_and_density_are_finite_and_positive(sh, field, track):
    r = np.asarray(sh.sfr_ratio(track))
    lg = np.log10(np.asarray(field.m))
    assert np.all(np.isfinite(r[(lg > 11.0) & (lg < 14.5)]))
    assert float(sh.sfrd(field, track)) > 0.0


def test_the_quench_redshift_is_the_half_crossing(sh):
    z = np.array([3.0, 2.0, 1.0, 0.0])
    f_q = np.array([[0.1, 0.3, 0.7, 0.9],     # crosses between 2 and 1, at 1.5
                    [0.6, 0.8, 0.9, 1.0],     # already above at the first node
                    [0.0, 0.1, 0.2, 0.3]])    # never
    tr = StellarTrack(z=z, t=z, log10_m=f_q, mu=f_q, sigma=f_q, mstar=f_q,
                      mdot=f_q, f_q=f_q)
    zq = sh.quench_redshift(tr)
    assert zq[0] == pytest.approx(1.5)
    assert zq[1] == pytest.approx(3.0)
    assert np.isnan(zq[2])


# -- the AGN energy by the time a central quenches ------------------------------

@pytest.fixture(scope="module")
def agn_chain():
    import jax.numpy as jnp
    from ggah_mod.cosmology.power import make_pk
    from ggah_mod.halos.field import make_field
    from ggah_mod.sectors import agn as A
    from ggah_mod.sectors.history import AccretionHistory
    f = make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=0.2,
                   m=jnp.logspace(11.5, 15.0, 8))
    agn = A.AgnSector(GAL, calibration="off")
    return f, AccretionHistory(agn, n_t=16), A.AgnParams()


def test_the_running_sums_end_on_the_totals(agn_chain):
    from ggah_mod.sectors import budget as B
    from ggah_mod.sectors import energetics as E
    f, hist, ap = agn_chain
    bp, ep = B.BudgetParams(timing="history"), E.EnergeticsParams()
    tot = hist.terms(f, ap, GalaxyParams(), ep, budget=bp)
    run = hist.terms(f, ap, GalaxyParams(), ep, budget=bp, cumulative=True)
    for a, b in zip(tot, run):
        assert np.asarray(b).shape == (8, 16)
        np.testing.assert_array_equal(np.asarray(b)[:, -1], np.asarray(a))
    assert np.all(np.diff(np.asarray(run.e_rad), axis=1) >= 0.0)


def test_the_quench_energy_ratio_is_where_the_centrals_quench(agn_chain):
    from ggah_mod.sectors import budget as B
    from ggah_mod.sectors import energetics as E
    f, hist, ap = agn_chain
    sh = StellarHistory(GAL, hist)
    tr = sh.track(f, GalaxyParams())
    r = sh.quench_energy_ratio(f, tr, hist, ap, GalaxyParams(),
                               E.EnergeticsParams(), B.BudgetParams(timing="history"))
    zq = sh.quench_redshift(tr)
    assert np.array_equal(np.isfinite(r), np.isfinite(zq))
    assert np.all(r[np.isfinite(r)] >= 0.0)
