r"""The closure's coupling refitted at the black holes of the AGN defaults
(:data:`~ggah_mod.sectors.energetics.CLOSURE_REFIT_165A2`, run 165a2) and of the
earlier ones (:data:`~ggah_mod.sectors.energetics.CLOSURE_REFIT_137N`, run 137n_v51d).

The contract: each set, at its own timing of the energy and at the AGN it was fitted
at, gives back the hot gas of the DPM within 15 per cent from 10^13.5 to 10^14.5
h^-1 Msun at z = 0.1; the defaults of :class:`EnergeticsParams` are the run-165a2
snapshot set.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.cosmology.power import make_pk
from ggah_mod.halos.field import make_field
from ggah_mod.sectors import agn as A
from ggah_mod.sectors import budget as B
from ggah_mod.sectors import gas as G
from ggah_mod.sectors.energetics import (CLOSURE_REFIT_137N, CLOSURE_REFIT_165A2,
                                         EnergeticsParams, eps_agn_dpl)
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults


@pytest.fixture(scope="module")
def setup():
    pk = make_pk("emu_pk")
    field = make_field(PLANCK18, DIFFERENTIABLE, pk, z=0.1,
                       m=jnp.logspace(12.0, 15.5, 29))
    gal = GalaxySector("zumandelbaum15")
    agn = A.AgnSector(gal, calibration="off")
    return pk, field, gal, agn, galaxy_defaults("zumandelbaum15")


def test_the_memory_set_is_fitted_at_the_free_fall_time():
    from ggah_mod.sectors.history import LOG10_T_FF, HistoryParams
    assert HistoryParams().log10_t_ret == LOG10_T_FF
    np.testing.assert_allclose(10.0 ** LOG10_T_FF, np.pi / (2.0 * np.sqrt(2.0)), rtol=1e-14)


def test_the_snapshot_set_is_the_default():
    e = EnergeticsParams()
    snap = CLOSURE_REFIT_165A2["snapshot"]
    assert {k: getattr(e, k) for k in snap} == snap
    m = jnp.logspace(11.0, 15.0, 9)
    np.testing.assert_array_equal(
        np.asarray(eps_agn_dpl(m)),
        np.asarray(eps_agn_dpl(m, **{k: v for k, v in snap.items() if k != "eps_sn"})))


def _ratio(setup, sets, timing, ap):
    pytest.importorskip("diffmah", reason="the history extra is absent")
    from ggah_mod.sectors.history import AccretionHistory
    pk, field, gal, agn, gp = setup
    ep = EnergeticsParams().replace(**sets[timing])
    cb = (B.ChannelBudget(B.BudgetParams()) if timing == "snapshot" else
          B.ChannelBudget(B.BudgetParams(timing=timing),
                          history=AccretionHistory(agn, n_t=24, pk=pk,
                                                   cosmology_scaling=True)))
    g = G.HotGasDPM(backend=DIFFERENTIABLE, feedback="closure", agn=agn,
                    galaxies=gal, budget=cb, energetics=ep)
    hot = np.asarray(g.feedback_budget(field, G.DpmParams(), ap, gp))
    dpm = np.asarray(G.HotGasDPM(backend=DIFFERENTIABLE).f_gas(
        field.m, field.z, field.cosmo, G.DpmParams(), 1.0, conc=field.conc))
    # The black hole's halo term reads the mean halo of each stellar mass off the
    # whole grid, so the grid is wide and the test reads three of its masses.
    lgm = np.log10(np.asarray(field.m))
    return np.interp([13.5, 14.0, 14.5], lgm, hot / dpm)


@pytest.mark.parametrize("timing", ["snapshot", "history", "memory"])
def test_each_set_gives_back_the_hot_gas(setup, timing):
    """At the AGN defaults (run 165a2): 0.94/0.94/1.06, 0.94/0.88/0.98, 1.12/1.05/1.04."""
    np.testing.assert_allclose(_ratio(setup, CLOSURE_REFIT_165A2, timing, A.AgnParams()),
                               1.0, atol=0.15)


@pytest.mark.parametrize("timing", ["snapshot", "history", "memory"])
def test_each_run_137n_set_gives_back_the_hot_gas_at_its_black_holes(setup, timing):
    """The run-137n sets at the run-137n_v51d AGN they were fitted at; at the run-165a2
    defaults the history set gives back 0.92, 0.82 and 0.87 of the hot gas."""
    from agn_137n_v51d import agn_params_137n_v51d
    np.testing.assert_allclose(_ratio(setup, CLOSURE_REFIT_137N, timing, agn_params_137n_v51d()),
                               1.0, atol=0.15)
