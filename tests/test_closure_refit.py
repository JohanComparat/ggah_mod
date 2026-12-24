r"""The closure's coupling refitted at the run-137n black holes (:data:`~ggah_mod.sectors.energetics.CLOSURE_REFIT_137N`).

The contract: each set, at its own timing of the energy, gives back the hot gas of
the DPM within 15 per cent from 10^13.5 to 10^14.5 h^-1 Msun at z = 0.1; the
defaults of :class:`EnergeticsParams` are those of 1.7.0.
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
from ggah_mod.sectors.energetics import CLOSURE_REFIT_137N, EnergeticsParams
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults


@pytest.fixture(scope="module")
def setup():
    pk = make_pk("emu_pk")
    field = make_field(PLANCK18, DIFFERENTIABLE, pk, z=0.1,
                       m=jnp.logspace(12.0, 15.5, 29))
    gal = GalaxySector("zumandelbaum15")
    agn = A.AgnSector(gal, calibration="off")
    return pk, field, gal, agn, A.AgnParams(), galaxy_defaults("zumandelbaum15")


def test_the_memory_set_is_fitted_at_the_free_fall_time():
    from ggah_mod.sectors.history import LOG10_T_FF, HistoryParams
    assert HistoryParams().log10_t_ret == LOG10_T_FF
    np.testing.assert_allclose(10.0 ** LOG10_T_FF, np.pi / (2.0 * np.sqrt(2.0)), rtol=1e-14)


def test_the_defaults_are_unchanged():
    e = EnergeticsParams()
    assert (e.log10_eps_agn_p, e.log10_m_eps_p, e.a_eps_lo, e.a_eps_hi, e.eps_sn) == (
        -1.104, 13.281, 1.405, 0.404, 0.0286)


@pytest.mark.parametrize("timing", ["snapshot", "history", "memory"])
def test_each_set_gives_back_the_hot_gas(setup, timing):
    pytest.importorskip("diffmah", reason="the history extra is absent")
    from ggah_mod.sectors.history import AccretionHistory
    pk, field, gal, agn, ap, gp = setup
    ep = EnergeticsParams().replace(**CLOSURE_REFIT_137N[timing])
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
    r = np.interp([13.5, 14.0, 14.5], lgm, hot / dpm)
    np.testing.assert_allclose(r, 1.0, atol=0.15)
