r"""Cosmic time and the AGN energy along the accretion history
(:mod:`ggah_mod.sectors.history`, ``BudgetParams.timing``).

The contract: the time integral is exact for a constant rate, the history is
anchored at the observed mass, ``"memory"`` only removes energy, the snapshot
timing is the closure of PR 2 bit for bit, and the gradients are finite and
match finite differences.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18, cosmic_time, dt_dz, hubble_e
from ggah_mod.cosmology.background import HUBBLE_TIME_GYR
from ggah_mod.cosmology.background import SEC_PER_GYR
from ggah_mod.halos.mass_definitions import parse_mass_def

diffmah = pytest.importorskip("diffmah", reason="the history extra is absent")

from ggah_mod.sectors import agn as A                      # noqa: E402
from ggah_mod.sectors import budget as B                   # noqa: E402
from ggah_mod.sectors import energetics as E               # noqa: E402
from ggah_mod.sectors import gas as G                      # noqa: E402
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults  # noqa: E402
from ggah_mod.sectors.history import (AccretionHistory,    # noqa: E402
                                      HistoryParams)
from ggah_mod.sectors.radio import RadioSector             # noqa: E402

Z = 0.2


class TestCosmicTime:

    def test_it_is_the_integral(self):
        from scipy.integrate import quad
        for z in (0.0, 0.2, 1.0, 3.0, 10.0):
            ref = HUBBLE_TIME_GYR / PLANCK18.h * quad(
                lambda a: 1.0 / (a * float(hubble_e(1.0 / a - 1.0, PLANCK18))),
                0.0, 1.0 / (1.0 + z), epsabs=0.0, epsrel=1e-12, limit=400)[0]
            assert float(cosmic_time(z, PLANCK18)[0]) == pytest.approx(
                ref, rel=1e-10)

    def test_the_age_is_planck18s(self):
        """13.80 Gyr; astropy's Planck18 differs in its neutrino and h digits."""
        assert float(cosmic_time(0.0, PLANCK18)[0]) == pytest.approx(13.79,
                                                                    abs=0.02)

    def test_dt_dz_is_its_derivative(self):
        g = jax.grad(lambda z: cosmic_time(z, PLANCK18)[0])(1.3)
        assert float(g) == pytest.approx(float(dt_dz(1.3, PLANCK18)),
                                         rel=1e-10)


@pytest.fixture(scope="module")
def chain():
    from ggah_mod.cosmology.power import make_pk
    from ggah_mod.halos.field import make_field
    field = make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=Z,
                       m=jnp.logspace(11.5, 15.0, 8))
    gal = GalaxySector("zumandelbaum15")
    agn = A.AgnSector(gal, calibration="off")
    hist = AccretionHistory(agn, RadioSector(agn), n_t=16)
    return field, agn, gal, hist, A.AgnParams(), galaxy_defaults("zumandelbaum15")


class TestTheHistory:

    def test_it_is_anchored_and_grows(self, chain):
        field, *_, hist, _, _ = chain
        lgm = np.asarray(hist.log10_m(field))
        assert np.all(np.diff(lgm, axis=1) > 0.0)           # earliest first
        assert np.all(lgm[:, -1] < np.log10(field.m))
        assert np.all(lgm[:, -1] > np.log10(field.m) - 0.1)  # the last node is near z_obs

    def test_the_stretch_scales_the_growth(self, chain):
        field, *_, hist, _, _ = chain
        lg0 = np.log10(np.asarray(field.m))[:, None]
        a = np.asarray(hist.log10_m(field)) - lg0
        b = np.asarray(hist.log10_m(field, HistoryParams(growth_stretch=0.2))) - lg0
        np.testing.assert_allclose(b, 1.2 * a, rtol=1e-12)

    def test_a_constant_rate_gives_rate_times_time(self, chain):
        field, agn, _, hist, ap, gp = chain

        class Flat(AccretionHistory):
            def mean_lbol(self, log10m, *a, **k):
                return jnp.full(jnp.shape(log10m), 1e44)

        flat = Flat(agn, n_t=16)
        t = flat.terms(field, ap, gp, E.EnergeticsParams(), budget=None)
        span = float(cosmic_time(Z, PLANCK18)[0]
                     - cosmic_time(flat.z_max, PLANCK18)[0])
        want = 1e44 * span * B.SEC_PER_GYR * PLANCK18.h / E.ERG_PER_MSUN_KMS2
        np.testing.assert_allclose(np.asarray(t.e_rad), want, rtol=1e-8)

    def test_memory_only_removes_energy(self, chain):
        field, *_, hist, ap, gp = chain
        en = E.EnergeticsParams()
        a = hist.terms(field, ap, gp, en, budget=B.BudgetParams(timing="history"))
        b = hist.terms(field, ap, gp, en, budget=B.BudgetParams(timing="memory"))
        assert np.all(np.asarray(b.e_qso) < np.asarray(a.e_qso))
        assert np.all(np.asarray(b.e_qso) > 0.0)
        np.testing.assert_array_equal(np.asarray(a.e_rad), np.asarray(b.e_rad))
        long = hist.terms(field, ap, gp, en,
                          budget=B.BudgetParams(timing="memory"),
                          p=HistoryParams(log10_t_ret=2.0, log10_t_cool=1.5))
        assert np.all(np.asarray(long.e_qso) > np.asarray(b.e_qso))

    def test_the_memory_time_is_the_free_fall_time(self, chain):
        """t_ret = (pi/2) sqrt(R^3 / 2GM) at the observation, the same for every mass."""
        field, *_, hist, ap, gp = chain
        G = 4.30091727e-9            # Mpc (km/s)^2 / Msun
        r = parse_mass_def(field.mdef).radius(field.m, field.z, field.cosmo)
        r_phys = np.asarray(r) / (1.0 + field.z) / field.cosmo.h
        m = np.asarray(field.m) / field.cosmo.h
        t_ff = 0.5 * np.pi * np.sqrt(r_phys ** 3 / (2.0 * G * m))  # Mpc / (km/s)
        t_ff = t_ff * 3.0856775814913673e19 / SEC_PER_GYR
        t_ret = 10.0 ** HistoryParams().log10_t_ret * np.asarray(hist.t_dyn(field))
        np.testing.assert_allclose(t_ret, t_ff, rtol=2e-3)
        assert np.ptp(t_ret) / np.mean(t_ret) < 1e-6

    def test_the_soltan_ratio_is_a_fraction(self, chain):
        """The X-ray chain grows less black hole along the history than the
        M_BH-M* relation holds at the observation (plan, stage 5)."""
        field, *_, hist, ap, gp = chain
        r = np.asarray(hist.soltan_ratio(field, ap, gp, E.EnergeticsParams()))
        assert np.all((r > 0.0) & (r < 1.0))


class TestTheBudget:

    def test_the_snapshot_needs_no_history(self, chain):
        field, agn, gal, *_ = chain
        with pytest.raises(ValueError, match="AccretionHistory"):
            B.ChannelBudget(B.BudgetParams(timing="history"))
        with pytest.raises(ValueError, match="timing"):
            B.ChannelBudget(B.BudgetParams(timing="yesterday"))

    @pytest.mark.parametrize("timing", ["history", "memory"])
    def test_the_gas_sector_along_the_history(self, chain, timing):
        field, agn, gal, hist, ap, gp = chain
        kw = dict(backend=DIFFERENTIABLE, feedback="closure", agn=agn,
                  galaxies=gal)
        cb = B.ChannelBudget(B.BudgetParams(timing=timing, f_th=0.3),
                             history=hist)
        g = G.HotGasDPM(budget=cb, **kw)
        hot = np.asarray(g.feedback_budget(field, G.DpmParams(), ap, gp))
        assert np.all(np.isfinite(hot)) and np.all(hot > 0.0)
        t = g.feedback_terms(field, ap, gp)
        assert np.all(np.asarray(t.e_th) > 0.0)

    def test_the_gradient_in_the_stretch(self, chain):
        field, *_, hist, ap, gp = chain
        en, bp = E.EnergeticsParams(), B.BudgetParams(timing="history")

        def f(s):
            return jnp.sum(jnp.log(hist.terms(
                field, ap, gp, en, budget=bp,
                p=HistoryParams().replace(growth_stretch=s)).e_qso))
        # The AGN chain's luminosity grids and stellar-mass inversion leave
        # 1e-7 to 1e-4 of noise in central differences of the masses along the
        # history, whatever the step; DiffmahPop's own derivative is exact.
        g, h = float(jax.grad(f)(0.1)), 1e-4
        assert g == pytest.approx(float(f(0.1 + h) - f(0.1 - h)) / (2 * h),
                                  rel=2e-3)
