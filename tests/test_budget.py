r"""The channel-split feedback budget (:mod:`ggah_mod.sectors.budget`).

The contract: at its null setting the split closure is the 1.7.7 closure bit
for bit, and every new freedom moves the budget in the direction Part 4.3 of
the thermal-feedback review says it should, with a finite gradient.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agn_pre137n import agn_params_pre137n
from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors import agn as A
from ggah_mod.sectors import budget as B
from ggah_mod.sectors import energetics as E
from ggah_mod.sectors import gas as G
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults
from ggah_mod.sectors.matter import cosmic_baryon_fraction
from ggah_mod.sectors.radio import RadioParams, RadioSector


@pytest.fixture(scope="module")
def sectors():
    gal = GalaxySector("zumandelbaum15")
    gp = galaxy_defaults("zumandelbaum15")
    agn = A.AgnSector(gal, calibration="off")
    # The goldens below were computed with the AGN defaults of 1.7.7.
    return agn, gal, agn_params_pre137n(), gp


@pytest.fixture(scope="module")
def inputs(analytic_pk, sectors):
    """``(field, m_star, m_bh)`` as the gas sector's closure forms them."""
    from ggah_mod.halos.field import make_field
    field = make_field(PLANCK18, DIFFERENTIABLE, analytic_pk, z=0.0,
                       cm_model="duffy08")
    agn, _, ap, gp = sectors
    m_star = sum(G.budget_stellar_mass(agn, field, ap, gp))
    m_bh = (agn.mean_mbh(jnp.log10(field.m), ap, gp, h=field.cosmo.h, z=field.z,
                         field=field)
            + agn.mean_mbh_satellites(field, ap, gp))
    return field, m_star, m_bh


def _budget(field, m_star, m_bh, **kw):
    return B.channel_budget(field.m, field.z, field.cosmo, m_star,
                            cosmic_baryon_fraction(field.cosmo), m_bh=m_bh,
                            mdef=field.mdef, **kw)


class TestTheNullSettingIs177:

    def test_the_split_closure_is_f_retained_energy_bit_for_bit(self, inputs):
        field, m_star, m_bh = inputs
        f_b = cosmic_baryon_fraction(field.cosmo)
        ref, ref_exp, ref_q = E.f_retained_energy(
            field.m, field.z, field.cosmo, m_star, f_b, m_bh=m_bh,
            mdef=field.mdef, return_expelled=True, return_ratio=True)
        t = _budget(field, m_star, m_bh)
        np.testing.assert_array_equal(np.asarray(t.f_retained), np.asarray(ref))
        np.testing.assert_array_equal(np.asarray(t.f_expelled),
                                      np.asarray(ref_exp))
        np.testing.assert_array_equal(np.asarray(t.q), np.asarray(ref_q))
        assert np.all(np.asarray(t.e_kin) == 0.0)
        assert np.all(np.asarray(t.e_th) == 0.0)

    @pytest.mark.parametrize("view", ["pressure", "xray", "mass", "density"])
    def test_a_default_budget_leaves_the_gas_sector_unchanged(self, inputs,
                                                               sectors, view):
        field = inputs[0]
        agn, gal, ap, gp = sectors
        kw = dict(backend=DIFFERENTIABLE, feedback="closure", agn=agn,
                  galaxies=gal)
        ref = G.HotGasDPM(**kw).weights(field, G.DpmParams(), view,
                                        agn_params=ap, galaxies_params=gp)
        new = G.HotGasDPM(budget=B.ChannelBudget(), **kw).weights(
            field, G.DpmParams(), view, agn_params=ap, galaxies_params=gp)
        np.testing.assert_array_equal(np.asarray(new.w_extended),
                                      np.asarray(ref.w_extended))

    def test_the_closure_matches_the_released_1_7_7_numbers(self, sectors):
        """Goldens computed with the 1.7.7 tag (8a3585e) on this field, at its coupling (1.7.0),
        then recomputed with the satellites of the budget at fc = 1 (``_every_star``,
        2026-12-31): the hot fraction moves by 0 to -13.5 per cent along the grid (the
        satellite stars and black holes of the pre-137n AGN parameters), the pressure
        weights by +2 to +16 per cent."""
        from ggah_mod.cosmology.power import make_pk
        from ggah_mod.halos.field import make_field
        from ggah_mod.sectors.energetics import EnergeticsParams
        field = make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=0.2)
        agn, gal, ap, gp = sectors
        coupling_170 = EnergeticsParams(eps_sn=0.0286, log10_eps_agn_p=-1.104,
                                        log10_m_eps_p=13.281, a_eps_lo=1.405, a_eps_hi=0.404)
        g = G.HotGasDPM(backend=DIFFERENTIABLE, feedback="closure", agn=agn,
                        galaxies=gal, budget=B.ChannelBudget(), energetics=coupling_170)
        idx = [0, 32, 64, 96, 128, 160, 192, 224, 255]
        hot = np.asarray(g.feedback_budget(field, G.DpmParams(), ap, gp))[idx]
        golden = [0.15331204034386975, 0.07547692327860375,
                  0.05711062144422879, 0.05985311135794938,
                  0.06651297147031743, 0.07448359847539722,
                  0.09066038575295127, 0.10467054037386507,
                  0.11483584834551394]
        np.testing.assert_allclose(hot, golden, rtol=1e-10)
        w = np.asarray(g.weights(field, G.DpmParams(), "pressure",
                                 agn_params=ap,
                                 galaxies_params=gp).w_extended)[0, idx]
        golden_w = [2.0595533404299916e-10, 7.004530122548264e-10,
                    3.210403137339928e-09, 1.9910098194915346e-08,
                    1.4333086150249907e-07, 1.2350215349596045e-06,
                    1.410830981077501e-05, 1.8106458766887682e-04,
                    2.2521148992899033e-03]
        np.testing.assert_allclose(w, golden_w, rtol=1e-10)


class TestTheThermalShare:

    def test_heat_competes_with_ejection(self, inputs):
        """Part 4.3: at fixed energy, more heat keeps more gas."""
        field, m_star, m_bh = inputs
        prev = None
        for f_th in (0.0, 0.3, 0.6, 0.9):
            t = _budget(field, m_star, m_bh, budget=B.BudgetParams(f_th=f_th))
            r = np.asarray(t.f_retained)
            np.testing.assert_allclose(np.asarray(t.e_th),
                                       f_th * np.asarray(t.e_inj), rtol=1e-14)
            # the work done ejecting never exceeds the share left for it
            assert np.all(np.asarray(t.e_ej)
                          <= (1 - f_th) * np.asarray(t.e_inj) * (1 + 1e-12))
            if prev is not None:
                assert np.all(r >= prev) and np.any(r > prev)
            prev = r

    def test_f_surv_scales_the_heat_only(self, inputs):
        field, m_star, m_bh = inputs
        a = _budget(field, m_star, m_bh, budget=B.BudgetParams(f_th=0.4))
        b = _budget(field, m_star, m_bh,
                    budget=B.BudgetParams(f_th=0.4, f_surv=0.5))
        np.testing.assert_array_equal(np.asarray(a.f_retained),
                                      np.asarray(b.f_retained))
        np.testing.assert_allclose(np.asarray(b.e_th), 0.5 * np.asarray(a.e_th))

    def test_the_gradient_in_f_th_is_finite_and_positive(self, inputs):
        field, m_star, m_bh = inputs

        def gas_at(f_th):
            p = B.BudgetParams().replace(f_th=f_th)
            return jnp.sum(_budget(field, m_star, m_bh, budget=p).f_retained)

        g = jax.grad(gas_at)(0.2)
        assert np.isfinite(float(g)) and float(g) > 0.0


class TestTheChannels:

    def test_a_kinetic_channel_adds_energy(self, inputs):
        field, m_star, m_bh = inputs
        ref = _budget(field, m_star, m_bh)
        t = _budget(field, m_star, m_bh,
                    budget=B.BudgetParams(kinetic="efficiency"))
        np.testing.assert_array_equal(np.asarray(t.e_qso), np.asarray(ref.e_qso))
        assert np.all(np.asarray(t.e_kin) > 0.0)
        assert np.all(np.asarray(t.f_retained) <= np.asarray(ref.f_retained))
        # E_kin / E_rad = eps_kin / eps_r
        np.testing.assert_allclose(np.asarray(t.e_kin / t.e_rad),
                                   10 ** -2.4 / 0.1, rtol=1e-12)

    def test_a_constant_radiative_coupling(self, inputs):
        field, m_star, m_bh = inputs
        t = _budget(field, m_star, m_bh,
                    budget=B.BudgetParams(qso_coupling="constant",
                                          log10_eps_qso=-1.0))
        np.testing.assert_allclose(np.asarray(t.e_qso),
                                   0.1 * np.asarray(t.e_rad), rtol=1e-14)

    def test_the_radio_channel_reads_the_jet_power(self, inputs):
        field, m_star, m_bh = inputs
        p_kin = jnp.full(field.m.shape, 1e43)
        t = _budget(field, m_star, m_bh, p_kin=p_kin,
                    budget=B.BudgetParams(kinetic="radio", log10_t_kin=1.0))
        e_erg = 1e43 * 10.0 * B.SEC_PER_GYR
        np.testing.assert_allclose(
            np.asarray(t.e_kin),
            e_erg * field.cosmo.h / E.ERG_PER_MSUN_KMS2, rtol=1e-12)

    def test_the_radio_channel_without_power_is_refused(self, inputs):
        field, m_star, m_bh = inputs
        with pytest.raises(ValueError, match="p_kin"):
            _budget(field, m_star, m_bh, budget=B.BudgetParams(kinetic="radio"))
        with pytest.raises(ValueError, match="RadioSector"):
            B.ChannelBudget(B.BudgetParams(kinetic="radio"))

    def test_unknown_modes_and_the_dpl_energy_are_refused(self, inputs):
        field, m_star, m_bh = inputs
        with pytest.raises(ValueError, match="kinetic"):
            _budget(field, m_star, m_bh,
                    budget=B.BudgetParams(kinetic="magnetic"))
        with pytest.raises(ValueError, match="qso_coupling"):
            B.ChannelBudget(B.BudgetParams(qso_coupling="sometimes"))
        with pytest.raises(ValueError, match="black-hole modes"):
            _budget(field, m_star, m_bh,
                    energetics=E.EnergeticsParams(agn_energy="dpl"))

    def test_the_gas_sector_with_jets(self, inputs, sectors):
        """The radio channel end to end: the jets remove gas, the terms are
        reported, and the gradient reaches the radio parameters."""
        field = inputs[0]
        agn, gal, ap, gp = sectors
        radio = RadioSector(agn)
        kw = dict(backend=DIFFERENTIABLE, feedback="closure", agn=agn,
                  galaxies=gal)
        ref = np.asarray(G.HotGasDPM(**kw).feedback_budget(
            field, G.DpmParams(), ap, gp))
        cb = B.ChannelBudget(B.BudgetParams(kinetic="radio"), radio=radio)
        g = G.HotGasDPM(budget=cb, **kw)
        hot = np.asarray(g.feedback_budget(field, G.DpmParams(), ap, gp))
        assert np.all(np.isfinite(hot)) and np.all(hot <= ref + 1e-15)
        assert np.any(hot < ref)
        terms = g.feedback_terms(field, ap, gp)
        assert np.all(np.asarray(terms.e_kin) >= 0.0)

        f_b = cosmic_baryon_fraction(field.cosmo)
        _, m_star, m_bh = inputs

        def retained(rp):
            p_kin = radio.mean_jet_power(field, rp, ap, gp)
            return jnp.sum(_budget(field, m_star, m_bh, p_kin=p_kin,
                                   budget=B.BudgetParams(kinetic="radio"))
                           .f_retained) / f_b

        grad = jax.grad(retained)(RadioParams())
        assert np.isfinite(float(grad.log10_f_rl0))
        assert float(grad.log10_f_rl0) < 0.0      # more jets, less gas
        assert float(grad.cav_norm) == 0.0        # power, not luminosity

    def test_feedback_terms_needs_a_budget(self, inputs, sectors):
        agn, gal, ap, gp = sectors
        g = G.HotGasDPM(backend=DIFFERENTIABLE, feedback="closure", agn=agn,
                        galaxies=gal)
        with pytest.raises(ValueError, match="budget"):
            g.feedback_terms(inputs[0], ap, gp)
