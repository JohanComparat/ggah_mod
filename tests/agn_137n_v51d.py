"""The AGN parameters of run 137n_v51d, the defaults before run 165a2, for tests of quantities
fitted at them (the closure coupling sets of ``CLOSURE_REFIT_137N``)."""
from ggah_mod.sectors.agn import AgnParams

AGN_137N_V51D = {
    'mu_bh': 7.506,
    'al_bh': 1.927,
    'sig_bh': 0.402,
    'rho': -0.326,
    'log10_mbh_mh_slope': 1.678,
    'log10_mbh_mh_dmax': 1.393,
    'log10_lstar': -1.851,
    'log10_lstar_mslope': -2.291,
    'delta1': 0.045,
    'delta2': 1.606,
    'gam_lam': 5.897,
    'gam_lam_hi': -4.695,
    'z_lam': 2.012,
    'log10_ferdf': -0.771,
    'log10_ferdf_mslope': 1.769,
    'gamma_x': 1.859,
    'f_duty_sat': 1.0,
    'log10_a_q': -0.919,
    'log10_a_q_mslope': -0.984,
    'gamma_sat': 0.426,
    'lg_mh_sat_pivot': 13.664,
}


def agn_params_137n_v51d(**overrides):
    """``AgnParams`` at the run-137n_v51d defaults, with ``overrides`` applied."""
    return AgnParams(**(AGN_137N_V51D | overrides))
