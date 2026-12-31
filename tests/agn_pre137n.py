"""Defaults of the AGN, obscuration, radio and torus parameters before the run-137n freeze
(1.8.x), for tests whose goldens or reference implementation were set with them.  The
obscuration set lists every coefficient that run 137n or 165a2 moved."""
from ggah_mod.sectors.agn import AgnParams, ObscurationParams
from ggah_mod.sectors.radio import RadioParams
from ggah_mod.sectors.torus import TorusParams

AGN_PRE_137N = {
    'mu_bh': 7.893,
    'al_bh': 1.055,
    'sig_bh': 0.314,
    'rho': 0.0,
    'log10_mbh_mh_slope': 0.0,
    'log10_mbh_mh_dmax': 0.0,
    'log10_lstar': -0.967,
    'log10_lstar_mslope': -2.219,
    'delta1': 0.319,
    'delta2': 2.365,
    'gam_lam': 0.0,
    'gam_lam_hi': 0.0,
    'z_lam': 2.0,
    'log10_ferdf': -0.937,
    'log10_ferdf_mslope': 2.12,
    'gamma_x': 1.837,
    'f_duty_sat': 0.046,
    'log10_a_q': 0.0,
    'log10_a_q_mslope': 0.0,
    'gamma_sat': 0.0,
    'lg_mh_sat_pivot': 13.0,
}

OBSCURATION_PRE_137N = {
    'f_faint_norm': 1.0,
    'f_bright_floor': 0.01,
    'z_bright_scale': 4.0,
    'f_bright_amp': 0.4,
    'l_blend_0': 43.084,
    'l_blend_z_amp': 0.0,
    'l_blend_width': 0.05,
    'l_blend_m_amp': -0.873,
    'l_blend_m_zslope': 0.0,
    'l_blend_m_lslope': 0.0,
    'f_thick': 0.3,
}

RADIO_PRE_137N = {
    'log10_f_rl0': -1.003,
    'beta_rl': 1.33,
    'gamma_rl': 3.95,
    'log10_lamj_star': -3.74,
    'delta1_j': -1.0,
    'delta2_j': 1.26,
    'cav_norm': 1.80,
    'cav_slope': 0.61,
    'sig_cav': 0.54,
    'f_sat_rl': 1.0,
    'gamma_sat_rl': 0.0,
    'kappa_rl': 0.0,
    'log10_a_sf_rl': 0.0,
    'log10_a_sf_rl_mslope': 0.0,
}

TORUS_PRE_137N = {
    'log10_f6': -0.43,
    'sig_l6': 0.3,
    'alpha_mir': 1.5,
}


def agn_params_pre137n(**overrides):
    """``AgnParams`` at the pre-137n defaults, with ``overrides`` applied."""
    return AgnParams(**(AGN_PRE_137N | overrides))


def obscuration_params_pre137n(**overrides):
    """``ObscurationParams`` at the pre-137n defaults, with ``overrides`` applied."""
    return ObscurationParams(**(OBSCURATION_PRE_137N | overrides))


def radio_params_pre137n(**overrides):
    """``RadioParams`` at the pre-137n defaults, with ``overrides`` applied."""
    return RadioParams(**(RADIO_PRE_137N | overrides))


def torus_params_pre137n(**overrides):
    """``TorusParams`` at the pre-137n defaults, with ``overrides`` applied."""
    return TorusParams(**(TORUS_PRE_137N | overrides))
