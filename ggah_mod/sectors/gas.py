r"""Hot gas: one parameter set, four tracer views.

The DPM (Oppenheimer, Voit & Bahe 2025, MNRAS 543, 2649, arXiv:2505.14782,
*Introducing the Descriptive Parametric Model: gaseous profiles for galaxies,
groups, and clusters*) describes the hot circumgalactic and intracluster
plasma with three generalised-NFW profiles sharing one scale radius (electron
density, electron pressure and metallicity), each normalised at
:math:`0.3\,R_\Delta`.
Here that radius is the halo's own, :math:`R_s = R_\Delta/c(M,z)`, with the
concentration the halo field carries for the dark matter's NFW profile:

.. math::

    n_e(r|M,z) &= n_{e,0.3}\,\frac{f(x|\alpha^{n})}{f(0.3c)}\,
                  E(z)^{\gamma_n}\,M_{12}^{\beta_n} \\
    P_e(r|M,z) &= P_{0.3}\,\frac{f(x|\alpha^{P})}{f(0.3c)}\,
                  E(z)^{\gamma_P}\,M_{12}^{\beta_P} \\
    Z(r|M)     &= \frac{Z_{0.3}}{1 + (M_Z/M_{12})^{\beta_Z}}\,
                  \frac{f(x|\alpha^{Z})}{f(0.3c)}

with :math:`x = r/R_s`, :math:`c = c(M,z)` and :math:`f` the gNFW shape.
Everything else follows:
the temperature is :math:`kT = P_e/n_e`, and the X-ray emissivity is
:math:`n_e^2\Lambda(kT, Z)`.

Four views come out of that one parameter set:

=================  ==================================  ======================
view               quantity                            consumer
=================  ==================================  ======================
``mass_uk``        gas mass profile, and `f_gas`       lensing, matter field
``density_uk``     :math:`\tilde n_e(k|M)`             kSZ
``pressure_uk``    :math:`\tilde y(k|M)`               tSZ
``emissivity_uk``  :math:`\tilde X(k|M)`               X-ray brightness
=================  ==================================  ======================

The shape function is :func:`ggah_mod.halos.gnfw_shape`, which layer 2 owns;
``tests/test_sector_coherence.py`` (``test_the_gnfw_shape_is_not_redefined``)
and ``tests/test_gas.py`` keep it to one definition (the predecessor had six
copies of it and seven literals of ``c_DPM = 2.772``).

Normalisations and concentration
--------------------------------

Two normalisations differ from the predecessor's, which a sampler would absorb
into an amplitude while reporting a good fit at wrong physics.

**Pressure.** :math:`P_{0.3}` is published as :math:`P/k_B` in
:math:`{\rm cm^{-3}\,K}`, and the conversion to :math:`{\rm keV\,cm^{-3}}` is
:math:`k_B = 8.617333\times10^{-8}\,{\rm keV/K}`
(:data:`ggah_mod.cosmology.constants.K_B_KEV_PER_K`).
The predecessor read the table as "meV cm^-3" and multiplied by
:math:`10^{-6}`, a factor 11.605 off.

**Mass pivot.** :math:`M_{12} \equiv M_{200}/10^{12}M_\odot` with :math:`M`
physical; the predecessor divided an :math:`M_\odot/h` mass by
:math:`10^{12}` at four sites.
With the physical pivot the gas profiles depend on :math:`h`.

The acceptance test is closed form, not a golden file: with
:math:`\beta_n = 0` and :math:`\beta_P = 2/3` the profiles are self-similar by
construction, so :math:`kT/kT_{\rm vir}` at the anchor radius must be flat in
mass, which holds only with both normalisations right.
With the predecessor's, the calibrated profile gives a 70 keV cluster.

**Concentration.** All three profiles take the halo field's :math:`c(M,z)`,
passed in as ``conc`` and never defaulted, scaled by
:math:`10^{r + r_{\rm var}\lg M_{12}}` (``log10_conc_ratio`` and
``log10_conc_ratio_var``) so the gas may sit on a scale radius of its own.
The predecessor let the density use a per-halo :math:`c(M,z)` while the
pressure hard-coded :math:`c_{\rm DPM}`, so :math:`T = P_e/n_e` mixed two
conventions.
The published form fixes :math:`c_{\rm DPM} = 2.772` in
:math:`R_{200{\rm c}}`, which is 4.5877 at the shipped 200m definition.
At Planck 2018 and :math:`z = 0` the halo value runs from 11.3 at
:math:`10^{10}` to 5.3 at :math:`10^{16}\,M_\odot/h` (7.55 at
:math:`10^{14}`); at :math:`0.3R_\Delta` each profile equals its anchor
whatever :math:`c` is.

**Metallicity.** :math:`Z_{0.3}` is the metallicity at :math:`0.3R_\Delta`
of groups and clusters, where it no longer depends on mass; below the
transition mass :math:`M_Z` it falls as :math:`M^{\beta_Z}`.
The transition is not in Oppenheimer et al.: it lets the profile reach both
the iron of clusters and the oxygen-dominated hot halo of the Milky Way.
At the shipped defaults (:math:`M_Z = 10^9\,M_\odot`) it changes
:math:`Z` by less than 1 per cent above :math:`10^{11}\,M_\odot`, so the
defaults reproduce the profiles of 1.7.5.
The priors of the five metallicity parameters come from measurements, in
Anders & Grevesse (1989) solar units, those of the cooling tables (``soxs``'
default ``angr``):
the Fe profiles of X-COP (Ghizzardi et al. 2021), of the CHEERS clusters and
groups (Mernier et al. 2017) and of 207 nearby systems (Lovisari & Reiprich
2019), 0.16--0.25 at :math:`0.6R_{500{\rm c}}` (about :math:`0.3R_{200{\rm m}}`)
for clusters and 0.20 for groups, with inner logarithmic slopes of
:math:`-0.25` to :math:`-0.3` and flat outskirts; and the hot halo of the
Milky Way, :math:`Z = 0.052`--:math:`0.072` in Lodders (2003) units (Ponti et
al. 2023), 0.03--0.06 in Anders & Grevesse units.
The prior centres give :math:`Z_{0.3} = 0.04` at :math:`10^{12}`, 0.15 at
:math:`10^{13}` and 0.21 at :math:`10^{14}\,M_\odot`.
The median profiles of the CAMELS haloes (TNG, SIMBA, SWIFT-EAGLE) lie within
the widths: 0.08--0.28 at :math:`0.3R_{200{\rm c}}`, with inner slopes of
:math:`-0.45` to :math:`-0.9`.

Free parameters
---------------

:math:`\gamma_n`, :math:`\gamma_P`, :math:`\alpha_{\rm out}^{\rm var}`,
:math:`\sigma_{\rm scatter}`, :math:`n_H/n_e`, and the metallicity parameters
(for which the predecessor's class took no constructor arguments)
are each a :class:`~ggah_mod.sectors.params.Param` with a bound and a reason.

Default parameters
------------------

Oppenheimer et al. publish three parameter sets for this form, tuned to one
sample of low-mass haloes; none is carried here.
The defaults below are the maximum a posteriori (MAP) of the final hot-gas
fit of ggah_cal (``build_gas_final_fit(r6=True, fit_sz=False,
variant="P3")``, 2026-10-20): every parameter but ``aperture`` and
``r_max_over_rdelta`` is free, with a hydrostatic mass bias, the AGN
duty-cycle amplitude ``log10_ferdf``, the eROSITA-to-XMM temperature scale and
three X-ray template amplitudes, 32 in all.
The data are the eRASS:4 0.5--2 keV galaxy--event cross-correlation of the
LS10 galaxies above :math:`10^{10.5}\,M_\odot` beyond 30 arcsec and its fifteen
100 eV band shares in two annuli (44 points), at the 1.2.0 galaxy and 1.5.0
AGN defaults, and 99 measurements of the gas from galaxy haloes to clusters
(``ggah_cal.gas_observed``, ``r6=True``):
the X-COP density, pressure, temperature and Fe profiles and gas fractions
(Ghirardini et al. 2019; Ghizzardi et al. 2021; Eckert et al. 2019), the
Arnaud et al. (2010) pressure profile, the Planck (2011) and Hilton et al.
(2021) :math:`Y`--:math:`M` relations, the latter at weak-lensing masses,
gas fractions and temperatures of groups and clusters (Lovisari et al. 2015,
2020; Mantz et al. 2016 at their lensing masses), temperatures of eRASS1
clusters (Bulbul et al. 2024), of stacked groups (Toptun et al. 2025), of XXL
clusters within 300 kpc (Lieu et al. 2016) and of the Milky Way's hot halo
(Ponti et al. 2023), and the stacked :math:`L_X` of galaxy haloes (Zhang et
al. 2024).
The ACT tSZ profile is predicted and not fitted.
The fit holds the profiles physical from :math:`10^{11.5}\,M_\odot\,h^{-1}`
up: the pressure falls outward (effective inner slope at least 0), the
temperature rises inward by at most :math:`r^{-0.1}` and falls inward by at
most :math:`r^{0.5}`, the effective outer density slope is at least 1.5,
:math:`kT_X` rises with mass, :math:`Z \ge 0.1\,Z_\odot` out to
:math:`2R_{500c}`, and the hot gas within ``r_max_over_rdelta`` holds at most the
cosmic baryon share of the NFW mass enclosed there (1.4--1.7 times the share
of :math:`M_\Delta` itself).
These limits are the fit's and are not enforced here.
:math:`\chi^2 = 320.7` for the 143 fitted points (X-ray 116.1, measurements
204.6); the tSZ profile gives 919.2 for its 19 points.
The fit gives :math:`1-b = 0.637 \pm 0.020` and
:math:`\log_{10} f_{\rm erdf} = -1.48 \pm 0.07` (posterior medians and half the
16--84 % intervals of an emcee chain), 4.8 sigma below the AGN prior
of the 1.5.0 AGN fit (:math:`-0.94 \pm 0.11`).
``alpha_in_p`` sits on the fit's limit of 0 (the MAP is :math:`-3\times10^{-5}`
and is shipped as 0), ``alpha_tr_z`` on its ceiling of 10, and
``sigma_scatter`` and the ISM point-source template on 0.
The calibration ran with ``cooling="apec_wide"`` and ``scatter="isobaric"``,
which are not the sector's own defaults (``"apec"`` and ``"constant"``): a call
at the default parameters and modes is near that calibration, not on it.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..cosmology import constants as C
from ..cosmology.background import hubble_e
from ..halos.profiles import gnfw_shape, profile_uk_gl
from .params import Gaussian, Flat, LogGaussian, Param, SectorParams, sector_params

#: Whether the gas amplitudes carry an energy-predicted baryon budget.
#:
#: ``"none"`` is the default and is the model that shipped: the amplitudes
#: are this sector's own free parameters and the energy closure reaches
#: nothing.  ``"closure"`` couples them, and needs the AGN and galaxy
#: sectors because the budget is built from a black-hole mass and a
#: stellar mass.
FEEDBACK_MODES = ("none", "closure")

#: How ``sigma_scatter`` reaches the X-ray emissivity.  ``"constant"`` is the
#: shipped behaviour, a boost of :math:`\langle n_e^2\rangle` at the mean
#: temperature; ``"isobaric"`` is the published DPM's, a log-normal of density
#: at the local pressure, so the denser phases are cooler (Oppenheimer et al.
#: 2025, Sec. 2).
SCATTER_MODES = ("constant", "isobaric")

#: The mass definition used when no field says otherwise.
#:
#: Read from the accurate flavour rather than restated, because the whole
#: point of this change is that the package carries **one** definition and
#: this sector no longer keeps its own.  A bare call with no field behind it
#: still has to pick something; picking what the flavours declare means the
#: two cannot drift apart.
def _default_mdef():
    from ..backend import ACCURATE
    return ACCURATE.mdef

from ..numerics import require_x64
from .protocol import TracerWeights


__all__ = ["DpmParams", "HotGasDPM", "MU_E", "M_PROTON_G", "M_SUN_G",
           "SIGMA_T_CM2", "ME_C2_KEV", "budget_stellar_mass"]

# --- microphysical constants -------------------------------------------------
# Not in `cosmology.constants` because nothing above layer 3 needs them.  If a
# later layer does, they move up rather than being written a second time.

#: Proton mass [g].  CODATA 2018.
M_PROTON_G = 1.67262192369e-24
#: Solar mass [g].  IAU 2015 nominal, consistent with `ERG_PER_MSUN_KMS2`.
M_SUN_G = 1.98892e33
#: Mean molecular weight **per electron**, :math:`\rho_{\rm gas} = \mu_e m_p n_e`.
#: 1.14 for a fully ionised solar-abundance plasma.
MU_E = 1.14
#: Thomson cross-section [cm^2].
SIGMA_T_CM2 = 6.6524587e-25

#: One electron density [cm^-3] integrated over a comoving :math:`({\rm Mpc}/h)^3`,
#: expressed in :math:`M_\odot/h`, with the :math:`h` and :math:`(1+z)` factors left
#: outside.  Folded into a single Python float **on purpose**: written as separate
#: factors the conversion cannot survive single precision, because
#: ``MPC_CM**3`` is 2.9e73 (above the largest float32, 3.4e38) and
#: ``M_PROTON_G / M_SUN_G`` is 8.4e-58 (below the smallest normal, 1.2e-38).
#: Either one flushes to ``inf`` or to zero the moment it meets a ``jnp`` array,
#: which is how ``gas_mass`` came to return ``inf`` for every mass under JAX's
#: default dtype.  Their product is 2.8e16 and is representable everywhere.
_NE_INTEGRAL_TO_MSUN_H = MU_E * M_PROTON_G / M_SUN_G * C.MPC_CM ** 3
#: Electron rest energy [keV].
ME_C2_KEV = 510.99895


# =========================================================================
# Parameters
# =========================================================================

@sector_params
class DpmParams(SectorParams):
    r"""The DPM gas sector's free parameters, with bounds and reasons.

    The form is Oppenheimer et al.'s (2025) with two conventions of this
    package's: the amplitudes are anchored at :math:`0.3R_\Delta` of the
    field's mass definition, with the mass dependence in :math:`M_\Delta`,
    where the paper uses :math:`0.3R_{200{\rm c}}` and :math:`M_{200{\rm c}}`;
    and ``log10_pe_anchor`` is :math:`\log_{10}` of :math:`P/k_B` in
    :math:`{\rm cm^{-3}\,K}`, converted to :math:`{\rm keV\,cm^{-3}}` once, in
    :meth:`HotGasDPM.pressure`.
    A number read from that paper is therefore not a value of these parameters.
    The defaults are calibrated on observations (see the module docstring).
    """

    # -- the aperture the mass view integrates to -----------------------------
    aperture: float = 1.0

    # -- density -------------------------------------------------------------
    # Every default from here down is the MAP of the final hot-gas fit (see
    # the module docstring), not a published DPM parameter set.
    log10_ne_anchor: float = -4.5178
    alpha_in_n: float = 0.4636
    alpha_tr_n: float = 0.3382
    alpha_out_n: float = 1.8242
    alpha_in_n_var: float = -0.1112
    alpha_tr_n_var: float = 0.1304
    alpha_out_n_var: float = 0.6024
    beta_n: float = 0.2201
    gamma_n: float = 4.9065
    # -- pressure ------------------------------------------------------------
    log10_pe_anchor: float = 1.9961
    alpha_in_p: float = 0.0
    alpha_tr_p: float = 1.6989
    alpha_out_p: float = 2.958
    alpha_in_p_var: float = 0.0
    alpha_tr_p_var: float = -0.2387
    alpha_out_var: float = 0.524
    beta_p: float = 0.5923
    gamma_p: float = 6.0452
    # -- metallicity ---------------------------------------------------------
    z_anchor: float = 0.1796
    alpha_in_z: float = 0.2269
    alpha_tr_z: float = 10.0
    alpha_out_z: float = 0.5697
    # Not fitted: at these two the mass dependence is off (see the module
    # docstring, *Metallicity*), so the profiles are those of 1.7.5.
    log10_m_z: float = -3.0
    beta_z: float = 1.0
    # -- shared --------------------------------------------------------------
    # No concentration: the three profiles sit on the halo's own scale radius,
    # r_delta / c(M,z), read from the field and scaled by the ratio below.
    r_max_over_rdelta: float = 2.5368
    log10_conc_ratio: float = -0.818
    log10_conc_ratio_var: float = 0.2178
    sigma_scatter: float = 0.0
    nh_over_ne: float = 0.8372
    # -- the SZ pressure (fallback R3) --------------------------------------
    # The pressure the SZ effect sees over the thermal pressure of the model,
    # 10^a (M/1e14)^s; zero is one pressure for both (HotGasDPM.sz_pressure_ratio).
    log10_y_ratio: float = 0.0
    y_ratio_mslope: float = 0.0

    # No annotation: an annotated assignment in a dataclass body declares a
    # *field*, so `_STATIC: tuple = ()` would make the classification list
    # itself a traced leaf.  Caught by `test_every_declared_field_is_classified`.
    _STATIC = ()

    _PARAMS = {
        "aperture": Param(
            1.0, (0.1, 5.0), Flat(), "R_Delta",
            "the radius the mass view integrates to, in units of R_Delta. It "
            "is a declared parameter and not a call argument because it is not "
            "a convenience: the box admits outer density slopes below 3, for "
            "which int r^2 rho dr does not converge and the gas mass is "
            "whatever the aperture says it is. A number the answer depends on "
            "that strongly is a parameter with a bound and a reason, which is "
            "this package's standing rule. Below 0.1 R_Delta the integral is "
            "inside the core and is not a halo gas mass; above ~5 the profile "
            "has merged with the field and the ejected sector is the one "
            "describing it",
            "physical"),
        "log10_ne_anchor": Param(
            -4.5178, (-7.5, -3.5), Flat(), "log10 cm^-3",
            "n_e at 0.3 R_Delta spans the group-to-cluster range within "
            "these decades; outside, the gas mass exceeds the halo's baryons "
            "or underflows the CGM census.  The window is Oppenheimer et "
            "al.'s, shifted with the anchor: -0.42 dex, which is what their "
            "profile does between 0.3 R_200c and 0.3 R_Delta at the shipped "
            "definition", "prior"),
        "alpha_in_n": Param(
            0.4636, (0.0, 1.4), Flat(), "",
            "the emission integral int x^{2-2 alpha_in} dx diverges at "
            "alpha_in >= 1.5, so the upper bound is definitional, not a prior",
            "definitional"),
        "alpha_tr_n": Param(0.3382, (0.1, 5.0), Flat(), "",
                            "transition sharpness; below 0.1 the two power "
                            "laws never separate and the fit is degenerate",
                            "definitional"),
        "alpha_out_n": Param(
            1.8242, (0.3, 8.0), Flat(), "",
            "outer density slope. The gas-mass integral int r^{2-alpha_out} dr "
            "converges only for alpha_out > 3, and the emission integral for "
            "alpha_out > 1.5 -- yet flat low-mass profiles are observed, so "
            "the box is not set by convergence; the final hot-gas fit holds "
            "the effective slope at or above 1.5 from 10^11.5 Msun/h up. The "
            "ceiling of 8 is that fit's box; the mass view carries an "
            "explicit aperture so a divergent profile gives an "
            "aperture-dominated answer rather than a silently infinite one",
            "validity"),
        "alpha_in_n_var": Param(
            -0.1112, (-2.0, 2.0), Flat(), "per dex",
            "DPM Eq. 5: the change of the inner density slope per dex in "
            "M_Delta, which lets one parameter set be flat in galaxy haloes "
            "and cluster-like at 1e15",
            "prior"),
        "alpha_tr_n_var": Param(
            0.1304, (-2.0, 2.0), Flat(), "per dex",
            "DPM Eq. 5: the change of the density transition sharpness per "
            "dex in M_Delta",
            "prior"),
        "alpha_out_n_var": Param(
            0.6024, (-2.0, 2.0), Flat(), "per dex",
            "DPM Eq. 5: the change of the outer density slope per dex in "
            "M_Delta",
            "prior"),
        "beta_n": Param(0.2201, (-0.4, 1.2), Flat(), "",
                        "mass scaling; 0 is self-similar, and the measured "
                        "range brackets it generously", "prior"),
        "gamma_n": Param(4.9065, (-3.0, 8.0), Gaussian(2.0, 1.0), "",
                         "redshift scaling of the density, E(z)^gamma_n; 2 is "
                         "self-similar, and the prior N(2, 1) is centred on "
                         "it, as no measurement at z < 0.3 bounds it. The box "
                         "holds the prior's centre 5 sigma from the floor and "
                         "6 from the ceiling, and admits a density falling "
                         "with redshift",
                         "prior"),
        "log10_pe_anchor": Param(
            1.9961, (-0.7, 5.0), Flat(), "log10 K cm^-3",
            "log10 of P_0.3/k_B in cm^-3 K, the form's own unit, converted to "
            "keV cm^-3 once in HotGasDPM.pressure, at M_Delta = 1e12 Msun "
            "(physical) and z = 0. With beta_p at its floor 0 it is the "
            "pressure at 0.3 R_Delta of every halo, so it cannot exceed that "
            "of the most massive clusters: 10^4.7 K cm^-3 for M500c = 1e15 "
            "Msun on the universal profile of Arnaud et al. (2010), at "
            "0.5 R500c, about 0.3 R_200m. The ceiling 5.0 holds that value "
            "with 0.3 dex to spare. The floor keeps the four decades below "
            "group pressures of the earlier window", "physical"),
        "alpha_in_p": Param(0.0, (-3.0, 2.5), Flat(), "",
                            "the box allows negative values, a pressure "
                            "rising outward in the core, which hydrostatic "
                            "equilibrium excludes; the final hot-gas fit "
                            "holds the effective slope at or above 0, and the "
                            "default sits on that limit. It "
                            "may be negative: the pressure profile can be "
                            "cored, unlike the density. The floor was -0.7, "
                            "with no basis; it bound **11 of 15** tSZ MAP "
                            "fits in the v0.6.0 campaign. It is not a "
                            "degeneracy: the shape at the fitted radii moves "
                            "12% for a 0.3 change in this parameter and 66% "
                            "for 1.3, because the profile was normalised at "
                            "0.3 c = 1.38, with c then a single parameter at "
                            "4.5877, where the gNFW (1 + x^a_tr) term has not "
                            "yet reached its power-law limit, so the inner "
                            "slope does not cancel out of the ratio. -3.0 is "
                            "wide enough to tell an interior optimum from a "
                            "runaway, which a floor at -0.7 cannot. Those two numbers are the outer power-law "
                            "limit, (1 + (0.3c)^-a_tr)^(d a_in/a_tr) - 1. Re-"
                            "measured on the halo's own concentration (0.8.8), "
                            "0.3 c = 1.7-2.2 over 1e13-1e15 Msun/h at z = 0.2: "
                            "8.4% and 42% at 1e14, 35-52% for the 1.3 change "
                            "across the range, so the inner slope still does "
                            "not cancel and the bound stands", "physical"),
        "alpha_tr_p": Param(1.6989, (0.1, 10.0), Flat(), "",
                            "transition sharpness of the pressure profile; "
                            "below 0.1 the inner and outer power laws never "
                            "separate and the fit is degenerate. The ceiling "
                            "was 5.0 with no reason attached to it -- the "
                            "sentence above justifies only the floor -- and it "
                            "bound **7 of 15** tSZ MAP fits. 10.0 is where the "
                            "data stops resolving it: the gNFW transition has "
                            "width ~1/a_tr in ln x, and the finest radial "
                            "spacing in the fitted data is dln r = 0.11 (the "
                            "outermost CAP apertures; the y-profile bins are "
                            "0.341 apart), so above a_tr ~ 9 the transition is "
                            "narrower than any bin and the parameter stops "
                            "being constrained rather than becoming "
                            "unphysical", "definitional"),
        "alpha_out_p": Param(2.958, (2.0, 8.0), Flat(), "",
                             "pressure falls faster than density; > 2 keeps "
                             "the thermal energy finite", "definitional"),
        "alpha_in_p_var": Param(
            0.0, (-2.0, 2.0), Flat(), "per dex",
            "DPM Eq. 5: the change of the inner pressure slope per dex in "
            "M_Delta",
            "prior"),
        "alpha_tr_p_var": Param(
            -0.2387, (-2.0, 2.0), Flat(), "per dex",
            "DPM Eq. 5: the change of the pressure transition sharpness per "
            "dex in M_Delta",
            "prior"),
        "alpha_out_var": Param(
            0.524, (-2.0, 2.0), Flat(), "per dex",
            "DPM Eq. 5: the change of the outer pressure slope per dex in "
            "M_Delta",
            "prior"),
        "beta_p": Param(0.5923, (0.0, 1.8), Flat(), "",
                        "mass scaling; 2/3 is self-similar",
                        "prior"),
        "gamma_p": Param(6.0452, (-3.0, 8.0), Gaussian(8.0 / 3.0, 1.0), "",
                         "redshift scaling of the pressure, E(z)^gamma_p; 8/3 "
                         "is self-similar, and the prior N(8/3, 1) is the one "
                         "the final hot-gas fit used, which placed it at 6.0. "
                         "The ceiling 8 holds that fit; the floor -3 admits a "
                         "pressure falling with redshift, as for gamma_n",
                         "prior"),
        "z_anchor": Param(0.1796, (0.017, 2.5), Gaussian(0.22, 0.05),
                      "Z_sun",
                      "metallicity at 0.3 R_Delta of haloes above the transition "
                      "mass M_Z.  The cooling table is built "
                      "over 0.02-3 Z_sun in *absolute* metallicity and clamps "
                      "outside it, so that bound moves with the anchor while "
                      "the table does not -- the numbers here are the table's "
                      "range expressed at the new radius.  The prior is the Fe "
                      "of clusters and groups at 0.6 R500c: X-COP 0.25, CHEERS "
                      "0.16 (clusters) and 0.20 (groups), Lovisari & Reiprich "
                      "(2019) 0.17, in Anders & Grevesse (1989) units", "validity"),
        "alpha_in_z": Param(0.2269, (-1.0, 1.5), Gaussian(0.30, 0.15), "",
                            "metallicity profiles are flat or mildly cored in "
                            "the centre.  The prior is the inner logarithmic "
                            "slope of the Fe profiles, 0.29 (X-COP) and 0.25 "
                            "(CHEERS), widened towards the CAMELS haloes "
                            "(0.45-0.9)", "physical"),
        "alpha_tr_z": Param(10.0, (0.1, 10.0), Flat(), "",
                            "transition sharpness of the metallicity profile; "
                            "below 0.1 the inner and outer power laws never "
                            "separate and the fit is degenerate. Above about "
                            "10 the transition is narrower than the radial "
                            "bins of the Fe profiles, so the final hot-gas "
                            "fit's MAP on that ceiling is a step, not a "
                            "measurement",
                            "definitional"),
        "alpha_out_z": Param(0.5697, (0.0, 5.0), Gaussian(0.10, 0.20), "",
                             "metallicity declines outward; 0 is a flat "
                             "profile, which is the no-gradient limit.  The "
                             "prior is the flat Fe of X-COP and CHEERS between "
                             "0.3 and 1 R500c",
                             "physical"),
        "log10_m_z": Param(
            -3.0, (-3.0, 2.0), Gaussian(0.65, 0.4), "log10 (1e12 Msun)",
            "the halo mass below which the metallicity falls, M_Z in units of "
            "1e12 Msun (physical, at the field's mass definition).  The floor, "
            "1e9 Msun, switches the mass dependence off above 1e11 Msun (less "
            "than 1 per cent for beta_z = 1); above 1e14 Msun the drop would "
            "reach the clusters, whose Fe is flat in mass from 1e13.5 Msun up.  "
            "The prior puts the Milky Way (1e12 Msun) at Z = 0.04 and the "
            "groups (3e13 Msun) on the cluster value: Ponti et al. (2023) "
            "measure 0.052-0.072 Z_sun in Lodders (2003) units, 0.03-0.06 in "
            "Anders & Grevesse (1989) units", "prior"),
        "beta_z": Param(
            1.0, (0.1, 3.0), Gaussian(1.0, 0.5), "",
            "the logarithmic slope of the metallicity with mass below M_Z.  "
            "Below 0.1 the drop spans more than ten decades of mass and is "
            "degenerate with z_anchor; above 3 it is a step narrower than the "
            "half decade between the Milky Way and the groups", "prior"),
        "r_max_over_rdelta": Param(
            2.5368, (0.6, 3.6), Flat(), "R_Delta",
            "outer truncation. Below 1 the profile is cut inside the halo; "
            "above ~6 the DPM calibration has no data", "validity"),
        "log10_conc_ratio": Param(
            -0.818, (-2.5, 0.5), Flat(), "dex",
            "the gas profiles' scale radius against the halo's: c_gas = "
            "c(M,z) 10^(this + log10_conc_ratio_var lg M12). Zero puts the gas "
            "on the dark matter's R_Delta/c; observed "
            "cluster pressure profiles have c500 ~ 1.2 (Arnaud+2010), about a "
            "quarter of the halo's, which with this at 0 the slopes can only "
            "fake through extreme transition widths. The floor of -2.5 is "
            "the box of the final hot-gas fits",
            "prior"),
        "log10_conc_ratio_var": Param(
            0.2178, (-1.0, 1.0), Flat(), "per dex",
            "change of log10_conc_ratio per dex in M_Delta; feedback flattens "
            "low-mass haloes' gas more", "prior"),
        "sigma_scatter": Param(
            0.0, (0.0, 1.0), LogGaussian(-0.62, 0.11), "dex",
            "DPM Eq. 6, log-normal scatter in n_e boosting <n_e^2>. Exactly "
            "degenerate with log10_ne_anchor in the "
            "X-ray amplitude alone, so freeing both needs a second observable. "
            "The clumping factor is C = <n_e^2>/<n_e>^2 = exp[(sigma ln 10)^2]. "
            "The prior, log10 sigma ~ N(-0.62, 0.11), spans sigma = 0.19-0.31 "
            "dex, sqrt(C) = 1.10-1.29 at 1 sigma, centred on sqrt(C) = 1.17: "
            "the sqrt(C) = 1.1-1.25 measured beyond R500 (Eckert et al. 2015) "
            "and simulated (Nagai & Lau 2011). "
            "The default 0 is the unclumped gas of 1.7.6",
            "prior"),
        "nh_over_ne": Param(
            0.8372, (0.7, 1.0), Gaussian(0.83, 0.02), "",
            "n_H/n_e for a fully ionised plasma; depends on abundance, which "
            "is fitted, so it is not a constant", "physical"),
        "log10_y_ratio": Param(
            0.0, (-0.5, 0.5), Flat(), "dex",
            "log10 of the pressure the SZ effect sees over the thermal pressure "
            "whose temperature the X-ray emission sees, at M_Delta = 1e14 h^-1 "
            "Msun: the fallback R3 of the ERC proposal, which gives the X-ray "
            "and the SZ data each their own pressure when the two disagree. "
            "Zero is one pressure for both. The box, a factor 3 either way, "
            "exceeds the hydrostatic bias and the clumping of the gas that a "
            "disagreement would point to", "physical"),
        "y_ratio_mslope": Param(
            0.0, (-0.5, 0.5), Flat(), "per dex of M_Delta",
            "the slope in halo mass of that ratio. Zero is the same ratio at "
            "every mass", "physical"),
    }


# =========================================================================
# The sector
# =========================================================================


def sz_ratio_is_off(p: DpmParams) -> bool:
    """True when both parameters of the SZ pressure ratio are plain zeros.

    A traced value is never off, so the gradient exists at zero.
    """
    for v in (p.log10_y_ratio, p.y_ratio_mslope):
        if isinstance(v, jax.core.Tracer) or float(v) != 0.0:
            return False
    return True


class ShapedAmplitude(NamedTuple):
    r"""A gas amplitude :math:`A(M)` with a radial shape of its own per profile.

    :class:`HotGasDPM` accepts it wherever it accepts
    ``amplitude``: the density is multiplied by :math:`A\,R_n(x)` and the
    pressure by :math:`A\,R_P(x)`, with :math:`x = r/R_\Delta`.
    The ratios are held at their edge values outside the grid.
    :class:`~ggah_mod.sectors.hse.HydrostaticGas` builds it.
    """

    a: jnp.ndarray
    ln_x: jnp.ndarray
    lg_n: jnp.ndarray
    lg_p: jnp.ndarray
    r_delta: jnp.ndarray

    def lg(self, r, which):
        r""":math:`\log_{10}[A\,R]` at the comoving radii ``r``, ``(NM, n)``."""
        table = {"n": self.lg_n, "p": self.lg_p}[which]
        r = jnp.asarray(r)
        rd = jnp.atleast_1d(self.r_delta)
        r2 = r if r.ndim > 1 else jnp.broadcast_to(r, (rd.shape[0], r.shape[-1]))
        shape = jax.vmap(lambda q, t: jnp.interp(q, self.ln_x, t))(
            jnp.log(jnp.maximum(r2, 1e-30) / rd[:, None]), table)
        out = jnp.log10(self.a)[:, None] + shape
        if r.ndim > 1:
            return out
        # 1-D radii: one halo at many radii, or one radius per halo
        return out[0] if rd.shape[0] == 1 else jnp.diagonal(out)


def _lg(amplitude, r=None, which="n"):
    r""":math:`\log_{10}A`, and exactly zero when no amplitude is given.

    Written as a log shift on the anchor rather than a multiplication of the
    profile, so that ``amplitude=None`` reproduces the shipped number bit for
    bit.
    A :class:`ShapedAmplitude` also depends on the radius
    ``r`` and on the profile, ``which`` = ``"n"`` (density) or ``"p"``
    (pressure).
    """
    if amplitude is None:
        return 0.0
    if isinstance(amplitude, ShapedAmplitude):
        return amplitude.lg(r, which)
    a = jnp.log10(jnp.asarray(amplitude))
    # A per-halo amplitude arrives as (NM,) and the profiles are (NM, Nr) --
    # including inside `_uk`, where the radii are the quadrature's (NM, n_gl).
    # Give it the trailing axis rather than making every caller remember to.
    return a[:, None] if a.ndim == 1 else a


def _every_star(galaxies_params):
    r"""The galaxy parameters with the selection threshold at its box floor
    and the central completeness ``fc`` at 1.

    For a threshold occupation ``log10m_star_thresh`` says which galaxies a
    sample holds, and ``fc`` how complete the sample is in centrals; an energy
    budget wants every star.
    The satellites of zu15 scale with :math:`\langle N_{\rm cen}\rangle`, and
    so with ``fc`` (Zu & Mandelbaum 2015, Eq. 22): at the 1.8 defaults
    (``fc`` = 0.726) the budget held 0.73 of the satellite stars.
    Parameters without the fields (a non-threshold occupation) are returned
    unchanged.
    """
    import dataclasses

    from .galaxies import GalaxyParams

    floor = float(GalaxyParams._PARAMS["log10m_star_thresh"].bounds[0])
    if dataclasses.is_dataclass(galaxies_params):
        if hasattr(galaxies_params, "log10m_star_thresh"):
            kw = {"log10m_star_thresh": floor}
            if hasattr(galaxies_params, "fc"):
                kw["fc"] = 1.0
            return dataclasses.replace(galaxies_params, **kw)
        return galaxies_params
    if isinstance(galaxies_params, dict) and \
            "log10m_star_thresh" in galaxies_params:
        out = {**galaxies_params, "log10m_star_thresh": floor}
        if "fc" in out:
            out["fc"] = 1.0
        return out
    return galaxies_params


def budget_stellar_mass(agn, field, agn_params, galaxies_params):
    r"""``(central, satellite)`` stellar mass per halo [Msun/h] of the galaxies whose black holes
    :meth:`~ggah_mod.sectors.agn.AgnSector.mean_mbh` and
    :meth:`~ggah_mod.sectors.agn.AgnSector.mean_mbh_satellites` count.

    The energy budget compares the supernovae of a halo's stars with the
    accretion of its black holes, so both are counted over one population:

    .. math::

        M_*^{\rm budget}(M) = F_{\rm c}(M)\,10^{\langle\lg M_*\rangle(M)}
            e^{(\ln 10\,\sigma_{M_*})^2/2}
            + \int_{\lg M_*^{\min}} \dd\lg M_*\,
              \frac{\dd N_{\rm sat}}{\dd\lg M_*}(M_*|M)\,M_*,

    the central fraction above the AGN sector's cut :math:`M_*^{\min} = 10^8\,M_\odot`
    (:meth:`~ggah_mod.sectors.agn.AgnSector.central_fraction`), the lognormal mean
    of the central's stellar mass with the galaxy sector's scatter
    (:meth:`~ggah_mod.sectors.agn.AgnSector.sigma_mstar`), and the satellites on
    the AGN sector's stellar-mass grid.  The centrals carry no central
    completeness :math:`f_{\rm c}`, which describes a sample, not the stars a
    halo holds; the satellites of zu15 scale with it (through
    :math:`\langle N_{\rm cen}\rangle`), so the closure passes the parameters
    through :func:`_every_star`, which sets it to 1.
    """
    lgm = jnp.log10(field.m)
    h, z = field.cosmo.h, field.z
    ms = agn.log10_mstar(lgm, galaxies_params, h=h, z=z)
    sig = agn.sigma_mstar(lgm, galaxies_params, h=h, z=field.z)
    frac = agn.central_fraction(lgm, agn_params, galaxies_params, h=h, z=z)
    cen = frac * jnp.power(10.0, ms) * jnp.exp(0.5 * (jnp.log(10.0) * sig) ** 2)
    lg_ms, dn = agn._satellite_csmf(field, galaxies_params)
    sat = jnp.trapezoid(dn * jnp.power(10.0, lg_ms)[:, None], lg_ms, axis=0)
    return cen * h, sat * h                     # physical Msun -> Msun/h



def _slope(p, name, var, lm):
    r"""The slope ``name`` at :math:`\lg M_{12}` = ``lm`` (DPM Eq. 5), held inside the box of ``name``.

    The mass-dependent slope :math:`\alpha + \alpha_{\rm var}\lg M_{12}` can leave the box the
    parameter itself is held to at the ends of the mass grid.  A transition sharpness at zero
    makes the gNFW shape 0/0, so one mass node of the grid gives NaN and every derivative of
    the observables with it is non-finite.  The clip keeps the slope physical and the
    derivative finite (zero where the slope sits on the edge).
    """
    lo, hi = DpmParams._PARAMS[name].bounds
    return jnp.clip(getattr(p, name) + getattr(p, var) * lm, lo, hi)

class HotGasDPM:
    """The hot-gas sector: four views of one parameter set."""

    name = "gas"
    differentiable = True

    def __init__(self, cooling=None, n_gl: int | None = None, backend=None,
                 *, feedback: str = "none", feedback_pivot: float = 1e14,
                 agn=None, galaxies=None, energetics=None, coldgas=None,
                 scatter: str = "constant", n_scatter: int = 12,
                 budget=None, hse=None, icl=None):
        """``n_gl`` comes from the backend unless it is given explicitly.

        :attr:`~ggah_mod.backend.Backend.n_gl` is 200 under ``ACCURATE`` and 64
        under ``DIFFERENTIABLE``.
        An explicit argument wins, so that a convergence test can sweep it.

        ``cooling`` is a cooling function with the call signature of
        :mod:`~ggah_mod.sectors.cooling`, ``make_cooling("apec")`` when
        ``None``.
        An observer-frame one (``observer_frame = True``,
        :class:`~ggah_mod.sectors.cooling.BandCooling`) is evaluated at the
        redshift of each halo field.

        ``icl`` is an :class:`~ggah_mod.sectors.icl.IclParams`, the
        intracluster light the closure takes out of its hot gas
        (:meth:`closure_icl`); ``None`` is none.
        """
        from ..backend import resolve_backend
        self._cooling = cooling
        self._backend = resolve_backend(backend)
        self.n_gl = int(self._backend.n_gl if n_gl is None else n_gl)
        if str(feedback) not in FEEDBACK_MODES:
            raise ValueError(f"unknown feedback mode {feedback!r}; expected "
                             f"one of {sorted(FEEDBACK_MODES)}")
        #: Whether the amplitudes carry an energy-predicted baryon budget.
        #: ``"none"`` is the default and asserts no coupling at all.
        self.feedback = str(feedback)
        #: The halo mass at which the fitted anchor keeps its meaning.
        self.feedback_pivot = float(feedback_pivot)
        #: The peers the budget reads; ``None`` unless a closure was asked for.
        self.agn, self.galaxies = agn, galaxies
        #: Optional (0.9.5): the neutral gas the closure may not expel.
        #: Without it the budget treats every non-stellar baryon as expellable.
        self.coldgas = coldgas
        from .energetics import EnergeticsParams
        self.energetics = EnergeticsParams() if energetics is None else energetics
        #: Optional :class:`~ggah_mod.sectors.budget.ChannelBudget`: the closure
        #: with the AGN energy split by channel and a thermal share split off
        #: before ejection.  ``None`` is the closure of
        #: :func:`~ggah_mod.sectors.energetics.f_retained_energy`; so is a
        #: budget at its default parameters, bit for bit.
        self.budget = budget
        if hse is not None and (budget is None or self.feedback == "none"):
            raise ValueError("hse= thermalises the heat of a channel budget: "
                             "build the sector with feedback='closure' and "
                             "budget=ChannelBudget(...) as well")
        #: Optional :class:`~ggah_mod.sectors.hse.HydrostaticGas`: the heat of
        #: the budget reaches the density and pressure profiles.  ``None``
        #: leaves it in :meth:`feedback_terms` only.
        self.hse = hse
        if icl is not None and self.feedback == "none":
            raise ValueError("icl= takes the intracluster light out of the "
                             "closure's hot gas: build the sector with "
                             "feedback='closure' as well")
        #: Optional :class:`~ggah_mod.sectors.icl.IclParams`: stars the closure
        #: does not count, taken out of its hot gas.  ``None``, or an amplitude
        #: of zero, leaves every output bit for bit.
        self.icl = icl
        if str(scatter) not in SCATTER_MODES:
            raise ValueError(f"unknown scatter mode {scatter!r}; expected "
                             f"one of {sorted(SCATTER_MODES)}")
        #: How ``sigma_scatter`` enters the X-ray emissivity; see
        #: :data:`SCATTER_MODES` and :meth:`_isobaric_sum`.
        self.scatter = str(scatter)
        # Gauss-Hermite nodes for the isobaric phase sum.  numpy constants, so
        # nothing traced is cached on the instance.
        self._gh_x, self._gh_w = np.polynomial.hermite.hermgauss(int(n_scatter))

    # -- geometry ------------------------------------------------------------
    @staticmethod
    def _m12(m, cosmo):
        r""":math:`M_\Delta/10^{12}M_\odot`, with a physical mass, at the
        field's mass definition.

        ``m`` is in :math:`M_\odot/h`, so the :math:`h` is divided out.
        """
        return jnp.asarray(m) / (1e12 * cosmo.h)

    @staticmethod
    def _per_halo(conc, like):
        """``conc`` on the mass axis of ``like``: ``(NM, 1)`` against an
        ``(NM, n)`` radius array, unchanged against a 1-D one."""
        c = jnp.atleast_1d(jnp.asarray(conc))
        return c[..., None] if jnp.ndim(like) > 1 else c

    @staticmethod
    def _shape_ratio(x, a_in, a_tr, a_out, c):
        r""":math:`f(x)/f(0.3\,c)`: the profile normalised at
        :math:`0.3R_\Delta`, where these amplitudes are quoted.
        ``c`` is the halo's concentration, shaped like ``x``'s mass axis."""
        return (gnfw_shape(x, a_in, a_tr, a_out)
                / gnfw_shape(0.3 * c, a_in, a_tr, a_out))

    def _gas_conc(self, conc, m, cosmo, p):
        r""":math:`c_{\rm gas} = c(M,z)\,10^{r + r_{\rm var}\lg M_{12}}`.

        With both at zero this is ``conc`` itself: the gas on the dark
        matter's scale radius.  The calibrated defaults are not zero.
        """
        lm = jnp.log10(self._m12(m, cosmo))
        return jnp.asarray(conc) * jnp.power(
            10.0, p.log10_conc_ratio + p.log10_conc_ratio_var * lm)

    def _x(self, r, r_delta, conc):
        r"""r/R_s with :math:`R_s = R_\Delta/c`, broadcasting over the mass
        axis; the profiles pass :meth:`_gas_conc` as ``c``."""
        r_s = jnp.atleast_1d(r_delta) / jnp.atleast_1d(jnp.asarray(conc))
        return jnp.asarray(r) / r_s[..., None] if jnp.ndim(r) > 1 \
            else jnp.asarray(r) / r_s

    # -- the three profiles --------------------------------------------------
    def n_e(self, r, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
            amplitude=None):
        r""":math:`n_e(r|M,z)` [cm^-3].  ``r`` shape ``(NM, n)``.

        ``conc`` is the halo concentration :math:`c(M,z)`, shape ``(NM,)``, in
        the mass definition ``mdef``: a field's ``conc``, as :meth:`weights`
        passes it.
        It is required, and every method below takes it the same way: the three
        profiles share the halo's scale radius :math:`R_\Delta/c`, and a default
        here would be a second convention.
        """
        conc = self._gas_conc(conc, m, cosmo, p)
        x = self._x(r, self._r_delta(m, z, cosmo, mdef), conc)
        # DPM Eq. 5 for the density: each slope may depend on mass.
        lm = jnp.log10(self._m12(m, cosmo))
        a_in = _slope(p, "alpha_in_n", "alpha_in_n_var", lm)[..., None]
        a_tr = _slope(p, "alpha_tr_n", "alpha_tr_n_var", lm)[..., None]
        a_out = _slope(p, "alpha_out_n", "alpha_out_n_var", lm)[..., None]
        return (jnp.power(10.0, p.log10_ne_anchor + _lg(amplitude, r, "n"))
                * self._shape_ratio(x, a_in, a_tr, a_out,
                                    self._per_halo(conc, r))
                * jnp.power(hubble_e(z, cosmo), p.gamma_n)
                * jnp.power(self._m12(m, cosmo), p.beta_n)[..., None])

    def pressure(self, r, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
                 amplitude=None):
        r""":math:`P_e(r|M,z)` [keV cm^-3].

        The :math:`k_B` conversion is here and nowhere else: the stored
        :math:`P_{0.3}` is :math:`P/k_B` in :math:`{\rm cm^{-3}\,K}`, as
        published.
        """
        m12 = self._m12(m, cosmo)
        # DPM Eq. 5: every slope may itself depend on mass.
        lm = jnp.log10(m12)
        a_in = _slope(p, "alpha_in_p", "alpha_in_p_var", lm)[..., None]
        a_tr = _slope(p, "alpha_tr_p", "alpha_tr_p_var", lm)[..., None]
        a_out = _slope(p, "alpha_out_p", "alpha_out_var", lm)
        conc = self._gas_conc(conc, m, cosmo, p)
        x = self._x(r, self._r_delta(m, z, cosmo, mdef), conc)
        return (jnp.power(10.0, p.log10_pe_anchor + _lg(amplitude, r, "p")) * C.K_B_KEV_PER_K
                * self._shape_ratio(x, a_in, a_tr,
                                    a_out[..., None], self._per_halo(conc, r))
                * jnp.power(hubble_e(z, cosmo), p.gamma_p)
                * jnp.power(m12, p.beta_p)[..., None])

    def metallicity(self, r, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
                   amplitude=None):
        r""":math:`Z(r|M)` [:math:`Z_\odot`].

        The amplitude falls below the transition mass :math:`M_Z` as
        :math:`1/[1 + (M_Z/M_{12})^{\beta_Z}]` and has no redshift dependence;
        the halo's concentration sets the radius."""
        conc = self._gas_conc(conc, m, cosmo, p)
        x = self._x(r, self._r_delta(m, z, cosmo, mdef), conc)
        lm = jnp.log10(self._m12(m, cosmo))
        drop = 1.0 / (1.0 + jnp.power(10.0, p.beta_z * (p.log10_m_z - lm)))
        return p.z_anchor * drop[..., None] * self._shape_ratio(
            x, p.alpha_in_z, p.alpha_tr_z, p.alpha_out_z, self._per_halo(conc, r))

    def temperature(self, r, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
                    amplitude=None):
        r""":math:`kT = P_e/n_e` [keV].

        Derived, not parametrised: there is no polytropic index in the DPM,
        the radial temperature shape follows from the two profiles' ratio, and
        both use the same halo concentration.
        """
        # The amplitude cancels here and that is the point of passing it to
        # both: kT is invariant under a shared rescaling, so an energy-driven
        # gas mass cannot silently de-calibrate the kT-M relation.
        return (self.pressure(r, m, z, cosmo, p, mdef, conc=conc,
                              amplitude=amplitude)
                / jnp.maximum(
                    self.n_e(r, m, z, cosmo, p, mdef, conc=conc,
                             amplitude=amplitude),
                    1e-40))

    def emissivity(self, r, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
                   amplitude=None):
        r""":math:`\varepsilon = n_e^2\,\Lambda(kT, Z)\,b_\sigma` [erg s^-1 cm^-3].

        An observer-frame cooling function is read at the source redshift
        ``z``; a rest-frame one does not depend on it.
        """
        ne = self.n_e(r, m, z, cosmo, p, mdef, conc=conc, amplitude=amplitude)
        kt = (self.pressure(r, m, z, cosmo, p, mdef, conc=conc,
                            amplitude=amplitude)
              / jnp.maximum(ne, 1e-40))
        zz = self.metallicity(r, m, z, cosmo, p, mdef, conc=conc)
        if self.scatter == "isobaric":
            return self._isobaric_sum(ne, kt, zz, p, z)
        lam = self._lambda(kt, zz, p, z)
        return ne ** 2 * self._scatter_boost(p) * lam

    def _isobaric_sum(self, ne, kt, zz, p, z, weight_kt: bool = False):
        r""":math:`\langle n^2\Lambda(P/n, Z)\rangle` over a log-normal of density.

        At each radius :math:`\ln n` is normal with dispersion
        :math:`s = \sigma_{\rm scatter}\ln 10` and mean
        :math:`\ln\bar n - s^2/2`, so :math:`\langle n\rangle = \bar n`, the DPM
        density: the gas mass, the pressure and :math:`y` are untouched.
        Every phase sits at the local pressure, :math:`T_k = P_e/n_k`, so a
        denser phase is a cooler one.
        The sum is a Gauss-Hermite quadrature in :math:`\ln n`:

        .. math::

            \varepsilon = \sum_k \frac{w_k}{\sqrt\pi}\,n_k^2\,
                \Lambda(P_e/n_k, Z),\qquad
            n_k = \bar n\,e^{-s^2/2 + \sqrt2\,s\,x_k}.

        With :math:`\Lambda` constant this is exactly the ``"constant"`` mode's
        :math:`\bar n^2 e^{s^2}`; at :math:`s = 0` it is the unscattered
        emissivity.
        Where :math:`\Lambda` falls steeply with temperature (the soft band
        below ~0.2 keV) the cool phases emit less than the boost assumes, and
        above the line-emission peak they emit more.
        ``weight_kt`` returns :math:`\sum_k w_k n_k^2\Lambda_k T_k/\sqrt\pi`,
        the numerator of the emission-weighted temperature.
        """
        s = p.sigma_scatter * jnp.log(10.0)
        x = jnp.asarray(self._gh_x)
        w = jnp.asarray(self._gh_w) / jnp.sqrt(jnp.pi)
        f = jnp.exp(-0.5 * s ** 2 + jnp.sqrt(2.0) * s * x)
        nk = jnp.asarray(ne)[..., None] * f
        tk = jnp.asarray(kt)[..., None] / f
        lam = self._lambda(tk, jnp.asarray(zz)[..., None], p, z)
        terms = nk ** 2 * lam
        if weight_kt:
            terms = terms * tk
        return jnp.sum(terms * w, axis=-1)

    @staticmethod
    def _scatter_boost(p):
        r""":math:`\exp[(\sigma\ln 10)^2]`, DPM Eq. 6.

        A ``jnp`` expression of a traced leaf, so that
        :math:`\partial/\partial\sigma` is not structurally zero, as it is for
        the predecessor's ``float(np.exp(...))``.
        """
        return jnp.exp((p.sigma_scatter * jnp.log(10.0)) ** 2)

    def _lambda(self, kt, z_metal, p, z):
        r""":math:`\Lambda(kT, Z)` [erg cm^3 s^-1] from the sector's cooling function.

        ``z`` is the redshift of the halo field.
        It is passed as ``z_obs`` to a cooling function with
        ``observer_frame = True``
        (:class:`~ggah_mod.sectors.cooling.BandCooling`), whose band limits are
        :math:`E(1+z)`; a rest-frame table, the power law, and any callable
        without the attribute are called without it.
        """
        if self._cooling is None:
            from .cooling import make_cooling
            self._cooling = make_cooling("apec")
        if getattr(self._cooling, "observer_frame", False):
            return self._cooling(kt, z_metal, nh_over_ne=p.nh_over_ne, z_obs=z)
        return self._cooling(kt, z_metal, nh_over_ne=p.nh_over_ne)

    # -- radii ---------------------------------------------------------------
    @staticmethod
    def _r_delta(m, z, cosmo, mdef: str = None):
        r""":math:`R_\Delta` [comoving Mpc/h] at the package's mass definition.

        Oppenheimer et al. quote the DPM against a critical overdensity (their
        Sec. 2), but a field at 200m hands over an :math:`M_{200{\rm m}}`, and a
        critical-overdensity radius computed from it would be wrong at the
        shipped default by a factor
        :math:`(M_{200{\rm m}}/M_{200{\rm c}})^{1/3} \simeq 1.12`.
        The package carries one mass definition end to end, and this reads it.
        The parameters are therefore not Oppenheimer's, and none of them is
        named as his are (see :class:`DpmParams`).
        """
        from ..halos.mass_definitions import parse_mass_def

        md = parse_mass_def(mdef if mdef is not None else _default_mdef())
        return md.radius(jnp.asarray(m), z, cosmo)

    # -- gas mass and f_gas --------------------------------------------------
    def gas_mass(self, m, z, cosmo, p: DpmParams, aperture=None, *, conc,
                 amplitude=None,
                 mdef=None):
        r""":math:`M_{\rm gas} = \mu_e m_p \int_0^{a R_\Delta} n_e\,4\pi r^2 dr` [Msun/h].

        The integral is in proper cm, since a density in cm^-3 times a comoving
        volume is not a mass.
        ``r_delta`` is comoving Mpc/h, so the conversion carries both :math:`h`
        and :math:`(1+z)`.

        This view, which the predecessor lacked, lets the lensing leg see the
        same gas the X-rays do.

        Parameters
        ----------
        aperture : float
            Integration radius in units of :math:`R_\Delta`.
            Defaults to ``p.aperture`` (1), not to the profile's truncation
            radius: ``r_max_over_rdelta`` is the extent of the profile, but a
            baryon budget compared against the cosmic share,
            :func:`~ggah_mod.sectors.matter.cosmic_baryon_fraction`, has to be
            taken over the halo; beyond it the profile counts gas that is not
            bound to the halo.

            For an outer density slope below 3, which the parameter box
            admits, :math:`\int r^2\rho\,dr` diverges and the gas mass is
            whatever the aperture says it is.
        """
        m = jnp.atleast_1d(jnp.asarray(m))
        r_delta = self._r_delta(m, z, cosmo, mdef)
        aperture = p.aperture if aperture is None else aperture
        r_max = aperture * r_delta

        # Gauss-Legendre in comoving Mpc/h, converted once at the end.
        from ..halos.profiles import _leggauss_cached
        x_gl, w_gl = _leggauss_cached(self.n_gl)
        half = 0.5 * r_max
        r_nodes = half[:, None] * (jnp.asarray(x_gl) + 1.0)[None, :]
        ne = self.n_e(r_nodes, m, z, cosmo, p, mdef, conc=conc,
                      amplitude=amplitude)
        integral = jnp.sum(half[:, None] * jnp.asarray(w_gl)[None, :]
                           * ne * r_nodes ** 2, axis=-1) * 4.0 * jnp.pi

        # (Mpc/h)^3 comoving -> proper cm^3, then g -> Msun/h.  The whole
        # conversion is one pre-folded constant (see
        # `_NE_INTEGRAL_TO_MSUN_H`); forming `(MPC_CM / (h(1+z)))**3` on the
        # way, as this did, overflows float32 and returns `inf`.  The result,
        # ~1e13 Msun/h, is representable in single precision -- only the
        # intermediate was not, so this needs no precision guard.
        return (_NE_INTEGRAL_TO_MSUN_H * integral
                / (cosmo.h ** 2 * (1.0 + z) ** 3))

    def f_gas(self, m, z, cosmo, p: DpmParams, aperture=None, *, conc,
              amplitude=None,
              mdef=None):
        r""":math:`M_{\rm gas}(M)/M` within ``aperture`` :math:`\times R_\Delta`.

        A diagnostic when the energy closure is in use: the closure defines
        :math:`f_{\rm gas}`, and the ratio of the two says whether the X-ray
        amplitude and the feedback budget agree (see
        :mod:`ggah_mod.sectors.energetics`).

        Nothing here forces :math:`f_{\rm gas} \le f_b^{\rm cosmic}`: a clip
        would give a plausible number with a dead gradient, while exceeding the
        budget says that the density normalisation and the aperture are
        inconsistent with the cosmology, and the fit should be rejected.
        """
        aperture = p.aperture if aperture is None else aperture
        return (self.gas_mass(m, z, cosmo, p, aperture, conc=conc,
                              amplitude=amplitude, mdef=mdef)
                / jnp.atleast_1d(jnp.asarray(m)))

    # -- the four Fourier views ---------------------------------------------

    def amplitude_from_budget(self, m, z, cosmo, p: DpmParams, f_budget, *,
                              conc, m_pivot=1e14, aperture=None, mdef=None,
                              normalise=True):
        r"""The shared amplitude :math:`A(M)` an energy-predicted budget asks for.

        .. math::

            A(M) = \frac{f_{\rm gas}^{\rm budget}(M)/f_{\rm gas}^{\rm profile}(M)}
                        {f_{\rm gas}^{\rm budget}(M_{\rm p})/f_{\rm gas}^{\rm profile}(M_{\rm p})}

        Normalised at a pivot :math:`M_{\rm p}`.
        The unnormalised ratio would make the profile carry the budget exactly
        at every mass, fixing the X-ray amplitude to the feedback closure and
        leaving the data nothing to say about the level.
        Dividing by the pivot keeps :attr:`DpmParams.log10_ne_anchor` and
        :attr:`DpmParams.log10_pe_anchor` as the amplitude at
        :math:`0.3R_\Delta` for an :math:`M_{\rm p}` halo, fitted to X-ray data,
        and lets the energy supply only the mass dependence, the part a sigmoid
        stood in for.

        It also keeps :math:`\epsilon_{\rm AGN}` and :math:`\epsilon_{\rm SN}`
        identifiable: they would be degenerate with a free overall amplitude,
        but not with a shape, because the two channels scale as
        :math:`M_{\rm BH}(M)` and :math:`M_\star(M)`, which differ by a factor
        30 across the grid.

        ``A = 1`` everywhere, which a budget proportional to the profile gives,
        reproduces the shipped model exactly.

        With ``normalise=False`` the ratio is returned as it is, so the profile
        holds the budget's gas at every mass.
        :meth:`weights` takes it for the mass and density views, whose
        amplitude is the gas mass the baryon budget books
        (:meth:`~ggah_mod.sectors.ejecta.EjectaSector.split_from_gas`); the
        pressure and X-ray views keep the normalised one.
        The two differ by :meth:`closure_profile_ratio`.

        Returns
        -------
        array (NM,)
            Pass it to :meth:`n_e` and :meth:`pressure` together, never to one
            alone: sharing it leaves :math:`kT = P_e/n_e` invariant.
        """
        m = jnp.atleast_1d(jnp.asarray(m))
        f_prof = self.f_gas(m, z, cosmo, p, aperture, conc=conc, mdef=mdef)
        ratio = jnp.asarray(f_budget) / f_prof
        if not normalise:
            return ratio
        # Interpolate the RATIO at the pivot, not the budget -- dividing an
        # interpolated budget by a separately evaluated profile leaves a
        # residual where the two are exactly proportional, and `A = 1` has to
        # be exact for the identity test to mean anything.
        ratio_p = jnp.interp(jnp.log10(jnp.asarray(m_pivot)),
                             jnp.log10(m), ratio)
        return ratio / ratio_p

    def _uk(self, k, m, z, cosmo, p, integrand, mdef=None):
        r_delta = self._r_delta(jnp.atleast_1d(jnp.asarray(m)), z, cosmo, mdef)
        r_max = p.r_max_over_rdelta * r_delta
        return profile_uk_gl(k, r_max, integrand, n_gl=self.n_gl)

    def mass_uk(self, k, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
                 amplitude=None):
        r""":math:`\tilde u_{\rm gas}(k|M)`, normalised so :math:`u(k\to0)=1`."""
        return self._uk(k, m, z, cosmo, p, mdef=mdef, integrand=
                        lambda r: self.n_e(r, m, z, cosmo, p, mdef, conc=conc,
                                           amplitude=amplitude))

    #: The gas mass profile and the electron-density profile have the same
    #: *shape*: rho_gas = mu_e m_p n_e, and the constant cancels in a
    #: normalised transform.  One function, two names, so a caller asking for
    #: either gets the same array rather than two that could drift.
    density_uk = mass_uk

    def bound_uk(self, k, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
                 amplitude=None):
        r""":math:`\tilde u` of the bound hot gas: the density shape of
        :meth:`mass_uk` cut at :math:`R_\Delta`, normalised so
        :math:`u(k\to0)=1`.

        The profile for the gas a halo kept, in a matter budget whose expelled
        baryons are a component of their own
        (:meth:`~ggah_mod.sectors.matter.BaryonSplit.from_retained` with
        :func:`~ggah_mod.halos.profiles.ejected_uk`).
        The X-ray and SZ profiles show the gas after feedback moved it; carried
        to ``r_max_over_rdelta`` (2.54 by default), they would hold the
        displaced gas beyond :math:`R_\Delta` that the ejected component holds
        too, and count the displacement twice.
        Inside :math:`R_\Delta` the shape is the sector's own.
        """
        return self.mass_uk(k, m, z, cosmo, p.replace(r_max_over_rdelta=1.0), mdef,
                            conc=conc, amplitude=amplitude)

    def pressure_uk(self, k, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
                 amplitude=None):
        r""":math:`\tilde y(k|M)`, normalised."""
        return self._uk(k, m, z, cosmo, p, mdef=mdef, integrand=
                        lambda r: self.pressure(r, m, z, cosmo, p, mdef,
                                                conc=conc,
                                                amplitude=amplitude))

    def emissivity_uk(self, k, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
                      amplitude=None):
        r""":math:`\tilde X(k|M)`, normalised."""
        return self._uk(k, m, z, cosmo, p, mdef=mdef, integrand=
                        lambda r: self.emissivity(r, m, z, cosmo, p, mdef,
                                                  conc=conc,
                                                  amplitude=amplitude))

    # -- amplitudes ----------------------------------------------------------
    def _shell_integral(self, integrand, m, z, cosmo, p, mdef, r_min, r_max):
        r""":math:`4\pi\int_{r_{\min}}^{r_{\max}} f(r)\,r^2\,dr` per halo, by
        Gauss-Legendre on the sector's ``n_gl`` nodes.

        ``r_max`` defaults to ``p.r_max_over_rdelta`` :math:`R_\Delta` (the
        only aperture before 0.9.6), ``r_min`` to zero.  Both are comoving Mpc/h, a scalar or one per halo,
        so a caller can integrate to another mass definition's radius
        (:func:`~ggah_mod.halos.mass_definitions.translate_mass`) without a
        Param whose declared box would not hold it.  ``integrand`` maps the
        ``(n_m, n_gl)`` radius nodes to the function's values there.
        """
        from ..halos.profiles import _leggauss_cached
        m = jnp.atleast_1d(jnp.asarray(m))
        r_delta = self._r_delta(m, z, cosmo, mdef)
        hi = (p.r_max_over_rdelta * r_delta if r_max is None
              else jnp.broadcast_to(jnp.asarray(r_max, dtype=float), m.shape))
        lo = (jnp.zeros_like(hi) if r_min is None
              else jnp.broadcast_to(jnp.asarray(r_min, dtype=float), m.shape))
        x_gl, w_gl = _leggauss_cached(self.n_gl)
        half = 0.5 * (hi - lo)
        r_nodes = lo[:, None] + half[:, None] * (jnp.asarray(x_gl) + 1.0)[None, :]
        return jnp.sum(half[:, None] * jnp.asarray(w_gl)[None, :]
                       * integrand(r_nodes) * r_nodes ** 2,
                       axis=-1) * 4.0 * jnp.pi

    def y_amplitude(self, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
                    amplitude=None, r_max=None, r_min=None):
        r"""Compton-:math:`y` volume integral, :math:`\int P_e\,dV\,\sigma_T/m_ec^2`
        [(Mpc/h)^2], within ``r_max`` (default ``p.r_max_over_rdelta``
        :math:`R_\Delta`; comoving Mpc/h, see :meth:`_shell_integral`)."""
        m = jnp.atleast_1d(jnp.asarray(m))
        integral = self._shell_integral(
            lambda r: self.pressure(r, m, z, cosmo, p, mdef, conc=conc,
                                    amplitude=amplitude),
            m, z, cosmo, p, mdef, r_min, r_max)
        cm_per_unit = C.MPC_CM / (cosmo.h * (1.0 + z))
        y = (SIGMA_T_CM2 / ME_C2_KEV) * integral * cm_per_unit
        if sz_ratio_is_off(p):
            return y
        return y * self.sz_pressure_ratio(m, p)

    @staticmethod
    def sz_pressure_ratio(m, p: DpmParams):
        r"""The pressure the SZ effect sees over the thermal pressure, shape ``(NM,)``.

        :math:`10^{a}(M_\Delta/10^{14}\,h^{-1}M_\odot)^{s}`, with
        :math:`a` = ``log10_y_ratio`` and :math:`s` = ``y_ratio_mslope``, in the
        field's mass definition.
        It multiplies :meth:`y_amplitude`, so the pressure view and every
        Compton-:math:`y` quantity built on it, and nothing else: the
        temperature :math:`P_e/n_e` of the X-ray emission and the density keep
        the model's pressure.
        This is the fallback R3 of the ERC proposal: with the ratio free, the
        X-ray and the SZ data each constrain their own pressure, and a ratio
        away from one measures their disagreement.
        Both parameters at zero give one, and :meth:`y_amplitude` then skips
        the product, bit for bit.
        """
        lm = jnp.log10(jnp.atleast_1d(jnp.asarray(m)) / 1e14)
        return jnp.power(10.0, p.log10_y_ratio + p.y_ratio_mslope * lm)

    def x_ray_luminosity(self, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
                         amplitude=None, r_max=None, r_min=None):
        r"""Band luminosity :math:`L_X = \int \varepsilon\,dV` [erg/s], within
        ``r_max`` (default ``p.r_max_over_rdelta`` :math:`R_\Delta`; comoving
        Mpc/h, see :meth:`_shell_integral`).

        The band is that of the cooling function: rest-frame 0.5--2 keV for
        ``apec``, and :math:`[E_1(1+z), E_2(1+z)]` at this ``z`` for an
        observer-frame band :math:`[E_1, E_2]`.

        Named ``x_ray_luminosity``, not ``lx``, to keep it apart from the AGN
        sector's point source, :meth:`~ggah_mod.sectors.agn.AgnSector.l_x_agn`.
        """
        m = jnp.atleast_1d(jnp.asarray(m))
        integral = self._shell_integral(
            lambda r: self.emissivity(r, m, z, cosmo, p, mdef, conc=conc,
                                      amplitude=amplitude),
            m, z, cosmo, p, mdef, r_min, r_max)
        require_x64("x_ray_luminosity", order="1e44 erg/s",
                    in_range="Densities, pressures, temperatures, `gas_mass`, "
                             "`f_gas` and `y_amplitude` are all in range and do "
                             "not need this.")
        cm_per_unit = C.MPC_CM / (cosmo.h * (1.0 + z))
        return integral * cm_per_unit ** 3

    def x_ray_temperature(self, m, z, cosmo, p: DpmParams, mdef=None, *, conc,
                          amplitude=None, r_max=None, r_min=None):
        r"""The band-luminosity-weighted temperature [keV],

        .. math::

            kT_X = \frac{\int \varepsilon\,kT\,dV}{\int \varepsilon\,dV},

        with :math:`\varepsilon` the emissivity in the sector's cooling band
        (rest-frame 0.5-2 keV for the default ``apec`` table) and :math:`kT`
        the pointwise :math:`P_e/n_e`: the temperature a spectral fit of the
        integrated band emission would return if every shell's spectrum were
        its own temperature's.
        ``r_min`` excises a core, as most measured :math:`T_X` do
        (0.15 :math:`R_{500c}`); ``r_max`` defaults to
        ``p.r_max_over_rdelta`` :math:`R_\Delta` (comoving Mpc/h, see
        :meth:`_shell_integral`).

        Weighted by the band emissivity :math:`n_e^2\Lambda(T, Z)` rather than
        the emission measure :math:`n_e^2`: the band's own :math:`\Lambda`
        falls with temperature above a keV, so the two weightings part at
        cluster temperatures.
        The shared amplitude cancels in the ratio, as it
        does in :meth:`temperature`, so an energy-driven gas mass cannot
        de-calibrate the :math:`kT`-:math:`M` relation.
        """
        m = jnp.atleast_1d(jnp.asarray(m))

        def eps(r):
            return self.emissivity(r, m, z, cosmo, p, mdef, conc=conc,
                                   amplitude=amplitude)

        def eps_kt(r):
            if self.scatter == "isobaric":
                ne = self.n_e(r, m, z, cosmo, p, mdef, conc=conc,
                              amplitude=amplitude)
                kt = (self.pressure(r, m, z, cosmo, p, mdef, conc=conc,
                                    amplitude=amplitude)
                      / jnp.maximum(ne, 1e-40))
                zz = self.metallicity(r, m, z, cosmo, p, mdef, conc=conc)
                return self._isobaric_sum(ne, kt, zz, p, z, weight_kt=True)
            return eps(r) * self.temperature(r, m, z, cosmo, p, mdef, conc=conc,
                                             amplitude=amplitude)

        num = self._shell_integral(eps_kt, m, z, cosmo, p, mdef, r_min, r_max)
        den = self._shell_integral(eps, m, z, cosmo, p, mdef, r_min, r_max)
        return num / jnp.maximum(den, 1e-300)

    # -- the sector contract -------------------------------------------------

    def feedback_budget(self, field, params: DpmParams, agn_params,
                        galaxies_params, coldgas_params=None):
        r""":math:`f_{\rm gas}` the energy closure predicts, on the mass grid.

        **Gas, not baryons.** The closure returns the retained baryon fraction,
        stars included (:func:`~ggah_mod.sectors.energetics.f_retained_energy`),
        and :meth:`amplitude_from_budget` takes a gas fraction.
        The stars are subtracted here, and the closure caps what it can expel at
        the non-stellar baryons, so the result is at least the retained floor
        and never negative.
        Neutral gas is subtracted only when the sector is built with a
        ``coldgas`` peer (below); with ``catinella18`` at the default parameters
        and z = 0.202 it is 1.4% of the hot phase at 10^13 h^-1 Msun and 0.4% at
        10^14.

        The AGN sector's mean black-hole mass gives
        :math:`E_{\rm AGN} = \epsilon_{\rm AGN}(M)\epsilon_{\rm r}M_\bullet c^2`,
        with the coupling :func:`~ggah_mod.sectors.energetics.eps_agn_dpl` of the
        halo mass by default (a constant with ``agn_energy = "soltan"``; or, with ``energetics.agn_energy = "dpl"``, the law in halo mass of
        :func:`~ggah_mod.sectors.energetics.e_agn_dpl`, and no black hole),
        the galaxy sector's stellar mass gives
        :math:`E_{\rm SN} = \epsilon_{\rm SN}M_\star/(1-R)\,e_{\rm SN}`, and
        :func:`~ggah_mod.sectors.energetics.f_retained_energy` balances the pair
        against :math:`\Delta f_b M v_\Delta^2(1-\eta_{\rm ej}^{-1})`.
        This method is the closure's production caller.

        **Satellites.** A halo's supernova budget is every star in it, so the
        stellar mass is ``stellar_fraction(..., satellites=True)``: the centrals
        plus the first moment of the conditional stellar-mass function the AGN
        sector integrates for its own satellites.
        There is no duty-cycle analogue: an AGN is active or it is not, while
        every satellite's stars have already exploded.
        :meth:`~ggah_mod.sectors.agn.AgnSector.omega_bh` likewise counts every
        satellite black hole whatever ``f_duty_sat`` is, because a duty cycle is
        about activity and not about mass.

        **Every star, whatever the selection** (from 0.9.4). A threshold
        occupation's parameters carry ``log10m_star_thresh``, the sample's cut,
        and :meth:`~ggah_mod.sectors.galaxies.GalaxySector.stellar_fraction`
        counts centrals above it.
        A galaxy x tSZ fit hands the sample's parameters over for its galaxy
        leg; counting only the selected galaxies' stars, for M* > 10^11, would
        lose most of the supernova energy of 10^12 haloes.
        The budget therefore reads the threshold at the floor of its declared
        box, 8.5 in h^-2 Msun, where it has converged (it is the same from 9.0
        down), so no caller can pass a selection into it.

        **Neutral gas** (from 0.9.5). When the sector is built with a
        ``coldgas`` peer and handed its parameters, the closure is capped at
        the stars plus the neutral gas, and the neutral gas is subtracted from
        what it returns as well as the stars, so the result is the hot gas and
        is never negative.
        Without the peer the arithmetic is 0.9.4's.

        The stars and the black holes are counted over one population
        (:func:`budget_stellar_mass`, from 1.5.0): from the AGN sector's cut
        :data:`~ggah_mod.sectors.agn.LG_MSTAR_MIN`, the central's lognormal mean,
        and no central completeness :math:`f_{\rm c}`.
        """
        f_ret, m_star, m_cold, _ = self._closure(field, agn_params,
                                                 galaxies_params, coldgas_params)
        hot = f_ret - m_star / field.m
        hot = hot if m_cold is None else hot - m_cold / field.m
        f_icl = self.closure_icl(field)
        return hot if f_icl is None else hot - f_icl

    def closure_icl(self, field):
        r"""The intracluster light the closure books, as a fraction of each halo's mass, or ``None``.

        :func:`~ggah_mod.sectors.icl.icl_fraction` of the sector's ``icl``
        parameters; ``None`` when the sector has none or their amplitude is a
        plain zero.
        The light releases no energy, lowers the cap on what the closure can
        expel, and comes out of the hot gas (:mod:`~ggah_mod.sectors.icl`), in
        :meth:`feedback_budget` and in the split of
        :meth:`~ggah_mod.sectors.ejecta.EjectaSector.split_from_gas` alike.
        """
        from .icl import icl_fraction, icl_is_off
        if icl_is_off(self.icl):
            return None
        return icl_fraction(field, self.icl)

    def closure_stars(self, field, agn_params, galaxies_params):
        r"""``(f_star_cen, f_star_sat)``, the stellar fractions of the baryon
        budget, on the mass grid.

        The stars whose supernovae the closure counts, and which it subtracts
        from the retained baryons: :func:`budget_stellar_mass` of every star
        (:func:`_every_star`), divided by the halo mass.
        A :class:`~ggah_mod.sectors.matter.BaryonSplit` of a closure-coupled
        model takes these, not
        :meth:`~ggah_mod.sectors.galaxies.GalaxySector.stellar_fraction`: that
        one counts the occupation's centrals at their median stellar mass above
        the occupation's threshold, and at the default parameters it holds
        0.41, 0.57, 0.71, 0.89 and 0.97 of these stars at :math:`10^{11}`,
        :math:`10^{12}`, :math:`10^{13}`, :math:`10^{14}` and
        :math:`10^{15}\,h^{-1}M_\odot`.
        """
        agn, _ = self._peer_sectors()
        cen, sat = budget_stellar_mass(agn, field, agn_params,
                                       _every_star(galaxies_params))
        return cen / field.m, sat / field.m

    def _closure(self, field, agn_params, galaxies_params, coldgas_params=None):
        """``(f_retained, m_star, m_cold, q)`` of the energy closure on the mass
        grid, as :meth:`feedback_budget` forms them; ``q`` as
        :func:`~ggah_mod.sectors.energetics.f_retained_energy` returns it."""
        from . import energetics as E
        from .matter import cosmic_baryon_fraction
        agn, gal = self._peer_sectors()
        f_b = cosmic_baryon_fraction(field.cosmo)
        # Every star, not the selected sample's: the budget is what the halo's
        # stars and black holes released, whatever a survey later selected.
        everyone = _every_star(galaxies_params)
        # stars and black holes over one population (budget_stellar_mass)
        # (the same call as closure_stars, kept in mass units bit for bit)
        m_star = sum(budget_stellar_mass(agn, field, agn_params, everyone))
        # the "dpl" energy is a law in halo mass, and reads no black hole
        m_bh = (None if self.energetics.agn_energy == "dpl" else
                agn.mean_mbh(jnp.log10(field.m), agn_params, everyone,
                             h=field.cosmo.h, z=field.z, field=field)
                + agn.mean_mbh_satellites(field, agn_params, everyone))
        m_cold = self._neutral_gas(field, coldgas_params, everyone)
        f_icl = self.closure_icl(field)
        m_icl = None if f_icl is None else f_icl * field.m
        if self.budget is not None:
            t = self.budget.terms(field, m_star=m_star, m_bh=m_bh,
                                  energetics=self.energetics,
                                  agn_params=agn_params,
                                  galaxies_params=everyone, m_cold=m_cold,
                                  m_icl=m_icl)
            return t.f_retained, m_star, m_cold, t.q
        f_ret, q = E.f_retained_energy(field.m, field.z, field.cosmo, m_star, f_b,
                                       m_bh=m_bh, params=self.energetics,
                                       mdef=field.mdef, m_cold=m_cold,
                                       return_ratio=True,
                                       conc=field.conc, m_icl=m_icl)
        return f_ret, m_star, m_cold, q

    def feedback_terms(self, field, agn_params, galaxies_params,
                       coldgas_params=None):
        r"""The channel energies of the closure on the mass grid,
        :class:`~ggah_mod.sectors.budget.BudgetTerms`: injected, spent on
        ejection and kept as heat, radiative and kinetic.

        Needs a :class:`~ggah_mod.sectors.budget.ChannelBudget` peer
        (``budget=``); a closure without one has no channel split to report.
        """
        if self.budget is None:
            raise ValueError("feedback_terms needs the sector built with "
                             "budget=ChannelBudget(...)")
        agn, _ = self._peer_sectors()
        everyone = _every_star(galaxies_params)
        m_star = sum(budget_stellar_mass(agn, field, agn_params, everyone))
        m_bh = (agn.mean_mbh(jnp.log10(field.m), agn_params, everyone,
                             h=field.cosmo.h, z=field.z, field=field)
                + agn.mean_mbh_satellites(field, agn_params, everyone))
        m_cold = self._neutral_gas(field, coldgas_params, everyone)
        return self.budget.terms(field, m_star=m_star, m_bh=m_bh,
                                 energetics=self.energetics,
                                 agn_params=agn_params,
                                 galaxies_params=everyone, m_cold=m_cold)

    #: The density shape the hot gas takes where no energy displaced it in
    #: :meth:`closure_shape`: the dark matter's NFW, on its scale radius (cut at
    #: the halo's boundary by :meth:`bound_uk`).
    _DM_SHAPE = {"log10_conc_ratio": 0.0, "log10_conc_ratio_var": 0.0,
                 "alpha_in_n": 1.0, "alpha_in_n_var": 0.0,
                 "alpha_tr_n": 1.0, "alpha_tr_n_var": 0.0,
                 "alpha_out_n": 3.0, "alpha_out_n_var": 0.0}

    def closure_shape(self, field, params: DpmParams, agn_params,
                      galaxies_params, coldgas_params=None) -> DpmParams:
        r"""``params`` with the density shape set, halo by halo, by the energy
        the closure released.

        With :math:`q(M)` the AGN and supernova energy against the binding
        energy of the halo's baryons
        (:func:`~ggah_mod.sectors.energetics.f_retained_energy`) and
        :math:`q_0 = 10^{\rm log10\_q\_shape}` (:class:`EnergeticsParams`),
        each density-shape parameter :math:`\theta` of :data:`_DM_SHAPE` becomes

        .. math::

            \theta(M) = \theta_{\rm DM} + w(M)\,(\theta - \theta_{\rm DM}),
            \qquad w = \frac{q}{q + q_0},

        so the gas keeps this sector's shape where the energy displaced it
        (:math:`q \gg q_0`) and follows the dark matter where none did, as gas
        without feedback does.
        The returned parameters hold arrays on the field's mass axis, which the
        density profile reads as it reads the ``_var`` slopes; the pressure and
        the metallicity are unchanged.
        Pass them to :meth:`bound_uk` for the matter field.
        """
        _, _, _, q = self._closure(field, agn_params, galaxies_params,
                                   coldgas_params)
        w = q / (q + jnp.power(10.0, self.energetics.log10_q_shape))
        kw = {n: t + w * (getattr(params, n) - t) for n, t in self._DM_SHAPE.items()}
        return params.replace(**kw)

    def _neutral_gas(self, field, coldgas_params, galaxies_params):
        """Neutral gas per halo [Msun/h] for the closure, or ``None``.

        Built without ``coldgas`` the sector ignores cold-gas parameters: layer
        4 hands them to every gas component of a spectrum that carries them (a
        matter spectrum with neutral gas in it, among others), and they must not
        change a gas sector that was not asked to see them.
        Built with one, the parameters are required, since a peer with no
        parameters would silently mean no neutral gas.
        """
        if self.coldgas is None:
            return None
        if coldgas_params is None:
            raise ValueError(
                "this gas sector was built with a cold-gas peer, so its closure "
                "floors the retained baryons at stars + neutral gas and needs "
                "the cold-gas parameters: pass `coldgas_params=`, or put a "
                "'coldgas' block in the spectrum's parameters")
        return self.coldgas.m_neutral(field, coldgas_params, galaxies_params)

    def _peer_sectors(self):
        """The two sectors the budget reads, refused when they were not given."""
        if self.agn is None or self.galaxies is None:
            raise ValueError(
                "feedback='closure' needs the AGN and galaxy *sectors*, not "
                "only their parameters: the budget is built from a black-hole "
                "mass and a stellar mass, which are the sectors' to compute.  "
                "Build it as HotGasDPM(feedback='closure', agn=..., "
                "galaxies=...), with the same instances the spectrum uses.")
        return self.agn, self.galaxies

    def _feedback_amplitude(self, field, params, agn_params, galaxies_params,
                            coldgas_params=None, normalise=True):
        """``A(M)`` from the feedback closure, or ``None`` when it is off.

        ``None`` rather than an array of ones, so that every shipped number is
        reproduced bit for bit (see ``_lg``).
        """
        if self.feedback == "none":
            return None
        if agn_params is None or galaxies_params is None:
            raise ValueError(
                "feedback='closure' needs both the AGN and the galaxy "
                "parameters: the budget is the energy the black holes and the "
                "stars released, so it cannot be formed from the gas sector's "
                "own numbers.  Pass them through layer 4 -- they are declared "
                "in `spectra.tracers.OPTIONAL_PEERS` -- or build the sector "
                "with feedback='none', which asserts no coupling.")
        f_hot = self.feedback_budget(field, params, agn_params,
                                     galaxies_params, coldgas_params)
        a = self.amplitude_from_budget(
            field.m, field.z, field.cosmo, params, f_hot,
            conc=field.conc, m_pivot=self.feedback_pivot, mdef=field.mdef,
            normalise=normalise)
        if self.hse is None:
            return a
        e_th = self.feedback_terms(field, agn_params, galaxies_params,
                                   coldgas_params).e_th
        heated = self.hse.amplitude(field, a, f_hot, e_th)
        # The heat rearranges the gas within the aperture and adds none.
        mass = [self.gas_mass(field.m, field.z, field.cosmo, params,
                              conc=field.conc, mdef=field.mdef, amplitude=x)
                for x in (a, heated)]
        return heated._replace(a=a * (mass[0] / mass[1]))

    def closure_profile_ratio(self, field, params: DpmParams, agn_params,
                              galaxies_params, coldgas_params=None):
        r"""The DPM's hot gas over the closure's, at the pivot mass.

        The pressure and X-ray views carry the closure's mass dependence at the
        level of the fitted anchors (:meth:`amplitude_from_budget`); the mass
        and density views carry the closure's gas itself.
        The two differ by this one number, the same at every mass by
        construction.
        It compares the X-ray level with the energy budget: at the default
        parameters it is 1.05 at z = 0, 0.97 at z = 0.2 and 2.15 at z = 1
        (Planck 2018, a field from 1e12 to 1e15.5 h^-1 Msun).
        """
        a = self._feedback_amplitude(field, params, agn_params,
                                     galaxies_params, coldgas_params,
                                     normalise=False)
        if a is None:
            raise ValueError("closure_profile_ratio needs feedback='closure'")
        return jnp.interp(jnp.log10(jnp.asarray(self.feedback_pivot)),
                          jnp.log10(field.m), 1.0 / a)

    def weights(self, field, params: DpmParams,
                view: str = "pressure", *, agn_params=None,
                galaxies_params=None, coldgas_params=None) -> TracerWeights:
        """One of the four views, as :class:`TracerWeights`.

        Continuous: the gas is a field, so its one-halo auto-spectrum has no
        self-pair to exclude.

        The peers are optional and absent by default.
        With neither, the amplitudes are this sector's own free parameters.
        With both, and a sector built with ``feedback="closure"``, the energy
        the AGN and the stars released sets the halo's baryon budget, and the
        budget sets the amplitude through :meth:`amplitude_from_budget`: the
        mass and density views hold the closure's gas at every mass, and the
        pressure and X-ray views its mass dependence, with the level at the
        fitted anchor, which keeps the two efficiencies identifiable.
        Optional peers keep a gas spectrum with no galaxy sector in it possible.
        """
        views = {"pressure": (self.pressure_uk, self.y_amplitude),
                 "xray": (self.emissivity_uk, self.x_ray_luminosity),
                 "mass": (self.mass_uk, self.gas_mass),
                 "density": (self.density_uk, self.gas_mass)}
        # The mass view's amplitude is taken over R_Delta, its profile over
        # r_max: the first is a budget, the second is a shape.
        if view not in views:
            raise ValueError(f"unknown gas view {view!r}; expected one of "
                             f"{sorted(views)}")
        uk_fn, amp_fn = views[view]
        m, z, cosmo = field.m, field.z, field.cosmo
        # The mass and density views carry the closure's gas, the one the baryon
        # budget books; pressure and X-ray carry its mass dependence at the
        # anchors' level (amplitude_from_budget).
        a = self._feedback_amplitude(field, params, agn_params, galaxies_params,
                                     coldgas_params,
                                     normalise=view in ("pressure", "xray"))
        # The field's own definition and concentration, not this sector's idea
        # of either: the profiles sit on the halo's scale radius r_delta/c.
        amp = amp_fn(m, z, cosmo, params, mdef=field.mdef, conc=field.conc,
                     amplitude=a)
        uk = uk_fn(field.k, m, z, cosmo, params, mdef=field.mdef,
                   conc=field.conc, amplitude=a)
        # The baryons below the mass grid are not in a hot atmosphere -- haloes
        # under 1e10 Msun/h hold none (Okamoto et al. 2008) -- so none of this
        # sector's four views continues below it.  The ejecta sector books those
        # baryons as diffuse gas; without this the counterterm would extrapolate
        # the DPM's pressure, emissivity and mass per unit halo mass to masses it
        # was never fitted at.
        return TracerWeights(w_point=None, w_extended=amp[None, :] * uk,
                             norm=jnp.asarray(1.0), discrete=False,
                             bias_weight=None, name=f"gas:{view}",
                             w_unresolved=jnp.zeros(uk.shape[0]))
