r"""The 1.7.7 outputs that every option added in 1.8.0 must leave alone.

1.8.0 adds redshift-space distortions to :math:`w_p` and :math:`\xi_\ell`, and a
non-Limber term to :math:`C_\ell`, all as options that are off by default.  This
module evaluates the statistics those options sit beside, with the options off,
so that ``tests/test_options_off_is_177.py`` can compare them with the arrays
computed on 1.7.7 (``tests/data/golden_177/``) and
``tools/validation/rsd/make_goldens.py`` can write those arrays.  Both import
:func:`compute`, so the two cannot evaluate different things.

The statistics, on ``ACCURATE`` and ``DIFFERENTIABLE``, at one cosmology
(``PLANCK18``, ``emu_pk``) and one galaxy sample (``zumandelbaum15`` at its
defaults):

* :math:`\xi`, :math:`w_p` at three :math:`\pi_{\max}`, :math:`\Sigma`,
  :math:`\Delta\Sigma` by both routes, at :math:`z = 0.25`;
* :math:`C_\ell` of galaxies with galaxies, with shear, with CMB lensing and
  with the thermal SZ effect through a King beam, and :math:`w(\theta)` of the
  first;
* the data vectors of two specifications through ``make_model``, and on
  ``DIFFERENTIABLE`` the derivative of the first with respect to one HOD
  parameter.
"""
from __future__ import annotations

import hashlib
import platform

import numpy as np

#: Separations [Mpc/h], multipoles and angles [rad] every statistic is read at.
RP = np.logspace(-2.0, 1.8, 24)
ELL = np.logspace(1.0, 3.7, 12)
THETA = np.radians(np.logspace(-2.0, 0.7, 10))
PI_MAX = (40.0, 60.0, 100.0)
Z = 0.25
FLAVOURS = ("ACCURATE", "DIFFERENTIABLE")


def fingerprint() -> dict:
    """What an exact comparison depends on: the libraries and the processor.

    XLA's CPU code generation follows the instruction set, so two hosts can
    differ in the last bit with the same source; :func:`compare` asks for
    bit-for-bit equality only when this matches the stored one.
    """
    import jax
    import jaxlib
    flags = ""
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("flags"):
                    flags = line
                    break
    except OSError:
        pass
    return {"jax": jax.__version__, "jaxlib": jaxlib.__version__,
            "numpy": np.__version__, "machine": platform.machine(),
            "cpu_flags": hashlib.sha1(flags.encode()).hexdigest()}


def _setup(flavour_name):
    import jax.numpy as jnp
    import ggah_mod
    import ggah_mod.sectors as S
    from ggah_mod.cosmology import PLANCK18, make_pk
    from ggah_mod.halos.field import make_field

    flavour = getattr(ggah_mod, flavour_name)
    pk = make_pk("emu_pk")
    gal = S.GalaxySector("zumandelbaum15", backend=flavour)
    gal_p = S.galaxy_defaults("zumandelbaum15")
    sectors = {"galaxies": gal, "gas": S.HotGasDPM(backend=flavour),
               "agn": S.AgnSector(gal), "matter": S.MatterField()}

    def params_for(field):
        f_cen, _ = gal.stellar_fraction(field, gal_p)
        return {"galaxies": gal_p, "gas": S.DpmParams(), "agn": S.AgnParams(),
                "matter": {"split": S.BaryonSplit.from_hot(
                    PLANCK18.Omega_b / PLANCK18.Omega_m,
                    jnp.full(field.n_m, 0.1), f_star_cen=f_cen)}}

    field = make_field(PLANCK18, flavour, pk, z=Z)
    return flavour, pk, sectors, gal_p, params_for, field


def compute(flavour_name: str) -> dict:
    """Every golden array of one flavour, as ``name -> numpy array``."""
    import jax
    import jax.numpy as jnp
    import ggah_mod.observables as OB
    import ggah_mod.spectra as SP
    from ggah_mod.cosmology import PLANCK18
    from ggah_mod.halos.field import make_fields

    flavour, pk, sectors, gal_p, params_for, field = _setup(flavour_name)
    options = SP.PkOptions.from_backend(flavour)
    params = params_for(field)
    k = np.asarray(field.k)
    out = {}

    p_gg = SP.spectrum(field, "galaxies", "galaxies", sectors, params, options=options)
    p_gm = SP.spectrum(field, "galaxies", "matter", sectors, params, options=options)
    out["pk_gg"] = p_gg.total
    out["pk_gm"] = p_gm.total
    out["xi_gg"] = OB.xi(RP, (k, p_gg.total), backend=flavour)
    for pm in PI_MAX:
        out[f"wp_gg_{int(pm)}"] = OB.wp(RP, (k, p_gg.total), pi_max=pm, backend=flavour)
    out["sigma_gm"] = OB.sigma(RP, (k, p_gm.total), PLANCK18, backend=flavour)
    out["ds_gm"] = OB.delta_sigma(RP, (k, p_gm.total), PLANCK18, backend=flavour)
    out["ds_gm_abel"] = OB.delta_sigma_via_abel(RP, (k, p_gm.total), PLANCK18,
                                                backend=flavour)

    # The angular statistics, on a grid of their own.
    z, chi = OB.limber_grid(PLANCK18, z_max=1.5, n=12, backend=flavour)
    fields = make_fields(PLANCK18, flavour, pk, z)
    stack = {}
    for pair in (("galaxies", "galaxies"), ("galaxies", "matter"),
                 ("galaxies", "pressure")):
        rows = []
        for f in fields:
            rows.append(SP.spectrum(f, *pair, sectors, params_for(f),
                                    options=options).total)
        stack[pair] = jnp.stack(rows)
    nz = jnp.exp(-0.5 * ((z - 0.5) / 0.15) ** 2)
    nz_src = jnp.exp(-0.5 * ((z - 1.0) / 0.25) ** 2)
    counts = OB.number_counts(z, chi, nz)
    shear = OB.lensing_efficiency(z, chi, nz_src, PLANCK18)
    cmbk = OB.cmb_lensing(z, chi, PLANCK18)
    tsz = OB.thermal_sz(z, chi)
    beam = OB.king(ELL, 8.64, 1.5)
    out["cl_gg"] = OB.c_ell(ELL, k, stack[("galaxies", "galaxies")], counts, counts)
    out["cl_gk"] = OB.c_ell(ELL, k, stack[("galaxies", "matter")], counts, shear)
    out["cl_gkcmb"] = OB.c_ell(ELL, k, stack[("galaxies", "matter")], counts, cmbk)
    out["cl_gy"] = OB.c_ell(ELL, k, stack[("galaxies", "pressure")], counts, tsz,
                            beam_b=beam)
    ell_w = np.asarray(OB.spec.DEFAULT_WTHETA_ELL)
    cl_w = OB.c_ell(ell_w, k, stack[("galaxies", "galaxies")], counts, counts)
    out["wtheta_gg"] = OB.w_theta(THETA, cl_w, ell_w, backend=flavour)

    # Two specifications through make_model.
    kernels = {"counts": counts, "tsz": tsz, "shear": shear}
    spec_a = OB.ObservableSpec((
        OB.Wp("wp_gg", "galaxies", "galaxies", RP[::3], pi_max=60.0, z=Z),
        OB.DeltaSigma("ds_gm", "galaxies", "matter", RP[::4], z=Z),
        OB.Cl("cl_gy", "galaxies", "pressure", ELL[::3], kernel_a="counts",
              kernel_b="tsz", beam_b="erosita"),
    ))
    spec_b = OB.ObservableSpec((
        OB.Xi("xi_gg", "galaxies", "galaxies", RP[::3], z=0.5),
        OB.WTheta("w_gg", "galaxies", "galaxies", THETA[::2],
                  kernel_a="counts", kernel_b="counts"),
        OB.Cl("cl_gk", "galaxies", "matter", ELL[::3], kernel_a="counts",
              kernel_b="shear"),
    ))
    field_params = params_for(field)
    for tag, spec in (("a", spec_a), ("b", spec_b)):
        model = OB.make_model(
            spec, fields_at=lambda zz: make_fields(PLANCK18, flavour, pk, zz),
            sectors=sectors, kernels=kernels,
            beams={"erosita": lambda ell: OB.king(ell, 8.64, 1.5)},
            cosmo=PLANCK18, backend=flavour, z_proj=z, k=k)
        _, vec = model(field_params)
        out[f"model_{tag}"] = vec
        if tag == "a" and flavour_name == "DIFFERENTIABLE":
            def of(lg_m1h, model=model):
                p = dict(field_params)
                p["galaxies"] = dict(gal_p) | {"lg_m1h": lg_m1h}
                return model(p)[1]
            out["model_a_dlgm1h"] = jax.jacfwd(of)(jnp.asarray(gal_p["lg_m1h"]))

    return {name: np.asarray(v) for name, v in out.items()}
