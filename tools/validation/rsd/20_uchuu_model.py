r"""Predict the Uchuu-UniverseMachine measurements of ``10_uchuu_measure.py``.

For each stellar-mass threshold: the occupation measured in the box
(:math:`\langle N_{\rm cen}\rangle` and :math:`\langle N_{\rm sat}\rangle` per
bin of host :math:`M_{\rm vir}`), the ``zheng07`` fit to it, and the
predictions of this package at the box's cosmology (Planck 2015, massless
neutrinos, :math:`\sigma_8 = 0.8159`, CLASS) and redshift (:math:`z = 0.2481`),
in the virial mass definition of the catalogue.  The predictions are
:math:`w_p` in real space and in redshift space (``vdb13``, ``halo``,
``halo`` with fingers of God at :math:`b_v = 1`) at every
:math:`\pi_{\max}` measured, and :math:`\xi_\ell`.

Output: ``$GGAH_VALIDATION/uchuu/model_<sample>.npz`` and a summary table.

    PYTHONPATH=<worktree> python tools/validation/rsd/20_uchuu_model.py
"""
import json
import os
import pathlib
import sys

import jax
jax.config.update("jax_enable_x64", True)

import warnings                                             # noqa: E402
import numpy as np                                          # noqa: E402
import jax.numpy as jnp                                     # noqa: E402
from scipy.optimize import least_squares                    # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
import ggah_mod                                             # noqa: E402
assert pathlib.Path(ggah_mod.__file__).resolve().is_relative_to(ROOT), ggah_mod.__file__
warnings.filterwarnings("ignore", category=ggah_mod.WorkInProgressWarning)
import ggah_mod.observables as OB                           # noqa: E402
import ggah_mod.sectors as S                                # noqa: E402
import ggah_mod.spectra as SP                               # noqa: E402
from ggah_mod import ACCURATE                               # noqa: E402
from ggah_mod.cosmology import Cosmology, make_pk           # noqa: E402
from ggah_mod.cosmology.amplitude import sigma_tophat       # noqa: E402
from ggah_mod.cosmology.growth import growth_rate           # noqa: E402
from ggah_mod.halos.field import make_field                 # noqa: E402
from ggah_mod.sectors.kinematics import KinematicsParams    # noqa: E402
from ggah_mod.sectors.occupation import n_cen_zheng07, n_sat_zheng07  # noqa: E402

BASE = pathlib.Path(os.environ.get("GGAH_VALIDATION",
                                   pathlib.Path.home() / "data" / "ggah_mod_validation")) / "uchuu"
SAMPLES = {"M10p5": 10 ** 10.5, "M11p0": 10 ** 11.0}


def measured_occupation(d, sm_min):
    edges = d["mvir_edges"]
    n_halo = d["n_halo"].astype(float)
    sel = d["sm"] > sm_min
    cen = sel & (d["upid"] == -1)
    sat = sel & (d["upid"] != -1) & np.isfinite(d["host_mvir"])
    n_c = np.histogram(d["mvir"][cen], edges)[0].astype(float)
    n_s = np.histogram(d["host_mvir"][sat], edges)[0].astype(float)
    mid = 0.5 * (np.log10(edges[:-1]) + np.log10(edges[1:]))
    ok = n_halo > 50
    return mid[ok], n_c[ok] / n_halo[ok], n_s[ok] / n_halo[ok], n_halo[ok], \
        int(sel.sum())


def fit_zheng07(lm, nc, ns, nh):
    def resid(p):
        lmin, sig, lm0, lm1, alpha = p
        mc = np.asarray(n_cen_zheng07(lm, lmin, sig))
        ms = np.asarray(n_sat_zheng07(lm, lmin, sig, lm0, lm1, alpha))
        ec = np.sqrt(np.maximum(nc, 1.0 / nh) / nh) + 0.01 * nc
        es = np.sqrt(np.maximum(ns, 1.0 / nh) / nh) + 0.01 * ns
        return np.concatenate([(mc - nc) / ec, (ms - ns) / es])
    p0 = [12.0, 0.3, 12.0, 13.2, 1.0]
    res = least_squares(resid, p0, bounds=([10.5, 0.01, 9.0, 11.0, 0.3],
                                           [15.0, 1.5, 15.0, 16.0, 2.0]))
    keys = ("log10mmin", "sigma_logm", "log10m0", "log10m1", "alpha")
    return dict(zip(keys, (float(v) for v in res.x))), float(np.sum(res.fun ** 2))


def main():
    d = np.load(BASE / "um_z0p25_sm1e10.npz")
    a = float(d["attr_ascale"])
    z = 1.0 / a - 1.0
    cosmo = Cosmology(Omega_m=float(d["attr_Omega0"]), Omega_b=float(d["attr_OmegaBaryon"]),
                      h=float(d["attr_Hubble"]), n_s=float(d["attr_PrimodialIndex"]),
                      ln10A_s=3.044, sum_mnu=0.0)
    pk = make_pk("class")
    kk = np.logspace(-4, 2, 2048)
    s8 = float(sigma_tophat(jnp.asarray(pk.pk(kk, 0.0, cosmo)), kk, 8.0))
    cosmo = cosmo.replace(ln10A_s=3.044 + 2.0 * np.log(float(d["attr_Sigma8"]) / s8))
    field = make_field(cosmo, ACCURATE, pk, z=z, mdef="vir")
    k = np.asarray(field.k)
    f = float(growth_rate(z, cosmo, pk, variant="cold"))
    summary = {"z": z, "f": f, "cosmo": str(cosmo)}
    for name, sm_min in SAMPLES.items():
        meas = np.load(BASE / f"measure_{name}.npz")
        lm, nc, ns, nh, n_gal = measured_occupation(d, sm_min)
        hod, chi2 = fit_zheng07(lm, nc, ns, nh)
        gal = S.GalaxySector("zheng07", backend=ACCURATE)
        sectors, params = {"galaxies": gal}, {"galaxies": hod}
        p = SP.spectrum(field, "galaxies", "galaxies", sectors, params)
        rp = np.sqrt(meas["rp_edges"][:-1] * meas["rp_edges"][1:])
        s = np.sqrt(meas["s_edges"][:-1] * meas["s_edges"][1:])
        out = {"rp": rp, "s": s, "lm": lm, "nc": nc, "ns": ns,
               "hod": json.dumps(hod)}
        terms = {
            "vdb13": SP.redshift_space_terms(field, "galaxies", "galaxies", sectors,
                                             params, f=f, model="vdb13"),
            "halo": SP.redshift_space_terms(field, "galaxies", "galaxies", sectors,
                                            params, f=f, model="halo"),
            "halofog": SP.redshift_space_terms(field, "galaxies", "galaxies", sectors,
                                               params, f=f, model="halo", fog=True,
                                               kinematics=KinematicsParams(b_v=1.0)),
        }
        for pm in meas["pi_max"]:
            pm = int(pm)
            out[f"wp_real_{pm}"] = np.asarray(OB.wp(rp, (k, p.total), pi_max=pm,
                                                    backend=ACCURATE))
            for tag, t in terms.items():
                out[f"wp_{tag}_{pm}"] = np.asarray(OB.wp(rp, (k, p.total), pi_max=pm,
                                                         rsd=t, backend=ACCURATE))
        out["xi_real"] = np.asarray(OB.xi(s, (k, p.total), backend=ACCURATE))
        for tag, t in terms.items():
            out[f"xi_ell_{tag}"] = np.asarray(OB.xi_multipoles(
                s, (k, p.total), t, ells=(0, 2, 4), backend=ACCURATE))
        np.savez(BASE / f"model_{name}.npz", **out)
        bias = float(SP.large_scale_bias(field, "galaxies", sectors, params))
        n_bar = float(gal.number_density(field, hod)) if hasattr(gal, "number_density") else None
        summary[name] = {"hod": hod, "chi2_occupation": chi2, "bias": bias,
                         "n_gal_mock": n_gal / float(meas["box"]) ** 3,
                         "n_gal_model": n_bar}
        print(name, json.dumps(summary[name]), flush=True)
    (BASE / "model_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
