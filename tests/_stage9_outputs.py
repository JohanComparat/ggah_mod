"""The outputs that stage 9's null setting must leave unchanged.

``compute()`` evaluates the X-ray, mid-IR, optical and radio chains at their
defaults on one field (z = 0.3).  ``tests/goldens/stage9_null.npz`` holds the
same outputs from commit 33459cc, the last one before the host-dependent duty
cycles, with the radio outputs (``radio_*``) recomputed at 99c04be, when the jet
and core distributions began integrating their scatter over fixed grids (every
other output is still 33459cc's, bit for bit); ``tests/test_host_duty.py``
compares the two.  Not collected by pytest
(leading underscore).
"""
from __future__ import annotations

import pathlib

import jax.numpy as jnp
import numpy as np

GOLDEN = pathlib.Path(__file__).parent / "goldens" / "stage9_null.npz"


def setup():
    from ggah_mod import DIFFERENTIABLE
    from ggah_mod.cosmology import PLANCK18
    from ggah_mod.cosmology.power import make_pk
    from ggah_mod.halos.field import make_field
    from ggah_mod.sectors import (AgnSector, OpticalAgnSector, RadioSector,
                                  TorusSector)
    from ggah_mod.sectors.galaxies import GalaxySector
    field = make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=0.3)
    gal = GalaxySector("zumandelbaum15", backend=DIFFERENTIABLE)
    agn = AgnSector(gal, calibration="off")
    split = AgnSector(gal, calibration="off", obscuration="split")
    return field, {"galaxies": gal, "agn": agn, "split": split,
                   "radio": RadioSector(agn), "torus": TorusSector(agn),
                   "agn_optical": OpticalAgnSector(agn)}


def compute(field, s, ap=None, rp=None, gp=None) -> dict:
    from agn_pre137n import (agn_params_pre137n, obscuration_params_pre137n,
                             radio_params_pre137n, torus_params_pre137n)
    from ggah_mod.sectors import OpticalAgnParams
    from ggah_mod.sectors.galaxies import galaxy_defaults
    # the goldens of 33459cc were computed at the defaults before run 137n
    ap = agn_params_pre137n() if ap is None else ap
    rp = radio_params_pre137n() if rp is None else rp
    ob, tp = obscuration_params_pre137n(), torus_params_pre137n()
    gp = galaxy_defaults("zumandelbaum15") if gp is None else gp
    agn, split, radio = s["agn"], s["split"], s["radio"]
    torus, opt = s["torus"], s["agn_optical"]
    out = {}
    out["xlf_hard"] = agn.xlf(field, ap, gp)[1]
    out["xlf_soft_split"] = split.xlf(field, ap, gp, band="soft", obsc=ob)[1]
    out["xlf_aird15"] = split.xlf(field, ap, gp, observed="aird15", obsc=ob)[1]
    out["n_sat"] = agn.satellite_occupation(field, ap, gp)
    out["l_sat"] = agn.satellite_occupation(field, ap, gp, power=1)
    n_cen, lx_cen = agn.occupation(field, ap, gp)
    out["n_cen"], out["lx_cen"] = n_cen, lx_cen
    w = agn.weights(field, ap, gp)
    out["agn_w_point"], out["agn_self_pair"] = w.w_point, w.self_pair
    out["validity_n_agn"] = agn.validity_cost(field, ap, gp, quantity="n_agn")
    out["bhmf_active"] = split.active_bhmf(
        field, jnp.linspace(6.0, 10.0, 9), ap, gp, type1=False)
    out["wise_occ"] = torus.wise_occupation(field, ap, gp, tp, ob)
    out["lf_6um"] = torus.luminosity_function_6um(field, ap, gp, tp, ob)[1]
    oc, osat = opt.occupation(field, ap, gp, OpticalAgnParams(), ob,
                              m1450_max=-22.0)
    out["opt_n_cen"], out["opt_n_sat"] = oc, osat
    out["lf_1450"] = opt.luminosity_function_1450(field, ap, gp, None, ob)[1]
    out["radio_occ"] = radio.occupation(field, rp, ap, gp, 23.0)
    out["radio_occ_cen"] = radio.occupation(field, rp, ap, gp, 23.0,
                                            satellites=False)
    out["radio_pjet"] = radio.mean_jet_power(field, rp, ap, gp)
    out["radio_lf_jet"] = radio.luminosity_function(field, rp, ap, gp)
    out["radio_lf_total"] = radio.luminosity_function(field, rp, ap, gp,
                                                      component="total")
    return {k: np.asarray(v) for k, v in out.items()}


if __name__ == "__main__":                                # pragma: no cover
    field, s = setup()
    np.savez(GOLDEN, **compute(field, s))
    print("wrote", GOLDEN)
