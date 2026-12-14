r"""Compare the Uchuu-UniverseMachine measurements with the model predictions.

Reads ``measure_<sample>.npz`` and ``model_<sample>.npz`` and writes
``tools/validation/rsd/results/uchuu.json``: per sample and aperture, the
redshift-space excess :math:`w_p^s/w_p^r` of the mock (mean and spread of the
three lines of sight) and of the three models, the real-space :math:`w_p` of
both, and :math:`\xi_0`, :math:`\xi_2` of the mock in redshift space against the
models.
"""
import json
import os
import pathlib

import numpy as np

BASE = pathlib.Path(os.environ.get("GGAH_VALIDATION",
                                   pathlib.Path.home() / "data" / "ggah_mod_validation")) / "uchuu"
HERE = pathlib.Path(__file__).resolve().parents[3]
out = {}
for name in ("M10p5", "M11p0"):
    m = np.load(BASE / f"measure_{name}.npz")
    p = np.load(BASE / f"model_{name}.npz")
    rp = p["rp"]
    res = {"rp": rp.tolist(), "s": p["s"].tolist(), "hod": json.loads(str(p["hod"]))}
    print(f"== {name}  (n mock {int(m['n_full'])})")
    for pm in m["pi_max"]:
        pm = int(pm)
        r = np.array([m[f"wp_rsd_{pm}_{a}"] / m[f"wp_real_{pm}_{a}"] for a in "xyz"])
        mock = r.mean(0)
        err = r.std(0, ddof=1) / np.sqrt(3)
        row = {"mock": mock.tolist(), "mock_err": err.tolist()}
        for tag in ("vdb13", "halo", "halofog"):
            row[tag] = (p[f"wp_{tag}_{pm}"] / p[f"wp_real_{pm}"]).tolist()
        wr_mock = np.mean([m[f"wp_real_{pm}_{a}"] for a in "xyz"], axis=0)
        row["wp_real_mock"] = wr_mock.tolist()
        row["wp_real_model"] = p[f"wp_real_{pm}"].tolist()
        res[f"pi{pm}"] = row
        sel = rp > 0.3
        print(f" pi_max={pm}")
        print("   rp       ", np.round(rp[sel], 2))
        print("   mock     ", np.round(mock[sel], 3), "+-", np.round(err[sel].max(), 3))
        for tag in ("vdb13", "halo", "halofog"):
            print(f"   {tag:9s}", np.round(np.array(row[tag])[sel], 3))
        print("   real model/mock", np.round((p[f"wp_real_{pm}"] / wr_mock)[sel], 3))
    for ell in (0, 2):
        res[f"xi{ell}_mock"] = np.mean([m[f"xi{ell}_rsd_{a}"] for a in "xyz"], axis=0).tolist()
        for tag in ("vdb13", "halo", "halofog"):
            res[f"xi{ell}_{tag}"] = p[f"xi_ell_{tag}"][ell // 2].tolist()
    s = p["s"]
    print("  s      ", np.round(s, 1))
    print("  xi2 mock", np.round(res["xi2_mock"], 3))
    for tag in ("vdb13", "halo", "halofog"):
        print(f"  xi2 {tag:7s}", np.round(res[f"xi2_{tag}"], 3))
    out[name] = res
dest = HERE / "tools" / "validation" / "rsd" / "results"
dest.mkdir(parents=True, exist_ok=True)
(dest / "uchuu.json").write_text(json.dumps(out, indent=1))
