r"""Measure :math:`w_p` and :math:`\xi_\ell` of Uchuu-UniverseMachine samples,
in real and in redshift space.

For each stellar-mass threshold, on a random subsample, along each of the three
axes as the line of sight: :math:`w_p(r_p)` at :math:`\pi_{\max} = 20, 40, 60,
100` Mpc/h from Corrfunc ``DDrppi``, and :math:`\xi_0, \xi_2, \xi_4` from
``DDsmu``, with analytic random pairs in the periodic box.  The redshift-space
position along the line of sight is
:math:`x + v(1+z)/100E(z)` [Mpc/h], with :math:`v` the physical peculiar
velocity in km/s.

Output: ``$GGAH_VALIDATION/uchuu/measure_<sample>.npz``.

    python tools/validation/rsd/10_uchuu_measure.py [--nmax 4000000] [--threads 24]
"""
import argparse
import os
import pathlib
import time

import numpy as np
from Corrfunc.theory import DDrppi, DDsmu

BASE = pathlib.Path(os.environ.get("GGAH_VALIDATION",
                                   pathlib.Path.home() / "data" / "ggah_mod_validation")) / "uchuu"
SAMPLES = {"M10p5": 10 ** 10.5, "M11p0": 10 ** 11.0}
PI_MAX = (20, 40, 60, 100)
RP_EDGES = np.logspace(np.log10(0.05), np.log10(50.0), 22)
S_EDGES = np.logspace(np.log10(0.5), np.log10(60.0), 22)
N_MU = 40


def los_shift(cat, axis, a, om):
    z = 1.0 / a - 1.0
    e = np.sqrt(om * (1 + z) ** 3 + (1 - om))
    return cat["v" + axis] * (1.0 + z) / (100.0 * e)


def wp_from_counts(dd, n, box):
    rp1, rp2 = RP_EDGES[:-1], RP_EDGES[1:]
    npi = dd.size // rp1.size
    dd = dd.reshape(rp1.size, npi)
    rr = n * (n - 1) / box ** 3 * np.pi * (rp2 ** 2 - rp1 ** 2)[:, None] * 2.0
    xi = dd / rr - 1.0
    return {pm: 2.0 * np.sum(xi[:, :pm], axis=1) for pm in PI_MAX}


def xi_ell_from_counts(dd, n, box):
    s1, s2 = S_EDGES[:-1], S_EDGES[1:]
    dd = dd.reshape(s1.size, N_MU)
    dmu = 1.0 / N_MU
    rr = n * (n - 1) / box ** 3 * 4.0 / 3.0 * np.pi * (s2 ** 3 - s1 ** 3)[:, None] * dmu
    xi = dd / rr - 1.0
    mu = (np.arange(N_MU) + 0.5) * dmu
    leg = {0: np.ones_like(mu), 2: 0.5 * (3 * mu ** 2 - 1),
           4: (35 * mu ** 4 - 30 * mu ** 2 + 3) / 8}
    return {ell: (2 * ell + 1) * np.sum(xi * leg[ell], axis=1) * dmu for ell in leg}


def measure(pos, n, box, threads):
    x, y, z = (np.ascontiguousarray(p, dtype=np.float64) for p in pos)
    rp = DDrppi(1, threads, max(PI_MAX), RP_EDGES, x, y, z, periodic=True,
                boxsize=box)
    sm = DDsmu(1, threads, S_EDGES, 1.0, N_MU, x, y, z, periodic=True,
               boxsize=box)
    return (wp_from_counts(rp["npairs"].astype(float), n, box),
            xi_ell_from_counts(sm["npairs"].astype(float), n, box))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nmax", type=int, default=4_000_000)
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()
    d = np.load(BASE / "um_z0p25_sm1e10.npz")
    box, a, om = float(d["attr_Boxsize"]), float(d["attr_ascale"]), float(d["attr_Omega0"])
    cat_all = {k: d[k] for k in ("x", "y", "z", "vx", "vy", "vz", "sm")}
    rng = np.random.default_rng(20261209)
    for name, sm_min in SAMPLES.items():
        sel = np.flatnonzero(cat_all["sm"] > sm_min)
        n_full = sel.size
        if sel.size > args.nmax:
            sel = rng.choice(sel, args.nmax, replace=False)
        cat = {k: v[sel] for k, v in cat_all.items()}
        n = sel.size
        out = {"n_full": n_full, "n": n, "box": box, "rp_edges": RP_EDGES,
               "s_edges": S_EDGES, "pi_max": np.array(PI_MAX)}
        for axis in "xyz":
            t0 = time.time()
            # Corrfunc measures pi (and mu) along its third coordinate, so the
            # line of sight goes last.
            others = [c for c in "xyz" if c != axis]
            pos = [cat[others[0]], cat[others[1]], cat[axis]]
            wr, xr = measure(pos, n, box, args.threads)
            pos[2] = np.mod(pos[2] + los_shift(cat, axis, a, om), box)
            ws, xs = measure(pos, n, box, args.threads)
            for pm in PI_MAX:
                out[f"wp_real_{pm}_{axis}"] = wr[pm]
                out[f"wp_rsd_{pm}_{axis}"] = ws[pm]
            for ell in (0, 2, 4):
                out[f"xi{ell}_real_{axis}"] = xr[ell]
                out[f"xi{ell}_rsd_{axis}"] = xs[ell]
            print(f"{name} los={axis} n={n} {time.time() - t0:.0f} s", flush=True)
        np.savez(BASE / f"measure_{name}.npz", **out)
        print("written", BASE / f"measure_{name}.npz", flush=True)


if __name__ == "__main__":
    main()
