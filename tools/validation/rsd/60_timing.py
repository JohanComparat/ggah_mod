r"""Time the 1.8.0 options against the real-space and Limber predictions.

Every case is the jitted chain from the galaxy parameters to the statistic,
through :func:`~ggah_mod.observables.spec.make_model` on a fixed field, the way
a fit evaluates it.  For each: the compile time, the median of ``--repeat``
warm evaluations (``block_until_ready``), and the median warm ``jax.jacfwd``
in one parameter.  Run on an idle machine.

Output: ``tools/validation/rsd/results/timing.<host>.json``, and the ratios
the budgets are stated in.

    PYTHONPATH=<worktree> python tools/validation/rsd/60_timing.py [--off-only]
"""
import argparse
import json
import pathlib
import platform
import socket
import statistics
import subprocess
import time

import jax
jax.config.update("jax_enable_x64", True)

import warnings                                     # noqa: E402
import numpy as np                                  # noqa: E402
import jax.numpy as jnp                             # noqa: E402

import os                                           # noqa: E402
HERE = pathlib.Path(__file__).resolve().parents[3]
#: The tree being timed; GGAH_TREE times another checkout (the 1.7.7 baseline)
#: with this script.
ROOT = pathlib.Path(os.environ.get("GGAH_TREE", HERE)).resolve()
import ggah_mod                                     # noqa: E402
assert pathlib.Path(ggah_mod.__file__).resolve().is_relative_to(ROOT), ggah_mod.__file__
warnings.filterwarnings("ignore", category=ggah_mod.WorkInProgressWarning)
warnings.filterwarnings("ignore", category=UserWarning)
import ggah_mod.observables as OB                   # noqa: E402
import ggah_mod.sectors as S                        # noqa: E402
from ggah_mod.cosmology import PLANCK18, make_pk    # noqa: E402
from ggah_mod.cosmology.growth import growth_rate   # noqa: E402
from ggah_mod.halos.field import make_field, make_fields  # noqa: E402

#: The budgets, as ratios to the case without options.
BUDGETS = {"wp_vdb13": 1.3, "wp_halo": 3.0, "wp_halofog": 5.0,
           "cl_nonlimber": 1.25}

#: The 2031-like band centres: 24 logarithmic bands of 20 < ell < 1e4.
EDGES = np.geomspace(20.0, 1.0e4, 25)
ELL_2031 = np.sqrt(EDGES[:-1] * EDGES[1:])


def _time(fn, arg, repeat):
    t0 = time.perf_counter()
    jax.block_until_ready(fn(arg))
    compile_s = time.perf_counter() - t0
    runs = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(arg))
        runs.append(time.perf_counter() - t0)
    return compile_s, statistics.median(runs)


def cases(flavour_name, off_only):
    flavour = getattr(ggah_mod, flavour_name)
    pk = make_pk("emu_pk")
    field = make_field(PLANCK18, flavour, pk, z=0.25)
    k = np.asarray(field.k)
    gal = S.GalaxySector("zheng07", backend=flavour)
    gp = S.galaxy_defaults("zheng07")
    sectors = {"galaxies": gal}
    z, chi = OB.limber_grid(PLANCK18, z_max=1.0, n=flavour.n_z_proj, backend=flavour)
    counts = OB.number_counts(z, chi, jnp.exp(-0.5 * ((z - 0.35) / 0.05) ** 2))
    rp = np.logspace(-1.5, 1.6, 20)

    def gr(zz, c):
        return growth_rate(np.asarray(zz), c, pk, variant="cold")

    specs = {
        "wp": (OB.Wp("s", "galaxies", "galaxies", rp, pi_max=40.0, z=0.25), False),
        "cl": (OB.Cl("s", "galaxies", "galaxies", ELL_2031, kernel_a="c",
                     kernel_b="c"), False),
    }
    if not off_only:
        specs.update({
            "wp_vdb13": (OB.Wp("s", "galaxies", "galaxies", rp, pi_max=40.0,
                               z=0.25, rsd="vdb13"), True),
            "wp_halo": (OB.Wp("s", "galaxies", "galaxies", rp, pi_max=40.0,
                              z=0.25, rsd="halo"), True),
            "wp_halofog": (OB.Wp("s", "galaxies", "galaxies", rp, pi_max=40.0,
                                 z=0.25, rsd="halo", fog=True), True),
            "xi2_halo": (OB.XiMultipole("s", "galaxies", "galaxies", rp[8:], z=0.25,
                                        ell=2, rsd="halo"), True),
            "cl_nonlimber": (OB.Cl("s", "galaxies", "galaxies", ELL_2031,
                                   kernel_a="c", kernel_b="c", non_limber=True,
                                   rsd="kaiser"), True),
        })
    for name, (stat, needs_f) in specs.items():
        model = OB.make_model(
            OB.ObservableSpec((stat,)),
            fields_at=lambda zz: make_fields(PLANCK18, flavour, pk, zz),
            sectors=sectors, kernels={"c": counts}, cosmo=PLANCK18,
            backend=flavour, z_proj=np.asarray(z), k=k,
            **({"growth_rate": gr} if needs_f else {}))
        yield name, model, gp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--off-only", action="store_true")
    args = ap.parse_args()
    out = {"host": socket.gethostname(), "machine": platform.machine(),
           "jax": jax.__version__,
           "commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                    capture_output=True, text=True).stdout.strip(),
           "dirty": bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain",
                                         "ggah_mod"], capture_output=True,
                                        text=True).stdout.strip()),
           "cases": {}}
    for flavour in ("DIFFERENTIABLE", "ACCURATE"):
        res = {}
        for name, model, gp in cases(flavour, args.off_only):
            fwd = jax.jit(lambda a, model=model, gp=gp:
                          model({"galaxies": gp | {"alpha": a}})[1])
            jac = jax.jit(jax.jacfwd(lambda a, model=model, gp=gp:
                                     model({"galaxies": gp | {"alpha": a}})[1]))
            c_f, t_f = _time(fwd, 1.0, args.repeat)
            c_j, t_j = _time(jac, 1.0, max(3, args.repeat // 4))
            res[name] = {"compile_s": c_f, "eval_s": t_f, "jac_compile_s": c_j,
                         "jac_s": t_j}
            print(f"{flavour:15s} {name:13s} compile {c_f:7.2f} s  eval "
                  f"{1e3 * t_f:8.2f} ms  jac {1e3 * t_j:8.2f} ms", flush=True)
        ratios = {}
        for name, budget in BUDGETS.items():
            if name in res:
                base = res["cl" if name.startswith("cl") else "wp"]
                ratios[name] = {"eval": res[name]["eval_s"] / base["eval_s"],
                                "jac": res[name]["jac_s"] / base["jac_s"],
                                "budget": budget}
        out["cases"][flavour] = {"timings": res, "ratios": ratios}
        for name, r in ratios.items():
            flag = "ok" if r["eval"] <= r["budget"] else "OVER"
            print(f"{flavour:15s} {name:13s} x{r['eval']:.2f} (jac x{r['jac']:.2f}) "
                  f"budget x{r['budget']}  {flag}", flush=True)
    dest = HERE / "tools" / "validation" / "rsd" / "results"
    dest.mkdir(parents=True, exist_ok=True)
    tag = ("off" if args.off_only else "all") + ("" if ROOT == HERE else "_" + ROOT.name)
    (dest / f"timing_{tag}.{out['host']}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
