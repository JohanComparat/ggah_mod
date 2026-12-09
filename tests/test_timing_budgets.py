r"""The cost of the 1.8.0 options, against the budgets agreed for them.

Each option is timed against the same statistic without it, in one process,
back to back, on ``DIFFERENTIABLE``: the jitted chain from the galaxy
parameters to the statistic through ``make_model``, the median of warm
evaluations.  The budgets are ratios: :math:`\times1.3` for ``vdb13``,
:math:`\times3` for ``halo``, :math:`\times5` for ``halo`` with the fingers
of God, and :math:`\times1.25` for the non-Limber correction on a 2031-like
band set.

Opt-in: ``GGAH_TIMING=1`` on an idle machine, without ``-n``.  Under the
suite's parallel workers the times measure the load, not the code.
``tools/validation/rsd/60_timing.py`` records the absolute times per host.
"""
import importlib.util
import os
import pathlib

import pytest

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(os.environ.get("GGAH_TIMING") != "1",
                                 reason="timing budgets need GGAH_TIMING=1 and "
                                        "an idle machine")]

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "tools" / "validation" / "rsd" / "60_timing.py"


@pytest.fixture(scope="module")
def timing():
    spec = importlib.util.spec_from_file_location("timing60", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import jax
    out = {}
    for name, model, gp in mod.cases("DIFFERENTIABLE", off_only=False):
        fwd = jax.jit(lambda a, model=model, gp=gp:
                      model({"galaxies": gp | {"alpha": a}})[1])
        out[name] = mod._time(fwd, 1.0, 10)[1]
    return mod.BUDGETS, out


@pytest.mark.parametrize("case", ["wp_vdb13", "wp_halo", "wp_halofog",
                                  "cl_nonlimber"])
def test_within_budget(timing, case):
    budgets, t = timing
    base = t["cl" if case.startswith("cl") else "wp"]
    assert t[case] / base <= budgets[case], (case, t[case] / base)
