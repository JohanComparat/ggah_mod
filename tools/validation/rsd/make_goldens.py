r"""Write the 1.7.7 golden arrays that ``tests/test_options_off_is_177.py`` reads.

Run once, on the commit the goldens describe (1.7.7, 8a3585e), before any 1.8.0
option exists::

    PYTHONPATH=<worktree> python tools/validation/rsd/make_goldens.py

Regenerating them later turns the test into a comparison of the code with
itself, so it needs a reason recorded in the commit that does it.
"""
import json
import pathlib
import subprocess
import sys

import jax
jax.config.update("jax_enable_x64", True)

import warnings                                     # noqa: E402
import numpy as np                                  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))
import ggah_mod                                     # noqa: E402
warnings.filterwarnings("ignore", category=ggah_mod.WorkInProgressWarning)
import golden_177 as G                              # noqa: E402

assert pathlib.Path(ggah_mod.__file__).resolve().is_relative_to(ROOT), \
    f"imported {ggah_mod.__file__}, not the tree at {ROOT}"

OUT = ROOT / "tests" / "data" / "golden_177"
OUT.mkdir(parents=True, exist_ok=True)
commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                        capture_output=True, text=True).stdout.strip()
for name in G.FLAVOURS:
    arrays = G.compute(name)
    np.savez_compressed(OUT / f"{name.lower()}.npz", **arrays)
    print(name, len(arrays), "arrays")
meta = {"commit": commit, "version": ggah_mod.__version__, **G.fingerprint()}
(OUT / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
print(meta)
