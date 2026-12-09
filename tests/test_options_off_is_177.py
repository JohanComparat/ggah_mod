r"""With every 1.8.0 option off, the statistics are those of 1.7.7.

The redshift-space distortions of :math:`w_p` and :math:`\xi_\ell` and the
non-Limber term of :math:`C_\ell` are options, off by default.  This compares
the statistics they sit beside, computed by :mod:`golden_177` with the options
off, against the arrays 1.7.7 (8a3585e) produced, stored in
``tests/data/golden_177/``.

On the host and library versions that wrote the arrays the comparison is bit
for bit.  Elsewhere XLA may generate different CPU code, so the comparison is
to a relative :math:`10^{-10}`.
"""
import json
import pathlib

import numpy as np
import pytest

import golden_177 as G

pytestmark = pytest.mark.slow

DATA = pathlib.Path(__file__).parent / "data" / "golden_177"
META = json.loads((DATA / "meta.json").read_text())
SAME_HOST = all(META[key] == value for key, value in G.fingerprint().items())


@pytest.fixture(scope="module", params=G.FLAVOURS)
def flavour(request):
    stored = dict(np.load(DATA / f"{request.param.lower()}.npz"))
    return request.param, stored, G.compute(request.param)


def test_every_golden_is_recomputed(flavour):
    _, stored, now = flavour
    assert sorted(now) == sorted(stored)


def test_the_options_off_reproduce_177(flavour):
    name, stored, now = flavour
    for key, want in stored.items():
        got = now[key]
        assert got.shape == want.shape, (name, key)
        if SAME_HOST:
            assert np.array_equal(got, want), (
                name, key, float(np.max(np.abs(got / want - 1.0))))
        else:
            np.testing.assert_allclose(got, want, rtol=1e-10, atol=0.0,
                                       err_msg=f"{name}:{key}")


def test_the_goldens_were_written_by_177():
    assert META["version"] == "1.7.7"
    assert META["commit"].startswith("8a3585e")
