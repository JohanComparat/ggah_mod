r"""The fingers-of-God term against Monte Carlo pairs inside one halo.

Satellites are drawn from an NFW profile truncated at :math:`c\,r_s` around a
central at rest, and moved along the line of sight by a Gaussian of
dispersion :math:`s`.  The fraction of central--satellite pairs within an
aperture that the displacement removes, per bin of :math:`r_p`, is compared
with :math:`\Delta w_p / w_p^{1h}` from
:func:`~ggah_mod.observables.redshift_space._fog_wp_correction` for the same
profile.  The satellite--satellite pairs, which move by :math:`\sqrt2 s`, are
checked the same way.
"""
import math

import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod.backend import ACCURATE, DIFFERENTIABLE
from ggah_mod.halos.profiles import nfw_uk
from ggah_mod.observables import real_space as RS
from ggah_mod.observables import redshift_space as ZS
from ggah_mod.spectra.redshift_space import RedshiftSpaceTerms

pytestmark = pytest.mark.slow

R_S, C = 0.25, 6.0                      # a 1.5 Mpc/h halo
RP_EDGES = np.logspace(-1.3, np.log10(2.0), 9)
N_SAT = 4_000_000


def _sample_nfw(rng, n):
    """Radii from the truncated NFW profile, by inverting :math:`m(x)/m(c)`."""
    x = np.logspace(-6, np.log10(C), 20001)
    m = np.log1p(x) - x / (1 + x)
    u = rng.uniform(0, m[-1], n)
    r = np.interp(u, m, x) * R_S
    cos_t = rng.uniform(-1, 1, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    sin_t = np.sqrt(1 - cos_t ** 2)
    return r * sin_t * np.cos(phi), r * sin_t * np.sin(phi), r * cos_t


def _mc_fraction(rp, los, disp, pi_max):
    """Change in the pairs inside the aperture, per r_p bin, over the real ones."""
    real = np.histogram(rp[np.abs(los) < pi_max], RP_EDGES)[0].astype(float)
    moved = np.histogram(rp[np.abs(los + disp) < pi_max], RP_EDGES)[0].astype(float)
    return (moved - real) / real, real


def _model_fraction(pair, s, pi_max, flavour):
    k = np.logspace(-4, 4, 4096)
    uk = np.asarray(pair(k))
    terms = RedshiftSpaceTerms(f=jnp.asarray(0.0), bias_a=jnp.asarray(1.0),
                               bias_b=jnp.asarray(1.0), pair_pe=jnp.asarray(uk[:, None]),
                               sigma_pi=jnp.asarray([s]), model="halo", fog=True)
    rp = np.sqrt(RP_EDGES[:-1] * RP_EDGES[1:])
    # Bin averages, as the Monte Carlo counts are: on a fine grid, weighted by
    # the projected pair density.
    fine = np.logspace(np.log10(RP_EDGES[0]), np.log10(RP_EDGES[-1]), 400)
    delta = np.asarray(ZS._fog_wp_correction(jnp.asarray(fine), k, terms, pi_max,
                                             flavour.n_pi, flavour))
    real = np.asarray(RS.wp(fine, (k, uk), pi_max=pi_max, backend=flavour))
    out = []
    for lo, hi in zip(RP_EDGES[:-1], RP_EDGES[1:]):
        m = (fine >= lo) & (fine < hi)
        w = fine[m]
        out.append(np.trapezoid(delta[m] * w, w) / np.trapezoid(real[m] * w, w))
    return rp, np.array(out)


@pytest.fixture(scope="module")
def pairs():
    rng = np.random.default_rng(7)
    x, y, z = _sample_nfw(rng, N_SAT)
    x2, y2, z2 = _sample_nfw(rng, N_SAT)
    return {"cs": (np.hypot(x, y), z),
            "ss": (np.hypot(x - x2, y - y2), z - z2), "rng": rng}


@pytest.mark.parametrize("flavour", [ACCURATE, DIFFERENTIABLE], ids=lambda b: b.name)
@pytest.mark.parametrize("s, pi_max", [(3.0, 10.0), (6.0, 20.0), (10.0, 40.0)])
def test_central_satellite_pairs(pairs, flavour, s, pi_max):
    rp, los = pairs["cs"]
    disp = pairs["rng"].normal(0.0, s, rp.size)
    mc, n = _mc_fraction(rp, los, disp, pi_max)
    _, model = _model_fraction(lambda k: nfw_uk(jnp.asarray(k), jnp.asarray([R_S]),
                                                jnp.asarray([C]))[:, 0],
                               s, pi_max, flavour)
    sigma = np.sqrt(np.abs(mc) / n) + 1.0 / np.sqrt(n)   # Poisson on the moved pairs
    assert np.all(np.abs(model - mc) < 4.0 * sigma + 2e-3), (model, mc)


def test_satellite_pairs_move_by_root_two(pairs):
    """Two satellites, each with dispersion s, separate by sqrt(2) s."""
    rp, los = pairs["ss"]
    s, pi_max = 6.0, 20.0
    disp = pairs["rng"].normal(0.0, s * math.sqrt(2.0), rp.size)
    mc, n = _mc_fraction(rp, los, disp, pi_max)

    def ss(k):
        u = nfw_uk(jnp.asarray(k), jnp.asarray([R_S]), jnp.asarray([C]))[:, 0]
        return u * u

    _, model = _model_fraction(ss, s * math.sqrt(2.0), pi_max, DIFFERENTIABLE)
    sigma = np.sqrt(np.abs(mc) / n) + 1.0 / np.sqrt(n)
    assert np.all(np.abs(model - mc) < 4.0 * sigma + 2e-3), (model, mc)
