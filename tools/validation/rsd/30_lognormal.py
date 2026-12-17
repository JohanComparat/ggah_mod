r"""Lognormal galaxy mocks with linear velocities, against the Kaiser :math:`w_p`.

The galaxy density is lognormal with the real-space correlation
:math:`\xi_g = b^2\xi_{\rm L}` (the Gaussian field has
:math:`\xi_G = \ln(1+\xi_g)`), sampled by Poisson at :math:`\bar n`, and each
galaxy moves along the line of sight by :math:`f\Psi_z`, with
:math:`\Psi(\mathbf k) = i\mathbf k\,\delta_{\rm L}(\mathbf k)/k^2` the
linear displacement of the matter field that shares the Gaussian field's
phases (Agrawal et al. 2017).  :math:`w_p` is measured in real and in
redshift space in the same realisation, so their ratio carries little cosmic
variance, and compared with :func:`~ggah_mod.observables.wp` with
``rsd="vdb13"`` on the mock's own input spectrum, smoothed by the
nearest-grid-point window.

    PYTHONPATH=<worktree> python tools/validation/rsd/30_lognormal.py [--seeds 4]
"""
import argparse
import json
import pathlib

import jax
jax.config.update("jax_enable_x64", True)

import warnings                                                 # noqa: E402
import numpy as np                                              # noqa: E402
import jax.numpy as jnp                                         # noqa: E402
from Corrfunc.theory import DDrppi                              # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[3]
import ggah_mod                                                 # noqa: E402
warnings.filterwarnings("ignore", category=ggah_mod.WorkInProgressWarning)
import ggah_mod.observables as OB                               # noqa: E402
from ggah_mod import ACCURATE                                   # noqa: E402
from ggah_mod.cosmology import PLANCK18, make_pk                # noqa: E402
from ggah_mod.cosmology.growth import growth_rate               # noqa: E402
from ggah_mod.spectra.redshift_space import RedshiftSpaceTerms  # noqa: E402

L, N, Z, B, NBAR = 1000.0, 256, 0.5, 1.5, 1.0e-3
RP_EDGES = np.logspace(np.log10(5.0), np.log10(50.0), 11)
PI_MAX = (40, 60, 100)


def spectra():
    pk = make_pk("emu_pk")
    k = np.logspace(-4, 2, 4096)
    p_lin = np.asarray(pk.pk_cb(k, Z, PLANCK18))
    f = float(growth_rate(Z, PLANCK18, pk, variant="cold"))
    return k, p_lin, f


def gaussian_spectrum(k, p_g):
    """:math:`P_G` from :math:`\\xi_G = \\ln(1+\\xi_g)`, through the transforms."""
    from ggah_mod.observables.transforms import pk_to_xi
    r = np.logspace(-2, 3.5, 4096)
    xi_g = np.asarray(pk_to_xi(r, k, p_g, backend=ACCURATE))
    xi_G = np.log1p(np.maximum(xi_g, -0.999))
    # back to P(k) by the inverse transform: P = 4 pi int r^2 xi j0(kr) dr
    kr = k[:, None] * r[None, :]
    j0 = np.sinc(kr / np.pi)
    integrand = r[None, :] ** 3 * xi_G[None, :] * j0
    return 4 * np.pi * np.trapezoid(integrand, np.log(r), axis=1)


def realisation(seed, k_tab, p_g, p_G, p_lin, f):
    rng = np.random.default_rng(seed)
    kf = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    kz = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
    kx, ky, kzz = np.meshgrid(kf, kf, kz, indexing="ij")
    kk = np.sqrt(kx ** 2 + ky ** 2 + kzz ** 2)
    kk[0, 0, 0] = 1.0
    pG = np.interp(np.log(kk), np.log(k_tab), np.maximum(p_G, 0.0))
    pL = np.exp(np.interp(np.log(kk), np.log(k_tab), np.log(p_lin)))
    white = np.fft.rfftn(rng.standard_normal((N, N, N)))
    vol = L ** 3
    dG = white * np.sqrt(pG / vol) * (N ** 3 / np.sqrt(N ** 3))
    dG[0, 0, 0] = 0.0
    dL = white * np.sqrt(pL / vol) * (N ** 3 / np.sqrt(N ** 3))
    dL[0, 0, 0] = 0.0
    psi_z = np.fft.irfftn(1j * kzz / kk ** 2 * dL, s=(N, N, N))
    g = np.fft.irfftn(dG, s=(N, N, N))
    rho = np.exp(g - g.var() / 2.0)
    mean = NBAR * (L / N) ** 3 * rho
    counts = rng.poisson(mean)
    idx = np.repeat(np.arange(N ** 3), counts.ravel())
    ix, iy, iz = np.unravel_index(idx, (N, N, N))
    cell = L / N
    x = (ix + rng.uniform(size=idx.size)) * cell
    y = (iy + rng.uniform(size=idx.size)) * cell
    z = (iz + rng.uniform(size=idx.size)) * cell
    zs = np.mod(z + f * psi_z.ravel()[idx], L)
    return x, y, z, zs


def wp_of(x, y, z, threads=24):
    n = x.size
    res = DDrppi(1, threads, max(PI_MAX), RP_EDGES, x, y, z, periodic=True, boxsize=L)
    dd = res["npairs"].astype(float).reshape(RP_EDGES.size - 1, max(PI_MAX))
    rr = n * (n - 1) / L ** 3 * np.pi * (RP_EDGES[1:] ** 2 - RP_EDGES[:-1] ** 2)[:, None] * 2.0
    xi = dd / rr - 1.0
    return {pm: 2.0 * xi[:, :pm].sum(axis=1) for pm in PI_MAX}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    args = ap.parse_args()
    k, p_lin, f = spectra()
    p_g = B * B * p_lin
    p_G = gaussian_spectrum(k, p_g)
    ratios = {pm: [] for pm in PI_MAX}
    for seed in range(args.seeds):
        x, y, z, zs = realisation(seed, k, p_g, p_G, p_lin, f)
        wr, ws = wp_of(x, y, z), wp_of(x, y, zs)
        for pm in PI_MAX:
            ratios[pm].append(ws[pm] / wr[pm])
        print(f"seed {seed}: {x.size} galaxies", flush=True)
    rp = np.sqrt(RP_EDGES[:-1] * RP_EDGES[1:])
    cell = L / N
    window = np.sinc(k * cell / (2 * np.pi)) ** 2      # NGP, isotropic approximation
    terms = RedshiftSpaceTerms(f=jnp.asarray(f), bias_a=jnp.asarray(B),
                               bias_b=jnp.asarray(B), model="vdb13")
    out = {"rp": rp.tolist(), "f": f, "b": B, "z": Z, "nbar": NBAR, "L": L, "N": N}
    for pm in PI_MAX:
        mock = np.array(ratios[pm])
        model = (np.asarray(OB.wp(rp, (k, p_g * window), pi_max=pm, rsd=terms,
                                  backend=ACCURATE))
                 / np.asarray(OB.wp(rp, (k, p_g * window), pi_max=pm, backend=ACCURATE)))
        out[f"pi{pm}"] = {"mock_mean": mock.mean(0).tolist(),
                          "mock_err": (mock.std(0, ddof=1) / np.sqrt(len(mock))).tolist(),
                          "model": model.tolist()}
        print(f"pi_max={pm}: rp", np.round(rp, 1))
        print("  mock ", np.round(mock.mean(0), 4), "+-", np.round(mock.std(0, ddof=1) / np.sqrt(len(mock)), 4))
        print("  model", np.round(model, 4), flush=True)
    dest = HERE / "tools" / "validation" / "rsd" / "results"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "lognormal.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
