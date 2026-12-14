r"""Reproduce published redshift-space and non-Limber numbers.

1. van den Bosch et al. (2013, Fig. 5, middle panel): the correction factor
   :math:`f_{\rm corr} = w_p^s/w_p^r` at :math:`r_{\max} = 40` Mpc/h for mock
   galaxies of :math:`-21.0 < {}^{0.1}M_r - 5\log h < -19.5` in the L1000W box
   (z = 0; :math:`\Omega_m = 0.27`, :math:`\Omega_b = 0.044`, h = 0.7,
   :math:`n_s = 0.95`, :math:`\sigma_8 = 0.79`; their Sect. 4.1), in haloes of
   :math:`10^{13}`--:math:`10^{14.5}\,h^{-1}M_\odot` only (their Sect. 4.5).
   The points are digitised from the figure rendered at 300 dpi, to
   :math:`\pm0.004`.  We model the sample with centrals in every halo of that
   range and satellites :math:`\propto M/M_1`, and report :math:`f_{\rm corr}`
   for ``vdb13`` and ``halo`` at three satellite fractions.
2. Fang et al. (2020, Sect. 2.2.1 and Fig. 1): the Limber approximation of the
   density term misses the :math:`C_\ell` of the five LSST Y1 lens bins by
   about one per cent up to :math:`\ell = 50`.  We compute the same ratio for
   the LSST Y1 lens bins of the LSST DESC Science Requirements Document
   (Smail :math:`n(z)` with :math:`z_0 = 0.26`, :math:`\alpha = 0.94`, five bins
   of width 0.2 from 0.2, photometric scatter :math:`0.03(1+z)`).

Output: ``tools/validation/rsd/results/literature.json``.
"""
import json
import os
import pathlib

import jax
jax.config.update("jax_enable_x64", True)

import warnings                                                  # noqa: E402
import numpy as np                                               # noqa: E402
import jax.numpy as jnp                                          # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[3]
ROOT = pathlib.Path(os.environ.get("GGAH_TREE", HERE)).resolve()
import ggah_mod                                                  # noqa: E402
assert pathlib.Path(ggah_mod.__file__).resolve().is_relative_to(ROOT), ggah_mod.__file__
warnings.filterwarnings("ignore", category=ggah_mod.WorkInProgressWarning)
warnings.filterwarnings("ignore", category=UserWarning)
import ggah_mod.observables as OB                                # noqa: E402
import ggah_mod.sectors as S                                     # noqa: E402
import ggah_mod.spectra as SP                                    # noqa: E402
from ggah_mod import ACCURATE                                    # noqa: E402
from ggah_mod.cosmology import Cosmology, make_pk                # noqa: E402
from ggah_mod.cosmology.amplitude import sigma_tophat            # noqa: E402
from ggah_mod.cosmology.background import comoving_distance      # noqa: E402
from ggah_mod.cosmology.growth import growth_factor, growth_rate  # noqa: E402
from ggah_mod.halos.field import make_field                      # noqa: E402
from ggah_mod.observables import nonlimber as NL                 # noqa: E402

#: van den Bosch et al. (2013) Fig. 5, middle panel, digitised (log10 r_p, f_corr).
VDB13_MOCK = [(0.0, 1.006), (0.16, 1.012), (0.32, 1.022), (0.50, 1.031),
              (0.645, 1.041), (0.81, 1.056), (1.00, 1.075), (1.08, 1.089),
              (1.145, 1.103), (1.19, 1.118), (1.24, 1.134), (1.28, 1.150),
              (1.33, 1.167), (1.38, 1.193)]
VDB13_MODEL = [(0.50, 1.029), (0.645, 1.050), (0.82, 1.068), (1.03, 1.100),
               (1.24, 1.155), (1.34, 1.21)]


def cosmology_with_sigma8(pk, sigma8, **kw):
    c = Cosmology(ln10A_s=3.044, sum_mnu=0.0, **kw)
    k = np.logspace(-4, 2, 2048)
    s8 = float(sigma_tophat(jnp.asarray(pk.pk(k, 0.0, c)), k, 8.0))
    return c.replace(ln10A_s=3.044 + 2.0 * np.log(sigma8 / s8))


def vdb13_fig5():
    pk = make_pk("class")
    cosmo = cosmology_with_sigma8(pk, 0.79, Omega_m=0.27, Omega_b=0.044, h=0.7,
                                  n_s=0.95)
    m = np.logspace(13.0, 14.5, 96)
    field = make_field(cosmo, ACCURATE, pk, z=0.0, m=m)
    k = np.asarray(field.k)
    f = float(growth_rate(0.0, cosmo, pk, variant="cold"))
    lrp = np.array([p[0] for p in VDB13_MOCK])
    rp = 10 ** lrp
    gal = S.GalaxySector("zheng07", backend=ACCURATE)
    out = {"f": f, "mock": VDB13_MOCK, "model_vdb13_paper": VDB13_MODEL,
           "log10_rp": lrp.tolist(), "ours": {}}
    for lm1 in (13.0, 13.5, 14.0):
        hod = {"log10mmin": 12.0, "sigma_logm": 0.05, "log10m0": 12.0,
               "log10m1": lm1, "alpha": 1.0}
        sectors, params = {"galaxies": gal}, {"galaxies": hod}
        p = SP.spectrum(field, "galaxies", "galaxies", sectors, params)
        wr = np.asarray(OB.wp(rp, (k, p.total), pi_max=40.0, backend=ACCURATE))
        row = {"bias": float(SP.large_scale_bias(field, "galaxies", sectors, params))}
        for model in ("vdb13", "halo"):
            t = SP.redshift_space_terms(field, "galaxies", "galaxies", sectors, params,
                                        f=f, model=model)
            ws = np.asarray(OB.wp(rp, (k, p.total), pi_max=40.0, rsd=t,
                                  backend=ACCURATE))
            row[model] = (ws / wr).tolist()
        out["ours"][f"log10m1={lm1}"] = row
        mock = np.array([p[1] for p in VDB13_MOCK])
        print(f"vdB13 Fig. 5, log M1 = {lm1}: b = {row['bias']:.3f}, max |vdb13 - mock| = "
              f"{np.max(np.abs(np.array(row['vdb13']) - mock)):.4f}", flush=True)
    return out


def fang20_lsst():
    pk = make_pk("class")
    cosmo = cosmology_with_sigma8(pk, 0.82355, Omega_m=0.3, Omega_b=0.048, h=0.69,
                                  n_s=0.97)
    z = np.linspace(1e-3, 2.0, 3000)
    chi = np.asarray(comoving_distance(jnp.asarray(z), cosmo))
    k = np.logspace(-4, 2, 2048)
    p0 = np.asarray(pk.pk(k, 0.0, cosmo))
    zc = np.linspace(z[0], z[-1], 81)
    d = np.interp(z, zc, np.asarray(growth_factor(zc, cosmo, pk)))
    from scipy.special import erf
    smail = z ** 2 * np.exp(-(z / 0.26) ** 0.94)
    ell = np.array([2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0])
    biases = (1.24, 1.36, 1.47, 1.60, 1.76)
    out = {"ell": ell.tolist(), "bins": {}}
    for i, lo in enumerate(np.arange(0.2, 1.2, 0.2)):
        hi = lo + 0.2
        sig = 0.03 * (1 + z)
        sel = 0.5 * (erf((hi - z) / (np.sqrt(2) * sig)) - erf((lo - z) / (np.sqrt(2) * sig)))
        nz = smail * sel
        kern = OB.number_counts(jnp.asarray(z), jnp.asarray(chi), jnp.asarray(nz))
        b = np.full_like(z, biases[i])
        lim = np.asarray(NL.c_ell_linear_limber(ell, k, p0, kern, kern, b_a=b, b_b=b, d=d))
        nl = np.asarray(NL.c_ell_linear_nonlimber(ell, k, p0, kern, kern, b_a=b, b_b=b,
                                                  d=d))
        out["bins"][f"{lo:.1f}-{hi:.1f}"] = (nl / lim - 1.0).tolist()
        print(f"Fang+20 LSST Y1 bin {lo:.1f}-{hi:.1f}: NL/L - 1 = "
              + " ".join(f"{100 * v:6.2f}" for v in nl / lim - 1.0), flush=True)
    return out


def main():
    res = {"vdB13_fig5": vdb13_fig5(), "Fang20_lsst_y1": fang20_lsst()}
    dest = HERE / "tools" / "validation" / "rsd" / "results"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "literature.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
