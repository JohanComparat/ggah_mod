r"""Extract stellar-mass threshold samples from Uchuu-UniverseMachine at z = 0.25.

The box is 2 Gpc/h on a side (Planck 2015 cosmology, a = 0.80122).  For every
galaxy with :math:`M_* > 10^{10}\,M_\odot` (true stellar mass, ``sm``) this
writes the position, the peculiar velocity, the halo mass, the central or
satellite flag and the mass of the host halo, and for every central halo above
:math:`10^{10.5}\,h^{-1}M_\odot` the histogram of its mass, so that the
occupation can be measured.  Satellites carry the mass of the halo named by
their ``upid``.

Output, outside the repository: ``$GGAH_VALIDATION/uchuu/um_z0p25_sm1e10.npz``
(default ``~/data/ggah_mod_validation``).

    python tools/validation/rsd/00_extract_uchuu.py
"""
import os
import pathlib
import time

import h5py
import numpy as np

ROOT = pathlib.Path(os.environ.get("UCHUU", pathlib.Path.home() / "data" / "Uchuu")) / "Uchuu_UM"
OUT = pathlib.Path(os.environ.get("GGAH_VALIDATION",
                                  pathlib.Path.home() / "data" / "ggah_mod_validation")) / "uchuu"
FILES = [ROOT / f"Uchuu_UM_z0p25_data{i}.h5" for i in (1, 2, 3)]
SM_MIN = 1.0e10
MVIR_EDGES = np.logspace(10.5, 15.8, 107)       # 0.05 dex
CHUNK = 40_000_000


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f1, f2, f3 = (h5py.File(p, "r") for p in FILES)
    n = f1["sm"].shape[0]
    attrs = {k: f1.attrs[k] for k in ("Boxsize", "Hubble", "Omega0", "OmegaBaryon",
                                      "OmegaLambda", "PrimodialIndex", "Sigma8",
                                      "ascale")}
    keep = {k: [] for k in ("x", "y", "z", "vx", "vy", "vz", "mvir", "upid",
                            "id", "sm")}
    cen_ids, cen_mvir = [], []
    n_halo = np.zeros(MVIR_EDGES.size - 1, dtype=np.int64)
    t0 = time.time()
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        sm = f1["sm"][start:stop]
        upid = f1["upid"][start:stop]
        mvir = f1["Mvir"][start:stop]
        ids = f1["id"][start:stop]
        cen = upid == -1
        n_halo += np.histogram(mvir[cen], MVIR_EDGES)[0]
        big = cen & (mvir > 10 ** 10.5)
        cen_ids.append(ids[big])
        cen_mvir.append(mvir[big])
        sel = sm > SM_MIN
        for name, arr in (("sm", sm), ("upid", upid), ("mvir", mvir), ("id", ids)):
            keep[name].append(arr[sel])
        for name, f in (("x", f2), ("y", f2), ("z", f2), ("vx", f3), ("vy", f3),
                        ("vz", f3)):
            keep[name].append(f[name][start:stop][sel])
        print(f"{stop / n:6.1%}  {sum(len(a) for a in keep['sm']):>11d} galaxies  "
              f"{time.time() - t0:6.0f} s", flush=True)
    cat = {k: np.concatenate(v) for k, v in keep.items()}
    ids = np.concatenate(cen_ids)
    mv = np.concatenate(cen_mvir)
    order = np.argsort(ids)
    ids, mv = ids[order], mv[order]
    host = cat["mvir"].copy()
    sat = cat["upid"] != -1
    j = np.searchsorted(ids, cat["upid"][sat])
    j = np.clip(j, 0, ids.size - 1)
    found = ids[j] == cat["upid"][sat]
    host_sat = np.where(found, mv[j], np.nan)
    host[sat] = host_sat
    print(f"satellites: {sat.sum()}, host found for {found.mean():.4f}")
    np.savez(OUT / "um_z0p25_sm1e10.npz", **cat, host_mvir=host,
             mvir_edges=MVIR_EDGES, n_halo=n_halo,
             **{f"attr_{k}": v for k, v in attrs.items()})
    print("written", OUT / "um_z0p25_sm1e10.npz", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
