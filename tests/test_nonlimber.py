r"""The non-Limber and Kaiser correction to the :math:`C_\ell` of number counts.

The transfer functions are checked against direct quadrature with
``scipy.special.spherical_jn``, the full :math:`C_\ell` against a direct double
integral, and the correction against its limits: no Kaiser term at
:math:`f = 0`, and no correction at high :math:`\ell`.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import spherical_jn

from ggah_mod.cosmology import PLANCK18
from ggah_mod.observables import kernels as KN
from ggah_mod.observables import nonlimber as NL

#: A smooth linear spectrum, :math:`k^{0.96}` turned over at 0.02 h/Mpc.
K = np.logspace(-4, 2, 1024)
P = 2.0e4 * (K / 0.02) ** 0.96 / (1.0 + (K / 0.02) ** 2.0) ** 1.98


@pytest.fixture(scope="module")
def grid():
    z = np.linspace(1e-3, 1.2, 2400)
    chi = np.asarray(KN.background.comoving_distance(jnp.asarray(z), PLANCK18))
    return z, chi


def _kernel(grid, nz):
    z, chi = grid
    return KN.number_counts(jnp.asarray(z), jnp.asarray(chi), jnp.asarray(nz))


def _jdd(ell, x):
    """:math:`j_\\ell''` through the three-term relation."""
    L = ell
    return (L * (L - 1) / ((2 * L - 1) * (2 * L + 1)) * spherical_jn(L - 2, x)
            - (2 * L * L + 2 * L - 1) / ((2 * L - 1) * (2 * L + 3)) * spherical_jn(L, x)
            + (L + 1) * (L + 2) / ((2 * L + 1) * (2 * L + 3)) * spherical_jn(L + 2, x))


class TestTransfers:
    @pytest.mark.parametrize("shape", ["gauss", "tophat"])
    @pytest.mark.parametrize("kind", ["spherical", "spherical_dd"])
    def test_against_direct_quadrature(self, grid, shape, kind):
        """At most 9e-7 of the peak at ell = 20 and 300, top hat included.  At
        ell = 1000 the shared output grid leaves an absolute floor near 1e-9:
        7e-6 of the peak of the top hat's density term, and 3.4e-4 of its Kaiser
        term, whose peak there is 2 per cent of the density term's."""
        z, chi = grid
        nz = (np.exp(-0.5 * ((z - 0.35) / 0.05) ** 2) if shape == "gauss"
              else ((z > 0.3) & (z < 0.4)).astype(float))
        kern = _kernel(grid, nz)
        cf = NL.fine_chi_grid(chi, ell_max=1000.0)
        w = np.asarray(NL._on_fine(kern, kern.w, cf))
        fun = spherical_jn if kind == "spherical" else _jdd
        for ell in (20, 300, 1000):
            k, t = NL.transfer([float(ell)], cf, w, kind=kind)
            k, t = np.asarray(k[0]), np.asarray(t[0])
            idx = np.flatnonzero((k > 1e-4) & (k < 5.0))[::900]
            direct = np.array([np.trapezoid(w * fun(ell, kq * cf), cf)
                               for kq in k[idx]])
            tol = 1e-6 if ell <= 300 else 5e-4
            assert np.max(np.abs(t[idx] - direct)) / np.max(np.abs(direct)) < tol

    def test_rows_follow_the_multipoles(self, grid):
        z, chi = grid
        kern = _kernel(grid, np.exp(-0.5 * ((z - 0.35) / 0.05) ** 2))
        cf = NL.fine_chi_grid(chi, ell_max=300.0)
        w = NL._on_fine(kern, kern.w, cf)
        # 1.5 and 1.0 take another FFTLog bias for j'' than 20 and 300.
        _, both = NL.transfer([300.0, 1.0, 20.0, 1.5], cf, w, kind="spherical_dd")
        for i, ell in enumerate((300.0, 1.0, 20.0, 1.5)):
            _, one = NL.transfer([ell], cf, w, kind="spherical_dd")
            # Equal to round-off, not bit for bit: XLA may batch the FFTs of
            # several rows differently (3e-10 of the peak on GitHub's runners).
            ref = np.asarray(one[0])
            np.testing.assert_allclose(np.asarray(both[i]), ref, rtol=0,
                                       atol=1e-8 * np.max(np.abs(ref)))


class TestTheCorrection:
    @pytest.fixture(scope="class")
    def shell(self, grid):
        z, chi = grid
        kern = _kernel(grid, ((z > 0.3) & (z < 0.4)).astype(float))
        b = np.full_like(z, 1.8)
        d = 1.0 / (1.0 + z) ** 0.8
        f = np.full_like(z, 0.7)
        return kern, b, d, f

    def test_no_growth_rate_is_no_kaiser_term(self, shell):
        kern, b, d, f = shell
        ell = np.array([20.0, 80.0])
        none = NL.c_ell_linear_nonlimber(ell, K, P, kern, kern, b_a=b, b_b=b, d=d)
        zero = NL.c_ell_linear_nonlimber(ell, K, P, kern, kern, b_a=b, b_b=b, d=d,
                                         f=np.zeros_like(f))
        assert np.allclose(np.asarray(none), np.asarray(zero), rtol=1e-12)

    def test_it_vanishes_at_high_ell(self, grid):
        z, chi = grid
        kern = _kernel(grid, np.exp(-0.5 * ((z - 0.35) / 0.05) ** 2))
        b, d, f = np.full_like(z, 1.8), 1.0 / (1 + z) ** 0.8, np.full_like(z, 0.7)
        ell = np.array([20.0, 1000.0])
        corr = NL.non_limber_correction(ell, K, P, kern, kern, b_a=b, b_b=b,
                                        d=d, f=f)
        lim = NL.c_ell_linear_limber(ell, K, P, kern, kern, b_a=b, b_b=b, d=d)
        rel = np.abs(np.asarray(corr) / np.asarray(lim))
        assert rel[0] > 1e-3 and rel[1] < 1e-4

    def test_it_is_zero_above_ell_max(self, shell):
        kern, b, d, f = shell
        corr = NL.non_limber_correction(np.array([20.0, 600.0]), K, P, kern, kern,
                                        b_a=b, b_b=b, d=d, f=f, ell_max=500.0)
        assert float(corr[1]) == 0.0 and float(corr[0]) != 0.0

    def test_the_kaiser_term_lifts_a_narrow_shell(self, shell):
        """At ell = 20 on a 0.1-wide top hat the Kaiser term adds power.  The
        sign of the density term's departure from Limber depends on the slope
        of the spectrum at k ~ ell/chi, so it is not asserted."""
        kern, b, d, f = shell
        ell = np.array([20.0])
        nl0 = float(NL.c_ell_linear_nonlimber(ell, K, P, kern, kern, b_a=b, b_b=b, d=d)[0])
        nl1 = float(NL.c_ell_linear_nonlimber(ell, K, P, kern, kern, b_a=b, b_b=b,
                                              d=d, f=f)[0])
        assert nl1 > nl0

    def test_a_cross_is_symmetric(self, grid):
        z, chi = grid
        ka = _kernel(grid, np.exp(-0.5 * ((z - 0.35) / 0.05) ** 2))
        kb = _kernel(grid, np.exp(-0.5 * ((z - 0.40) / 0.08) ** 2))
        ba, bb = np.full_like(z, 1.5), np.full_like(z, 2.1)
        d, f = 1.0 / (1 + z) ** 0.8, np.full_like(z, 0.7)
        ell = np.array([20.0, 80.0])
        ab = NL.non_limber_correction(ell, K, P, ka, kb, b_a=ba, b_b=bb, d=d, f=f)
        ba_ = NL.non_limber_correction(ell, K, P, kb, ka, b_a=bb, b_b=ba, d=d, f=f)
        assert np.allclose(np.asarray(ab), np.asarray(ba_), rtol=1e-10)

    def test_it_differentiates_in_the_bias(self, shell):
        kern, b, d, f = shell
        ell = np.array([20.0, 80.0])
        g = jax.jacfwd(lambda s: NL.non_limber_correction(
            ell, K, P, kern, kern, b_a=s * b, b_b=s * b, d=d, f=f))(1.0)
        assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.slow
class TestAgainstADirectDoubleIntegral:
    r""":math:`C_\ell = (2/\pi)\int{\rm d}k\,k^2P\,\Delta_\ell^2` with
    :math:`\Delta_\ell` by direct quadrature in :math:`\chi` at every
    :math:`k`, independent of FFTLog."""

    def test_density_and_kaiser(self, grid):
        z, chi = grid
        nz = np.exp(-0.5 * ((z - 0.35) / 0.05) ** 2)
        kern = _kernel(grid, nz)
        b, d, f = np.full_like(z, 1.8), 1.0 / (1 + z) ** 0.8, np.full_like(z, 0.7)
        ell = 10
        got = float(NL.c_ell_linear_nonlimber(np.array([float(ell)]), K, P, kern,
                                              kern, b_a=b, b_b=b, d=d, f=f)[0])
        cd = np.linspace(chi[z > 0.1].min(), chi[z < 0.7].max(), 20000)
        w = np.interp(cd, chi, np.asarray(kern.w)) * np.interp(cd, chi, d)
        kk = np.logspace(-4, -0.5, 3000)
        delta = np.array([np.trapezoid(w * (1.8 * spherical_jn(ell, q * cd)
                                            - 0.7 * _jdd(ell, q * cd)), cd)
                          for q in kk])
        pk = np.interp(np.log(kk), np.log(K), P)
        want = 2.0 / np.pi * np.trapezoid(kk ** 3 * pk * delta ** 2, np.log(kk))
        assert abs(got / want - 1.0) < 1e-4


class TestRefusals:
    def test_a_lensing_kernel(self, grid):
        z, chi = grid
        kern = _kernel(grid, np.exp(-0.5 * ((z - 0.35) / 0.05) ** 2))
        shear = KN.lensing_efficiency(jnp.asarray(z), jnp.asarray(chi),
                                      jnp.exp(-0.5 * ((jnp.asarray(z) - 1.0) / 0.2) ** 2),
                                      PLANCK18)
        b, d = np.ones_like(z), np.ones_like(z)
        with pytest.raises(ValueError, match="number-counts"):
            NL.non_limber_correction([20.0], K, P, kern, shear, b_a=b, b_b=b, d=d)

    def test_a_monopole(self, grid):
        z, chi = grid
        cf = NL.fine_chi_grid(chi, ell_max=10.0)
        with pytest.raises(ValueError, match="ell >= 1"):
            NL.transfer([0.5], cf, np.ones(cf.size))

    def test_a_grid_that_is_not_logarithmic(self):
        with pytest.raises(ValueError, match="logarithmically uniform"):
            NL.transfer([20.0], np.linspace(1.0, 100.0, 64), np.ones(64))


class TestTheKernelKind:
    def test_positional_construction_is_unchanged(self, grid):
        z, chi = grid
        k = KN.RadialKernel(jnp.asarray(z), jnp.asarray(chi), jnp.ones(z.size), "x")
        assert k.kind == "generic" and k.name == "x"

    def test_number_counts_says_so(self, grid):
        z, _ = grid
        assert _kernel(grid, np.ones_like(z)).kind == "number_counts"

    def test_a_treedef_from_before_the_field_unflattens(self, grid):
        z, chi = grid
        leaves = (jnp.asarray(z), jnp.asarray(chi), jnp.ones(z.size))
        k = KN.RadialKernel.tree_unflatten(("old",), leaves)
        assert k.name == "old" and k.kind == "generic"

    def test_it_round_trips_through_a_pytree(self, grid):
        z, _ = grid
        kern = _kernel(grid, np.ones_like(z))
        back = jax.tree_util.tree_map(lambda x: x, kern)
        assert back.kind == "number_counts"
