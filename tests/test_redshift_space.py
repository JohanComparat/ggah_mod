r"""Redshift-space :math:`w_p` and :math:`\xi_\ell`: closed forms, limits, refusals.

The fast tests run on closed-form inputs: a Gaussian pair
:math:`P(k) = (2\pi A^2)^{3/2}e^{-k^2A^2/2}`, :math:`\xi = e^{-r^2/2A^2}`,
whose volume averages are error functions, and a power law, whose averages are
the factors :math:`3/(3-\gamma)` and :math:`5/(5-\gamma)`.  The slow tests run
on a halo-model galaxy sample.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import erf

from ggah_mod.backend import ACCURATE, DIFFERENTIABLE
from ggah_mod.observables import real_space as RS
from ggah_mod.observables import redshift_space as ZS
from ggah_mod.observables.transforms import fftlog, make_fftlog
from ggah_mod.sectors.protocol import TracerWeights
from ggah_mod.spectra.pair import pair_1h, pair_1h_by_velocity
from ggah_mod.spectra.redshift_space import RedshiftSpaceTerms
from ggah_mod.spectra.spec import Overlap

FLAVOURS = [ACCURATE, DIFFERENTIABLE]

#: The Gaussian pair's width [Mpc/h].
A = 5.0


@pytest.fixture(scope="module")
def gaussian():
    k = np.logspace(-5, 4, 4096)
    return k, (2 * np.pi * A ** 2) ** 1.5 * np.exp(-0.5 * (k * A) ** 2)


def _gauss_averages(r):
    """Closed-form volume averages of :math:`e^{-r^2/2A^2}`."""
    x = r / A
    e = np.exp(-0.5 * x * x)
    g = math.sqrt(math.pi / 2) * np.asarray(erf(x / math.sqrt(2)))
    i3 = g - x * e                                   # int_0^x t^2 e^{-t^2/2}
    i5 = 3 * g - x ** 3 * e - 3 * x * e              # int_0^x t^4 e^{-t^2/2}
    return 3 * i3 / x ** 3, 5 * i5 / x ** 5


def _vdb13(f, b_a, b_b=None):
    b_b = b_a if b_b is None else b_b
    return RedshiftSpaceTerms(f=jnp.asarray(f), bias_a=jnp.asarray(b_a),
                              bias_b=jnp.asarray(b_b), model="vdb13")


# =========================================================================
# Volume averages and multipole transforms
# =========================================================================

class TestVolumeAverages:
    def test_a_gaussian_matches_its_closed_form(self):
        """7.6e-8 and 7.7e-7 on 256 nodes.  Below r = 0.1 the closed form
        itself cancels, and beyond 40 Mpc/h both underflow."""
        r = np.logspace(-3, 2.5, 256)
        xi = np.exp(-0.5 * (r / A) ** 2)
        bar, bbar = ZS.volume_averages(r, xi)
        want_bar, want_bbar = _gauss_averages(r)
        keep = (r > 0.1) & (r < 40.0)
        assert np.max(np.abs(np.asarray(bar)[keep] / want_bar[keep] - 1)) < 2e-7
        assert np.max(np.abs(np.asarray(bbar)[keep] / want_bbar[keep] - 1)) < 2e-6

    @pytest.mark.parametrize("gamma", [0.8, 1.8, 2.5])
    def test_a_power_law_gives_the_hamilton_factors(self, gamma):
        """Between 0.01 and 100 Mpc/h, at most 4e-8 and 3e-7 (at gamma = 0.8);
        the one-sided derivatives of the first and last two nodes do worse."""
        r = np.logspace(-3, 2.5, 256)
        xi = r ** -gamma
        bar, bbar = ZS.volume_averages(r, xi)
        keep = (r > 0.01) & (r < 100.0)
        assert np.allclose(np.asarray(bar)[keep] / xi[keep], 3 / (3 - gamma), rtol=1e-7)
        assert np.allclose(np.asarray(bbar)[keep] / xi[keep], 5 / (5 - gamma), rtol=1e-6)

    def test_columns_are_averaged_independently(self):
        r = np.logspace(-3, 2.5, 256)
        table = np.stack([r ** -1.8, np.exp(-0.5 * (r / A) ** 2)], axis=-1)
        bar, _ = ZS.volume_averages(r, table)
        one, _ = ZS.volume_averages(r, table[:, 1])
        assert np.allclose(np.asarray(bar)[:, 1], np.asarray(one), rtol=1e-15, atol=0)


class TestTheMultipoleIdentities:
    """``FT_2 = xi_bar - xi`` and ``FT_4 = xi + 5/2 xi_bar - 7/2 xi_bbar``,
    against FFTLog transforms of orders 2 and 4 of the same spectrum."""

    @pytest.mark.parametrize("ell", [2, 4])
    def test_against_a_direct_transform(self, gaussian, ell):
        k, p = gaussian
        rule = make_fftlog(float(ell), k, kind="spherical", power=3.0,
                           backend=DIFFERENTIABLE)
        direct = np.asarray(fftlog(rule, p)) / (2 * np.pi ** 2)
        r = np.asarray(rule.y)
        keep = (r > 0.05) & (r < 30.0)
        xi = np.exp(-0.5 * (r / A) ** 2)
        bar, bbar = _gauss_averages(r)
        via = np.asarray(ZS._ft_multipole(ell, xi, bar, bbar))
        sign = -1.0 if ell == 2 else 1.0              # i^ell
        peak = np.max(np.abs(direct[keep]))
        # FFTLog's own error at order 4 is 1.3e-5 of the peak here.
        assert np.max(np.abs(sign * direct[keep] - via[keep])) / peak < 3e-5


# =========================================================================
# Redshift-space w_p, model vdb13
# =========================================================================

class TestKaiser:
    @pytest.mark.parametrize("flavour", FLAVOURS, ids=lambda b: b.name)
    def test_no_growth_is_real_space(self, flavour, gaussian):
        rp = np.logspace(-1, 1.3, 9)
        real = RS.wp(rp, gaussian, pi_max=40.0, backend=flavour)
        zero = RS.wp(rp, gaussian, pi_max=40.0, rsd=_vdb13(0.0, 1.5),
                     backend=flavour)
        assert np.max(np.abs(np.asarray(zero) / np.asarray(real) - 1)) < 1e-12

    def test_the_monopole_factor(self, gaussian):
        k, p = gaussian
        r = np.logspace(-3, 2.5, DIFFERENTIABLE.n_r_tab)
        beta = 0.4
        tables = ZS._multipole_tables(r, k, p, _vdb13(0.6, 1.5), DIFFERENTIABLE)
        xi = RS.xi(r, gaussian, backend=DIFFERENTIABLE)
        ratio = np.asarray(tables[:, 0]) / np.asarray(xi)
        assert np.allclose(ratio, 1 + 2 * beta / 3 + beta ** 2 / 5, rtol=1e-14)

    def test_a_cross_is_symmetric(self, gaussian):
        rp = np.logspace(-1, 1.3, 9)
        ab = RS.wp(rp, gaussian, pi_max=40.0, rsd=_vdb13(0.6, 1.2, 2.0))
        ba = RS.wp(rp, gaussian, pi_max=40.0, rsd=_vdb13(0.6, 2.0, 1.2))
        assert np.allclose(np.asarray(ab), np.asarray(ba), rtol=1e-14)

    def test_an_auto_is_a_cross_of_equal_biases(self, gaussian):
        rp = np.logspace(-1, 1.3, 9)
        auto = RS.wp(rp, gaussian, pi_max=40.0, rsd=_vdb13(0.6, 1.5))
        cross = RS.wp(rp, gaussian, pi_max=40.0, rsd=_vdb13(0.6, 1.5, 1.5))
        assert np.array_equal(np.asarray(auto), np.asarray(cross))

    def test_the_effect_closes_as_the_aperture_opens(self, gaussian):
        r"""The displacement keeps pairs, so the excess falls to zero as the
        aperture opens: as :math:`\pi_{\max}^{-2}` for a compact
        :math:`\xi`, whose :math:`\bar\xi` falls as :math:`r^{-3}`."""
        rp = np.array([1.0, 5.0, 10.0])
        excess = []
        for pi_max in (100.0, 200.0, 300.0):
            real = RS.wp(rp, gaussian, pi_max=pi_max, backend=DIFFERENTIABLE)
            zspace = RS.wp(rp, gaussian, pi_max=pi_max, rsd=_vdb13(0.6, 1.5),
                           backend=DIFFERENTIABLE)
            excess.append(np.asarray(zspace / real) - 1)
        excess = np.array(excess)
        assert np.all(np.abs(excess[0]) > np.abs(excess[1]))
        assert np.all(np.abs(excess[1]) > np.abs(excess[2]))
        assert np.allclose(excess[0] / excess[2], 9.0, rtol=0.05)

    def test_it_matches_a_direct_integral_over_k_and_mu(self, gaussian):
        r""":math:`w_p` from the multipoles against
        :math:`\pi^{-2}\int{\rm d}k\,k^2\int_0^1{\rm d}\mu\,(b+f\mu^2)^2P\,
        J_0(kr_p\sqrt{1-\mu^2})\sin(k\mu\pi_{\max})/k\mu`."""
        from scipy.special import j0
        k_tab, p_tab = gaussian
        b, f, pi_max = 1.5, 0.6, 40.0
        rp = np.array([1.0, 5.0, 10.0])
        got = np.asarray(RS.wp(rp, gaussian, pi_max=pi_max, rsd=_vdb13(f, b),
                               backend=ACCURATE)) * b * b
        k = np.linspace(1e-6, 1.6, 8001)
        pk = (2 * np.pi * A ** 2) ** 1.5 * np.exp(-0.5 * (k * A) ** 2)
        mu, w = np.polynomial.legendre.leggauss(400)
        mu, w = 0.5 * (mu + 1), 0.5 * w
        want = []
        for r in rp:
            kern = (j0(k[:, None] * r * np.sqrt(1 - mu * mu))
                    * np.sin(k[:, None] * mu * pi_max) / (k[:, None] * mu))
            inner = np.sum(w * kern * (b + f * mu * mu) ** 2, axis=1)
            want.append(np.trapezoid(k ** 2 * pk * inner, k) / np.pi ** 2)
        # The direct integral converges to 1e-12.  The 4.2e-6 at r_p = 10 is
        # the cubic interpolation of this steep xi on the 256-node log table,
        # which the real-space w_p shares; on a LambdaCDM spectrum the two
        # agree to 1e-6.
        assert np.max(np.abs(got / np.array(want) - 1)) < 1e-5

    def test_it_differentiates_in_the_growth_rate(self, gaussian):
        rp = np.array([2.0, 10.0])
        d = jax.jacfwd(lambda f: RS.wp(rp, gaussian, pi_max=40.0,
                                       rsd=_vdb13(f, 1.5)))(0.6)
        h = 1e-5
        fd = (np.asarray(RS.wp(rp, gaussian, pi_max=40.0, rsd=_vdb13(0.6 + h, 1.5)))
              - np.asarray(RS.wp(rp, gaussian, pi_max=40.0, rsd=_vdb13(0.6 - h, 1.5)))) / (2 * h)
        assert np.all(np.isfinite(np.asarray(d)))
        assert np.allclose(np.asarray(d), fd, rtol=1e-6)

    def test_it_compiles(self, gaussian):
        rp = np.array([2.0, 10.0])
        fn = jax.jit(lambda f: RS.wp(rp, gaussian, pi_max=40.0, rsd=_vdb13(f, 1.5)))
        assert np.allclose(np.asarray(fn(0.6)),
                           np.asarray(RS.wp(rp, gaussian, pi_max=40.0,
                                            rsd=_vdb13(0.6, 1.5))), rtol=1e-13)


class TestTheHaloModelReducesToKaiser:
    """With :math:`\\mathcal I = b` and a linear spectrum, ``"halo"`` is
    ``"vdb13"``: the two differ only in what they are fed."""

    def test_on_a_linear_spectrum(self, gaussian):
        k, p = gaussian
        b, f = 1.5, 0.6
        rp = np.logspace(-1, 1.3, 9)
        halo = RedshiftSpaceTerms(f=jnp.asarray(f), bias_a=jnp.asarray(b),
                                  bias_b=jnp.asarray(b), p_cross=jnp.asarray(b * p),
                                  p_lin=jnp.asarray(p), model="halo")
        one = RS.wp(rp, (k, b * b * p), pi_max=40.0, rsd=halo)
        two = RS.wp(rp, (k, b * b * p), pi_max=40.0, rsd=_vdb13(f, b))
        assert np.max(np.abs(np.asarray(one) / np.asarray(two) - 1)) < 1e-12


# =========================================================================
# Fingers of God
# =========================================================================

class TestGaussianDamping:
    @pytest.mark.parametrize("ell", [0, 2, 4])
    def test_against_quadrature(self, ell):
        from numpy.polynomial import legendre as L
        x = np.array([0.0, 1e-3, 0.1, 1.0, 2.8, 2.8284, 2.83, 3.0, 10.0,
                      100.0, 1e4])
        mu, w = L.leggauss(4000)
        mu, w = 0.5 * (mu + 1), 0.5 * w
        leg = L.legval(mu, [0] * ell + [1])
        want = (2 * ell + 1) * np.sum(w * np.exp(-0.5 * (x[:, None] * mu) ** 2)
                                      * leg, axis=1)
        got = np.asarray(ZS.gaussian_damping_multipole(ell, x))
        good = x <= 100.0                             # beyond, the nodes are too few
        assert np.max(np.abs(got[good] - want[good])) < 5e-12
        assert got[0] == (1.0 if ell == 0 else 0.0)

    @pytest.mark.parametrize("ell", [0, 2, 4])
    def test_the_gradient_is_finite_everywhere(self, ell):
        g = jax.vmap(jax.grad(lambda x: ZS.gaussian_damping_multipole(ell, x)))(
            jnp.array([0.0, 1e-8, 2.8284, 5.0, 1e5]))
        assert np.all(np.isfinite(np.asarray(g)))

    def test_the_large_argument_limit(self):
        """:math:`D_\\ell \\to (2\\ell+1)L_\\ell(0)\\sqrt{\\pi/2}/x`."""
        x = 1e4
        for ell, l0 in ((0, 1.0), (2, -0.5), (4, 3 / 8)):
            want = (2 * ell + 1) * l0 * math.sqrt(math.pi / 2) / x
            assert abs(float(ZS.gaussian_damping_multipole(ell, x)) / want - 1) < 1e-6


class TestTheWindow:
    def test_a_zero_dispersion_is_the_sharp_aperture(self):
        y = jnp.linspace(0.0, 40.0, 11)
        assert np.all(np.asarray(ZS._window_deficit(y, 40.0, 0.0)) == 0.0)
        g = jax.grad(lambda s: jnp.sum(ZS._window_deficit(y, 40.0, s)))(0.0)
        assert np.isfinite(float(g))

    def test_half_the_pairs_at_the_edge_leave(self):
        assert abs(float(ZS._window_deficit(40.0, 40.0, 5.0)) + 0.5) < 1e-12


def _weights(point, ext, *, discrete=True, name="t"):
    return TracerWeights(w_point=point, w_extended=ext, norm=jnp.asarray(2.0),
                         discrete=discrete, bias_weight=None, name=name,
                         self_pair=None if not discrete else jnp.ones(3))


class TestThePairSplit:
    """The three velocity classes add to the one-halo pair term."""

    rng = np.random.default_rng(1)
    P = jnp.asarray(rng.uniform(0.1, 1.0, 3))
    E = jnp.asarray(rng.uniform(0.1, 1.0, (4, 3)))
    Q = jnp.asarray(rng.uniform(0.1, 1.0, 3))
    F = jnp.asarray(rng.uniform(0.1, 1.0, (4, 3)))

    def _check(self, wa, wb, overlap):
        parts = [p for p in pair_1h_by_velocity(wa, wb, 4, overlap=overlap)
                 if p is not None]
        whole = pair_1h(wa, wb, 4, overlap=overlap)
        assert np.allclose(np.asarray(sum(parts[1:], parts[0])),
                           np.asarray(whole), rtol=1e-15, atol=0)
        return pair_1h_by_velocity(wa, wb, 4, overlap=overlap)

    def test_an_auto_of_galaxies(self):
        w = _weights(self.P, self.E)
        pp, pe, ee = self._check(w, w, "identical")
        assert pp is None and pe is not None and ee is not None

    def test_an_auto_of_centrals_alone_has_no_pairs(self):
        w = _weights(self.P, None)
        assert pair_1h_by_velocity(w, w, 4, overlap="identical") == (None, None, None)

    def test_an_auto_of_a_continuous_field(self):
        w = _weights(self.P, self.E, discrete=False)
        self._check(w, w, "identical")

    def test_two_independent_samples(self):
        pp, _, _ = self._check(_weights(self.P, self.E),
                               _weights(self.Q, self.F, name="u"), "none")
        assert pp is not None

    def test_two_samples_sharing_their_centrals(self):
        ov = Overlap(point="same_object", why="test")
        pp, _, _ = self._check(_weights(self.P, self.E),
                               _weights(self.Q, self.F, name="u"), ov)
        assert pp is None

    def test_a_nested_pair_is_refused_as_pair_1h_refuses_it(self):
        with pytest.raises(NotImplementedError):
            pair_1h_by_velocity(_weights(self.P, self.E), _weights(self.Q, self.F),
                                4, overlap="nested")


# =========================================================================
# Refusals
# =========================================================================

class TestRefusals:
    def test_terms_of_the_wrong_type(self, gaussian):
        with pytest.raises(TypeError, match="RedshiftSpaceTerms"):
            RS.wp([1.0], gaussian, pi_max=40.0, rsd={"f": 0.6})

    def test_terms_from_another_grid(self, gaussian):
        k, p = gaussian
        bad = RedshiftSpaceTerms(f=jnp.asarray(0.6), bias_a=jnp.asarray(1.0),
                                 bias_b=jnp.asarray(1.0), p_cross=jnp.ones(10),
                                 p_lin=jnp.ones(10), model="halo")
        with pytest.raises(ValueError, match="one field"):
            RS.wp([1.0], gaussian, pi_max=40.0, rsd=bad)

    def test_an_unknown_model(self, gaussian):
        bad = RedshiftSpaceTerms(f=jnp.asarray(0.6), bias_a=jnp.asarray(1.0),
                                 bias_b=jnp.asarray(1.0), model="streaming")
        with pytest.raises(ValueError, match="unknown redshift-space model"):
            RS.wp([1.0], gaussian, pi_max=40.0, rsd=bad)

    def test_a_multipole_kaiser_does_not_have(self, gaussian):
        with pytest.raises(ValueError, match="not one of"):
            ZS.xi_multipoles([1.0], gaussian, _vdb13(0.6, 1.5), ells=(0, 1))

    def test_pi_max_is_still_required(self, gaussian):
        with pytest.raises(ValueError, match="pi_max"):
            RS.wp([1.0], gaussian, pi_max=None, rsd=_vdb13(0.6, 1.5))


class TestMultipoles:
    def test_the_vdb13_multipoles_of_a_gaussian(self, gaussian):
        s = np.logspace(-1, 1.3, 7)
        beta = 0.4
        got = np.asarray(ZS.xi_multipoles(s, gaussian, _vdb13(0.6, 1.5),
                                          ells=(0, 2, 4), backend=DIFFERENTIABLE))
        xi = np.exp(-0.5 * (s / A) ** 2)
        bar, bbar = _gauss_averages(s)
        want = [(1 + 2 * beta / 3 + beta ** 2 / 5) * xi,
                (4 * beta / 3 + 4 * beta ** 2 / 7) * (xi - bar),
                8 * beta ** 2 / 35 * (xi + 2.5 * bar - 3.5 * bbar)]
        # The hexadecapole is a strong cancellation, 3.5e-5 of its peak.
        for row, w, tol in zip(got, want, (1e-5, 1e-5, 1e-4)):
            assert np.max(np.abs(row - w)) / np.max(np.abs(w)) < tol

    def test_the_order_follows_ells(self, gaussian):
        s = [1.0, 5.0]
        both = np.asarray(ZS.xi_multipoles(s, gaussian, _vdb13(0.6, 1.5), ells=(2, 0)))
        rev = np.asarray(ZS.xi_multipoles(s, gaussian, _vdb13(0.6, 1.5), ells=(0, 2)))
        assert np.array_equal(both[0], rev[1]) and np.array_equal(both[1], rev[0])
