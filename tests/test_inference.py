"""The model side of a likelihood: ggah_mod.inference (compression, blinding, NUTS)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ggah_mod.inference import Blinding, ParameterSpace, ScoreCompressor, fisher_matrix, nuts
from ggah_mod.sectors.params import Gaussian
from ggah_mod.sectors.response import MatterResponseParams

RNG = np.random.default_rng(3)
N, P = 40, 3
A = jnp.asarray(RNG.normal(size=(N, P)))
MU0 = jnp.asarray(RNG.normal(size=N)) + 5.0
L = RNG.normal(size=(N, N)) * 0.1
COV = jnp.asarray(L @ L.T + np.diag(np.full(N, 0.5)))
TRUE = jnp.array([0.3, -0.2, 0.1])


def linear(theta):
    return MU0 + A @ theta


def full_loglike(theta, d):
    r = d - linear(theta)
    return -0.5 * r @ jnp.linalg.solve(COV, r)


class TestCompression:
    def test_the_fisher_matrix_is_that_of_the_linear_model(self):
        want = A.T @ jnp.linalg.inv(COV) @ A
        np.testing.assert_allclose(fisher_matrix(linear, jnp.zeros(P), COV), want, rtol=1e-8)

    def test_the_estimator_is_generalised_least_squares(self):
        d = linear(TRUE) + jnp.asarray(np.linalg.cholesky(np.asarray(COV)) @ RNG.normal(size=N))
        c = ScoreCompressor.at(linear, jnp.zeros(P), COV)
        cinv = jnp.linalg.inv(COV)
        gls = jnp.linalg.solve(A.T @ cinv @ A, A.T @ cinv @ (d - MU0))
        np.testing.assert_allclose(c.estimate(d), gls, rtol=1e-8)

    def test_the_compressed_likelihood_differs_from_the_full_one_by_a_constant(self):
        d = linear(TRUE) + 0.1
        c = ScoreCompressor.at(linear, jnp.zeros(P), COV)
        t = c.compress(d)
        pts = jnp.asarray(RNG.normal(size=(6, P)))
        diff = [float(c.log_likelihood(x, t) - full_loglike(x, d)) for x in pts]
        np.testing.assert_allclose(diff, diff[0], atol=1e-8)

    def test_the_statistics_have_the_fisher_matrix_as_covariance(self):
        c = ScoreCompressor.at(linear, jnp.zeros(P), COV)
        ch = np.linalg.cholesky(np.asarray(COV))
        draws = np.stack([np.asarray(c.compress(linear(TRUE) + ch @ RNG.normal(size=N)))
                          for _ in range(4000)])
        np.testing.assert_allclose(np.cov(draws.T), c.fisher, rtol=0.1, atol=0.1 * float(c.fisher.max()))

    def test_on_a_ggah_mod_model_the_response_is_recovered_exactly(self):
        """ln P with two response coefficients is linear in them, so the estimator is exact."""
        from ggah_mod.sectors.response import delta_ln_s

        k = jnp.geomspace(0.05, 20.0, 60)

        def model(theta):
            p = MatterResponseParams(dlns_a2=theta[0], dlns_a4=theta[1])
            return jnp.log(1e3 * k ** -1.5) + delta_ln_s(k, 0.35, p)

        cov = jnp.eye(k.size) * 0.01 ** 2
        c = ScoreCompressor.at(model, jnp.zeros(2), cov)
        truth = jnp.array([-0.05, 0.08])
        np.testing.assert_allclose(c.estimate(model(truth)), truth, atol=1e-10)


class TestBlinding:
    def test_the_shift_follows_from_the_key_and_is_not_printed(self):
        b1 = Blinding(linear, np.zeros(P), np.array([0.1, 0.0, 0.2]), key="shells", names=("a", "b", "c"))
        b2 = Blinding(linear, np.zeros(P), np.array([0.1, 0.0, 0.2]), key="shells")
        b3 = Blinding(linear, np.zeros(P), np.array([0.1, 0.0, 0.2]), key="other")
        np.testing.assert_array_equal(b1.reveal(), b2.reveal())
        assert not np.allclose(b1.reveal(), b3.reveal())
        s = b1.reveal()
        assert s[1] == 0.0 and abs(s[0]) <= 0.1 and abs(s[2]) <= 0.2
        text = repr(b1)
        assert "shells" not in text and b1.fingerprint in text
        assert all(f"{x:.4f}" not in text for x in s if x != 0.0)

    @pytest.mark.parametrize("mode", ["multiplicative", "additive"])
    def test_removing_undoes_applying(self, mode):
        b = Blinding(linear, np.zeros(P), np.full(P, 0.2), key="k", mode=mode)
        d = linear(TRUE)
        np.testing.assert_allclose(b.remove(b.apply(d)), d, rtol=1e-13)

    def test_an_additive_blinding_moves_the_fit_by_the_shift(self):
        b = Blinding(linear, np.zeros(P), np.full(P, 0.2), key="k", mode="additive")
        c = ScoreCompressor.at(linear, jnp.zeros(P), COV)
        d = linear(TRUE)
        np.testing.assert_allclose(c.estimate(b.apply(d)) - c.estimate(d), b.reveal(), atol=1e-10)

    def test_a_multiplicative_blinding_refuses_a_zero_model(self):
        b = Blinding(lambda th: jnp.zeros(3) * th[0], np.zeros(1), np.ones(1), key="k")
        with pytest.raises(ValueError, match="additive"):
            b.apply(jnp.ones(3))


class TestSampling:
    def test_the_space_of_a_sector_carries_its_boxes_and_priors(self):
        s = ParameterSpace.from_params(MatterResponseParams, ["dlns_a3", "dlns_b3"])
        assert s.names == ("dlns_a3", "dlns_b3")
        np.testing.assert_array_equal(s.lower, [-0.5, -0.5])
        assert isinstance(s.priors[0], Gaussian) and s.priors[0].sigma == 0.1

    def test_the_map_to_unbounded_coordinates_is_inverted_with_its_jacobian(self):
        s = ParameterSpace.flat(["a", "b"], [-1.0, 2.0], [3.0, 2.5])
        th = jnp.array([0.4, 2.2])
        back, lj = s.from_unbounded(s.to_unbounded(th))
        np.testing.assert_allclose(back, th, rtol=1e-12)
        jac = jax.jacfwd(lambda u: s.from_unbounded(u)[0])(s.to_unbounded(th))
        np.testing.assert_allclose(lj, np.log(np.linalg.det(np.asarray(jac))), rtol=1e-10)

    @pytest.mark.parametrize("backend", ["numpyro", "blackjax"])
    def test_nuts_recovers_a_correlated_gaussian(self, backend):
        mean = jnp.array([0.2, -0.1])
        cov = jnp.array([[0.04, 0.03], [0.03, 0.09]])
        icov = jnp.linalg.inv(cov)

        def loglike(th):
            r = th - mean
            return -0.5 * r @ icov @ r

        space = ParameterSpace.flat(["x", "y"], [-3.0, -3.0], [3.0, 3.0])
        out = nuts(loglike, space, np.array([0.0, 0.0]), num_warmup=400, num_samples=3000,
                   seed=1, backend=backend)
        s = out["samples"]
        assert s.shape == (3000, 2) and out["divergences"] == 0
        np.testing.assert_allclose(s.mean(axis=0), mean, atol=0.03)
        np.testing.assert_allclose(np.cov(s.T), cov, rtol=0.15, atol=0.005)

    def test_a_gaussian_prior_enters_the_posterior(self):
        s = ParameterSpace.from_params(MatterResponseParams, ["dlns_a3"])
        out = nuts(lambda th: 0.0 * th[0], s, np.array([0.01]), num_warmup=300,
                   num_samples=3000, seed=2)
        x = out["samples"][:, 0]
        assert abs(x.mean()) < 0.015 and x.std() == pytest.approx(0.1, rel=0.12)

    def test_an_init_outside_the_box_is_refused(self):
        s = ParameterSpace.flat(["a"], [0.0], [1.0])
        with pytest.raises(ValueError, match="inside the box"):
            nuts(lambda th: 0.0, s, np.array([1.0]))
