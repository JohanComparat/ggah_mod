r"""Score compression of a data vector to one number per parameter (Alsing & Wandelt 2018).

This module takes a model :math:`\mu(\theta)` of a data vector, its covariance
:math:`C` and an expansion point :math:`\theta_*`, and returns the compressed
statistics

.. math::

    t = \nabla\mu_*^{T}\,C^{-1}\,(d - \mu_*),

one per parameter, with :math:`\nabla\mu_*` the Jacobian of the model at
:math:`\theta_*` (Alsing & Wandelt 2018, Eq. 6, for a covariance that does
not depend on the parameters).
The Jacobian is the model's own derivative (``jax.jacfwd``), not a finite
difference.

:class:`ScoreCompressor` holds :math:`\mu_*`, :math:`\nabla\mu_*`,
:math:`C^{-1}` and the Fisher matrix :math:`F = \nabla\mu_*^T C^{-1}\nabla\mu_*`.
:meth:`ScoreCompressor.compress` gives :math:`t`,
:meth:`ScoreCompressor.estimate` the quasi-maximum-likelihood estimator
:math:`\hat\theta = \theta_* + F^{-1}t`, whose covariance is :math:`F^{-1}` to
first order, and :meth:`ScoreCompressor.log_likelihood` the Gaussian likelihood
of the compressed statistics,

.. math::

    \ln L(\theta) = -\tfrac12\,[t(\theta) - t_{\rm obs}]^T F^{-1}
                    [t(\theta) - t_{\rm obs}],
    \qquad t(\theta) = \nabla\mu_*^{T} C^{-1}\,[\mu(\theta) - \mu_*].

For a model linear in :math:`\theta` the compression loses no information:
the compressed and full likelihoods differ by a constant, and
:math:`\hat\theta` is the generalised least-squares solution.
For a non-linear model the compression is optimal at :math:`\theta_*`; a
compressed likelihood far from it is still a valid likelihood of :math:`t`,
with less information than the full one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp

__all__ = ["ScoreCompressor", "fisher_matrix"]


def _inverse(cov):
    cov = jnp.asarray(cov, dtype=float)
    chol = jnp.linalg.cholesky(cov)
    eye = jnp.eye(cov.shape[0])
    linv = jax.scipy.linalg.solve_triangular(chol, eye, lower=True)
    return linv.T @ linv


def fisher_matrix(model: Callable, theta, cov):
    r"""The Fisher matrix :math:`\nabla\mu^T C^{-1}\nabla\mu` at ``theta``, shape ``(P, P)``.

    Parameters
    ----------
    model : callable
        ``model(theta) -> mu``, ``theta`` of shape ``(P,)``, ``mu`` of shape ``(N,)``.
    theta : array, shape (P,)
        Where the Jacobian is taken.
    cov : array, shape (N, N)
        The covariance of the data vector, independent of ``theta``.
    """
    jac = jax.jacfwd(model)(jnp.asarray(theta, dtype=float))
    return jac.T @ _inverse(cov) @ jac


@dataclass(frozen=True)
class ScoreCompressor:
    r"""The compression of a data vector to :math:`P` numbers about one expansion point.

    Build it with :meth:`at`.

    Attributes
    ----------
    theta_star : array, shape (P,)
        The expansion point.
    mu_star : array, shape (N,)
        The model at the expansion point.
    jacobian : array, shape (N, P)
        :math:`\partial\mu/\partial\theta` at the expansion point.
    cov_inv : array, shape (N, N)
        :math:`C^{-1}`.
    fisher : array, shape (P, P)
        :math:`\nabla\mu^T C^{-1}\nabla\mu`.
    model : callable
        The model, for :meth:`log_likelihood`.
    """

    theta_star: jnp.ndarray
    mu_star: jnp.ndarray
    jacobian: jnp.ndarray
    cov_inv: jnp.ndarray
    fisher: jnp.ndarray
    model: Callable

    @classmethod
    def at(cls, model: Callable, theta_star, cov) -> "ScoreCompressor":
        """The compressor of ``model`` at ``theta_star`` for data of covariance ``cov``."""
        th = jnp.asarray(theta_star, dtype=float)
        mu = jnp.asarray(model(th), dtype=float)
        jac = jax.jacfwd(model)(th)
        cinv = _inverse(cov)
        return cls(th, mu, jac, cinv, jac.T @ cinv @ jac, model)

    @property
    def weights(self):
        r""":math:`\nabla\mu^T C^{-1}`, shape ``(P, N)``: :math:`t` is ``weights @ (d - mu_star)``."""
        return self.jacobian.T @ self.cov_inv

    def compress(self, d):
        r""":math:`t = \nabla\mu_*^T C^{-1}(d - \mu_*)`, shape ``(P,)``, for data ``d``."""
        return self.weights @ (jnp.asarray(d, dtype=float) - self.mu_star)

    def estimate(self, d):
        r""":math:`\hat\theta = \theta_* + F^{-1}t`, the quasi-maximum-likelihood estimator, shape ``(P,)``."""
        return self.theta_star + jnp.linalg.solve(self.fisher, self.compress(d))

    def model_statistics(self, theta):
        r""":math:`t(\theta)`, the compressed statistics of the model at ``theta``."""
        return self.compress(self.model(jnp.asarray(theta, dtype=float)))

    def log_likelihood(self, theta, t_obs):
        r"""The Gaussian log-likelihood of ``t_obs`` at ``theta``, covariance :math:`F`, normalisation dropped."""
        r = self.model_statistics(theta) - jnp.asarray(t_obs, dtype=float)
        return -0.5 * r @ jnp.linalg.solve(self.fisher, r)
