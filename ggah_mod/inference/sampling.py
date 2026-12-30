r"""Hamiltonian Monte Carlo with the No-U-Turn sampler on a box of named parameters.

This module takes a log-likelihood of a parameter vector and the parameters'
boxes and priors, and returns posterior samples drawn with NUTS (Hoffman &
Gelman 2014), through NumPyro (the default) or BlackJAX.

:class:`ParameterSpace` holds the names, the boxes and the priors, built from
the :class:`~ggah_mod.sectors.params.Param` declarations of any
:class:`~ggah_mod.sectors.params.SectorParams` class
(:meth:`ParameterSpace.from_params`) or given directly.
The sampler works in unbounded coordinates
:math:`u_i = {\rm logit}[(\theta_i - a_i)/(b_i - a_i)]`, so a proposal never
leaves the box, and the log-density it sees carries the Jacobian of the map,

.. math::

    \ln p(u) = \ln L(\theta(u)) + \ln\pi(\theta(u))
             + \sum_i \ln\frac{\partial\theta_i}{\partial u_i}.

A flat prior on the box is therefore flat in :math:`\theta`, as declared.
The gradient of :math:`\ln L` is the model's own (``jax.grad``), so the
likelihood must be written in JAX.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from ..sectors.params import Flat

__all__ = ["ParameterSpace", "nuts", "BACKENDS"]

#: The libraries :func:`nuts` can run on.
BACKENDS = ("numpyro", "blackjax")


@dataclass(frozen=True)
class ParameterSpace:
    r"""Named parameters with their boxes and priors, and the map to unbounded coordinates.

    Attributes
    ----------
    names : tuple of str
    lower, upper : array, shape (P,)
        The box.
    priors : tuple of Prior
        One per parameter, each with ``log_prob``; :class:`Flat` is flat on the box.
    """

    names: tuple
    lower: np.ndarray
    upper: np.ndarray
    priors: tuple

    def __post_init__(self):
        lo = np.asarray(self.lower, dtype=float)
        hi = np.asarray(self.upper, dtype=float)
        if not (len(self.names) == lo.size == hi.size == len(self.priors)):
            raise ValueError("names, lower, upper and priors must have one entry per parameter")
        if not np.all(np.isfinite(lo) & np.isfinite(hi) & (hi > lo)):
            raise ValueError("every parameter needs a finite box with upper > lower")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)

    @classmethod
    def from_params(cls, params_cls, names=None) -> "ParameterSpace":
        """The space of ``names`` (all by default) of a ``SectorParams`` class, from its declarations."""
        decl = params_cls._PARAMS
        names = tuple(decl) if names is None else tuple(names)
        unknown = [n for n in names if n not in decl]
        if unknown:
            raise KeyError(f"{params_cls.__name__} has no parameters {unknown}")
        return cls(names, [decl[n].bounds[0] for n in names],
                   [decl[n].bounds[1] for n in names], tuple(decl[n].prior for n in names))

    @classmethod
    def flat(cls, names, lower, upper) -> "ParameterSpace":
        """A space with flat priors on the boxes."""
        return cls(tuple(names), lower, upper, tuple(Flat() for _ in names))

    @property
    def size(self) -> int:
        return len(self.names)

    def to_unbounded(self, theta):
        r""":math:`u = {\rm logit}[(\theta - a)/(b - a)]`."""
        x = (jnp.asarray(theta, dtype=float) - self.lower) / (self.upper - self.lower)
        return jnp.log(x) - jnp.log1p(-x)

    def from_unbounded(self, u):
        r""":math:`(\theta, \sum\ln\partial\theta/\partial u)` from unbounded ``u``."""
        u = jnp.asarray(u, dtype=float)
        width = self.upper - self.lower
        theta = self.lower + width * jax.nn.sigmoid(u)
        log_jac = jnp.sum(jnp.log(width) + jax.nn.log_sigmoid(u) + jax.nn.log_sigmoid(-u))
        return theta, log_jac

    def log_prior(self, theta):
        """The sum of the declared log-priors at ``theta`` (no box term)."""
        theta = jnp.asarray(theta, dtype=float)
        return sum(jnp.sum(p.log_prob(theta[i])) for i, p in enumerate(self.priors))

    def log_density(self, log_likelihood: Callable) -> Callable:
        r"""``f(u)``: the log-posterior in unbounded coordinates, with the Jacobian."""

        def f(u):
            theta, log_jac = self.from_unbounded(u)
            return log_likelihood(theta) + self.log_prior(theta) + log_jac

        return f


def nuts(log_likelihood: Callable, space: ParameterSpace, init, *, num_warmup: int = 500,
         num_samples: int = 1000, seed: int = 0, target_accept: float = 0.8,
         backend: str = "numpyro") -> dict:
    r"""Posterior samples of ``space`` under ``log_likelihood``, drawn with NUTS.

    Parameters
    ----------
    log_likelihood : callable
        ``log_likelihood(theta) -> float``, ``theta`` of shape ``(P,)`` in the
        parameters' own units; written in JAX.
    space : ParameterSpace
        Names, boxes and priors.
    init : array, shape (P,)
        Starting point, strictly inside the box.
    num_warmup, num_samples : int
        Adaptation steps (step size and a diagonal mass matrix) and kept draws.
    seed : int
        Seed of the sampler's random key.
    target_accept : float
        Target acceptance probability of the step-size adaptation.
    backend : {"numpyro", "blackjax"}

    Returns
    -------
    dict
        ``samples`` (``(num_samples, P)`` in the parameters' units), ``names``,
        ``log_density`` (per draw, unbounded coordinates), ``divergences``
        (count) and ``backend``.
    """
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")
    init = np.asarray(init, dtype=float)
    if init.shape != (space.size,) or np.any(init <= space.lower) or np.any(init >= space.upper):
        raise ValueError("init must have one value per parameter, strictly inside the box")
    logp = space.log_density(log_likelihood)
    u0 = space.to_unbounded(init)
    rng = jax.random.PRNGKey(seed)

    if backend == "numpyro":
        from numpyro.infer import MCMC, NUTS

        kernel = NUTS(potential_fn=lambda u: -logp(u), target_accept_prob=target_accept)
        mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False)
        mcmc.run(rng, init_params=u0, extra_fields=("potential_energy", "diverging"))
        u = mcmc.get_samples()
        extra = mcmc.get_extra_fields()
        lp = -extra["potential_energy"]
        div = int(np.sum(np.asarray(extra["diverging"])))
    else:
        import blackjax

        k_warm, k_run = jax.random.split(rng)
        warm = blackjax.window_adaptation(blackjax.nuts, logp, target_acceptance_rate=target_accept)
        (state, par), _ = warm.run(k_warm, u0, num_steps=num_warmup)
        step = jax.jit(blackjax.nuts(logp, **par).step)

        def body(st, key):
            st, info = step(key, st)
            return st, (st.position, st.logdensity, info.is_divergent)

        keys = jax.random.split(k_run, num_samples)
        _, (u, lp, divs) = jax.lax.scan(body, state, keys)
        div = int(np.sum(np.asarray(divs)))

    theta = jax.vmap(lambda x: space.from_unbounded(x)[0])(jnp.asarray(u))
    return {"samples": np.asarray(theta), "names": space.names, "log_density": np.asarray(lp),
            "divergences": div, "backend": backend}
