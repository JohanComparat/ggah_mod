r"""Blinding of a data vector by a model shift at an unknown parameter point (Muir et al. 2020).

This module takes a data vector, a model :math:`\mu(\theta)`, a reference point
:math:`\theta_{\rm ref}` and a secret key, and returns the blinded data

.. math::

    d_{\rm b} = d\;\frac{\mu(\theta_{\rm ref} + \Delta\theta)}{\mu(\theta_{\rm ref})}
    \quad\text{(multiplicative)},\qquad
    d_{\rm b} = d + \mu(\theta_{\rm ref} + \Delta\theta) - \mu(\theta_{\rm ref})
    \quad\text{(additive)},

with the shift :math:`\Delta\theta` drawn from the key (:class:`Blinding`).
A fit of :math:`d_{\rm b}` with the model then lands near
:math:`\hat\theta + \Delta\theta` rather than :math:`\hat\theta`, and every
consistency test between subsets of the data, which compares fits with each
other, is unchanged.
The multiplicative form is the one Muir et al. (2020) apply to two-point
functions; the additive form suits a data vector that crosses zero, where a
ratio is undefined.

The shift
---------

:math:`\Delta\theta_i` is uniform in :math:`[-w_i, w_i]` for each blinded
parameter, with the widths :math:`w_i` given by the analysis (for instance
several times the expected error of :math:`S_8`).
It is drawn from a NumPy generator seeded with the SHA-256 digest of the key,
so the same key gives the same shift on any machine, and the shift never needs
to be written down.
:class:`Blinding` does not print the shift: its ``repr`` shows the parameter
names, the widths and an eight-character fingerprint of the key, so two people
can check they hold the same blinding without seeing it.
:meth:`Blinding.reveal` returns the shift, for the unblinding.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable

import jax.numpy as jnp
import numpy as np

__all__ = ["Blinding", "MODES"]

#: The two forms of the blinding factor.
MODES = ("multiplicative", "additive")


def _seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


@dataclass(frozen=True)
class Blinding:
    r"""A blinding of one data vector: the model, the reference point and the hidden shift.

    Parameters
    ----------
    model : callable
        ``model(theta) -> mu``, ``theta`` of shape ``(P,)``.
    theta_ref : array, shape (P,)
        The reference point, typically the fiducial cosmology of the analysis.
    widths : array, shape (P,)
        Half-widths of the uniform shift per parameter; 0 leaves a parameter
        unblinded.
    key : str
        The secret; the shift is a deterministic function of it.
    mode : {"multiplicative", "additive"}
        The form of the factor (module docstring).
    names : tuple of str, optional
        Parameter names, for the ``repr``.
    """

    model: Callable
    theta_ref: np.ndarray
    widths: np.ndarray
    key: str = field(repr=False)
    mode: str = "multiplicative"
    names: tuple = ()

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"unknown blinding mode {self.mode!r}; expected one of {MODES}")
        th = np.asarray(self.theta_ref, dtype=float)
        w = np.asarray(self.widths, dtype=float)
        if th.shape != w.shape or th.ndim != 1:
            raise ValueError("theta_ref and widths must be 1-d arrays of the same length")
        if np.any(w < 0):
            raise ValueError("the widths of the shift must be non-negative")
        if not self.key:
            raise ValueError("a blinding needs a non-empty key")
        object.__setattr__(self, "theta_ref", th)
        object.__setattr__(self, "widths", w)

    def __repr__(self):
        names = self.names or tuple(f"theta{i}" for i in range(self.widths.size))
        w = ", ".join(f"{n}: +-{x:g}" for n, x in zip(names, self.widths))
        return f"Blinding({self.mode}; {w}; key {self.fingerprint})"

    @property
    def fingerprint(self) -> str:
        """The first eight hex characters of the SHA-256 of the key: safe to share."""
        return hashlib.sha256(self.key.encode()).hexdigest()[:8]

    def reveal(self) -> np.ndarray:
        r""":math:`\Delta\theta`, shape ``(P,)``: call it only to unblind."""
        rng = np.random.default_rng(_seed(self.key))
        return rng.uniform(-1.0, 1.0, self.widths.size) * self.widths

    def _factor(self):
        mu_ref = jnp.asarray(self.model(jnp.asarray(self.theta_ref)), dtype=float)
        mu_b = jnp.asarray(self.model(jnp.asarray(self.theta_ref + self.reveal())), dtype=float)
        if self.mode == "multiplicative":
            if bool(jnp.any(mu_ref == 0.0)):
                raise ValueError("the model is zero at the reference point in some element: "
                                 "a multiplicative blinding is undefined there; use mode='additive'")
            return mu_b / mu_ref
        return mu_b - mu_ref

    def apply(self, d):
        r"""The blinded data :math:`d_{\rm b}`, same shape as ``d``."""
        d = jnp.asarray(d, dtype=float)
        f = self._factor()
        return d * f if self.mode == "multiplicative" else d + f

    def remove(self, d_blind):
        r"""The data before blinding, from :math:`d_{\rm b}`: the inverse of :meth:`apply`."""
        d_blind = jnp.asarray(d_blind, dtype=float)
        f = self._factor()
        return d_blind / f if self.mode == "multiplicative" else d_blind - f
