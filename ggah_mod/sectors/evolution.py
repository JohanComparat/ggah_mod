r"""Parameters linear in :math:`\log_{10}(1+z)`, kept inside their boxes.

Every sector's redshift slope ``<name>_zslope`` evolves its parameter this way,
pivoted at :math:`z = 0`: the AGN sector's ``delta2`` and ``log10_ferdf``
(:mod:`~ggah_mod.sectors.agn`) and the galaxy sector's nineteen parameters of
:data:`~ggah_mod.sectors.galaxies.GALAXY_ZSLOPE_PARAMS` (the iHOD, its two
high-mass terms and the halo quenching; :mod:`~ggah_mod.sectors.galaxies`).
"""

from __future__ import annotations

import jax.numpy as jnp

__all__ = ["evolve_in_redshift"]


def evolve_in_redshift(value, zslope, z, bounds):
    r"""A parameter linear in :math:`\log_{10}(1+z)`, kept inside its box.

    .. math::

        v(z) = {\rm clip}\big(v + s\log_{10}(1+z),\ \min(v_{\rm lo}, v),\
                                \max(v_{\rm hi}, v)\big),

    with :math:`[v_{\rm lo}, v_{\rm hi}]` = ``bounds``, the box of the
    parameter.

    **Exact at zero.**  At ``zslope`` = 0, or at :math:`z = 0`, the sum is
    :math:`v + 0` and the clip leaves it unchanged, so the value is ``value``
    to the last bit, inside the box or not: the box of the clip is widened to
    hold ``value`` itself.  ``value`` keeps meaning the local, :math:`z = 0`
    one, which is what its prior constrains.  The clip stops the term from
    carrying the parameter out of its box at high redshift, where its gradient
    is zero.
    """
    lo, hi = bounds
    v = value + zslope * jnp.log10(1.0 + jnp.asarray(z))
    return jnp.clip(v, jnp.minimum(lo, value), jnp.maximum(hi, value))
