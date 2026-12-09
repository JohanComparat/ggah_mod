r"""What a tracer pair needs, beyond its real-space spectrum, to be put in redshift space.

This module takes a halo field, two tracers and the growth rate :math:`f`, and
returns :class:`RedshiftSpaceTerms`: the large-scale biases, the linear
spectra that carry the Kaiser velocity terms, and the one-halo pairs split by
how their members move.
Layer 5 reads them in :func:`~ggah_mod.observables.real_space.wp` and
:func:`~ggah_mod.observables.redshift_space.xi_multipoles`; the module docstring
of :mod:`~ggah_mod.observables.redshift_space` gives the equations.

Nothing here runs unless a caller asks for it: the real-space spectra of
:mod:`~ggah_mod.spectra.tracers` do not read this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .pair import pair_1h_by_velocity
from .pk import linear_spectrum, two_halo_amplitude
from .spec import PkOptions, overlap_of
from .transition import one_halo_transition

__all__ = ["RedshiftSpaceTerms", "redshift_space_terms", "large_scale_bias",
           "two_halo_amplitude_of", "satellite_displacement", "RSD_MODELS"]

#: The Kaiser models :func:`redshift_space_terms` builds terms for.
RSD_MODELS = ("vdb13", "halo")


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class RedshiftSpaceTerms:
    r"""One tracer pair's redshift-space terms, on one field.

    Attributes
    ----------
    f : array, scalar
        Linear growth rate :math:`{\rm d}\ln D/{\rm d}\ln a` at the field's
        redshift.
    bias_a, bias_b : array, scalar
        Large-scale bias of each tracer, :math:`\mathcal I(k_{\min})`.
    p_cross : array (Nk,) or None
        :math:`\tfrac12(\mathcal I_a+\mathcal I_b)P_{\rm L}` [(Mpc/h)^3]; halo
        model only.
    p_lin : array (Nk,) or None
        :math:`P_{\rm L}` [(Mpc/h)^3], the spectrum of the two-halo term; halo
        model only.
    pair_pe, pair_ee : array (Nk, NM) or None
        One-halo pairs of a central with a satellite and of two satellites,
        multiplied by :math:`{\rm d}n/{\rm d}M`, the mass quadrature weights and
        the one-halo transition, so that a sum over the mass axis is the
        one-halo spectrum of that class [(Mpc/h)^3]; with ``fog`` only.
    sigma_pi : array (NM,) or None
        Line-of-sight displacement of a satellite [comoving Mpc/h],
        :math:`\sigma_v(1+z)/100E(z)`; with ``fog`` only.
    model : str
        Static: ``"vdb13"`` or ``"halo"``.
    fog : bool
        Static.
    """

    f: jnp.ndarray
    bias_a: jnp.ndarray
    bias_b: jnp.ndarray
    p_cross: jnp.ndarray | None = None
    p_lin: jnp.ndarray | None = None
    pair_pe: jnp.ndarray | None = None
    pair_ee: jnp.ndarray | None = None
    sigma_pi: jnp.ndarray | None = None
    model: str = "vdb13"
    fog: bool = False

    def tree_flatten(self):
        return ((self.f, self.bias_a, self.bias_b, self.p_cross, self.p_lin,
                 self.pair_pe, self.pair_ee, self.sigma_pi),
                (self.model, self.fog))

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, *aux)


def _components(field, tracer, sectors, params):
    """``[(component, weights)]`` of one tracer."""
    from .tracers import build_weights, resolve
    spec = resolve(tracer)
    return [(c, build_weights(c, field, sectors, params)) for c in spec.components]


def two_halo_amplitude_of(field, tracer, sectors, params, *,
                          options: PkOptions = PkOptions()):
    r""":math:`\mathcal I(k)` of a tracer, summed over its components, shape ``(Nk,)``.

    The two-halo term of a pair is :math:`P_{\rm L}\mathcal I_a\mathcal I_b`
    (:func:`~ggah_mod.spectra.pk.pk_2h`), and a tracer's amplitude is the sum of
    its components' :func:`~ggah_mod.spectra.pk.two_halo_amplitude`.
    """
    return _amplitude(field, _components(field, tracer, sectors, params),
                      options)


def _amplitude(field, comps, options):
    """:math:`\\sum_i \\mathcal I_i(k)` over ``[(component, weights)]``."""
    parts = [two_halo_amplitude(field, w, options) for _, w in comps]
    return sum(parts[1:], parts[0])


def large_scale_bias(field, tracer, sectors, params, *,
                     options: PkOptions = PkOptions()):
    r"""Large-scale bias of a tracer, :math:`\mathcal I(k_{\min})`, the
    two-halo amplitude at the field's smallest wavenumber.

    This is the bias the model's own two-halo term carries as
    :math:`k \to 0`, the weighted :math:`\bar b` of van den Bosch et al. (2013,
    Eq. 50) with the low-mass counterterm and the neutrino leg included.
    """
    return two_halo_amplitude_of(field, tracer, sectors, params,
                                 options=options)[0]


def redshift_space_terms(field, a, b, sectors: dict, params: dict, *, f,
                         model: str, fog: bool = False, kinematics=None,
                         options: PkOptions = PkOptions(),
                         transition_params=None,
                         overlaps: dict | None = None) -> RedshiftSpaceTerms:
    r"""The redshift-space terms of the pair ``(a, b)`` on ``field``.

    Parameters
    ----------
    field : HaloField
    a, b : str or TracerSpec
        The two tracers, as for :func:`~ggah_mod.spectra.tracers.spectrum`.
    sectors, params : dict
        As for :func:`~ggah_mod.spectra.tracers.spectrum`.
    f : float or array
        Linear growth rate at ``field.z``; required, since it depends on the
        cosmology and the field does not carry it.  With the default cold
        two-halo spectrum, ``growth_rate(z, cosmo, pk, variant="cold")``
        (:func:`~ggah_mod.cosmology.growth.growth_rate`) is the consistent one.
    model : str
        ``"vdb13"`` or ``"halo"``; required.  See
        :mod:`~ggah_mod.observables.redshift_space`.
    fog : bool
        Fingers of God, for ``model="halo"`` and discrete tracers.
    kinematics : KinematicsParams, optional
        The satellites' velocity bias :math:`b_v`; ``None`` takes the declared
        default, :math:`b_v = 1`.
    options : PkOptions
    transition_params : TransitionParams, optional
        As for :func:`~ggah_mod.spectra.pk.pk_cross`.
    overlaps : dict, optional
        As for :func:`~ggah_mod.spectra.tracers.spectrum`.
    """
    if model not in RSD_MODELS:
        raise ValueError(f"unknown redshift-space model {model!r}; expected one "
                         f"of {RSD_MODELS}")
    if fog and model != "halo":
        raise ValueError(
            "fingers of God need model='halo'.  model='vdb13' applies the "
            "Kaiser factors to the whole correlation function, one-halo pairs "
            "included, so a velocity dispersion on top would move those pairs "
            "twice.")

    f = jnp.asarray(f)
    comps_a = _components(field, a, sectors, params)
    comps_b = _components(field, b, sectors, params)
    amp_a = _amplitude(field, comps_a, options)
    amp_b = _amplitude(field, comps_b, options)
    terms = dict(f=f, bias_a=amp_a[0], bias_b=amp_b[0], model=model, fog=fog)
    if model == "vdb13":
        return RedshiftSpaceTerms(**terms)

    p_lin = linear_spectrum(field, options)
    terms.update(p_cross=0.5 * (amp_a + amp_b) * p_lin, p_lin=p_lin)
    if not fog:
        return RedshiftSpaceTerms(**terms)

    pe, ee = _velocity_pairs(field, comps_a, comps_b, options,
                             transition_params, overlaps or {})
    terms.update(pair_pe=pe, pair_ee=ee,
                 sigma_pi=satellite_displacement(field, kinematics))
    return RedshiftSpaceTerms(**terms)


def satellite_displacement(field, kinematics=None):
    r""":math:`\sigma_\pi(M) = \sigma_v(M)(1+z)/100E(z)` [comoving Mpc/h], shape ``(NM,)``.

    The line-of-sight displacement in redshift space of a satellite whose
    peculiar velocity has the dispersion :math:`\sigma_v(M)` [km/s] of
    :func:`~ggah_mod.sectors.kinematics.halo_velocity_dispersion`.
    """
    from ..cosmology.background import hubble_e
    from ..sectors.kinematics import KinematicsParams, halo_velocity_dispersion
    if kinematics is None:
        kin = KinematicsParams()
    elif isinstance(kinematics, dict):
        kin = KinematicsParams(**kinematics)
    else:
        kin = kinematics
    sigma_v = halo_velocity_dispersion(field, kin)
    return sigma_v * (1.0 + field.z) / (100.0 * hubble_e(field.z, field.cosmo))


def _velocity_pairs(field, comps_a, comps_b, options, transition_params,
                    overlaps):
    r"""``(pair_pe, pair_ee)`` summed over the component pairs, each
    ``(Nk, NM)`` or ``None``."""
    from .tracers import _branch_overlap
    n_k = int(jnp.atleast_1d(field.k).shape[-1])
    weight = (field.dndm * field.quadrature_measure())[None, :] * one_halo_transition(
        linear_spectrum(field, options), field.k,
        transition=options.one_halo_transition, params=transition_params)[:, None]
    pe = ee = None
    for ca, wa in comps_a:
        for cb, wb in comps_b:
            for w in (wa, wb):
                if not w.discrete:
                    raise ValueError(
                        f"fingers of God need discrete tracers, and "
                        f"{w.name!r} is a continuous field: it has no "
                        f"satellites whose velocities would displace it.")
            key = (ca.population, cb.population)
            ov = (overlaps.get(key) or overlaps.get(key[::-1])
                  or _branch_overlap(ca, cb, wa, wb)
                  or overlap_of(ca, cb, a_discrete=wa.discrete,
                                b_discrete=wb.discrete))
            _, p_e, e_e = pair_1h_by_velocity(wa, wb, n_k, overlap=ov)
            if p_e is not None:
                pe = p_e * weight if pe is None else pe + p_e * weight
            if e_e is not None:
                ee = e_e * weight if ee is None else ee + e_e * weight
    return pe, ee
