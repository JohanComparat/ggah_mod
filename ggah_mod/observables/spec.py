r"""The statistics a data vector holds, and the power spectra they need.

A list of :class:`Statistic` in, one ``jax.jit``-able function of the parameters
out.  The list is static: every field is a hashable, array-free value, so the
whole spec lives in a treedef and only the parameters are traced.  So the
output shapes are fixed and ``jax.jacfwd`` of a data vector exists, which
``DIFFERENTIABLE`` is for.

De-duplication of the spectra
-----------------------------

``w_p^{gg}``, ``ΔΣ^{gm}`` and ``C_ℓ^{gy}`` share tracers and redshifts;
computing each statistic independently evaluates the galaxy weights three times
and :math:`P_{gg}` twice.  :meth:`ObservableSpec.resolve` unions the redshifts
and canonicalises each pair, so each :math:`P_{ab}(k, z)` is computed once and
every statistic reads the one it needs.

Order of the data vector
------------------------

JAX flattens a ``dict`` pytree sorted by key, not by insertion order.  So
``jax.jacfwd`` of a ``dict[name, array]`` reorders its rows against the order
the spec was written in, and a Fisher matrix built from it stops matching the
covariance it is paired with, with nothing raising, because both are still
matrices of the right size.  :func:`make_model` therefore returns the dict and
an explicit concatenation whose :attr:`Plan.slices` come from the spec order,
and ``tests/test_spec.py`` asserts the two orders differ where sorting would
change them.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ..numerics import log_grid
from .real_space import CAP_OUTER
from ..spectra.spec import PkOptions

__all__ = ["Statistic", "Wp", "DeltaSigma", "Xi", "XiMultipole", "TauKsz",
           "Cl", "WTheta", "ObservableSpec", "Plan", "make_model", "KINDS",
           "DEFAULT_WTHETA_ELL"]

#: The statistics this layer knows how to compute.
KINDS = ("wp", "delta_sigma", "xi", "tau_ksz", "cl", "wtheta", "xi_ell")

#: The real-space statistics, each evaluated at its own redshift.
_REAL_SPACE = ("wp", "delta_sigma", "xi", "tau_ksz", "xi_ell")

#: ``kind -> the redshift-space options it accepts``.
_RSD_OPTIONS = {"wp": ("vdb13", "halo"), "xi_ell": ("vdb13", "halo"),
                "cl": ("kaiser",), "wtheta": ("kaiser",)}


@dataclass(frozen=True)
class Statistic:
    """One wanted measurement: frozen, hashable and free of arrays.

    ``x``, the abscissa (:math:`r_p` or :math:`r` in Mpc/h, :math:`\\ell`, or
    :math:`\\theta` in radians), is a ``tuple`` of floats rather than an array:
    an array here would become a pytree leaf, and a traced :math:`\\ell` grid
    breaks ``jacfwd``'s fixed output shape as a traced band edge would.
    """

    name: str
    kind: str
    a: str
    b: str
    x: tuple[float, ...]
    z: float | None = None
    pi_max: float | None = None
    kernel_a: str | None = None
    kernel_b: str | None = None
    beam_a: str | None = None
    beam_b: str | None = None
    #: For ``wtheta``: the intermediate multipole grid the projection runs on.
    #: Part of the spec, not a hidden default, because ``w(theta)`` inherits its
    #: accuracy from it.
    ell: tuple[float, ...] = ()
    #: Redshift-space distortions: ``None`` (real space), ``"vdb13"`` or
    #: ``"halo"`` for ``wp`` and ``xi_ell``, ``"kaiser"`` for ``cl`` and
    #: ``wtheta`` with ``non_limber``.
    rsd: str | None = None
    #: Fingers of God, with ``rsd="halo"``.
    fog: bool = False
    #: For ``xi_ell``: the Legendre order, 0, 2 or 4.
    multipole: int | None = None
    #: For ``cl`` and ``wtheta``: add the non-Limber correction of
    #: :mod:`~ggah_mod.observables.nonlimber` to number-counts pairs.
    non_limber: bool = False
    #: The multipole above which that correction is zero; ``None`` takes
    #: :data:`~ggah_mod.observables.nonlimber.NON_LIMBER_ELL_MAX`.
    non_limber_ell_max: float | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown statistic kind {self.kind!r}; expected "
                             f"one of {list(KINDS)}")
        if not self.x:
            raise ValueError(f"statistic {self.name!r} has an empty abscissa")
        self._check_options()
        if self.kind in _REAL_SPACE \
                and self.z is None:
            raise ValueError(
                f"{self.name!r} is a real-space statistic and needs a `z`: it "
                f"is evaluated at one redshift, and there is no default "
                f"because which one is a property of the sample.")
        if self.kind in ("cl", "wtheta") and (self.kernel_a is None
                                              or self.kernel_b is None):
            raise ValueError(
                f"{self.name!r} is a projected statistic and needs a radial "
                f"kernel for each leg; they are what turn a 3D field into "
                f"something on the sky, and lensing exists only as one.")

    def _check_options(self):
        """The 1.8.0 options: each on the kinds that have it, off elsewhere."""
        allowed = _RSD_OPTIONS.get(self.kind, ())
        if self.rsd is not None and self.rsd not in allowed:
            raise ValueError(
                f"{self.name!r} ({self.kind}) does not take rsd={self.rsd!r}; "
                f"it takes {allowed or 'none'}.")
        if self.fog and self.rsd != "halo":
            raise ValueError(
                f"{self.name!r}: fingers of God need rsd='halo'.  With "
                f"rsd='vdb13' the Kaiser factors already move the one-halo "
                f"pairs, and without rsd there is no redshift space.")
        if self.kind == "xi_ell":
            if self.rsd is None:
                raise ValueError(
                    f"{self.name!r}: a multipole needs rsd='vdb13' or 'halo'.  "
                    f"In real space only the monopole is non-zero, and it is "
                    f"`Xi`.")
            if self.multipole not in (0, 2, 4):
                raise ValueError(f"{self.name!r}: multipole must be 0, 2 or 4, "
                                 f"got {self.multipole!r}")
        elif self.multipole is not None:
            raise ValueError(f"{self.name!r}: only kind 'xi_ell' takes a "
                             f"multipole")
        if self.kind in ("cl", "wtheta"):
            if self.rsd == "kaiser" and not self.non_limber:
                raise ValueError(
                    f"{self.name!r}: rsd='kaiser' needs non_limber=True.  The "
                    f"Kaiser term of an angular spectrum vanishes in the Limber "
                    f"approximation, so it exists only through the non-Limber "
                    f"correction.")
        elif self.non_limber or self.non_limber_ell_max is not None:
            raise ValueError(f"{self.name!r}: only 'cl' and 'wtheta' take "
                             f"non_limber")

    @property
    def needs_growth_rate(self) -> bool:
        """Whether evaluating this statistic needs :math:`f(z)`."""
        return self.rsd is not None

    @property
    def n(self) -> int:
        return len(self.x)


def Wp(name, a, b, rp, *, pi_max, z, rsd=None, fog=False) -> Statistic:
    r""":math:`w_p(r_p;\pi_{\max})`.  ``pi_max`` is required; see
    :func:`~ggah_mod.observables.real_space.wp`.

    ``rsd`` (``None``, ``"vdb13"`` or ``"halo"``) and ``fog`` select the
    redshift-space projection of :mod:`~ggah_mod.observables.redshift_space`;
    by default the projection is in real space.
    """
    return Statistic(name, "wp", a, b, tuple(float(v) for v in rp), z=float(z),
                     pi_max=float(pi_max), rsd=rsd, fog=bool(fog))


def XiMultipole(name, a, b, s, *, z, ell, rsd, fog=False) -> Statistic:
    r""":math:`\xi_\ell(s)` in redshift space, :math:`\ell \in \{0, 2, 4\}`.

    ``rsd`` (``"vdb13"`` or ``"halo"``) is required; see
    :func:`~ggah_mod.observables.redshift_space.xi_multipoles`.
    """
    return Statistic(name, "xi_ell", a, b, tuple(float(v) for v in s),
                     z=float(z), rsd=rsd, fog=bool(fog), multipole=int(ell))


def DeltaSigma(name, a, b, rp, *, z) -> Statistic:
    r""":math:`\Delta\Sigma(r_p)`.  ``b`` should be ``"matter"``."""
    return Statistic(name, "delta_sigma", a, b,
                     tuple(float(v) for v in rp), z=float(z))


def TauKsz(name, a, b, r_ap, *, z, r_grid=None) -> Statistic:
    r""":math:`\tau_{\rm kSZ}` through a compensated aperture, at ``r_ap``.

    The abscissa is the aperture radius [comoving Mpc/h], not a separation,
    because a stacked kinetic-SZ measurement reports that: the estimator that
    removes the primary CMB is the aperture filter, so a profile at a radius is
    not the measured quantity.  See
    :func:`~ggah_mod.observables.real_space.compensated_aperture`.

    ``b`` should be ``"electrons"``, the tracer of every free electron, and
    ``a`` the galaxy sample being stacked on; an auto-spectrum answers a
    different question (:func:`~ggah_mod.observables.real_space.tau_ksz`).

    ``r_grid`` is the internal grid the profile is tabulated on before
    filtering.  It is part of the spec, as ``WTheta``'s ``ell`` is, because the
    statistic inherits its accuracy from it.  ``None`` takes 256 points
    log-spaced from a decade inside the smallest aperture to
    :math:`\sqrt2\times` the largest, what the filter needs at each end.
    """
    r_ap = tuple(float(v) for v in r_ap)
    if r_grid is None:
        lo, hi = min(r_ap) / 10.0, CAP_OUTER * max(r_ap)
        r_grid = tuple(float(v) for v in log_grid(lo, hi, 256))
    else:
        r_grid = tuple(float(v) for v in r_grid)
    return Statistic(name, "tau_ksz", a, b, r_ap, z=float(z), ell=r_grid)


def Xi(name, a, b, r, *, z) -> Statistic:
    r""":math:`\xi(r)`."""
    return Statistic(name, "xi", a, b, tuple(float(v) for v in r), z=float(z))


def Cl(name, a, b, ell, *, kernel_a, kernel_b, beam_a=None,
       beam_b=None, non_limber=False, rsd=None,
       non_limber_ell_max=None) -> Statistic:
    r""":math:`C_\ell^{ab}`.  ``beam_*`` name one entry of the beams mapping.

    ``non_limber=True`` adds the correction of
    :mod:`~ggah_mod.observables.nonlimber` (number-counts kernels only), and
    ``rsd="kaiser"`` its Kaiser term; both are off by default.
    """
    return Statistic(name, "cl", a, b, tuple(float(v) for v in ell),
                     kernel_a=kernel_a, kernel_b=kernel_b,
                     beam_a=beam_a, beam_b=beam_b, non_limber=bool(non_limber),
                     rsd=rsd, non_limber_ell_max=non_limber_ell_max)


#: The default intermediate multipole grid for a ``w(theta)``.
#:
#: Wide, because ``w(theta)`` inherits its accuracy from it: a grid stopping at
#: the multipoles someone happened to plot would truncate the transform rather
#: than the plot.
#:
#: **Built with numpy, and that is not a style choice.**  This was
#: ``10.0 ** jnp.linspace(0.0, 5.0, 256)``, evaluated at import time in whatever
#: dtype JAX was configured for and then widened by ``float()`` -- so the tuple
#: held *float32-rounded values inside float64 Python floats*, with nothing in
#: the object recording where they came from.  Two processes differing only in
#: ``JAX_ENABLE_X64`` projected ``w(theta)`` onto different multipole grids.
#: That is a provenance bug rather than a precision one, and it is exactly the
#: kind the widening hides: ``make_fftlog`` reads float64 off the tuple,
#: applies the tolerance float64 has earned, and refuses a grid whose
#: deviation is 3.3e9 eps64.
DEFAULT_WTHETA_ELL = tuple(float(v) for v in log_grid(1.0, 1e5, 256))


def WTheta(name, a, b, theta, *, kernel_a, kernel_b, ell=None,
           beam_a=None, beam_b=None, non_limber=False, rsd=None,
           non_limber_ell_max=None) -> Statistic:
    r""":math:`w(\theta)`, through :math:`C_\ell`.

    ``theta`` is in radians; ``ell`` defaults to :data:`DEFAULT_WTHETA_ELL`.
    ``non_limber`` and ``rsd`` are those of :func:`Cl`, applied to the
    intermediate :math:`C_\ell`.
    """
    return Statistic(name, "wtheta", a, b, tuple(float(v) for v in theta),
                     kernel_a=kernel_a, kernel_b=kernel_b,
                     beam_a=beam_a, beam_b=beam_b,
                     ell=DEFAULT_WTHETA_ELL if ell is None
                     else tuple(float(v) for v in ell),
                     non_limber=bool(non_limber), rsd=rsd,
                     non_limber_ell_max=non_limber_ell_max)


@dataclass(frozen=True)
class Plan:
    """The resolved form of an :class:`ObservableSpec`, all static."""

    statistics: tuple[Statistic, ...]
    #: Canonically ordered, de-duplicated tracer-name pairs.
    pairs: tuple[tuple[str, str], ...]
    #: Every redshift a spectrum is needed at, once -- the projection grid
    #: plus each real-space statistic's own.
    z_nodes: tuple[float, ...]
    #: ``(name, start, stop)`` into the concatenated data vector, **in spec
    #: order** -- not sorted, which is what a dict would give.
    slices: tuple[tuple[str, int, int], ...]
    #: The projection grid alone, **in its own order**.
    #:
    #: Kept apart from :attr:`z_nodes` rather than filtered out of it: a
    #: ``C_l`` stack has to line up row-for-row with its kernels' chi grid, and
    #: a real-space statistic at some other redshift joins ``z_nodes`` without
    #: belonging in that stack.  Merging the two is a shape error on a good day
    #: and a silently misaligned projection on a bad one.
    z_proj: tuple[float, ...] = ()
    #: Every ``(pair, z)`` some statistic actually reads, once, sorted by
    #: ``(z, pair)``.
    #:
    #: :attr:`pairs` and :attr:`z_nodes` are honest summaries -- which tracers
    #: appear, and which redshifts -- but their *product* is not the work.
    #: Fitting complementary probes at different redshifts is exactly the case
    #: where it is much larger: a spec with clustering and lensing at one
    #: redshift, clustering at a second and an AGN correlation at a third needs
    #: four spectra out of a nine-element product, and adding one ``C_l`` on a
    #: 32-node Limber grid makes it 34 out of 99.  Computing the product means
    #: evaluating the tSZ pair at the galaxy redshift and both galaxy pairs at
    #: every projection node, and no statistic ever reads any of them.
    needs: tuple[tuple[tuple[str, str], float], ...] = ()

    @property
    def size(self) -> int:
        return self.slices[-1][2] if self.slices else 0

    def pairs_at(self, z: float) -> tuple[tuple[str, str], ...]:
        """The pairs some statistic reads at ``z``, in :attr:`needs` order.

        A method rather than an inline filter in :func:`make_model`, so that a
        test can assert the sparsity on the plan itself.
        """
        zf = float(z)
        return tuple(pair for pair, zz in self.needs if zz == zf)


def _canonical(a: str, b: str) -> tuple[str, str]:
    """``(a, b)`` sorted by name.

    Sorted rather than a ``frozenset``: a set of one element cannot tell
    :math:`P_{gg}` from a cross of two tracers that happen to share a name, and
    the auto case has a different pair rule.
    """
    return (a, b) if a <= b else (b, a)


@dataclass(frozen=True)
class ObservableSpec:
    """The list of wanted statistics."""

    statistics: tuple[Statistic, ...]

    def __post_init__(self):
        names = [s.name for s in self.statistics]
        if len(set(names)) != len(names):
            dupes = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(
                f"two statistics share a name: {dupes}.  Names index the output "
                f"dict and the data-vector slices, so a duplicate silently "
                f"drops one of them.")

    def resolve(self, *, z_proj: tuple[float, ...] = ()) -> Plan:
        """De-duplicate into a :class:`Plan`.

        ``z_proj`` is the projection grid, supplied by the caller because it
        comes from :func:`~ggah_mod.observables.kernels.limber_grid` and is
        shared by every projected statistic: a pair integrated on different
        grids has an inconsistent cross-covariance.
        """
        pairs, needs, slices, start = [], [], [], 0
        for s in self.statistics:
            pair = _canonical(s.a, s.b)
            if pair not in pairs:
                pairs.append(pair)
            # A projected statistic reads its pair at *every* node of the
            # shared grid; a real-space one at its own redshift and nowhere
            # else.  That asymmetry is the whole point of the sparse set.
            zs = z_proj if s.kind in ("cl", "wtheta") else (s.z,)
            for z in zs:
                entry = (pair, float(z))
                if entry not in needs:
                    needs.append(entry)
            slices.append((s.name, start, start + s.n))
            start += s.n
        # Sorted by (z, pair) so `make_model` can walk one redshift at a time
        # through fields its builder handed back in this same order.
        needs.sort(key=lambda e: (e[1], e[0]))
        z_nodes = sorted({z for _, z in needs})
        return Plan(tuple(self.statistics), tuple(pairs),
                    tuple(z_nodes), tuple(slices),
                    tuple(float(z) for z in z_proj), tuple(needs))

    def required_tracers(self) -> tuple[str, ...]:
        """Every tracer named, once, in first-appearance order."""
        seen = []
        for s in self.statistics:
            for name in (s.a, s.b):
                if name not in seen:
                    seen.append(name)
        return tuple(seen)


def make_model(spec: ObservableSpec, *, fields_at, sectors, kernels,
               beams=None, cosmo, backend=None,
               options: PkOptions | None = None, z_proj=(), field_at=None,
               k=None, growth_rate=None):
    r"""Compile a spec into ``params -> (dict, data_vector)``.

    The returned ``model(params, cosmo=None)`` compiles under ``jax.jit``.
    With ``cosmo`` given, that cosmology replaces the one passed here, it may
    be traced, and ``fields_at`` is called as ``fields_at(z_nodes, cosmo)``;
    ``k`` must then be given, since the transforms need concrete wavenumbers.

    Parameters
    ----------
    fields_at : callable
        ``(z0, z1, ...) -> (HaloField, HaloField, ...)``, one field per node in
        the order given.  It is supplied rather than built here, so that the
        caller states which linear spectrum produced each number.

        It takes the whole node set rather than one redshift, because layer 1
        is batched in the redshift and layer 2 is not.  A Boltzmann solve is
        memoised on the redshift tuple
        (:class:`~ggah_mod.cosmology.power._BoltzmannBase`), so a callable asked
        one redshift at a time pays a full solve for each: with this flavour's
        :attr:`~ggah_mod.backend.Backend.n_z_proj`, one solve per node on every
        evaluation of the returned model.
        :func:`~ggah_mod.halos.field.make_fields` is the builder this
        expects.
    sectors, kernels, beams : dict
        ``name -> object``, supplied for the same reason.  A kernel may also be
        a callable ``cosmo -> RadialKernel``, evaluated at the cosmology of each
        call, so that :math:`\chi(z)` follows a varied cosmology.
    z_proj : array
        The shared projection grid from
        :func:`~ggah_mod.observables.kernels.limber_grid`.
    field_at
        Refused: the one-redshift form, replaced by ``fields_at``.
    k : array, optional
        The wavenumbers [h/Mpc] of every field, as a NumPy array: the
        transforms build their rules from it, which needs concrete values.
        ``None`` reads ``field.k``, which is concrete only at a fixed
        cosmology outside a trace.
    growth_rate : callable, optional
        ``(z_tuple, cosmo) -> f``, the linear growth rate at each redshift,
        e.g. ``lambda zz, c: growth_rate(np.asarray(zz), c, pk,
        variant="cold")`` (:func:`~ggah_mod.cosmology.growth.growth_rate`).
        Required when a statistic has ``rsd`` set, and refused otherwise.
        Statistics with ``rsd`` read the ``"kinematics"`` entry of the
        parameters, a :class:`~ggah_mod.sectors.kinematics.KinematicsParams`,
        when it is there, and its declared defaults when it is not.

    Returns
    -------
    callable
        ``params -> (dict[name, array], concatenated)``.  Both, because JAX
        flattens a dict sorted by key, so ``jacfwd`` of it reorders the rows
        against the spec.  The concatenation follows :attr:`Plan.slices`, which
        is spec order.  The plan is attached as ``model.plan``.
    """
    from ..backend import resolve_backend
    from ..spectra.tracers import spectrum as pk_spectrum
    from .limber import c_ell
    from .real_space import (
        compensated_aperture, delta_sigma, tau_ksz, wp, xi,
    )
    from .transforms import cl_to_wtheta

    if field_at is not None:
        raise ValueError(
            "`field_at` is now `fields_at`, and it takes the whole redshift "
            "set at once rather than one redshift at a time.  The old shape "
            "made one linear-P(k) call per node, and a Boltzmann solve is "
            "memoised on the redshift tuple -- so a 64-node projection grid "
            "cost 64 solves per likelihood evaluation where it now costs two, "
            "and nothing in the output said so.  Pass "
            "`fields_at=lambda zz: make_fields(cosmo, backend, pk, zz)`.")

    b = resolve_backend(backend)
    options = options or PkOptions.from_backend(b)
    beams = beams or {}
    plan = spec.resolve(z_proj=tuple(float(z) for z in z_proj))
    k_static = None if k is None else np.asarray(k, dtype=float)
    cosmo_default = cosmo

    needs_f = any(s.needs_growth_rate for s in plan.statistics)
    if needs_f and growth_rate is None:
        names = [s.name for s in plan.statistics if s.needs_growth_rate]
        raise ValueError(
            f"{names} ask for redshift-space distortions, which need the "
            f"growth rate f(z); pass `growth_rate=` as a callable "
            f"(z_tuple, cosmo) -> f.")
    if growth_rate is not None and not needs_f:
        raise ValueError(
            "`growth_rate` was given but no statistic has `rsd` set, so it "
            "would be accepted and never read.")
    chi_static = None
    if any(s.non_limber for s in plan.statistics):
        from ..cosmology.background import comoving_distance
        if not plan.z_proj:
            raise ValueError("a non-Limber statistic needs the projection grid "
                             "`z_proj=`")
        # Static, at the cosmology given here: the fine grid of the non-Limber
        # transforms must be concrete, and it spans three times the projection
        # grid's range either way.
        chi_static = np.asarray(comoving_distance(np.asarray(plan.z_proj),
                                                  cosmo_default))
        for s in plan.statistics:
            if not s.non_limber:
                continue
            for name in (s.kernel_a, s.kernel_b):
                kv = kernels[name]
                if not callable(kv) and getattr(kv, "kind", "generic") != "number_counts":
                    raise ValueError(
                        f"{s.name!r}: non_limber needs number-counts kernels, "
                        f"and {name!r} is of kind {getattr(kv, 'kind', 'generic')!r}.")

    def model(params, cosmo=None):
        if cosmo is None:
            cosmo, fields = cosmo_default, fields_at(plan.z_nodes)
        else:
            fields = fields_at(plan.z_nodes, cosmo)
        kern = {name: kv(cosmo) if callable(kv) else kv
                for name, kv in kernels.items()}
        # One spectrum per (pair, z) that some statistic actually reads.
        #
        # `plan.needs` rather than `pairs x z_nodes`: the product computes
        # spectra nobody reads, and the gap widens precisely as the fit gets
        # more interesting -- see `Plan.needs`.  What this does *not* save is
        # fields: a `HaloField` is built at a redshift if any pair is wanted
        # there, so layer 2's sigma(M), dn/dM and concentration work is
        # unchanged and the saving is entirely layer-4 spectra.
        #
        # The fields themselves come in **one** call for the whole node set,
        # because layer 1 is batched in the redshift and layer 2 is not: asked
        # one at a time, each would make its own linear-P(k) request and a
        # Boltzmann solve is memoised on the redshift tuple.  See `fields_at`.
        fields = tuple(fields)
        if len(fields) != len(plan.z_nodes):
            raise ValueError(
                f"fields_at returned {len(fields)} fields for "
                f"{len(plan.z_nodes)} redshifts {plan.z_nodes}; the "
                f"correspondence is positional, so a short or long answer "
                f"would pair a spectrum with the wrong redshift and say "
                f"nothing.")

        from ..spectra.bnl import table_for
        cache = {}
        for z, field in zip(plan.z_nodes, fields):
            # One beyond-linear table per field, not per pair.
            tab = table_for(field, options)
            for a, b_name in plan.pairs_at(z):
                p = pk_spectrum(field, a, b_name, sectors, params,
                                options=options, bnl_table=tab)
                if k_static is not None and \
                        int(field.k.shape[-1]) != k_static.size:
                    raise ValueError(
                        f"`k` has {k_static.size} wavenumbers but the field "
                        f"at z = {z} has {int(field.k.shape[-1])}; pass the "
                        f"grid the fields were built on.")
                cache[(a, b_name, z)] = (
                    field.k if k_static is None else k_static, p.total)

        extras = _OptionTerms(plan, fields, sectors, params, options, cosmo,
                              growth_rate, cache, b, chi_static)
        out = {}
        for s in plan.statistics:
            a, b_name = _canonical(s.a, s.b)
            x = np.asarray(s.x)  # static: a jnp constant is a tracer under jit
            if s.kind in _REAL_SPACE:
                k, p = cache[(a, b_name, float(s.z))]
                if s.kind == "wp" and s.rsd is not None:
                    out[s.name] = wp(x, (k, p), pi_max=s.pi_max,
                                     rsd=extras.terms(s, a, b_name), backend=b)
                elif s.kind == "xi_ell":
                    from .redshift_space import xi_multipoles
                    out[s.name] = xi_multipoles(
                        x, (k, p), extras.terms(s, a, b_name),
                        ells=(s.multipole,), backend=b)[0]
                elif s.kind == "wp":
                    out[s.name] = wp(x, (k, p), pi_max=s.pi_max, backend=b)
                elif s.kind == "delta_sigma":
                    out[s.name] = delta_sigma(x, (k, p), cosmo, backend=b)
                elif s.kind == "tau_ksz":
                    out[s.name] = compensated_aperture(
                        x, np.asarray(s.ell),
                        tau_ksz(np.asarray(s.ell), (k, p), cosmo, s.z,
                                backend=b))
                else:
                    out[s.name] = xi(x, (k, p), backend=b)
                continue

            if not plan.z_proj:
                raise ValueError(
                    f"{s.name!r} is a projected statistic but the plan has no "
                    f"projection grid; pass `z_proj=` from `limber_grid` so "
                    f"every projected statistic shares one.")
            k = cache[(a, b_name, plan.z_proj[0])][0]
            stack = jnp.stack([cache[(a, b_name, z)][1] for z in plan.z_proj])
            ell = x if s.kind == "cl" else np.asarray(s.ell)
            cl = c_ell(ell, k, stack, kern[s.kernel_a], kern[s.kernel_b],
                       beam_a=None if s.beam_a is None else beams[s.beam_a](ell),
                       beam_b=None if s.beam_b is None else beams[s.beam_b](ell))
            if s.non_limber:
                corr = extras.non_limber(s, a, b_name, ell, k,
                                         kern[s.kernel_a], kern[s.kernel_b])
                for beam in (s.beam_a, s.beam_b):
                    if beam is not None:
                        corr = corr * beams[beam](ell)
                cl = cl + corr
            out[s.name] = cl if s.kind == "cl" else cl_to_wtheta(
                x, ell, cl, backend=b)

        vector = jnp.concatenate([out[name] for name, _, _ in plan.slices])
        return out, vector

    model.plan = plan
    return model


class _OptionTerms:
    """What the 1.8.0 options read, built on demand once per model call.

    Nothing here runs for a statistic without options: the caches stay empty
    and ``growth_rate`` is never called.
    """

    def __init__(self, plan, fields, sectors, params, options, cosmo,
                 growth_rate, cache, backend, chi_static):
        self.plan, self.sectors, self.params = plan, sectors, params
        self.options, self.cosmo, self.backend = options, cosmo, backend
        self.growth_rate, self.cache, self.chi_static = growth_rate, cache, chi_static
        self.field_of = dict(zip(plan.z_nodes, fields))
        self._f, self._terms, self._bias, self._lin = None, {}, {}, None

    def f(self, z):
        if self._f is None:
            zs = set()
            for s in self.plan.statistics:
                if s.rsd is not None and s.kind in _REAL_SPACE:
                    zs.add(float(s.z))
                if s.rsd == "kaiser":
                    zs.update(float(v) for v in self.plan.z_proj)
            zs = tuple(sorted(zs))
            fz = jnp.atleast_1d(jnp.asarray(self.growth_rate(zs, self.cosmo)))
            self._f = {zz: fz[i] for i, zz in enumerate(zs)}
        return self._f[float(z)]

    def terms(self, s, a, b_name):
        from ..spectra.redshift_space import redshift_space_terms
        key = (a, b_name, float(s.z), s.rsd, s.fog)
        if key not in self._terms:
            self._terms[key] = redshift_space_terms(
                self.field_of[float(s.z)], a, b_name, self.sectors, self.params,
                f=self.f(s.z), model=s.rsd, fog=s.fog,
                kinematics=self.params.get("kinematics"), options=self.options)
        return self._terms[key]

    def bias(self, tracer, z):
        from ..spectra.redshift_space import large_scale_bias
        key = (tracer, float(z))
        if key not in self._bias:
            self._bias[key] = large_scale_bias(
                self.field_of[float(z)], tracer, self.sectors, self.params,
                options=self.options)
        return self._bias[key]

    def linear(self, k):
        r"""``(P_L at the first projection node, D(z) on the projection grid)``,
        with :math:`D` the ratio of :math:`\sigma_8` (:mod:`~ggah_mod.cosmology.growth`)."""
        if self._lin is None:
            from ..cosmology import constants as C
            from ..cosmology.amplitude import sigma_tophat
            from ..spectra.pk import linear_spectrum
            rows = [linear_spectrum(self.field_of[float(z)], self.options)
                    for z in self.plan.z_proj]
            s8 = jnp.stack([sigma_tophat(r, k, C.R8) for r in rows])
            self._lin = (rows[0], s8 / s8[0])
        return self._lin

    def non_limber(self, s, a, b_name, ell, k, kern_a, kern_b):
        from .nonlimber import NON_LIMBER_ELL_MAX, fine_chi_grid, non_limber_correction
        ell_max = (NON_LIMBER_ELL_MAX if s.non_limber_ell_max is None
                   else float(s.non_limber_ell_max))
        ell = np.asarray(ell, dtype=float)
        if not np.any(ell <= ell_max):
            return jnp.zeros(ell.shape)
        p_lin, d = self.linear(k)
        zp = self.plan.z_proj
        b_a = jnp.stack([self.bias(a, z) for z in zp])
        b_b = jnp.stack([self.bias(b_name, z) for z in zp])
        f = (jnp.stack([self.f(z) for z in zp]) if s.rsd == "kaiser" else None)
        grid = fine_chi_grid(self.chi_static,
                             ell_max=float(np.max(ell[ell <= ell_max])))
        return non_limber_correction(ell, k, p_lin, kern_a, kern_b, b_a=b_a,
                                     b_b=b_b, d=d, f=f, ell_max=ell_max,
                                     chi_grid=grid)

