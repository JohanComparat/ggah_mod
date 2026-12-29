r"""Radial kernels :math:`W(\chi)`, which project a 3D field onto the sky.

.. math::

    C_\ell^{ab} = \int d\chi\,
        \frac{W_a(\chi)\,W_b(\chi)}{\chi^2}\,
        P_{ab}\Big(k = \frac{\ell+\tfrac12}{\chi},\, z(\chi)\Big)

**Lensing lives here, not in layer 4.**  Convergence, shear and CMB lensing are
not 3D fields: they are the *matter* field under different :math:`W(\chi)`.
Giving them names in the tracer registry would make :math:`P_{\kappa\kappa}` and
:math:`P_{mm}` two arrays that can drift apart.  In the predecessor they did:
its :math:`C_\ell^{\kappa y}` used a total-matter NFW on the lensing side and a
DPM pressure profile on the :math:`y` side, so one halo had two gas contents
depending on which spectrum was being computed.

The lensing efficiency and its geometry mask
--------------------------------------------

The predecessor has two lensing kernels that compute :math:`g(\chi)`
differently, one integrating in :math:`z` and one in :math:`\chi` with an
explicit :math:`dz/d\chi` Jacobian, in two files.  There is one here.

Both write the lensing geometry as ``jnp.clip((chi_s - chi_l)/chi_s, 0, None)``,
an idiom that :mod:`ggah_mod.numerics` documents as splitting a gradient 50/50
at its tie.  The tie here is :math:`\chi_s = \chi_l`, the source plane, which
every source-redshift distribution passes through by construction.  This module
uses ``jnp.where`` instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..cosmology import background
from ..cosmology import constants as C
from ..cosmology.background import transverse_distance

__all__ = ["RadialKernel", "limber_grid", "number_counts",
           "lensing_efficiency", "cmb_lensing", "thermal_sz", "Z_STAR",
           "dispersion_measure", "mean_dispersion_measure",
           "mean_electron_density", "PC_CM", "velocity_rms", "kinetic_sz",
           "TAU_REION", "electrons_per_mass_density"]

#: Redshift of last scattering, for the CMB lensing kernel.  Planck 2018.
Z_STAR = 1089.92


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class RadialKernel:
    r"""One tracer's :math:`W(\chi)`, on a shared :math:`(z, \chi)` grid.

    Attributes
    ----------
    z, chi : array (Nz,)
        Redshift and comoving distance [Mpc/h].
    w : array (Nz,)
        The kernel.  Units are whatever makes :math:`\int W_aW_b\,d\chi/\chi^2`
        dimensionless for the pair: a number-counts kernel is in
        :math:`(\mathrm{Mpc}/h)^{-1}`, a lensing one likewise.
    name : str
        Static.
    kind : str
        Static: ``"number_counts"`` for :func:`number_counts`, ``"generic"``
        otherwise.  The non-Limber correction of
        :mod:`~ggah_mod.observables.nonlimber` reads it.
    """

    z: jnp.ndarray
    chi: jnp.ndarray
    w: jnp.ndarray
    name: str = "kernel"
    kind: str = "generic"

    def tree_flatten(self):
        return ((self.z, self.chi, self.w), (self.name, self.kind))

    @classmethod
    def tree_unflatten(cls, aux, children):
        # A one-element aux is a treedef written before `kind` existed.
        return cls(*children, *aux)


def limber_grid(cosmo, z_max: float = 3.0, n: int | None = None,
                backend=None, z_min: float = 1e-3):
    r"""One :math:`(z, \chi)` grid for every statistic in a spec.

    Returns ``(z, chi)``, with ``chi`` the comoving distance in Mpc/h and ``n``
    points, by default the backend's ``n_z_proj``.  The grid is shared rather
    than built per statistic: if :math:`C_\ell^{\kappa\kappa}` and
    :math:`C_\ell^{\kappa y}` were integrated on different redshift grids, their
    cross-covariance would be inconsistent with no error raised.  One grid also
    means :math:`P(k,z)` is stacked once.

    ``z_min`` is not zero: :math:`\chi \to 0` makes :math:`k = (\ell+1/2)/\chi`
    diverge and :math:`1/\chi^2` with it, and the integrand's limit is finite
    only because :math:`W(\chi) \to 0` at least as fast.  The grid starts just
    above zero rather than dividing by zero and repairing it afterwards.
    """
    from ..backend import resolve_backend

    b = resolve_backend(backend)
    n = int(b.n_z_proj if n is None else n)
    z = jnp.linspace(z_min, z_max, n)
    return z, background.comoving_distance(z, cosmo)


def _normalised(w, chi):
    r"""``w`` scaled so :math:`\int w\,d\chi = 1`."""
    return w / jnp.trapezoid(w, chi)


def number_counts(z, chi, nz, name: str = "counts") -> RadialKernel:
    r""":math:`W(\chi) = dN/d\chi`, normalised on the :math:`\chi` grid.

    ``nz`` is :math:`dN/dz`; the Jacobian is applied here rather than left to
    the caller, and the normalisation is over :math:`\chi`, the variable the
    Limber integral runs in.  Normalising over :math:`z` and integrating over
    :math:`\chi` introduces a factor :math:`d z/d\chi` that no shape comparison
    reveals.
    """
    nz = jnp.asarray(nz)
    dz_dchi = jnp.gradient(jnp.asarray(z)) / jnp.gradient(jnp.asarray(chi))
    return RadialKernel(z, chi, _normalised(nz * dz_dchi, chi), name,
                        "number_counts")


def lensing_efficiency(z, chi, nz_source, cosmo,
                       name: str = "lensing") -> RadialKernel:
    r""":math:`W_\kappa(\chi) = \frac{3\Omega_m}{2}\Big(\frac{H_0}{c}\Big)^2
    \frac{\chi}{a}\,g(\chi)`, with

    .. math::  g(\chi) = \int_\chi^\infty d\chi'\,n(\chi')\,
                        \frac{f_K(\chi'-\chi)}{f_K(\chi')}

    The distances are transverse ones, because lensing maps an angle, and the
    leading :math:`\chi` is :math:`f_K(\chi)` for the same reason.  They equal
    the radial distance exactly when :math:`\Omega_k = 0`.

    :math:`\Omega_m` is the total matter density, neutrinos included, since all
    the matter lenses; :class:`~ggah_mod.sectors.matter.MatterField` normalises
    on ``rho_matter`` for the same reason.
    """
    z, chi = jnp.asarray(z), jnp.asarray(chi)
    n_chi = _normalised(jnp.asarray(nz_source)
                        * jnp.gradient(z) / jnp.gradient(chi), chi)

    # (Nl, Ns): the source is behind the lens, or it does not lens it.  `where`,
    # not `clip`: the tie is chi_s = chi_l, which every n(z) passes through.
    #
    # `f_K` and not the bare difference.  The lensing kernel is built from
    # *transverse* comoving distances, because what a deflection does is map an
    # angle -- and the two coincide only when Omega_k = 0, which is what this
    # line assumed before PLAN.md item E2.  With curvature it is
    # f_K(chi_s - chi_l)/f_K(chi_s), and at Omega_k = 0 `transverse_distance`
    # returns its argument bit for bit, so nothing flat moved.
    d_ls = transverse_distance(chi[None, :] - chi[:, None], cosmo)
    d_s = transverse_distance(chi, cosmo)
    ratio = d_ls / d_s[None, :]
    geometry = jnp.where(chi[None, :] > chi[:, None], ratio, 0.0)
    g = jnp.trapezoid(n_chi[None, :] * geometry, chi, axis=-1)

    amp = 1.5 * cosmo.Omega_m / cosmo.hubble_distance ** 2
    return RadialKernel(z, chi, amp * transverse_distance(chi, cosmo)
                        * (1.0 + z) * g, name)


def cmb_lensing(z, chi, cosmo, z_star: float = Z_STAR,
                name: str = "cmb_lensing") -> RadialKernel:
    r"""The CMB-lensing kernel, with a single source plane at :math:`z_\star`.

    The distances are radial, :math:`\chi` and
    :math:`(\chi_\star-\chi)/\chi_\star`, so unlike :func:`lensing_efficiency`
    this kernel is exact only at :math:`\Omega_k = 0`.
    """
    z, chi = jnp.asarray(z), jnp.asarray(chi)
    chi_star = background.comoving_distance(z_star, cosmo)
    geometry = jnp.where(chi_star > chi, (chi_star - chi) / chi_star, 0.0)
    amp = 1.5 * cosmo.Omega_m / cosmo.hubble_distance ** 2
    return RadialKernel(z, chi, amp * chi * (1.0 + z) * geometry, name)


def thermal_sz(z, chi, name: str = "tsz") -> RadialKernel:
    r"""The Compton-:math:`y` window, :math:`W_y = 1`.

    The :math:`\sigma_T/m_ec^2` and the proper-length conversion are already in
    :meth:`~ggah_mod.sectors.gas.HotGasDPM.y_amplitude`, which returns
    :math:`(\mathrm{Mpc}/h)^2`, so :math:`P_{yy}` is already the spectrum of
    the projected field and the kernel adds nothing.  The window is written out
    with this reason, because a window of 1 cannot otherwise be told from a
    forgotten one.
    """
    z = jnp.asarray(z)
    return RadialKernel(z, jnp.asarray(chi), jnp.ones_like(z), name)


# =========================================================================
# The free electrons: dispersion measure
# =========================================================================

#: One parsec in cm.  A dispersion measure is quoted in pc cm^-3 and nothing
#: else, so the conversion lives here rather than at every call site.
PC_CM = C.MPC_CM / 1e6


def mean_dispersion_measure(z, cosmo, f_e=1.0, n=512):
    r"""The Macquart relation: :math:`\langle{\rm DM}\rangle(z)` [pc cm^-3].

    .. math::

        \langle{\rm DM}\rangle(z) = \frac{c}{H_0}\int_0^z
            \frac{\bar n_{e,0}\,(1+z')}{E(z')}\,dz'

    with :math:`\bar n_{e,0}` the comoving mean free-electron density
    (Macquart et al. 2020).

    The integrand carries one power of :math:`(1+z)`.  The proper electron
    density goes as :math:`(1+z)^3`; the proper path length contributes
    :math:`(1+z)^{-1}`; and the dispersion measure is observed, so the
    frequency-squared scaling redshifts it by a further :math:`(1+z)^{-1}`.
    Dropping the last factor is a 100% error at :math:`z = 1`.

    Parameters
    ----------
    z : float or array
        Source redshift.  Evaluated on its own quadrature grid per element, so
        an array of sources costs one pass.
    cosmo : Cosmology
    f_e : float or array
        The fraction of :math:`\Omega_b` that is diffuse and ionised; 1 counts
        every baryon.  :func:`~ggah_mod.sectors.census.census` computes it, as
        one minus the stellar and neutral shares, so the dispersion measure is
        the census's own number multiplied by geometry, compared against a
        measurement not used to build it.
    n : int
        Quadrature nodes in z.

    Returns
    -------
    array
        [pc cm^-3].

    Notes
    -----
    Returns the mean.  A real sightline scatters around it by of order the mean
    itself, because most of the path is void and the tail is set by how many
    haloes were crossed.  That scatter is a property of the electron
    distribution, i.e. of :func:`dispersion_measure`'s kernel crossed with the
    ejecta and gas sectors, not of this integral.
    """
    z = jnp.atleast_1d(jnp.asarray(z))
    # Comoving mean electron density [cm^-3], from the *input* Omega_b.
    n_e0 = mean_electron_density(cosmo, f_e)
    # c/H0 in cm: (c/100h) Mpc -> cm.
    c_over_h0_cm = C.C_KM_S / (100.0 * cosmo.h) * C.MPC_CM

    # One grid per source, scaled: z' = z * t with t in [0, 1].
    t = jnp.linspace(0.0, 1.0, int(n))
    zz = z[:, None] * t[None, :]
    integrand = (1.0 + zz) / background.hubble_e(zz, cosmo)
    integral = jnp.trapezoid(integrand, zz, axis=-1)
    return n_e0 * c_over_h0_cm * integral / PC_CM


def mean_electron_density(cosmo, f_e=1.0):
    r"""Comoving mean free-electron density :math:`\bar n_{e,0}` [cm^-3].

    .. math::  \bar n_{e,0} = \frac{f_e\,\Omega_b\,\rho_{c,0}}{\mu_e m_p}

    :math:`\mu_e = 1.14` is the mean molecular weight per electron for a fully
    ionised primordial plasma.  It is imported from :mod:`~ggah_mod.sectors.gas`
    rather than restated, so the two sectors cannot disagree about the helium
    abundance.  ``f_e`` is as for :func:`mean_dispersion_measure`.

    :data:`~ggah_mod.cosmology.constants.RHO_CRIT0` is in
    :math:`M_\odot h^{-1}({\rm Mpc}/h)^{-3}`, so a physical density needs
    :math:`h^2`.
    """
    from ..sectors.gas import M_PROTON_G, M_SUN_G, MU_E

    rho_b_cgs = (f_e * cosmo.Omega_b * C.RHO_CRIT0 * cosmo.h ** 2
                 * M_SUN_G / C.MPC_CM ** 3)
    return rho_b_cgs / (MU_E * M_PROTON_G)


def dispersion_measure(z, chi, cosmo, *, name="dm") -> RadialKernel:
    r"""The DM window, for :math:`C_\ell^{\rm DM\,\times\,anything}` against the ``electrons`` tracer.

    .. math::  W_{\rm DM}(\chi) = A\,(1+z)\,\frac{1}{a_{\rm pc}}

    with :math:`A` of :func:`electrons_per_mass_density`.
    The ``electrons`` tracer of :mod:`~ggah_mod.spectra.tracers` weights each halo by the
    mass of its free electrons' gas, the hot gas it holds and the gas it expelled, so
    :math:`P_{eX}` carries the electron *mass* density; :math:`A` turns it into the
    electron number density of the dispersion measure, and
    :math:`\int W\,\bar\rho_e\,d\chi = \langle{\rm DM}\rangle` for a mean electron mass
    density :math:`\bar\rho_e = f_e\Omega_b\rho_{c,0}` (:func:`mean_dispersion_measure`).
    The :math:`(1+z)` is that of the Macquart relation: :math:`(1+z)^3` in density,
    :math:`(1+z)^{-1}` in path and :math:`(1+z)^{-1}` for the observed frequency.

    The electrons outside the resolved haloes, the diffuse intergalactic medium and the
    WHIM, enter the tracer through the two-halo counterterm of
    :mod:`~ggah_mod.spectra.counterterm` (``two_halo_consistency="linear_deficit"``): a
    component of bias one with no one-halo term, the diffuse gas following the linear
    density field of the halo model of Fedeli (2014, JCAP 04, 028).
    The nonlinear structure of the WHIM in filaments is not in the halo model.

    Crossed with a galaxy sample this is the DM--galaxy cross-correlation that FLIMFLAM
    and its successors measure, which localises the missing baryons rather than counting
    them.
    Before this version the window was :math:`\bar n_{e,0}(1+z)/a_{\rm pc}`, which against
    the mass-weighted tracer made the spectra :math:`\bar\rho_e\sim10^{10}` too large.
    """
    z = jnp.asarray(z)
    # dchi is comoving Mpc/h; the electron density is comoving cm^-3, so the
    # length conversion carries h as well as Mpc -> pc.
    per_mpc_h = C.MPC_CM / cosmo.h / PC_CM
    w = electrons_per_mass_density(cosmo) * (1.0 + z) * per_mpc_h
    return RadialKernel(z, jnp.asarray(chi), w, name)


# =========================================================================
# The free electrons in motion: kinetic SZ
# =========================================================================

#: Optical depth to reionisation (Planck 2018, TT,TE,EE+lowE+lensing).  The kSZ of
#: the electrons after reionisation is damped by :math:`e^{-\tau}` on its way to us.
TAU_REION = 0.0544


def velocity_rms(z, cosmo, pk, k_min: float = 1e-4, k_max: float = 10.0, n: int = 512):
    r"""The linear rms peculiar velocity :math:`v_{\rm rms}(z)` [km/s], three-dimensional.

    .. math::

        v_{\rm rms}^2(z) = \bigl(a H f\bigr)^2 \int \frac{dk}{2\pi^2}\,P_{\rm lin}(k, z)

    with :math:`f` the growth rate of :func:`~ggah_mod.cosmology.growth.growth_rate` and
    :math:`P_{\rm lin}` the matter spectrum of the backend ``pk`` (:math:`k` in
    :math:`h\,{\rm Mpc}^{-1}` from ``k_min`` to ``k_max``, ``n`` nodes in :math:`\ln k`).
    At :math:`z = 0` and Planck 2018 it is 534 km/s (308 km/s per component), and 482 km/s
    at :math:`z = 1`.
    """
    from ..cosmology.growth import growth_rate

    z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
    k = jnp.geomspace(k_min, k_max, int(n))
    p = jnp.stack([jnp.asarray(pk.pk(k, zi, cosmo)).reshape(-1) for zi in z])
    integral = jnp.trapezoid(p * k[None, :], jnp.log(k), axis=-1) / (2.0 * jnp.pi ** 2)
    f = jnp.atleast_1d(growth_rate(z, cosmo, pk))
    a_h = 100.0 * background.hubble_e(z, cosmo) / (1.0 + z)     # km/s per Mpc/h
    return a_h * f * jnp.sqrt(integral)


def electrons_per_mass_density(cosmo):
    r"""The free-electron density per unit electron mass density, [cm^-3] per [:math:`h^2 M_\odot\,{\rm Mpc}^{-3}`].

    .. math::  A = \frac{M_\odot\,h^2}{{\rm Mpc}^3\,\mu_e m_p}

    The ``electrons`` tracer of :mod:`~ggah_mod.spectra.tracers` weights each halo by
    the mass of its free electrons' gas, so :math:`P_{ee}` is the power of the comoving
    electron mass density, in :math:`(h^{-1}M_\odot)^2(h^{-1}{\rm Mpc})^{-3}` (0.93 times
    :math:`\bar\rho_b^2 P_{mm}` at :math:`k = 0.1\,h\,{\rm Mpc}^{-1}`, with stars and
    cold gas removed); :math:`A` turns it into the comoving electron number density.
    :math:`A\,\Omega_b\rho_{c,0}` is :func:`mean_electron_density` at :math:`f_e = 1`.
    """
    from ..sectors.gas import M_PROTON_G, M_SUN_G, MU_E

    return cosmo.h ** 2 * M_SUN_G / C.MPC_CM ** 3 / (MU_E * M_PROTON_G)


def kinetic_sz(z, chi, cosmo, pk, tau_reion: float = TAU_REION,
               name: str = "ksz") -> RadialKernel:
    r"""The window of the late-time kinetic SZ power, for :math:`C_\ell^{\rm kSZ}`.

    .. math::

        W_{\rm kSZ}(\chi) = \sigma_T\,A\,(1+z)^2\,e^{-\tau_{\rm reion}}\,
            \frac{v_{\rm rms}(z)}{\sqrt3\,c}

    with :math:`A` of :func:`electrons_per_mass_density`, against the ``electrons``
    tracer, so that :math:`C_\ell^{\rm kSZ} = \int d\chi\,W_{\rm kSZ}^2\,
    P_{ee}(\ell/\chi)/\chi^2` is :math:`\langle(\Delta T/T)^2\rangle`, dimensionless.
    The temperature is :math:`\Delta T/T = -\sigma_T\int dl\,n_e\,v_r/c`; the proper
    density goes as :math:`(1+z)^3` and the proper path as :math:`(1+z)^{-1}`, hence
    :math:`(1+z)^2`.
    The momentum field is taken as the electron field moving with the linear velocity,
    each line-of-sight component carrying a third of :math:`v_{\rm rms}^2`
    (:func:`velocity_rms`): the approximation of Hu (2000, ApJ 529, 12) for the
    nonlinear regime, which Shaw et al. (2012, ApJ 756, 15) compare with the full
    momentum power of simulations.
    It drops the kSZ of reionisation (patchy) and the large-scale Ostriker--Vishniac
    term, and it is not normalised: the electron content is that of the tracer.
    """
    from ..sectors.gas import SIGMA_T_CM2

    z = jnp.asarray(z)
    cm_per_mpc_h = C.MPC_CM / cosmo.h
    v_over_c = velocity_rms(z, cosmo, pk) / C.C_KM_S
    w = (SIGMA_T_CM2 * electrons_per_mass_density(cosmo) * (1.0 + z) ** 2
         * jnp.exp(-tau_reion) * cm_per_mpc_h * v_over_c / jnp.sqrt(3.0))
    return RadialKernel(z, jnp.asarray(chi), w, name)
