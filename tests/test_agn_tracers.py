r"""Radio, mid-IR and optical AGN as layer-4 tracers (``agn_radio``,
``agn_ir``, ``agn_optical``).

The contract: the weights are the sectors' occupations split into centrals
and satellites, the spectrum closes on the effective bias at large scales,
the existing tracers are untouched, and the gradient reaches the radio and
torus parameters.
"""

from agn_pre137n import agn_params_pre137n, radio_params_pre137n, torus_params_pre137n
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ggah_mod.spectra as SP
from ggah_mod import DIFFERENTIABLE
from ggah_mod.cosmology import PLANCK18
from ggah_mod.sectors import (AgnParams, AgnSector, OpticalAgnParams,
                              OpticalAgnSector, RadioParams, RadioSector,
                              TorusParams, TorusSector)
from ggah_mod.sectors.galaxies import GalaxySector, galaxy_defaults

OPTS = SP.PkOptions(two_halo_spectrum="cb", two_halo_consistency="linear_deficit",
                    one_halo_transition="none", neutrino_two_halo="none",
                    bnl=False)


@pytest.fixture(scope="module")
def setup():
    from ggah_mod.cosmology.power import make_pk
    from ggah_mod.halos.field import make_field
    field = make_field(PLANCK18, DIFFERENTIABLE, make_pk("emu_pk"), z=0.3)
    gal = GalaxySector("zumandelbaum15", backend=DIFFERENTIABLE)
    agn = AgnSector(gal, calibration="off")
    sectors = {"galaxies": gal, "agn": agn, "radio": RadioSector(agn),
               "torus": TorusSector(agn), "agn_optical": OpticalAgnSector(agn)}
    params = {"galaxies": galaxy_defaults("zumandelbaum15"), "agn": agn_params_pre137n(),
              "radio": radio_params_pre137n(), "torus": torus_params_pre137n(),
              "agn_optical": OpticalAgnParams()}
    return field, sectors, params


@pytest.mark.parametrize("name", ["agn_radio", "agn_ir", "agn_optical"])
class TestTheTracers:

    def test_the_weights_are_the_occupation(self, setup, name):
        field, sectors, params = setup
        w = SP.build_weights(SP.resolve(name).components[0], field, sectors,
                             params)
        gp, ap = params["galaxies"], params["agn"]
        if name == "agn_radio":
            r = sectors["radio"]
            occ = r.occupation(field, params["radio"], ap, gp, r.log10_l150_min)
        elif name == "agn_ir":
            occ = sectors["torus"].wise_occupation(field, ap, gp,
                                                   params["torus"])
        else:
            o = sectors["agn_optical"]
            occ = sum(o.occupation(field, ap, gp, params["agn_optical"],
                                   m1450_max=o.m1450_max))
        assert w.discrete and np.shape(w.w_point) == np.shape(field.m)
        np.testing.assert_allclose(np.asarray(w.self_pair), np.asarray(occ),
                                   rtol=1e-12)
        sat = np.asarray(w.self_pair) - np.asarray(w.w_point)
        assert np.all(sat >= -1e-15)
        # The satellites' profile is normalised: their weight at k -> 0.  Where
        # satellites are 1e-16 of the centrals the difference above cancels,
        # so the tolerance is set by the occupation, not by the satellites.
        np.testing.assert_allclose(np.asarray(w.w_extended)[0], sat,
                                   rtol=1e-3,
                                   atol=1e-12 * float(np.max(np.asarray(occ))))

    def test_large_scales_close_on_the_effective_bias(self, setup, name):
        field, sectors, params = setup
        w = SP.build_weights(SP.resolve(name).components[0], field, sectors,
                             params)
        b = float(field.effective_bias(w.self_pair))
        p = SP.spectrum(field, name, name, sectors, params, options=OPTS)
        k = np.asarray(field.k)
        i = int(np.argmin(np.abs(k - 0.01)))
        ratio = float(np.asarray(p.total)[i] / np.asarray(field.pk_cb)[i])
        assert np.sqrt(ratio) == pytest.approx(b, rel=0.01)

    def test_the_view_is_counts(self, setup, name):
        field, sectors, params = setup
        sector = {"agn_radio": "radio", "agn_ir": "torus"}.get(name, name)
        bad = SP.TracerSpec.one(sector, "emission", population=name, name=name)
        with pytest.raises(ValueError, match="view"):
            SP.build_weights(bad.components[0], field, sectors, params)


def test_the_gradient_reaches_the_radio_duty_cycle(setup):
    field, sectors, params = setup

    def bias(p):
        w = sectors["radio"].weights(field, p, params["agn"], params["galaxies"])
        return field.effective_bias(w.self_pair)

    g = jax.grad(bias)(radio_params_pre137n())
    assert np.isfinite(float(g.log10_f_rl0)) and np.isfinite(float(g.beta_rl))
    assert float(g.beta_rl) > 0.0     # steeper in M*, more massive hosts


def test_the_gradient_reaches_the_torus(setup):
    field, sectors, params = setup

    def n(p):
        w = sectors["torus"].weights(field, p, params["agn"], params["galaxies"])
        return jnp.log(field.number_density(w.self_pair))

    g = jax.grad(n)(torus_params_pre137n())
    assert np.isfinite(float(g.log10_f6)) and float(g.log10_f6) > 0.0
