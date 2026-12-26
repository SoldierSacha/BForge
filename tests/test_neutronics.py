"""Tests of the neutron load on the first wall and of the fluence that reaches the coils.

None of the invariants CLAUDE.md lists for fields applies here: these are scalar
loads, with no divergence, no coil current, no symmetry and no far-field limit. Their
place is taken by the conservation of the neutron power, by the coefficients of the
attenuation fit in the units of its source, and by the properties of an exponential.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import (
    DT_FUSION_ENERGY,
    DT_NEUTRON_ENERGY,
    YEAR,
    coil_neutron_fluence,
    neutron_wall_load,
)

MEGAWATT = 1.0e6


def test_wall_load_times_the_wall_area_is_the_neutron_power() -> None:
    # Of the 17.589 MeV of a deuterium-tritium reaction the neutron carries 14.03 MeV,
    # so 3 GW of fusion power send 3 GW * 14.03 / 17.589 = 2.393 GW through the wall.
    wall_load = neutron_wall_load(3.0e9, 2000.0, 1.0)

    assert_allclose(wall_load * 2000.0, 3.0e9 * 14.03 / 17.589, rtol=1e-3)


def test_wall_load_is_a_power_per_area() -> None:
    # Twice the area halves the load, and it is about 1.2 MW/m^2 for the numbers above:
    # a load in MW/m^2 or a missing neutron fraction would fail.
    wall_load = neutron_wall_load(3.0e9, 2000.0, 1.0)

    assert_allclose(wall_load, 1.1965e6, rtol=1e-3)
    assert_allclose(neutron_wall_load(3.0e9, 4000.0, 1.0), 0.5 * wall_load, rtol=1e-14)


def test_peak_wall_load_is_the_average_times_the_peaking() -> None:
    average = neutron_wall_load(3.0e9, 2000.0, 1.0)

    assert_allclose(neutron_wall_load(3.0e9, 2000.0, 1.6), 1.6 * average, rtol=1e-14)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_a_wall_without_area_leaves_the_derivatives_of_the_other_entries(
    differentiate: Callable[..., Callable[..., tuple[jax.Array, ...]]],
) -> None:
    # The load is proportional to the fusion power, which the entries share, so its
    # derivative with respect to it is the peaking times the share of the neutrons over
    # the area. Reverse mode passes a zero back through the entry that is inf, and
    # forward mode the zero rate of the arguments that are held, and neither may spoil
    # the derivatives of the entries on either side.
    areas = np.array([2000.0, 0.0, 4000.0])

    derivatives = np.asarray(
        differentiate(neutron_wall_load, argnums=(0, 1, 2))(3.0e9, areas, 1.6)[0]
    )

    assert float(neutron_wall_load(3.0e9, 0.0, 1.6)) == np.inf
    assert_allclose(
        derivatives[[0, 2]],
        1.6 * (DT_NEUTRON_ENERGY / DT_FUSION_ENERGY) / areas[[0, 2]],
        rtol=1e-14,
    )


def test_fluence_at_unit_inputs_is_the_coefficient_of_the_fit() -> None:
    # PROCESS, `sc_tf_coil_nuclear_heating_iter90`: with no shielding at all, a wall
    # load of 1 MW/m^2 gives 4 * 2.19e18 neutrons per m^2 and second.
    fluence = coil_neutron_fluence(MEGAWATT, 0.0, 0.0, 0.0, 0.0, 1.0)

    assert_allclose(fluence, 8.76e18, rtol=1e-14)


def test_fluence_matches_the_fit_in_the_units_of_its_source() -> None:
    # The same routine, with the wall load in MW/m^2, lengths in m and time in s:
    # fluence = t * 4 * q * 2.19e18 * exp(-13.24 * d). For 1.2 MW/m^2 over 30 years
    # behind 0.05 + 0.45 + 0.35 + 0.06 = 0.91 m.
    expected = 30.0 * YEAR * 4.0 * 1.2 * 2.19e18 * np.exp(-13.24 * 0.91)

    fluence = coil_neutron_fluence(1.2 * MEGAWATT, 0.05, 0.45, 0.35, 0.06, 30.0 * YEAR)

    assert_allclose(fluence, expected, rtol=1e-13)


def test_fluence_is_halved_by_the_same_thickness_of_any_layer() -> None:
    # An exponential with the coefficient 13.24 per m halves every ln(2) / 13.24 m,
    # which is 5.2 cm, in whichever layer the material is added.
    halving_thickness = float(np.log(2.0) / 13.24)
    layers = (0.05, 0.45, 0.35, 0.06)
    reference = float(coil_neutron_fluence(MEGAWATT, *layers, YEAR))

    for layer in range(4):
        first_wall, blanket, shield, case = (
            thickness + halving_thickness if index == layer else thickness
            for index, thickness in enumerate(layers)
        )
        assert_allclose(
            coil_neutron_fluence(MEGAWATT, first_wall, blanket, shield, case, YEAR),
            0.5 * reference,
            rtol=1e-13,
        )
    assert_allclose(halving_thickness, 0.0524, rtol=2e-3)


def test_fluence_is_linear_in_the_wall_load_and_in_time() -> None:
    reference = coil_neutron_fluence(MEGAWATT, 0.05, 0.45, 0.35, 0.06, YEAR)

    assert_allclose(
        coil_neutron_fluence(3.0 * MEGAWATT, 0.05, 0.45, 0.35, 0.06, YEAR),
        3.0 * np.asarray(reference),
        rtol=1e-14,
    )
    assert_allclose(
        coil_neutron_fluence(MEGAWATT, 0.05, 0.45, 0.35, 0.06, 7.0 * YEAR),
        7.0 * np.asarray(reference),
        rtol=1e-14,
    )


def test_thicker_shielding_lowers_the_fluence() -> None:
    # d(fluence)/d(thickness) = -13.24 * fluence: a wrong sign of the exponent fails.
    fluence, slope = jax.value_and_grad(coil_neutron_fluence, argnums=3)(
        MEGAWATT, 0.05, 0.45, jnp.asarray(0.35), 0.06, YEAR
    )

    assert_allclose(slope, -13.24 * np.asarray(fluence), rtol=1e-13)


def test_loads_are_float64_jax_arrays_and_broadcast() -> None:
    wall_loads = neutron_wall_load(np.array([2.0e9, 3.0e9]), 2000.0, 1.6)
    fluences = coil_neutron_fluence(wall_loads, 0.05, 0.45, 0.35, 0.06, YEAR)

    for loads in (wall_loads, fluences):
        assert isinstance(loads, jax.Array)
        assert loads.dtype == jnp.float64
        assert loads.shape == (2,)
