r"""Measure the field along the tangent of one coil, of a bundle of filaments and of ``bforge``.

Section 5.2 of ``docs/validation.md`` has the case. Run it from the root of the
repository::

    uv run python -W ignore validation/winding_pack_tangential.py

The coil is the curve of order 2 of ``tests/test_winding_pack.py``, alone, with 300 kA in
a winding pack of 0.06 m by 0.04 m that is turned by 0.6 rad from the centroid frame. At
the place of the surface of each of its 64 cross-sections where
``winding_pack_peak_field`` finds the largest field, with 9 places on a side, the script
takes the field of a bundle of filaments that fills the conductor and the field of
``winding_pack_magnetic_field``. It prints the component of each along the tangent, over
the strength of its field, and what the strength of the second changes when the
difference of the two components is added to it. The bundle has 16 by 16 filaments of
4096 segments, and the script prints what other numbers of filaments and of segments
change.

The bundle, the places and the field of the model are those of
``validation/stage_two_coils.py``, which this script loads by its path and whose winding
pack has the same two sides. It is no test: it imports ``bforge``.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

import bforge

FloatArray = NDArray[np.float64]

REPOSITORY = Path(__file__).resolve().parent.parent
# The coil of section 5.2, which is GENERAL_CURVE of tests/test_winding_pack.py: its
# coefficients, in m, its current, in A, and the rotation of its winding pack, in rad.
COIL: FloatArray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.6, 0.0, 0.0],
        [0.1, 0.0, 0.25],
        [0.0, 0.05, 0.3],
    ]
)
COIL_CURRENT = 3.0e5
PACK_ROTATION = 0.6
# The side of the winding pack along its normal, in m, and its ratio to the other side.
PACK_WIDTH = 0.06
PACK_RATIO = 1.5
SIDE_PLACE_COUNT = 9
POINT_COUNT = 64
# The bundle whose measures are printed: its filaments along each side and its segments.
CELLS = (16, 16)
SEGMENT_COUNT = 4096
# The test of section 5.2 takes the cross-section of the largest field and every fourth,
# with a bundle of this many segments.
TEST_SPACING = 4
TEST_SEGMENT_COUNT = 512


def write(line: str) -> None:
    """Write one line to the standard output.

    Parameters
    ----------
    line : str
        The line, without its end.
    """
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def load_bundles() -> ModuleType:
    """Import ``validation/stage_two_coils.py``, which holds the bundle and the places.

    Returns
    -------
    ModuleType
        The module.

    Raises
    ------
    RuntimeError
        If the script cannot be imported, or if its winding pack is not that of
        section 5.2 but for the rotation.
    """
    specification = importlib.util.spec_from_file_location(
        "stage_two_coils", REPOSITORY / "validation" / "stage_two_coils.py"
    )
    if specification is None or specification.loader is None:
        raise RuntimeError("validation/stage_two_coils.py cannot be imported")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    pack = (module.PACK_WIDTH, module.PACK_RATIO, module.SIDE_PLACE_COUNT)
    if pack != (PACK_WIDTH, PACK_RATIO, SIDE_PLACE_COUNT):
        raise RuntimeError("validation/stage_two_coils.py has another winding pack")
    return module


def fields_where_each_section_peaks(
    bundles: ModuleType, cells: tuple[int, int], segment_count: int
) -> tuple[FloatArray, FloatArray]:
    """Take the two fields at the place of each cross-section where the model's is largest.

    Parameters
    ----------
    bundles : ModuleType
        The module of ``validation/stage_two_coils.py``.
    cells : tuple[int, int]
        The numbers of filaments of the bundle along the normal and along the binormal.
    segment_count : int
        The number of segments of each filament of the bundle.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The field of ``winding_pack_magnetic_field`` and that of the bundle, each in T
        and of shape ``(64, 3)``: one place for each cross-section.
    """
    offsets = bundles.surface_offsets()
    model_at_every_place = np.asarray(
        jax.vmap(
            lambda normal_offset, binormal_offset: bundles.own_field(
                COIL, POINT_COUNT, COIL_CURRENT, normal_offset, binormal_offset, PACK_ROTATION
            )
        )(jnp.asarray(offsets[:, 0]), jnp.asarray(offsets[:, 1]))
    )
    place = np.argmax(np.linalg.norm(model_at_every_place, axis=-1), axis=0)
    section = np.arange(POINT_COUNT)
    position = bundles.places_of(COIL, POINT_COUNT, offsets, PACK_ROTATION)[place, section]
    bundle: FloatArray = bundles.bundle_field(
        COIL, COIL_CURRENT, position, cells, segment_count, PACK_ROTATION
    )
    model: FloatArray = model_at_every_place[place, section]
    return model, bundle


def tangential_measures(
    bundles: ModuleType, model: FloatArray, bundle: FloatArray
) -> dict[str, FloatArray]:
    """Measure the two fields along the tangent, one place for each cross-section.

    Parameters
    ----------
    bundles : ModuleType
        The module of ``validation/stage_two_coils.py``.
    model : FloatArray
        The field of ``winding_pack_magnetic_field``, in T, of shape ``(64, 3)``.
    bundle : FloatArray
        The field of the bundle at the same places, in T, of shape ``(64, 3)``.

    Returns
    -------
    dict[str, FloatArray]
        For each cross-section: ``strength``, that of the field of the model, in T;
        ``bundle_along`` and ``model_along``, the components of the two fields along
        the tangent, in T; ``bundle_fraction`` and ``model_fraction``, the sizes of
        those components over the strength of their own field, which are ``f`` and
        ``g`` of section 5.2; and ``change``, what the strength of the field of the
        model changes, over itself, when the difference of the two components is added.
    """
    tangent = np.asarray(bforge.curve_tangent(COIL, POINT_COUNT))
    bundle_along = np.sum(bundle * tangent, axis=1)
    model_along = np.sum(model * tangent, axis=1)
    strength = np.linalg.norm(model, axis=1)
    change = np.array(
        [
            bundles.strength_change(field, direction, lacking)[0]
            for field, direction, lacking in zip(
                model, tangent, bundle_along - model_along, strict=True
            )
        ]
    )
    return {
        "strength": strength,
        "bundle_along": bundle_along,
        "model_along": model_along,
        "bundle_fraction": np.abs(bundle_along) / np.linalg.norm(bundle, axis=1),
        "model_fraction": np.abs(model_along) / strength,
        "change": change,
    }


def show_section(measures: dict[str, FloatArray], section: int, which: str) -> None:
    """Print the measures of one cross-section.

    Parameters
    ----------
    measures : dict[str, FloatArray]
        What ``tangential_measures`` returns.
    section : int
        The index of the cross-section.
    which : str
        What singles the cross-section out.
    """
    bundle_fraction = float(measures["bundle_fraction"][section])
    write(
        f"  cross-section {section}, which has {which}: largest field "
        f"{measures['strength'][section]:.6f} T; along the tangent the bundle has "
        f"{measures['bundle_along'][section]:+.4e} T, f = {bundle_fraction:.3e} of its field, "
        f"and the model {measures['model_along'][section]:+.4e} T, g = "
        f"{measures['model_fraction'][section]:.3e} of its field; f^2 / 2 is "
        f"{0.5 * bundle_fraction**2:.2e}, and with the difference added the strength of the "
        f"field of the model changes by {measures['change'][section]:+.2e} of itself"
    )


def show_measures(measures: dict[str, FloatArray]) -> None:
    """Print the measures of the cross-sections that section 5.2 names, and their ranges.

    Parameters
    ----------
    measures : dict[str, FloatArray]
        What ``tangential_measures`` returns.
    """
    peak = int(np.argmax(measures["strength"]))
    show_section(measures, peak, "the largest field of the coil")
    show_section(measures, int(np.argmax(measures["bundle_fraction"])), "the largest f")
    show_section(measures, int(np.argmax(measures["model_fraction"])), "the largest g")
    show_section(measures, int(np.argmax(measures["change"])), "the largest change")
    show_section(measures, int(np.argmin(measures["change"])), "the least change")
    same_sign = measures["bundle_along"] * measures["model_along"] > 0.0
    write(
        f"  over the {POINT_COUNT} cross-sections: f at most "
        f"{np.max(measures['bundle_fraction']):.3e}, g at most "
        f"{np.max(measures['model_fraction']):.3e}, the change from "
        f"{np.min(measures['change']):+.2e} to {np.max(measures['change']):+.2e}; the two "
        f"components have the same sign on {int(np.sum(same_sign))}, that of the model is the "
        f"larger on {int(np.sum(measures['model_fraction'] > measures['bundle_fraction']))}, and "
        f"the change is negative on {int(np.sum(measures['change'] < 0.0))}"
    )
    tested = sorted({peak, *range(0, POINT_COUNT, TEST_SPACING)})
    write(
        f"  on cross-section {peak} and every fourth, which the test of section 5.2 takes: f at "
        f"most {np.max(measures['bundle_fraction'][tested]):.3e}, g at most "
        f"{np.max(measures['model_fraction'][tested]):.3e}, and the size of the change at most "
        f"{np.max(np.abs(measures['change'][tested])):.2e}"
    )


def main() -> None:
    """Print the measures with one bundle, and what other bundles change of them."""
    bundles = load_bundles()
    library = np.asarray(
        bforge.winding_pack_peak_field(
            COIL,
            POINT_COUNT,
            COIL_CURRENT,
            PACK_WIDTH,
            PACK_RATIO,
            PACK_ROTATION,
            SIDE_PLACE_COUNT,
        )
    )
    measures = tangential_measures(
        bundles, *fields_where_each_section_peaks(bundles, CELLS, SEGMENT_COUNT)
    )
    write(f"bundle of {CELLS[0]} by {CELLS[1]} filaments with {SEGMENT_COUNT} segments:")
    show_measures(measures)
    rebuilt = float(np.max(np.abs(measures["strength"] / library - 1.0)))
    write(
        "  largest field of a cross-section, rebuilt here against winding_pack_peak_field: "
        f"largest relative difference {rebuilt:.2e}"
    )
    for cells, segment_count, which in (
        ((32, 32), SEGMENT_COUNT, "twice the filaments along each side"),
        (CELLS, SEGMENT_COUNT // 2, "half the segments"),
        (CELLS, TEST_SEGMENT_COUNT, "the segments of the test of section 5.2"),
    ):
        other = tangential_measures(
            bundles, *fields_where_each_section_peaks(bundles, cells, segment_count)
        )
        write(
            f"with {which}, {cells[0]} by {cells[1]} filaments with {segment_count} segments: f "
            "differs by at most "
            f"{np.max(np.abs(other['bundle_fraction'] - measures['bundle_fraction'])):.2e} and "
            f"the change by at most {np.max(np.abs(other['change'] - measures['change'])):.2e}"
        )


if __name__ == "__main__":
    main()
