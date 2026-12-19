"""Tests of the boundary, the symmetry, the field and the flux against SIMSOPT and a log.

Section 14.2 of ``docs/validation.md`` has the case: the boundary of the precise
quasi-axisymmetric configuration of M. Landreman and E. Paul (Phys. Rev. Lett. 128,
035001 (2022)) on 32 by 32 points of half a field period, and the sixteen starting coils
of the coil optimization of F. Wechsung et al. (PNAS 119, e2202084119 (2022)). The
expected values are copied from the output of ``validation/simsopt_stage_two.py``, the
script of that section, run with SIMSOPT 1.11.1, and two of them are printed in the log
of the published optimization. The tolerances were committed in that section before the
script was run and before the functions existed. The section says what of the reference
side was known by then.

The two average radii of the boundary are those that ``validation/simsopt_surface_radii.py``
printed, with the same version, for section 20.1. Their tolerance was committed there before
either code had evaluated them.

These are comparisons of values. The invariants CLAUDE.md lists are tested for each
function in the test file of its module.
"""

import hashlib
import re
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from bforge import (
    curve_position,
    curve_set_magnetic_field,
    relative_squared_flux,
    squared_flux,
    stellarator_coils,
    surface_element_area,
    surface_normal,
    surface_position,
    symmetric_coil_currents,
    symmetric_coil_set,
)

FloatArray = NDArray[np.float64]

# The file tests/test_files/input.LandremanPaul2021_QA of SIMSOPT 1.11.1, unchanged:
# validation/data/README.md has its source and its licence.
BOUNDARY_FILE = (
    Path(__file__).resolve().parent.parent / "validation" / "data" / "input.LandremanPaul2021_QA"
)
BOUNDARY_FILE_SHA_256 = "4c6ba4bc391a69b5b6a5e84ff82df9b0ce92e20c42f2a47f89a9283fd5bc3458"
# One line of the file gives the two coefficients of a term, the toroidal order first.
BOUNDARY_TERM = re.compile(
    r"RBC\(\s*(-?\d+),\s*(\d+)\)\s*=\s*(\S+),\s*ZBS\(\s*(-?\d+),\s*(\d+)\)\s*=\s*(\S+)"
)
FIELD_PERIODS = 2
ANGLE_POINT_COUNT = 32
COIL_POINT_COUNT = 160
COIL_CURRENT = 1.0e5
# The twenty points that are compared one by one: SIMSOPT prints them with the toroidal
# index changing slowest, and the functions give the points of the grid with the
# poloidal index changing slowest.
TOROIDAL_INDICES = [0, 11, 22, 31]
POLOIDAL_INDICES = [0, 7, 14, 21, 28]
COMPARED_POINTS = [
    poloidal * ANGLE_POINT_COUNT + toroidal
    for toroidal in TOROIDAL_INDICES
    for poloidal in POLOIDAL_INDICES
]

SIMSOPT_POSITION: FloatArray = np.array(
    [
        [1.2998851293181508, 0.03191038882464297, 0.00419373730568936],
        [1.137263755860731, 0.02791825818080233, 0.3555593515394394],
        [1.1313025780450887, 0.02777191947928202, 0.14883148564250998],
        [1.12207023306529, 0.02754527813119371, -0.2845739656890896],
        [1.2351674786123799, 0.03032165967368956, -0.2575165019909788],
        [1.0400456405952692, 0.6586016384128802, 0.07133725145220769],
        [0.7845360132223141, 0.4968019513128234, 0.3574986306869028],
        [0.7332197310416109, 0.46430627400569563, 0.25298646785546597],
        [0.9487532823601864, 0.6007913901301333, -0.03796728229719089],
        [1.0536774034685488, 0.6672338570505731, -0.10581591862719156],
        [0.5001356929902523, 0.9935989718438265, 0.05552598184604132],
        [0.3846795854894139, 0.7642270807475453, 0.23746338689499644],
        [0.2953532171587542, 0.5867660657153382, 0.1523616765185901],
        [0.393617138282821, 0.7819829485866006, 0.00282684144655829],
        [0.4927735202464403, 0.9789728466315818, -0.04684483964939818],
        [0.02616875003757607, 1.0659966951082605, 0.00320316369772227],
        [0.02188887403940222, 0.8916538754101327, 0.12969973630414847],
        [0.0155161733456558, 0.6320588290784113, 0.04880183446160327],
        [0.01803276213781755, 0.7345732912341818, -0.08855868865027765],
        [0.0247206794544182, 1.0070088392223946, -0.09845287824663745],
    ]
)
SIMSOPT_UNIT_NORMAL: FloatArray = np.array(
    [
        [0.9993481141330245, 0.03169267849537979, 0.0172893293263808],
        [0.4109405570572835, -0.02198181533880243, 0.9113970914809089],
        [-0.9694827726917491, -0.18022186957260866, -0.1662023801925589],
        [-0.9558820491740343, 0.28048178224456727, 0.08728962077910658],
        [0.8628828966671028, -0.04034834536363797, -0.5037907478961939],
        [0.7108810662028952, 0.6273450858736014, 0.31794064374420367],
        [0.04217979883485305, 0.2923393933369294, 0.9553839770865153],
        [-0.3143122551981467, -0.744498111578456, -0.5890079524831292],
        [-0.6321052981306782, -0.5050111468318657, -0.5877130538372363],
        [0.6924704755942723, 0.6704464048897386, -0.2664324653653662],
        [0.26268718033110217, 0.9221156143584233, 0.284074354784241],
        [-0.21270880744365286, 0.20287968514276733, 0.9558215296760534],
        [-0.07011897268092589, -0.9712065689584888, -0.22768647320833868],
        [0.11175251281209692, -0.492036665871692, -0.8633720491874005],
        [0.1506047352140726, 0.5635370136783696, -0.8122464207034491],
        [0.01200585771503725, 0.9997864667852052, 0.01681904318568101],
        [-0.2443850146907739, 0.00138903577667937, 0.9696772840353647],
        [-0.3630751947545226, -0.6683766380746952, 0.649191090997045],
        [0.37225433738898395, -0.30667220683251506, -0.8760016357584975],
        [0.10944686399545238, 0.47026408743490605, -0.8757128936075886],
    ]
)
# The magnitude of SIMSOPT's normal: the cross product of the derivatives of the position
# with respect to its two parameters, each of which runs from 0 to 1 around the torus.
SIMSOPT_NORMAL_MAGNITUDE: FloatArray = np.array(
    [
        19.739328267390377,
        5.8237272338925115,
        14.861071086065062,
        9.094159088795157,
        13.674525775095708,
        14.985995992186814,
        9.011224311787092,
        8.420203903451968,
        11.169038685449415,
        7.05903287284561,
        8.498986671760985,
        9.329969767805972,
        3.098010605175913,
        8.49355228646685,
        4.65376769568869,
        6.698738560432418,
        7.7238670362389685,
        3.8392598162916367,
        6.638966521585995,
        6.6281961723132765,
    ]
)
SIMSOPT_AREA = 8.722515357730039
SIMSOPT_VOLUME = 0.5647123630248445
# Surface.minor_radius and Surface.major_radius, in m, on 128 by 128 points. On 64 by 64
# the last differs by 6e-16 of it.
SIMSOPT_MINOR_RADIUS = 0.16831206437162438
SIMSOPT_MAJOR_RADIUS = 1.009873697984888
# The constant, the first sine and the first cosine coefficient of each starting coil.
SIMSOPT_STARTING_COILS: FloatArray = np.array(
    [
        [
            [1.0788638084435536, 0.2145993542177411, 0.0],
            [0.0, 0.0, -0.6],
            [0.5884711682419382, 0.11705419320967694, 0.0],
        ],
        [
            [0.9146165735327998, 0.6111272563215624, 0.0],
            [0.0, 0.0, -0.6],
            [0.4988817673815271, 0.3333421398117613, 0.0],
        ],
        [
            [0.6111272563215626, 0.9146165735327998, 0.0],
            [0.0, 0.0, -0.6],
            [0.33334213981176136, 0.4988817673815271, 0.0],
        ],
        [
            [0.21459935421774118, 1.0788638084435536, 0.0],
            [0.0, 0.0, -0.6],
            [0.117054193209677, 0.5884711682419382, 0.0],
        ],
    ]
)
SIMSOPT_FIRST_POINTS: FloatArray = np.array(
    [
        [1.667334976685492, 0.33165354742741804, 0.0],
        [1.413498340914327, 0.9444693961333237, 0.0],
        [0.9444693961333239, 1.413498340914327, 0.0],
        [0.33165354742741815, 1.667334976685492, 0.0],
        [1.667334976685492, -0.33165354742741804, 0.0],
        [1.413498340914327, -0.9444693961333237, 0.0],
        [0.9444693961333239, -1.413498340914327, 0.0],
        [0.33165354742741815, -1.667334976685492, 0.0],
        [-1.667334976685492, -0.3316535474274178, 0.0],
        [-1.4134983409143271, -0.9444693961333235, 0.0],
        [-0.9444693961333241, -1.4134983409143267, 0.0],
        [-0.33165354742741837, -1.667334976685492, 0.0],
        [-1.667334976685492, 0.3316535474274178, 0.0],
        [-1.4134983409143271, 0.9444693961333235, 0.0],
        [-0.9444693961333241, 1.4134983409143267, 0.0],
        [-0.33165354742741837, 1.667334976685492, 0.0],
    ]
)
SIMSOPT_FIELD: FloatArray = np.array(
    [
        [-0.00776143644173825, 0.2408286018479131, -2.2901520764648553e-05],
        [-0.008335377917130724, 0.2687391538197505, -0.004119490869407715],
        [-0.00734272219324678, 0.28109962435326524, -0.0003335297991582261],
        [-0.007792830811963509, 0.27975403437412877, 0.001655315335406111],
        [-0.008282600765467787, 0.25051579856253464, 0.002115360194571508],
        [-0.1414312195411798, 0.22148040831428137, -0.00024992688784097037],
        [-0.1898130079113078, 0.30097422235017457, -0.004326048430188162],
        [-0.19851720297989972, 0.3141080834687675, -0.0010034164413993845],
        [-0.15314319615221508, 0.2413104587486709, 5.336545322378087e-05],
        [-0.14035899365769233, 0.21924472860067695, 0.0004636043829362036],
        [-0.25638301231423477, 0.1297476278167868, 0.0001798856798024633],
        [-0.3335179964752546, 0.16701416264719438, 0.001991010745580054],
        [-0.43489286325660914, 0.20436988830424968, 0.005975747617366769],
        [-0.3264524524893454, 0.16427194533967188, 3.849517914861927e-06],
        [-0.26032719447934494, 0.13160252388966484, -0.00013242836096572625],
        [-0.29956090542537517, 0.007493667632649819, 2.901946756576516e-06],
        [-0.3582486756004748, 0.008769048856267175, 0.0001253920720738471],
        [-0.4921153754436278, 0.006841285229823753, 0.0007242930111539432],
        [-0.4335801001733539, 0.01004118758952254, -0.0002560462212427856],
        [-0.31719473553843514, 0.007867657703878811, -8.396806316801706e-05],
    ]
)
SIMSOPT_SQUARED_FLUX = 0.0322288409926746
SIMSOPT_RELATIVE_SQUARED_FLUX = 0.24157370504928682

# The first iteration of the log of the published optimization from its unperturbed
# start: "Jflux=2.416e-01, sqrt(Jflux)/Mean(|B|)=1.476e+00".
PUBLISHED_RELATIVE_SQUARED_FLUX = 0.2416
PUBLISHED_FLUX_RATIO = 1.476


def boundary_coefficients() -> FloatArray:
    """Read the boundary from the lines ``RBC(n, m)`` and ``ZBS(n, m)`` of the file, in m.

    Entry ``[m, n + 5]`` of the result holds the two coefficients of the poloidal order
    ``m`` and the toroidal order ``n``.
    """
    terms = BOUNDARY_TERM.findall(BOUNDARY_FILE.read_text())
    coefficients = np.zeros((6, 11, 2))
    for toroidal_order, poloidal_order, radius, same_toroidal, same_poloidal, height in terms:
        assert (toroidal_order, poloidal_order) == (same_toroidal, same_poloidal)
        coefficients[int(poloidal_order), int(toroidal_order) + 5] = [float(radius), float(height)]
    return coefficients


def starting_coils() -> FloatArray:
    """Coefficients of the four starting coils of half a field period, in m.

    Each is a circle of radius 0.6 m about a point at the major radius 1.1 m and the
    toroidal angle (i + 1/2) pi / 8, in the plane through the axis there, with the
    current flowing down the leg that is away from the axis.
    """
    toroidal_angle = (np.arange(4) + 0.5) * np.pi / 8.0
    radial = np.stack([np.cos(toroidal_angle), np.sin(toroidal_angle), np.zeros(4)], axis=1)
    down = np.tile([0.0, 0.0, -1.0], (4, 1))
    return np.stack([1.1 * radial, 0.6 * down, 0.6 * radial], axis=1)


def largest_difference(computed: FloatArray, reference: FloatArray) -> float:
    """Largest difference at a point, as a vector, over the largest reference magnitude."""
    difference = np.linalg.norm(computed - reference, axis=-1)
    return float(np.max(difference) / np.max(np.linalg.norm(reference, axis=-1)))


@pytest.fixture(scope="module")
def boundary() -> tuple[FloatArray, FloatArray, FloatArray]:
    """Points, unit normals and element areas of the boundary on the grid of the case."""
    coefficients = boundary_coefficients()
    grid = (FIELD_PERIODS, ANGLE_POINT_COUNT, ANGLE_POINT_COUNT)
    return (
        np.asarray(surface_position(coefficients, *grid)),
        np.asarray(surface_normal(coefficients, *grid)),
        np.asarray(surface_element_area(coefficients, *grid)),
    )


@pytest.fixture(scope="module")
def field(boundary: tuple[FloatArray, FloatArray, FloatArray]) -> FloatArray:
    """Field of the sixteen coils at the 1024 points of the boundary, in T."""
    coil_set = symmetric_coil_set(starting_coils(), FIELD_PERIODS)
    currents = symmetric_coil_currents(np.full(4, COIL_CURRENT), FIELD_PERIODS)
    return np.asarray(curve_set_magnetic_field(coil_set, COIL_POINT_COUNT, currents, boundary[0]))


def test_boundary_file_is_the_one_that_simsopt_read() -> None:
    assert hashlib.sha256(BOUNDARY_FILE.read_bytes()).hexdigest() == BOUNDARY_FILE_SHA_256
    coefficients = boundary_coefficients()
    # 61 terms: the toroidal orders 0 to 5 of the poloidal order 0, and -5 to 5 of the
    # poloidal orders 1 to 5. The major radius is 1 m.
    assert len(BOUNDARY_TERM.findall(BOUNDARY_FILE.read_text())) == 61
    assert coefficients[0, 5, 0] == 1.0
    assert_array_equal(coefficients[0, :5], np.zeros((5, 2)))


def test_points_normals_and_element_areas_match_simsopt(
    boundary: tuple[FloatArray, FloatArray, FloatArray],
) -> None:
    position, normal, element_area = boundary

    assert largest_difference(position[COMPARED_POINTS], SIMSOPT_POSITION) < 1e-12
    assert largest_difference(normal[COMPARED_POINTS], SIMSOPT_UNIT_NORMAL) < 1e-12
    # The magnitude of SIMSOPT's normal over 2 Np Ntheta Nphi is the area of an element.
    element_count = 2 * FIELD_PERIODS * ANGLE_POINT_COUNT**2
    assert_allclose(
        element_area[COMPARED_POINTS], SIMSOPT_NORMAL_MAGNITUDE / element_count, rtol=1e-12
    )


def test_area_and_volume_of_the_boundary_match_simsopt(
    boundary: tuple[FloatArray, FloatArray, FloatArray],
) -> None:
    # The whole boundary is 2 Np times the points of half a field period, and the volume
    # is a third of the sum of r . n dS.
    position, normal, element_area = boundary

    area = 2 * FIELD_PERIODS * np.sum(element_area)
    volume = 2 * FIELD_PERIODS * np.sum(np.sum(position * normal, axis=1) * element_area) / 3.0

    assert_allclose(area, SIMSOPT_AREA, rtol=1e-12)
    assert_allclose(volume, SIMSOPT_VOLUME, rtol=1e-12)


def test_average_radii_of_the_boundary_match_simsopt() -> None:
    # The assembly of any coil about the boundary has its radii and its area: here a circle
    # of radius 0.6 m in the plane y = x.
    coils = stellarator_coils(
        FIELD_PERIODS, 16, 2, boundary_coefficients(), ANGLE_POINT_COUNT, ANGLE_POINT_COUNT
    )
    quantities = coils.evaluate(
        {
            "coil_set_coefficients": np.array([[[0.7, 0.7, 0], [0, 0, 0.6], [0.4, 0.4, 0]]]),
            "coil_currents": np.array([COIL_CURRENT]),
            "winding_pack_width": 0.05,
            "winding_pack_ratio": 1.0,
            "winding_pack_rotation": 0.0,
            "tape_width": 0.004,
            "smoothing_length": 1.0e-3,
            "smoothing_force_per_length": 1.0,
            "smoothing_field_strength": 1.0e-3,
            "smoothing_strain": 1.0e-5,
        }
    )

    assert_allclose(quantities["minor_radius"], SIMSOPT_MINOR_RADIUS, rtol=1e-10)
    assert_allclose(quantities["major_radius"], SIMSOPT_MAJOR_RADIUS, rtol=1e-10)
    assert_allclose(quantities["plasma_surface_area"], SIMSOPT_AREA, rtol=1e-10)


def test_starting_coils_are_those_of_simsopt() -> None:
    assert_allclose(starting_coils(), SIMSOPT_STARTING_COILS, rtol=1e-15, atol=1e-16)


def test_coils_and_currents_are_in_the_order_of_simsopt() -> None:
    coil_set = symmetric_coil_set(starting_coils(), FIELD_PERIODS)
    currents = symmetric_coil_currents(np.full(4, COIL_CURRENT), FIELD_PERIODS)

    first_points = np.stack(
        [np.asarray(curve_position(coil, COIL_POINT_COUNT))[0] for coil in coil_set]
    )

    assert largest_difference(first_points, SIMSOPT_FIRST_POINTS) < 1e-12
    # As SIMSOPT prints them: each field period in turn, in each the four coils and then
    # their four images with the currents reversed.
    signs = np.tile(np.repeat([1.0, -1.0], 4), FIELD_PERIODS)
    assert_array_equal(currents, COIL_CURRENT * signs)


def test_field_matches_simsopt(field: FloatArray) -> None:
    assert largest_difference(field[COMPARED_POINTS], SIMSOPT_FIELD) < 1e-9


def test_fluxes_match_simsopt(
    boundary: tuple[FloatArray, FloatArray, FloatArray], field: FloatArray
) -> None:
    # SquaredFlux of SIMSOPT is half the mean over the grid of the squared normal field
    # times the magnitude of its normal: the flux of the whole boundary, which is 2 Np
    # times that of the points of half a field period.
    _, normal, element_area = boundary

    flux = 2 * FIELD_PERIODS * squared_flux(field, normal, element_area)
    relative_flux = 2 * FIELD_PERIODS * relative_squared_flux(field, normal, element_area)

    assert_allclose(flux, SIMSOPT_SQUARED_FLUX, rtol=1e-9)
    assert_allclose(relative_flux, SIMSOPT_RELATIVE_SQUARED_FLUX, rtol=1e-10)


def test_relative_flux_and_its_ratio_to_the_field_match_the_published_log(
    boundary: tuple[FloatArray, FloatArray, FloatArray], field: FloatArray
) -> None:
    # The log prints four digits. Its second number is the square root of the flux over
    # the mean of the field strength at the points of the grid, without their areas: it
    # follows the size of the field, which the relative flux does not.
    _, normal, element_area = boundary

    relative_flux = float(2 * FIELD_PERIODS * relative_squared_flux(field, normal, element_area))
    ratio = np.sqrt(relative_flux) / np.mean(np.linalg.norm(field, axis=1))

    assert_allclose(relative_flux, PUBLISHED_RELATIVE_SQUARED_FLUX, rtol=3e-4)
    assert_allclose(ratio, PUBLISHED_FLUX_RATIO, rtol=4e-4)
