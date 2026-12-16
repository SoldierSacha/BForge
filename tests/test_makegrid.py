"""Tests of the reader of coils files of MAKEGRID.

Section 15 of ``docs/validation.md`` has the cases. The expected values come from three
places, and each test says which. The example of the page of MAKEGRID is read off its
nine lines, and the field at its centre is a closed form that is derived beside its
test. What STELLOPT reads from each text of `FORMS` and from its own coil is copied
from the output of ``validation/stellopt_coils_reader.py``, which compiles the
statements with which STELLOPT reads a coils file and runs them on the same texts. The
Fourier coefficients of that coil are copied from the output of
``validation/simsopt_makegrid.py``, run with SIMSOPT 1.11.1. The tolerances were
committed in that section before either script was run and before the reader existed.
The tenth text of `FORMS` came with issue 65 and the eleventh with issue 90: what STELLOPT
reads from each was written into that section, from the rules of list-directed input and
the range of a whole number of 32 bits, before the script was run on it.
The coils files that the reader refuses are decisions of
``docs/decisions/release-3.md``, and no reference gives them.

Of the invariants CLAUDE.md lists, none applies: the reader computes no field and no
geometry, it returns what a file says. The one test that involves a field checks,
through `filament_magnetic_field`, that the polyline of the example is closed, runs the
right way and carries the right current.
"""

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from bforge import (
    MU_0,
    MakegridCoils,
    filament_curve_coefficients,
    filament_magnetic_field,
    read_makegrid_coils,
)

FloatArray = NDArray[np.float64]

REPOSITORY = Path(__file__).resolve().parent.parent
# The first coil of a coils file of STELLOPT, each line unchanged:
# validation/data/README.md has its source and its licence.
STELLOPT_COIL_FILE = REPOSITORY / "validation" / "data" / "coils.COIL_OPT_FREE_first_coil"

# The example of the page of MAKEGRID, as the page prints it.
SQUARE = (
    "periods 3\n"
    "begin filament\n"
    "mirror NIL\n"
    "0.0   0.0   0.0   5.0\n"
    "1.0   0.0   0.0   5.0\n"
    "1.0   1.0   0.0   5.0\n"
    "0.0   1.0   0.0   5.0\n"
    "0.0   0.0   0.0   0.0   1   SQ\n"
    "end\n"
)
# The texts of section 15.2 of docs/validation.md, each one coils file. They are those
# of validation/stellopt_coils_reader.py, which a test below holds them to.
FORMS: dict[str, str] = {
    "square": SQUARE,
    "exponents": (
        "periods 2\n"
        "begin filament\n"
        "mirror NIL\n"
        "1.5D+00 -2.5d-1 +3.0E0 1.0D3\n"
        ".5 5. 1.0+1 2.0D3\n"
        "-1.25e-2 0 1 3.0D3\n"
        "1.5D+00 -2.5d-1 +3.0E0 0.0D0 7 EXP\n"
        "end\n"
    ),
    "commas": (
        "periods 1\n"
        "begin filament\n"
        "mirror NIL\n"
        "0.0,0.0,0.0,2.0\n"
        "1.0 , 0.0 , 0.0 , 2.0\n"
        "1.0,1.0, 0.0 ,2.0\n"
        "0.0,0.0,0.0,0.0,3,COMMA\n"
        "end\n"
    ),
    "carriage_returns": SQUARE.replace("\n", "\r\n"),
    "text_after_end": (
        SQUARE.removesuffix("end\n") + "end of the coils\n9.0 9.0 9.0 9.0\nnot a number\n"
    ),
    "groups": (
        "periods 5\n"
        "these two lines are not read\n"
        "1.0 2.0 3.0 4.0 5 NOT_A_COIL\n"
        "1.0 0.0 0.0 1.0E3\n"
        "0.0 1.0 0.0 1.0E3\n"
        "0.0 0.0 1.0 1.0E3\n"
        "1.0 0.0 0.0 0.0 55 TF\n"
        "2.0 0.0 0.0 -2.0E3\n"
        "0.0 2.0 0.0 -2.0E3\n"
        "0.0 0.0 2.0 -2.0E3\n"
        "2.0 0.0 0.0 0.0 11 PF\n"
        "3.0 0.0 0.0 3.0E3\n"
        "0.0 3.0 0.0 3.0E3\n"
        "-3.0 0.0 0.0 3.0E3\n"
        "0.0 -3.0 0.0 3.0E3\n"
        "3.0 0.0 0.0 0.0 55 TFB\n"
        "end\n"
    ),
    "start_string": (
        "A note that MAKEGRID does not read.\nperiods 9\n** coils_dot_starts_below **\n" + SQUARE
    ),
    "other_fields": (
        "periods 1\n"
        "begin filament\n"
        "mirror NIL\n"
        "0.0 0.0 0.0 4.0 17\n"
        "1.0\t0.0\t0.0\t4.0\n"
        "1.0 1.0 0.0 6.0 turns 3\n"
        "9.0 9.0 9.0 8.0 2 OPEN and more\n"
    ),
    "separators_at_the_end": (
        "periods 1\n"
        "begin filament\n"
        "mirror NIL\n"
        "0.0 0.0 0.0 2.0,\n"
        "1.0 0.0 0.0 2.0 , \n"
        "1.0 1.0 0.0 2.0\n"
        "0.0 0.0 0.0 0.0 4 NAME/rest\n"
        "end\n"
    ),
    "digits_of_another_script": (
        "\uff13*periods 2\n"
        "begin filament\n"
        "mirror NIL\n"
        "1.0 0.0 0.0 5.0\n"
        "0.0 1.0 0.0 5.0 \uff15 P\n"
        "0.0 0.0 1.0 5.0\n"
        "1.0 0.0 0.0 0.0 7 \uff13*T\n"
        "end\n"
    ),
    "default_integers": (
        "\tperiods 2147483647\n"
        "begin filament\n"
        "mirror NIL\n"
        "\t1.0 0.0 0.0 5.0\n"
        "0.0 1.0 0.0 5.0 2147483648 P\n"
        "0.0 0.0 1.0 5.0 -2147483649 P\n"
        "1.0 0.0 0.0 0.0 2147483647 MOST\n"
        "2.0 0.0 0.0 3.0\n"
        "0.0 2.0 0.0 3.0 99999999999 P\n"
        "0.0 0.0 2.0 3.0\n"
        "2.0 0.0 0.0 0.0 -2147483648 LEAST\n"
        "3.0 0.0 0.0 1.0\n"
        "0.0 3.0 0.0 1.0\n"
        "0.0 0.0 3.0 1.0\n"
        "3.0 0.0 0.0 0.0 00000000002 ZEROS\n"
        "end\n"
    ),
}


class StelloptCoil(NamedTuple):
    """One coil as the statements of STELLOPT read it."""

    points: list[list[float]]
    """The points that STELLOPT keeps, in m: those of the lines of the coil but the last."""
    current: float
    """The current, in A."""
    group_number: int
    """The number of the group."""
    group_name: str
    """The name, which the script prints between brackets."""


SQUARE_COIL = StelloptCoil(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], 5.0, 1, "SQ"
)
# For each text, the number of field periods and the coils that
# validation/stellopt_coils_reader.py prints (section 15.2 of docs/validation.md), with
# the 17 digits of each number. The name of `carriage_returns` is printed without the
# carriage return that follows it in the file.
STELLOPT_READS: dict[str, tuple[int, list[StelloptCoil]]] = {
    "square": (3, [SQUARE_COIL]),
    "exponents": (
        2,
        [
            StelloptCoil(
                [
                    [1.5000000000000000e000, -2.5000000000000000e-001, 3.0000000000000000e000],
                    [5.0000000000000000e-001, 5.0000000000000000e000, 1.0000000000000000e001],
                    [-1.2500000000000001e-002, 0.0000000000000000e000, 1.0000000000000000e000],
                ],
                1.0000000000000000e003,
                7,
                "EXP",
            )
        ],
    ),
    "commas": (
        1,
        [StelloptCoil([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], 2.0, 3, "COMMA")],
    ),
    "carriage_returns": (3, [SQUARE_COIL]),
    "text_after_end": (3, [SQUARE_COIL]),
    "groups": (
        5,
        [
            StelloptCoil([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 1.0e3, 55, "TF"),
            StelloptCoil([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]], -2.0e3, 11, "PF"),
            StelloptCoil(
                [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [-3.0, 0.0, 0.0], [0.0, -3.0, 0.0]],
                3.0e3,
                55,
                "TFB",
            ),
        ],
    ),
    "start_string": (3, [SQUARE_COIL]),
    "other_fields": (
        1,
        [StelloptCoil([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], 4.0, 2, "OPEN")],
    ),
    "separators_at_the_end": (
        1,
        [StelloptCoil([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], 2.0, 4, "NAME")],
    ),
    # What the script prints, which is what the rules of list-directed input gave before
    # it was run on this text (section 15.2). A full-width digit is no digit of Fortran,
    # so the first field of the first line and the name are no repeat counts, and the
    # line whose fifth field is a full-width five is a point.
    "digits_of_another_script": (
        2,
        [StelloptCoil([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 5.0, 7, "\uff13*T")],
    ),
    # A default integer holds -2147483648 to 2147483647 under the compiler of the script,
    # so the three lines whose fifth field is beyond that are points.
    "default_integers": (
        2147483647,
        [
            StelloptCoil(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 5.0, 2147483647, "MOST"
            ),
            StelloptCoil(
                [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]], 3.0, -2147483648, "LEAST"
            ),
            StelloptCoil([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]], 1.0, 2, "ZEROS"),
        ],
    ),
}

# The coil of STELLOPT as the same script prints it: 4 field periods and one coil of
# 127 points with -3.045e6 A, of the group 1 with the name MODULAR_COIL_01, and its
# first and its last point, in m.
STELLOPT_COIL_POINT_COUNT = 127
STELLOPT_COIL_CURRENT = -3.0450000000000000e006
STELLOPT_COIL_FIRST_POINT = [
    1.2219561348510100e001,
    8.8371321406078995e-001,
    1.0351352773119200e-001,
]
STELLOPT_COIL_LAST_POINT = [
    1.2220584613681000e001,
    8.9038403364020902e-001,
    2.2653860444374001e-002,
]

# The current, in A, and the Fourier coefficients, in m, that
# validation/simsopt_makegrid.py prints for that coil at the order 20 (section 15.3 of
# docs/validation.md): for each of x, y and z in turn the constant, the sine and the
# cosine of order 1, the sine and the cosine of order 2 and so on, 41 numbers.
CURVE_ORDER = 20
SIMSOPT_CURRENT = -3045000.0
SIMSOPT_COEFFICIENTS: FloatArray = np.array(
    [
        [
            1.0761243357333980e01,
            -3.1939670753795966e-02,
            1.5401872945192947e00,
            4.0260993466731509e-02,
            9.0831069594980982e-02,
            -6.5580837485242224e-02,
            -2.5614365822286872e-01,
            2.4594596979601452e-02,
            8.2826306143132036e-02,
            7.1366374466641331e-03,
            6.6386338662159606e-03,
            6.3585287133129898e-03,
            2.2281271766602371e-03,
            -6.0078117918050079e-03,
            -6.2994093668867655e-03,
            -4.1614910862483910e-03,
            -3.0482592298815437e-03,
            2.4096521250427001e-03,
            2.2226179204100463e-04,
            -1.3485118819931922e-03,
            9.4266226920905461e-04,
            2.4220342790299016e-03,
            -3.2194537298225676e-04,
            -1.0305943245110078e-03,
            -1.1671615352911532e-04,
            -1.0347665376871300e-03,
            -2.2235535861980038e-03,
            -6.0264509949562711e-05,
            3.1289359500290270e-03,
            6.0424093106894777e-04,
            -1.0194837199996975e-03,
            -6.1238693304861550e-04,
            1.4082906133700082e-03,
            5.4469414855543529e-04,
            -9.8480216408643314e-04,
            -6.5424763220585196e-04,
            7.5676445810400991e-05,
            3.7708138350242641e-04,
            5.1486705240988547e-04,
            -1.4154592577142214e-04,
            -5.1479754244811388e-04,
        ],
        [
            7.4087629539848154e-01,
            -3.6188125016087158e-01,
            2.0682159929603897e-01,
            2.3655402925147484e-01,
            -9.1457782637307000e-02,
            -1.3986438880276980e-01,
            4.7381113661264733e-02,
            6.5651256919262976e-02,
            -2.6614039311958985e-02,
            -1.9090874328724222e-02,
            1.1612020700054434e-02,
            1.9006322219114365e-03,
            -1.8609576973208166e-03,
            2.4625164194717773e-03,
            -2.1811210459662628e-03,
            -2.1309357501871165e-03,
            -5.9781942570129744e-05,
            2.1755088788010550e-03,
            1.4373737173113879e-05,
            -1.8400818520347933e-03,
            -2.5614535737691411e-05,
            5.9508299244982038e-04,
            -9.4294525440374562e-04,
            3.2198923090551640e-04,
            5.9593712255602972e-04,
            -4.9382307750885134e-04,
            -3.1534807665415244e-04,
            -3.7001041636849214e-04,
            -4.4979119088030852e-04,
            9.1879423229673058e-04,
            8.5369036455811985e-04,
            -1.1420148378095975e-03,
            -8.4070278034843629e-04,
            2.6530798357869635e-04,
            3.7375400235686949e-04,
            7.7476527965135737e-05,
            4.8521389152611931e-06,
            2.0163599309439283e-04,
            -2.4785350725688729e-04,
            -4.3781550680442442e-04,
            3.3016612806594420e-04,
        ],
        [
            9.8433837837694479e-02,
            2.1291867428326356e00,
            -6.8911167784642999e-02,
            -1.8135710249160775e-01,
            2.9743046772280100e-02,
            -1.6738072366008716e-01,
            4.4878204450271138e-02,
            7.6965246147037203e-02,
            -3.2325811124407820e-02,
            1.1159487604531226e-02,
            -5.7760636913763326e-03,
            -1.3619889618543541e-02,
            1.4416596700664221e-02,
            -4.7517589262606923e-03,
            7.8333060802521382e-03,
            -7.0081802246115422e-03,
            8.3837903242315586e-03,
            7.8306097430611045e-03,
            -1.6888686258621564e-03,
            -2.1888863091554527e-03,
            9.9128555139908585e-04,
            3.3952436908516494e-03,
            5.8840095339980462e-03,
            -1.4439453817811638e-03,
            1.7078292413452991e-04,
            3.2327768851833439e-03,
            2.1113228275192043e-03,
            -1.7356707718616849e-04,
            -2.1199085496970945e-03,
            1.8253750555610130e-03,
            8.3761969188238001e-04,
            -2.1016131868733467e-03,
            1.4955152257939669e-03,
            6.7752783643554272e-04,
            -1.3089601501517938e-03,
            -7.5632029741239701e-05,
            -1.3457303652717690e-04,
            2.0966960177199291e-04,
            9.6044720743652533e-04,
            -4.3614022429960060e-04,
            -7.6141845243582636e-04,
        ],
    ]
)

HEADER = "periods 1\nbegin filament\nmirror NIL\n"
TRIANGLE = "1.0 0.0 0.0 2.0\n0.0 1.0 0.0 2.0\n0.0 0.0 1.0 2.0\n"
TRIANGLE_END = "1.0 0.0 0.0 0.0 1 T\n"
# A whole coil after its first number, and a whole file after its first line: with a
# number or a first line that the reader is to refuse before them, nothing else of the
# file is wrong.
AFTER_FIRST_NUMBER = TRIANGLE.removeprefix("1.0") + TRIANGLE_END
AFTER_FIRST_LINE = "begin filament\nmirror NIL\n" + TRIANGLE + TRIANGLE_END
# The full-width digits one, three and five (U+FF11, U+FF13, U+FF15) and the
# Arabic-Indic digit three (U+0663), which Python takes for digits and Fortran does not.
FULL_WIDTH_ONE, FULL_WIDTH_THREE, FULL_WIDTH_FIVE = "\uff11", "\uff13", "\uff15"
ARABIC_INDIC_THREE = "\u0663"
# Coils files that the reader refuses, each with a part of what the error says.
# docs/decisions/release-3.md has why: STELLOPT stops on the file, goes on with numbers
# that it did not read, reads a coil that is no closed polyline, or reads a form of
# list-directed input that the reader does not take.
REFUSED: dict[str, tuple[str, str]] = {
    "empty file": ("", "must contain 'periods'"),
    "no periods on the first line": ("begin filament\nperiods 3\n", "must contain 'periods'"),
    "periods in capitals": ("PERIODS 3\nbegin filament\nmirror NIL\n", "must contain 'periods'"),
    "start string on the last line": (SQUARE + "** coils_dot_starts_below **\n", "must contain"),
    "no number of periods": ("periods\nbegin filament\nmirror NIL\n", "second field"),
    "number of periods before the word": ("3 periods\nbegin filament\n", "second field"),
    "number of periods that is not whole": ("periods 3.0\nbegin filament\n", "second field"),
    "coil of one line": (HEADER + "1.5 0.0 0.2 2.0 1 CIRCLE\nend\n", "no closed polyline"),
    "coil of two lines": (
        HEADER + "1.0 0.0 0.0 2.0\n0.0 1.0 0.0 0.0 1 SEGMENT\nend\n",
        "no closed polyline",
    ),
    "coil of three lines": (
        HEADER + "1.0 0.0 0.0 2.0\n0.0 1.0 0.0 2.0\n1.0 0.0 0.0 0.0 1 TWO\nend\n",
        "no closed polyline",
    ),
    "coil of two points, each given twice": (
        HEADER
        + "1.0 0.0 0.0 2.0\n1.0 0.0 0.0 2.0\n0.0 1.0 0.0 2.0\n0.0 1.0 0.0 2.0\n"
        + "1.0 0.0 0.0 0.0 1 TWICE\nend\n",
        "no closed polyline",
    ),
    "coil of two points and the first again": (
        HEADER + "1.0 0.0 0.0 2.0\n0.0 1.0 0.0 2.0\n1.0 0.0 0.0 2.0\n1.0 0.0 0.0 0.0 1 BACK\nend\n",
        "no closed polyline",
    ),
    "blank line": (HEADER + TRIANGLE + "\n" + TRIANGLE_END + "end\n", "fewer than four"),
    "three numbers": (HEADER + "1.0 0.0 0.0\n" + TRIANGLE + TRIANGLE_END, "fewer than four"),
    "end after a blank": (HEADER + TRIANGLE + TRIANGLE_END + " end\n", "fewer than four"),
    "word for a number": (HEADER + "1.0 zero 0.0 2.0\n", "not a decimal number"),
    "infinity": (HEADER + "1.0 INF 0.0 2.0\n", "not a decimal number"),
    "not a number": (HEADER + "1.0 NaN 0.0 2.0\n", "not a decimal number"),
    "hexadecimal number": (HEADER + "0X1.8P1 0.0 0.0 2.0\n", "not a decimal number"),
    "underscore in a number": (HEADER + "1_0.0 0.0 0.0 2.0\n", "not a decimal number"),
    "exponent without digits": (HEADER + "1.0E 0.0 0.0 2.0\n", "not a decimal number"),
    "repeat count in a number": (HEADER + "3*0.0 1.0 1.0 2.0\n", "not a decimal number"),
    "empty field among the numbers": (HEADER + "1.0,,0.0,2.0\n", "not a decimal number"),
    "points of no coil before end": (
        HEADER + TRIANGLE + TRIANGLE_END + TRIANGLE + "end\n",
        "belong to no coil",
    ),
    "points of no coil at the end of the file": (HEADER + TRIANGLE, "belong to no coil"),
    "slash before the fourth number": (HEADER + "1.0 0.0 / 0.0 2.0\n", "fewer than four"),
    "slash after the fourth number": (
        HEADER + TRIANGLE + "1.0 0.0 0.0 0.0 / 1 T\n",
        "slash before its group number or its name, where Fortran stops reading and leaves "
        "its variables as they were",
    ),
    "slash after the group number": (
        HEADER + TRIANGLE + "1.0 0.0 0.0 0.0 1 / T\n",
        "leaves its variables as they were",
    ),
    "repeat count in a group number": (HEADER + TRIANGLE + "1.0 0.0 0.0 0.0 2*1\n", "repeat"),
    "repeat count in a name": (HEADER + TRIANGLE + "1.0 0.0 0.0 0.0 1 2*T\n", "repeat"),
    "empty field for the group number": (HEADER + TRIANGLE + "1.0,0.0,0.0,0.0,,T\n", "empty"),
    "empty field for the name": (HEADER + TRIANGLE + "1.0,0.0,0.0,0.0,1,,T\n", "empty"),
    "name in quotes": (HEADER + TRIANGLE + "1.0 0.0 0.0 0.0 1 'MOD A'\n", "quotes"),
    "no-break space between two numbers": (HEADER + "7.0\u00a02.0 5.0 3.0\n", "fewer than four"),
    "unit separator between two numbers": (HEADER + "7.0\x1f2.0 5.0 3.0\n", "fewer than four"),
    "form feed between two points": (HEADER + "7 2 5 3\x0c0 5 5 3\n", "not a decimal number"),
    "form feed at the end of a line": (HEADER + "7 2 5 3\x0c\n", "not a decimal number"),
    "line separator between two points": (
        HEADER + "7 2 5 3\u20280 5 5 3\n",
        "not a decimal number",
    ),
    "carriage return within a line": (HEADER + "7.0\r2.0 5.0 3.0\n", "fewer than four"),
    "semicolon in a name": (HEADER + TRIANGLE + "1.0 0.0 0.0 0.0 1 a;b\n", "semicolon"),
    "semicolon after the group number": (
        HEADER + TRIANGLE + "1.0 0.0 0.0 0.0 1; T\n",
        "semicolon",
    ),
    "repeat count before the number of periods": (
        "2*periods 3\nbegin filament\nmirror NIL\n",
        "repeat",
    ),
    "semicolon before the number of periods": (
        "periods; 3\nbegin filament\nmirror NIL\n",
        "semicolon",
    ),
    "full-width digit before the point of a number": (
        HEADER + FULL_WIDTH_ONE + ".5" + AFTER_FIRST_NUMBER,
        "not a decimal number",
    ),
    "full-width digit after the point of a number": (
        HEADER + "1." + FULL_WIDTH_FIVE + AFTER_FIRST_NUMBER,
        "not a decimal number",
    ),
    "full-width digit after a point that begins a number": (
        HEADER + "." + FULL_WIDTH_FIVE + AFTER_FIRST_NUMBER,
        "not a decimal number",
    ),
    "full-width digit in an exponent with a letter": (
        HEADER + "1.0E" + FULL_WIDTH_ONE + AFTER_FIRST_NUMBER,
        "not a decimal number",
    ),
    "full-width digit in an exponent without a letter": (
        HEADER + "1.0+" + FULL_WIDTH_ONE + AFTER_FIRST_NUMBER,
        "not a decimal number",
    ),
    "full-width digits in a point before a coil": (
        HEADER + FULL_WIDTH_ONE + "." + FULL_WIDTH_FIVE + " 2 5 3\n" + TRIANGLE + TRIANGLE_END,
        "not a decimal number",
    ),
    "Arabic-Indic digit for a number": (
        HEADER + ARABIC_INDIC_THREE + AFTER_FIRST_NUMBER,
        "not a decimal number",
    ),
    "full-width digit for the number of periods": (
        "periods " + FULL_WIDTH_THREE + "\n" + AFTER_FIRST_LINE,
        "second field",
    ),
    "Arabic-Indic digit for the number of periods": (
        "periods " + ARABIC_INDIC_THREE + "\n" + AFTER_FIRST_LINE,
        "second field",
    ),
    "full-width digit for the group number": (
        HEADER + TRIANGLE + "1.0 0.0 0.0 0.0 " + FULL_WIDTH_ONE + " T\n",
        "belong to no coil",
    ),
    "first field in quotes that holds a blank": (
        "'periods 5 ' 7\n" + AFTER_FIRST_LINE,
        "first field in quotes",
    ),
    "first field in double quotes": ('"periods" 3\n' + AFTER_FIRST_LINE, "first field in quotes"),
    "first field in quotes after a blank": (
        " 'periods 5 ' 7\n" + AFTER_FIRST_LINE,
        "first field in quotes",
    ),
    "first field in quotes after a tab": (
        "\t'periods 5 ' 7\n" + AFTER_FIRST_LINE,
        "first field in quotes",
    ),
    "number of periods above a default integer": (
        "periods 2147483648\n" + AFTER_FIRST_LINE,
        "from -2147483648 to 2147483647",
    ),
    "number of periods below a default integer": (
        "periods -2147483649\n" + AFTER_FIRST_LINE,
        "from -2147483648 to 2147483647",
    ),
    "slash before the word periods": ("/periods 3\n" + AFTER_FIRST_LINE, "second field"),
}


def write_coils_file(directory: Path, text: str) -> Path:
    """Write a text as a coils file, byte for byte, and return its path."""
    coils_file = directory / "coils.test"
    coils_file.write_bytes(text.encode("utf-8"))
    return coils_file


def closed(points: list[list[float]]) -> list[list[float]]:
    """The points followed by the first, as the reader returns a coil."""
    return [*points, points[0]]


def test_texts_are_those_that_the_statements_of_stellopt_were_run_on() -> None:
    # The script is not a module of a package, so it is loaded from its file. It
    # compiles and runs nothing until its `main` is called.
    specification = importlib.util.spec_from_file_location(
        "stellopt_coils_reader", REPOSITORY / "validation" / "stellopt_coils_reader.py"
    )
    assert specification is not None
    assert specification.loader is not None
    script = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(script)

    assert script.FORMS == FORMS
    assert set(STELLOPT_READS) == set(FORMS)


def test_example_of_the_page_of_makegrid(tmp_path: Path) -> None:
    # The nine lines of the page: three field periods, and one coil of 5 A through the
    # corners of a square of side 1 m, of the group 1 with the name SQ. The fifth line
    # repeats the first point, and the polyline is closed by it.
    coils = read_makegrid_coils(write_coils_file(tmp_path, SQUARE))

    assert isinstance(coils, MakegridCoils)
    assert coils.field_period_count == 3
    assert len(coils.filament_vertices) == 1
    assert_array_equal(
        coils.filament_vertices[0],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
    )
    assert_array_equal(coils.coil_currents, [5.0])
    assert coils.group_numbers == (1,)
    assert coils.group_names == ("SQ",)


def test_field_at_the_centre_of_the_example_is_that_of_a_square_loop(tmp_path: Path) -> None:
    # Section 15.1 of docs/validation.md. A side of length a at the distance a / 2
    # from the centre gives MU_0 I / (4 pi) times the integral over the side of
    # (a / 2) dx / (x^2 + a^2 / 4)^(3/2), which is 2 sqrt(2) / a. The four sides give
    # the same, so the field is 2 sqrt(2) MU_0 I / (pi a), along +z because the
    # corners are listed counter-clockwise seen from +z. A coil that was not closed
    # would give three quarters of it, and the current of the last line zero.
    side, current = 1.0, 5.0
    coils = read_makegrid_coils(write_coils_file(tmp_path, SQUARE))

    magnetic_field = filament_magnetic_field(
        [[0.5, 0.5, 0.0]], coils.filament_vertices[0], coils.coil_currents[0]
    )

    expected = 2.0 * np.sqrt(2.0) * MU_0 * current / (np.pi * side)
    assert_allclose(magnetic_field, [[0.0, 0.0, expected]], rtol=1e-13, atol=1e-13 * expected)


@pytest.mark.parametrize("name", list(FORMS))
def test_reader_gives_what_the_statements_of_stellopt_read(name: str, tmp_path: Path) -> None:
    # Section 15.2 of docs/validation.md: every number is an equality.
    field_period_count, stellopt_coils = STELLOPT_READS[name]

    coils = read_makegrid_coils(write_coils_file(tmp_path, FORMS[name]))

    assert coils.field_period_count == field_period_count
    assert len(coils.filament_vertices) == len(stellopt_coils)
    for vertices, stellopt_coil in zip(coils.filament_vertices, stellopt_coils, strict=True):
        assert_array_equal(vertices, closed(stellopt_coil.points))
    assert_array_equal(coils.coil_currents, [coil.current for coil in stellopt_coils])
    assert coils.group_numbers == tuple(coil.group_number for coil in stellopt_coils)
    assert coils.group_names == tuple(coil.group_name for coil in stellopt_coils)


def test_reader_gives_the_coil_of_stellopt_as_its_statements_read_it() -> None:
    # Section 15.2 of docs/validation.md: the last case.
    coils = read_makegrid_coils(STELLOPT_COIL_FILE)

    assert coils.field_period_count == 4
    assert coils.group_numbers == (1,)
    assert coils.group_names == ("MODULAR_COIL_01",)
    assert_array_equal(coils.coil_currents, [STELLOPT_COIL_CURRENT])
    (vertices,) = coils.filament_vertices
    assert vertices.shape == (STELLOPT_COIL_POINT_COUNT + 1, 3)
    assert_array_equal(vertices[0], STELLOPT_COIL_FIRST_POINT)
    assert_array_equal(vertices[-2], STELLOPT_COIL_LAST_POINT)
    assert_array_equal(vertices[-1], STELLOPT_COIL_FIRST_POINT)


def test_coil_of_stellopt_has_the_current_and_the_coefficients_of_simsopt() -> None:
    # Section 15.3 of docs/validation.md. The tolerance on the coefficients is on the
    # largest difference over the largest coefficient.
    coils = read_makegrid_coils(STELLOPT_COIL_FILE)

    coefficients = filament_curve_coefficients(coils.filament_vertices[0], CURVE_ORDER)

    assert_allclose(coils.coil_currents, [SIMSOPT_CURRENT], rtol=1e-12)
    largest_coefficient = float(np.max(np.abs(SIMSOPT_COEFFICIENTS)))
    assert_allclose(
        coefficients, SIMSOPT_COEFFICIENTS.T, rtol=0.0, atol=1e-12 * largest_coefficient
    )


def test_number_of_field_periods_is_the_second_field_whatever_follows(tmp_path: Path) -> None:
    # STELLOPT reads two items from the line, a word and a whole number
    # (`READ (line, *, iostat=istat) group, nfp_bs`, line 164 of biotsavart.f), so what
    # follows them on the line is not read.
    text = SQUARE.replace("periods 3\n", "periods 3 4\n")

    assert read_makegrid_coils(write_coils_file(tmp_path, text)).field_period_count == 3


def test_group_number_of_any_length_is_read_as_a_default_integer(tmp_path: Path) -> None:
    # Python converts no string of more than 4300 digits to a whole number. A number of
    # 5000 nines is beyond a default integer, so that its line is a point, and 5000 zeros
    # before a 2 change nothing of the number 2.
    text = HEADER + TRIANGLE + "1.0 0.0 0.0 0.0 " + "9" * 5000 + " P\n"
    text += TRIANGLE + "1.0 0.0 0.0 0.0 " + "0" * 5000 + "2 T\n"

    coils = read_makegrid_coils(write_coils_file(tmp_path, text))

    assert coils.group_numbers == (2,)
    # The three points of each triangle, the line between them, and the first again.
    assert coils.filament_vertices[0].shape == (8, 3)


def test_zero_is_a_number_of_field_periods_and_of_a_group(tmp_path: Path) -> None:
    # A default integer of Fortran holds zero (J3/18-007r1, section 7.4.3.1), so the line
    # with the group 0 ends a coil, and the two triangles are two coils.
    text = "periods 0\nbegin filament\nmirror NIL\n" + TRIANGLE + "1.0 0.0 0.0 0.0 0 ZERO\n"
    text += TRIANGLE + TRIANGLE_END

    coils = read_makegrid_coils(write_coils_file(tmp_path, text))

    assert coils.field_period_count == 0
    assert coils.group_numbers == (0, 1)
    assert coils.group_names == ("ZERO", "T")


def test_name_is_returned_whole(tmp_path: Path) -> None:
    # STELLOPT reads the first 100 characters of a name (`group_id*100`, line 365 of
    # biotsavart.f) and gives the first 30 of them to the group (line 476, and line 152 of
    # bsc_T.f). The reader cuts nothing: docs/decisions/release-3.md has why. The name has
    # 120 characters, of which the last is not ASCII.
    name = "N" * 119 + "\u00e9"
    text = HEADER + TRIANGLE + f"1.0 0.0 0.0 0.0 1 {name}\n"

    assert read_makegrid_coils(write_coils_file(tmp_path, text)).group_names == (name,)


def test_path_may_be_a_string(tmp_path: Path) -> None:
    coils = read_makegrid_coils(str(write_coils_file(tmp_path, SQUARE)))

    assert coils.group_names == ("SQ",)


def test_results_are_float64_jax_arrays(tmp_path: Path) -> None:
    coils = read_makegrid_coils(write_coils_file(tmp_path, FORMS["groups"]))

    assert isinstance(coils.coil_currents, jax.Array)
    assert coils.coil_currents.dtype == jnp.float64
    assert coils.coil_currents.shape == (3,)
    for vertices, vertex_count in zip(coils.filament_vertices, [4, 4, 5], strict=True):
        assert isinstance(vertices, jax.Array)
        assert vertices.dtype == jnp.float64
        assert vertices.shape == (vertex_count, 3)


@pytest.mark.parametrize(
    "text",
    [
        HEADER,
        HEADER + "end\n",
        "periods 7\n",
        "periods 7",
        "periods 7\nbegin filament\n",
        "periods 7\nbegin filament\nend\n",
        "periods 7\nend\n",
    ],
    ids=[
        "header alone",
        "header and end",
        "first line alone",
        "first line without its line feed",
        "two lines of the header",
        "two lines of the header and end",
        "first line and end",
    ],
)
def test_file_without_a_coil_raises_value_error(text: str, tmp_path: Path) -> None:
    # Decided by the maintainer on 2026-12-08 (docs/decisions/release-3.md): a coils file
    # has a coil. STELLOPT stops on such a file unless a line of `end` follows the three
    # lines of its header.
    with pytest.raises(ValueError, match="the coils file has no coil"):
        read_makegrid_coils(write_coils_file(tmp_path, text))


def test_points_that_repeat_stay_in_a_coil_that_stellopt_closes(tmp_path: Path) -> None:
    # STELLOPT leaves out a point that repeats the one before it, which changes no
    # field. The reader keeps the points of the file, because a fit takes each as a
    # point of the curve, and counts them as STELLOPT does: three differ here.
    text = HEADER + "1.0 0.0 0.0 2.0\n" + TRIANGLE + TRIANGLE_END

    coils = read_makegrid_coils(write_coils_file(tmp_path, text))

    assert_array_equal(
        coils.filament_vertices[0],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    )


@pytest.mark.parametrize("name", list(REFUSED))
def test_refused_file_raises_value_error(name: str, tmp_path: Path) -> None:
    text, message = REFUSED[name]

    with pytest.raises(ValueError, match=message):
        read_makegrid_coils(write_coils_file(tmp_path, text))


def test_error_names_the_line_of_the_file(tmp_path: Path) -> None:
    # The blank line is the seventh of the file.
    text = HEADER + TRIANGLE + "\n" + TRIANGLE_END + "end\n"

    with pytest.raises(ValueError, match="line 7 "):
        read_makegrid_coils(write_coils_file(tmp_path, text))


def test_file_that_is_not_text_raises_value_error(tmp_path: Path) -> None:
    coils_file = tmp_path / "coils.bytes"
    coils_file.write_bytes(b"periods 1\n\xff\xfe\n")

    with pytest.raises(ValueError, match="utf-8"):
        read_makegrid_coils(coils_file)


def test_missing_file_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_makegrid_coils(tmp_path / "coils.none")
