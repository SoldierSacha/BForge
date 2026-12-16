"""Coils files of MAKEGRID, the format in which stellarator codes exchange coils."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
from jax import Array

# A line that contains this starts a coils file: nothing before it is read.
_START_STRING = "** coils_dot_starts_below **"
_PERIODS_WORD = "periods"
_END_WORD = "end"
# The line of the field periods and the two lines after it, which are not read.
_HEADER_LINE_COUNT = 3
_POINT_FIELD_COUNT = 4
# The fewest points of a coil that STELLOPT closes, counted as it counts them.
_CLOSED_COIL_POINT_COUNT = 3
# A number as a field of Fortran has it: digits with at most one point, and then an
# exponent, which is the letter E or D before a whole number, or a signed whole number
# alone. A digit is one of the ten of Fortran, 0 to 9, which is why no pattern has the
# class of digits of Python: that class holds the digits of every script.
_REAL = re.compile(
    r"(?P<mantissa>[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+))"
    r"(?:[EeDd](?P<lettered>[+-]?[0-9]+)|(?P<bare>[+-][0-9]+))?"
)
# The numbers that a default integer of Fortran holds under the compiler of section 15.2 of
# docs/validation.md, which are those of 32 bits: the standard leaves the range to the
# compiler.
_SMALLEST_DEFAULT_INTEGER = -(2**31)
_LARGEST_DEFAULT_INTEGER = 2**31 - 1
# A whole number of at most ten digits after its leading zeros: one of more digits is no
# default integer, and Python converts no string of more than 4300 digits.
_WHOLE_NUMBER = re.compile(r"(?P<sign>[+-]?)0*(?P<digits>[0-9]{1,10})")
_REPEAT_COUNT = re.compile(r"[0-9]+\*")
# A blank or a tab separates two fields, and nothing else that Python counts as white
# space does.
_BLANKS = " \t"
_SEPARATOR = re.compile(rf"[{_BLANKS}]*,[{_BLANKS}]*|[{_BLANKS}]+")
_LINE_END = "\n"
_SLASH = "/"
_SEMICOLON = ";"
_QUOTES = ("'", '"')

_Point = tuple[float, float, float]
_Group = tuple[int, str]


@dataclass(frozen=True)
class MakegridCoils:
    """The coils of a coils file of MAKEGRID, as `read_makegrid_coils` returns them.

    Attributes
    ----------
    filament_vertices : tuple of Array
        For each coil, in the order of the file, the vertices of its closed polyline,
        in m, of shape ``(V + 1, 3)`` for a coil of ``V`` points: the points in the
        order of the file, then the first again. Each is the ``filament_vertices``
        argument of `filament_magnetic_field` and of `filament_curve_coefficients`.
        The current flows in the order of the points.
    coil_currents : Array
        The current of each coil, in A, of shape ``(C,)`` for ``C`` coils.
    group_numbers : tuple of int
        The number of the group of each coil. MAKEGRID sums the fields of the coils
        of a group, which stands for the coils on one power supply.
    group_names : tuple of str
        The name on the line that ends each coil. MAKEGRID gives a group the name of
        the last of its coils in the file.
    field_period_count : int
        The number of field periods that the file states. The reader does nothing
        with it: the file lists every coil of the torus.
    """

    filament_vertices: tuple[Array, ...]
    coil_currents: Array
    group_numbers: tuple[int, ...]
    group_names: tuple[str, ...]
    field_period_count: int


def read_makegrid_coils(file_path: str | os.PathLike[str]) -> MakegridCoils:
    r"""Read the coils of a coils file of MAKEGRID.

    MAKEGRID is the code of STELLOPT that tabulates the field of a set of coils, and
    its coils file is the form in which the coils of a stellarator are most often
    passed from one code to another. Each coil is a list of points, joined by straight
    segments.

    Parameters
    ----------
    file_path : str or os.PathLike
        Path of the coils file, a text file in UTF-8, of which ASCII is a part.

    Returns
    -------
    MakegridCoils
        The closed polyline of each coil, in m, the current of each coil, in A, the
        number of its group, its name, and the number of field periods of the file.

    Raises
    ------
    ValueError
        If the file is not text in UTF-8, if its first line does not contain
        ``periods`` followed by a whole number from -2147483648 to 2147483647, if it
        has no coil, if a line of a coil does not start with four decimal numbers, if
        points are left that no line ends as a coil, if a coil is not a closed
        polyline, or if a line has a form of the list-directed input of Fortran that
        the reader does not take. The notes say which.
    OSError
        If the file cannot be opened.

    Notes
    -----
    The page of MAKEGRID [1]_ describes the file by an example. The reader follows
    the subroutines with which STELLOPT reads it, ``parse_coils_file`` and
    ``read_coils_pass2`` [2]_, which settle what the page leaves open:

    - The first line contains ``periods``, in lower case, and its second field is the
      number of field periods. The two lines after it, ``begin filament`` and
      ``mirror NIL`` in the example, are not read. Where a line of the file contains
      ``** coils_dot_starts_below **``, the file starts on the line after it.
    - Every line up to one that begins with ``end`` gives a point: ``x``, ``y``,
      ``z`` and a current. Fields are separated by blanks, by tabs or by commas, and
      by nothing else, and a number may have an exponent with ``E`` or with ``D``.
      The digits of a number are the ten of Fortran, ``0`` to ``9`` [4]_: a field
      written with a digit of another script, such as a full-width digit, is no
      number. A line ends at a line feed, at a carriage return or at the two together.
      Nothing after the line of ``end`` is read, and a file may stop without one
      after the last line of a coil.
    - A line with a fifth field that is a whole number, and a sixth, ends a coil:
      they are the number of its group and its name. A name ends at a blank, a comma
      or a slash.
    - The number of field periods and that of a group are default integers of Fortran,
      which hold -2147483648 to 2147483647 under the compiler of section 15.2 of
      ``docs/validation.md``: the standard leaves the range to the compiler [4]_. A
      number beyond it is no whole number here, so that a line which has one for its
      fifth field is a point and ends no coil.
    - The current of a coil is that of its first line. Those of its other lines are
      not used, and neither is the point of its last line: the coil is closed from
      the point before it to the first. The page asks that the last line repeat the
      first point with a current of zero, and STELLOPT does not check either.
    - The units are those in which MAKEGRID computes the field [3]_, which takes
      :math:`\mu_0 / (4 \pi) = 10^{-7}` H/m: the points are in m and the currents
      in A.
    - The coils are those of the whole torus. MAKEGRID applies no symmetry to them,
      and the number of field periods sets the grid on which it tabulates the field.

    The reader raises ``ValueError`` where STELLOPT does something else with a file:

    - A coil of one line, which STELLOPT reads as a circular coil about the ``z``
      axis, is no polyline. And STELLOPT does not close a coil that, without its last
      line, has fewer than three points once every point that repeats the one before
      it, and a last point that repeats the first, are left out [3]_: with two
      points it is one straight segment.
    - Where a line of a coil does not start with four numbers, STELLOPT does not
      check that it read them and goes on with what its variables held. Points after
      the last coil that no line ends are dropped by STELLOPT.
    - On a file without a coil STELLOPT stops, unless a line of ``end`` follows the
      three lines of the header: it then goes on with one group of no coil.
    - Of the forms of the list-directed input of Fortran [4]_, the reader does not
      take a repeat count (``3*0.0``), an empty field between two commas, a name in
      quotes, a first field of the first line that begins with a quote, a semicolon in
      the fifth field of a line or in a name, a slash right after the four numbers or
      right after the number of the group, where Fortran stops reading the line, or a
      number that is not decimal, such as ``NaN``.

    Lines are read whole, where STELLOPT reads the first 200 characters of a line. A
    name is returned whole too, where STELLOPT reads its first 100 characters and gives
    the first 30 of them to the group [2]_, [3]_.
    Section 15 of ``docs/validation.md`` compares the reader with the statements of
    STELLOPT, compiled into a program of their own, and with the loader of SIMSOPT.

    References
    ----------
    .. [1] STELLOPT, "MAKEGRID", section "Input Data Format",
       https://princetonuniversity.github.io/STELLOPT/MAKEGRID.
    .. [2] STELLOPT developers, STELLOPT, https://github.com/PrincetonUniversity/STELLOPT,
       commit 8f292717e0eb54c5f9c605bbf797b5e5dd8de141,
       ``LIBSTELL/Sources/Modules/biotsavart.f``.
    .. [3] The same repository and commit, ``bsc_coilcoll``, ``bsc_construct_coil`` and
       ``bsc_k2_def`` of ``LIBSTELL/Sources/Modules/bsc_T.f``.
    .. [4] J3/18-007r1, "F2018 Interpretation Document", the working draft of
       Fortran 2018 (2018), https://j3-fortran.org/doc/year/18/18-007r1.pdf, section
       6.1.3 for the digits, section 7.4.3.1 for the range of a default integer and
       sections 13.10.2 and 13.10.3.1 for list-directed input.

    Examples
    --------
    The example of the page of MAKEGRID, a square coil with 5 A:

    >>> import pathlib
    >>> import tempfile
    >>> import bforge
    >>> lines = ["periods 3", "begin filament", "mirror NIL"]
    >>> lines += ["0.0 0.0 0.0 5.0", "1.0 0.0 0.0 5.0", "1.0 1.0 0.0 5.0", "0.0 1.0 0.0 5.0"]
    >>> lines += ["0.0 0.0 0.0 0.0 1 SQ", "end"]
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     file_path = pathlib.Path(directory) / "coils.square"
    ...     character_count = file_path.write_text("\n".join(lines))
    ...     coils = bforge.read_makegrid_coils(file_path)
    >>> coils.group_names, coils.field_period_count
    (('SQ',), 3)
    >>> coils.filament_vertices[0].shape, float(coils.coil_currents[0])
    ((5, 3), 5.0)
    """
    lines = _lines(Path(file_path).read_text(encoding="utf-8"))
    header_index = _header_index(lines)
    field_period_count = _field_period_count(lines, header_index)

    polylines: list[Array] = []
    currents: list[float] = []
    groups: list[_Group] = []
    points: list[_Point] = []
    first_point_index = header_index + _HEADER_LINE_COUNT
    for line_number, line in enumerate(lines[first_point_index:], start=first_point_index + 1):
        if line.startswith(_END_WORD):
            break
        point, current, group = _point_line(line, line_number)
        if not points:
            currents.append(current)
        points.append(point)
        if group is not None:
            polylines.append(_closed_polyline(points, line_number))
            groups.append(group)
            points = []
    if points:
        raise ValueError(
            f"the last {len(points)} lines of points of the coils file belong to no coil: "
            "no line with a group number and a name ends them"
        )
    if not polylines:
        raise ValueError(
            "the coils file has no coil: nothing but its header is before its line of "
            f"'{_END_WORD}' or its end"
        )
    return MakegridCoils(
        filament_vertices=tuple(polylines),
        coil_currents=jnp.asarray(currents, dtype=jnp.float64),
        group_numbers=tuple(number for number, _ in groups),
        group_names=tuple(name for _, name in groups),
        field_period_count=field_period_count,
    )


def _lines(text: str) -> list[str]:
    """Split the text of a file into its lines.

    Parameters
    ----------
    text : str
        The text, in which Python has made a line feed of every carriage return
        and of every carriage return with its line feed.

    Returns
    -------
    list[str]
        The lines, each without its line feed. Nothing else ends a line: a form feed
        or a line separator stays in its line.
    """
    lines = text.split(_LINE_END)
    if lines[-1] == "":
        lines.pop()
    return lines


def _header_index(lines: list[str]) -> int:
    """Find the line of the field periods.

    Parameters
    ----------
    lines : list[str]
        The lines of the file.

    Returns
    -------
    int
        The index of the line after the first one that contains the start string, and
        zero if no line contains it.
    """
    for index, line in enumerate(lines):
        if _START_STRING in line:
            return index + 1
    return 0


def _field_period_count(lines: list[str], header_index: int) -> int:
    """Read the number of field periods.

    Parameters
    ----------
    lines : list[str]
        The lines of the file.
    header_index : int
        The index of the line of the field periods.

    Returns
    -------
    int
        The second field of that line.

    Raises
    ------
    ValueError
        If the line does not exist or does not contain ``periods``, if its first
        field begins with a quote, if its second field is not a whole number that a
        default integer of Fortran holds, or if one of its first two fields has a
        repeat count or a semicolon.
    """
    line = lines[header_index] if header_index < len(lines) else ""
    if _PERIODS_WORD not in line:
        raise ValueError(
            f"line {header_index + 1} of the coils file must contain '{_PERIODS_WORD}', "
            f"got {line!r}"
        )
    fields, _ = _fields(line)
    if fields and fields[0].startswith(_QUOTES):
        raise ValueError(
            f"line {header_index + 1} of the coils file has a first field in quotes, "
            f"{fields[0]!r}, which the reader does not take"
        )
    for field in fields[:2]:
        _refuse_unread_form(field, header_index + 1)
    field_period_count = _default_integer(fields[1]) if len(fields) > 1 else None
    if field_period_count is None:
        raise ValueError(
            f"line {header_index + 1} of the coils file must have the number of field "
            f"periods as its second field, a whole number from {_SMALLEST_DEFAULT_INTEGER} "
            f"to {_LARGEST_DEFAULT_INTEGER}, got {line!r}"
        )
    return field_period_count


def _fields(line: str) -> tuple[list[str], bool]:
    """Split a line into the fields that the list-directed input of Fortran reads.

    Parameters
    ----------
    line : str
        One line of the file.

    Returns
    -------
    fields : list[str]
        The fields before the first slash, where Fortran stops reading a line. They
        are separated by blanks, by tabs or by a comma, and a comma after the last
        field starts no field. A field between two commas is empty.
    has_slash : bool
        Whether the line has a slash.
    """
    before_slash, slash, _ = line.partition(_SLASH)
    fields = _SEPARATOR.split(before_slash.strip(_BLANKS))
    if fields[-1] == "":
        fields.pop()
    return fields, bool(slash)


def _default_integer(field: str) -> int | None:
    """Read a field as Fortran reads a default integer.

    Parameters
    ----------
    field : str
        The field.

    Returns
    -------
    int or None
        The number, or ``None`` if the field is no whole number or is one that a
        default integer does not hold under the compiler of section 15.2 of
        ``docs/validation.md``.
    """
    match = _WHOLE_NUMBER.fullmatch(field)
    if match is None:
        return None
    number = int(match["sign"] + match["digits"])
    return number if _SMALLEST_DEFAULT_INTEGER <= number <= _LARGEST_DEFAULT_INTEGER else None


def _real(field: str, line_number: int) -> float:
    """Read a field as Fortran reads a real number.

    Parameters
    ----------
    field : str
        The field.
    line_number : int
        The number of its line in the file, for the error.

    Returns
    -------
    float
        The number: ``1.5D+00``, ``1.5e0`` and ``15.-1`` are all 1.5.

    Raises
    ------
    ValueError
        If the field is not a decimal number with or without an exponent.
    """
    match = _REAL.fullmatch(field)
    if match is None:
        raise ValueError(f"line {line_number} of the coils file: {field!r} is not a decimal number")
    exponent = match["lettered"] or match["bare"] or "0"
    return float(f"{match['mantissa']}e{exponent}")


def _point_line(line: str, line_number: int) -> tuple[_Point, float, _Group | None]:
    """Read one line of a coil.

    Parameters
    ----------
    line : str
        The line.
    line_number : int
        Its number in the file, for an error.

    Returns
    -------
    point : tuple[float, float, float]
        The point, in m.
    current : float
        The current, in A.
    group : tuple[int, str] or None
        The number of the group and the name, if the line has them and so ends a coil.

    Raises
    ------
    ValueError
        If the line does not start with four numbers, or has a form that the reader
        does not take.
    """
    fields, has_slash = _fields(line)
    if len(fields) < _POINT_FIELD_COUNT:
        raise ValueError(
            f"line {line_number} of the coils file has fewer than four numbers: {line!r}"
        )
    x, y, z, current = (_real(field, line_number) for field in fields[:_POINT_FIELD_COUNT])
    return (x, y, z), current, _group(fields[_POINT_FIELD_COUNT:], has_slash, line_number)


def _group(fields: list[str], has_slash: bool, line_number: int) -> _Group | None:
    """Read the group number and the name of a line that ends a coil.

    Fortran reads the fifth field as a default integer and, if it is one, the sixth as
    a name. A line on which it fails to read either is a point of the coil.

    Parameters
    ----------
    fields : list[str]
        The fields of the line after its four numbers.
    has_slash : bool
        Whether a slash ends the fields.
    line_number : int
        The number of the line in the file, for an error.

    Returns
    -------
    tuple[int, str] or None
        The number of the group and the name, or ``None`` if the line does not have
        both.

    Raises
    ------
    ValueError
        If a field that Fortran would read is empty, has a repeat count or a
        semicolon or is a name in quotes, or if a slash stops Fortran before it has
        read both.
    """
    if fields:
        _refuse_empty_field(fields[0], line_number)
        _refuse_unread_form(fields[0], line_number)
        group_number = _default_integer(fields[0])
        if group_number is None:
            return None
        if len(fields) > 1:
            _refuse_empty_field(fields[1], line_number)
            _refuse_unread_form(fields[1], line_number)
            if fields[1].startswith(_QUOTES):
                raise ValueError(
                    f"line {line_number} of the coils file has a name in quotes, "
                    f"{fields[1]!r}, which the reader does not take"
                )
            return group_number, fields[1]
    if has_slash:
        raise ValueError(
            f"line {line_number} of the coils file has a slash before its group number or "
            "its name, where Fortran stops reading and leaves its variables as they were"
        )
    return None


def _refuse_empty_field(field: str, line_number: int) -> None:
    """Raise for an empty field, for which Fortran leaves its variable as it was.

    Parameters
    ----------
    field : str
        The field.
    line_number : int
        The number of its line in the file, for the error.

    Raises
    ------
    ValueError
        If the field is empty.
    """
    if field == "":
        raise ValueError(
            f"line {line_number} of the coils file has an empty field between two commas, "
            "which the reader does not take"
        )


def _refuse_unread_form(field: str, line_number: int) -> None:
    """Raise for a field that has a repeat count or a semicolon.

    Parameters
    ----------
    field : str
        The field.
    line_number : int
        The number of its line in the file, for the error.

    Raises
    ------
    ValueError
        If the field begins with a count and an asterisk, which Fortran reads as
        several fields, or has a semicolon: ``docs/decisions/release-3.md`` says why
        the reader does not take one.
    """
    if _REPEAT_COUNT.match(field):
        raise ValueError(
            f"line {line_number} of the coils file has a repeat count, {field!r}, which the "
            "reader does not take"
        )
    if _SEMICOLON in field:
        raise ValueError(
            f"line {line_number} of the coils file has a semicolon, {field!r}, which the "
            "reader does not take"
        )


def _closed_polyline(points: list[_Point], line_number: int) -> Array:
    """Close the points of a coil as STELLOPT does.

    Parameters
    ----------
    points : list[tuple[float, float, float]]
        The point of each line of the coil, in m.
    line_number : int
        The number of the last line of the coil in the file, for the error.

    Returns
    -------
    Array
        The points but the last, then the first again, in m, of shape ``(V + 1, 3)``
        for a coil of ``V + 1`` lines.

    Raises
    ------
    ValueError
        If fewer than three points are left once the last is left out, with every
        point that repeats the one before it and a last point that repeats the
        first: STELLOPT does not close such a coil.
    """
    kept = points[:-1]
    differing = [
        point for index, point in enumerate(kept) if index == 0 or point != kept[index - 1]
    ]
    if len(differing) > 1 and differing[-1] == differing[0]:
        differing.pop()
    if len(differing) < _CLOSED_COIL_POINT_COUNT:
        raise ValueError(
            f"the coil of {len(points)} lines that ends at line {line_number} of the coils "
            "file is no closed polyline: MAKEGRID reads a coil of one line as a circular "
            "coil, and does not close a coil of which, the last line left out, fewer than "
            "three points differ from the one before"
        )
    return jnp.asarray([*kept, kept[0]], dtype=jnp.float64)
