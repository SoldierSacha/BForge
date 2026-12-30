"""Field lines that turn back in their toroidal angle: a wire and a uniform field across it.

    uv run python validation/field_line_turning.py scan
    uv run python validation/field_line_turning.py coarse
    uv run python validation/field_line_turning.py around
    uv run python validation/field_line_turning.py bits FILE
    uv run python validation/field_line_turning.py compare FILE FILE
    uv run python validation/field_line_turning.py alone
    uv run python validation/field_line_turning.py finer

A wire on the z axis with the current I and a uniform field of the strength B along x
have, with a = MU_0 I / (2 pi B), the field B (cos(phi), a / R - sin(phi), 0) in its parts
along R, phi and z. A line in a plane of constant z obeys

    dR / dphi = R**2 cos(phi) / (a - R sin(phi)),

Frerichs, arXiv:2402.05225, Eq. (13), and ln(R) - (R / a) sin(phi) is constant along it.
With S its radius at phi = 0, a line with S < |a| / e comes round to S after every turn,
and one with S > |a| / e turns back at R = e S: followed from the angle zero, it has no
next point in the half-plane of its start.

The script follows lines of that field, for a of 1 m and of -1 m, with
`bforge.poincare_section` and with the classical Runge-Kutta method written out here in
NumPy. The NumPy method goes on whatever the field does, and notes in every step the
three conditions under which `poincare_section` ends a line: the sign of the toroidal
field, the directions of the field in the plane of R and phi and in that of z and phi,
and the sign of the radius.

``scan`` takes 60 lines that come round and 540 that turn back, with starts out to 30 m,
for two turns with 16 to 1024 steps a turn. It prints

- how many of the lines that turn back have a finite point after a turn: without the
  conditions, with each of the first two alone, with those two together, and from
  `poincare_section`;
- whether `poincare_section` ends the lines that the three conditions end here, and no
  other;
- of the lines that come round, how many are ended, the largest start that goes on, and
  the largest error of the lines that go on, against S.

``coarse`` takes 600 lines that come round and 6,000 that turn back, with starts out to
1e6 m, for one turn with every number of steps from 2 to 299 and every seventh from 300
to 1024. A case is a line at a number of steps. It prints how many cases of a line that
turns back pass the first two conditions, at how many numbers of steps and up to which,
and for those with more than 2 steps how many lines they are and where these start. It
prints the numbers of steps at which a line that turns back passes all three, with how
many lines do, and how many lines that come round the third condition ends. Six further
lines that pass the first two are then followed with `poincare_section` as well.

``around`` takes lines that do not start on the x axis: 30,000 starts in a disc of 5 cm
about the point (0, a, 0), where the field is zero. Followed in the increasing angle, a
line through such a start turns back, runs to infinity without turning, or comes round.
With S > |a| / e it runs to infinity where the start is beyond the point without field,
y / a > 1, on the side x a < 0, and turns back elsewhere. With S < |a| / e it runs to
infinity where the start is beyond that point, and comes round elsewhere. The script
follows the first 3,000 starts along the arc length with `bforge.trace_field_line` and
prints of how many that trace tells the same. It then
prints how many lines of each kind have a finite point after a turn from
`poincare_section`, with 16 to 1024 steps a turn, and how many of those that come round
are then more than 1 mm from the radius of their start: in the field above, and with a
uniform part along z of the strength B added, which leaves the lines as they are in their
radius and their angle. It then prints how many of the 540 lines of ``scan`` that turn
back have a point, with a part along z of 0.3, 1 and 10 times B.

``bits`` writes the sections of five cases to a file with every bit: lines of three
fields of `tests/test_field_line.py`, which it loads by its path, and lines of the field
above that come round, each followed without and with compilation. Run at two revisions,
``compare`` then prints how many of the numbers that are finite in both files differ, and
by how much of the largest coordinate of their case. ``alone`` follows the lines of
three of the cases together and one by one, and prints the same of the two, at the
revision that is checked out. Both print how many numbers are finite in one of the two
alone. ``finer`` follows the eight lines of the
case of a loop and a wire for four turns with 16 to 256 steps a turn, at that revision,
and prints for each whether it has ended, and if not how far it is from where 4,096 steps
a turn put it.

Section "Field lines that turn back" of `docs/validation.md`
(validation-field-lines-that-turn-back) records the output.
"""

import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

import bforge

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

STEP_COUNTS = (16, 32, 64, 96, 128, 256, 1024)
# Starts of `scan` in m: 60 that come round, 400 that turn back within a tenth of 1 / e
# above it, and 140 further out.
STARTS = np.concatenate(
    [
        np.geomspace(0.05, 0.3678, 60),
        (1.0 + np.geomspace(1.0e-9, 1.0e-1, 400)) / np.e,
        np.geomspace(0.41, 30.0, 140),
    ]
)
# Starts of `coarse` in m: 600 that come round, and 2,000 that turn back in each of three
# ranges, the last out to a million times |a|.
COARSE_STARTS = np.concatenate(
    [
        np.geomspace(0.01, 0.3678, 600),
        (1.0 + np.geomspace(1.0e-9, 1.0e-1, 2000)) / np.e,
        np.geomspace(0.41, 30.0, 2000),
        np.geomspace(30.0, 1.0e6, 2000),
    ]
)
COARSE_STEP_COUNTS = (*range(2, 300), *range(300, 1025, 7))
# Lines of a = -1 m that turn back and pass the first two conditions: start in m, steps.
FAR_LINES = (
    (34.0, 12),
    (42.0, 13),
    (69.797706615, 16),
    (202.132701527, 24),
    (1592.439708346, 50),
    (33424.55197295, 140),
)
LARGEST_TURN_COSINE = np.sqrt(0.5)
# Steps a turn of the lines that `finer` takes for right.
FINE_STEP_COUNT = 4096


def write(line: str) -> None:
    """Write a line of the output."""
    sys.stdout.write(line + "\n")


def field_parts(radius: FloatArray, angle: float, scale: float) -> FloatArray:
    """Parts of the field along R, phi and z, over the uniform field, of shape ``(N, 3)``."""
    return np.stack(
        [
            np.full_like(radius, np.cos(angle)),
            scale / radius - np.sin(angle),
            np.zeros_like(radius),
        ],
        axis=-1,
    )


def followed_in_numpy(
    starts: FloatArray, scale: float, steps_per_turn: int, turn_count: int
) -> tuple[FloatArray, BoolArray, BoolArray, BoolArray]:
    """Follow every line with the Runge-Kutta method, whatever the field does.

    Returns the radius after each turn, of shape ``(turn_count, N)``, and for each turn
    whether up to its end three things held at every place of every step: the slope was
    finite and the toroidal field had the sign of the start; the directions of the field
    at the four places of the step were within 45 degrees of each other in the plane of
    R and phi and in that of z and phi; and the radius was positive. The field has no
    part along z, so two directions are 0 or 180 degrees apart in the second plane, as
    the toroidal field has one sign at the two places or not.
    """
    step = 2.0 * np.pi / steps_per_turn
    radius = starts.copy()
    start_sign = np.sign(field_parts(radius, 0.0, scale)[:, 1])
    keeps_sign = np.ones(radius.shape, dtype=bool)
    turns_little = np.ones(radius.shape, dtype=bool)
    is_off_axis = np.ones(radius.shape, dtype=bool)
    radii, keeps_sign_by_turn, turns_little_by_turn, is_off_axis_by_turn = [], [], [], []
    with np.errstate(all="ignore"):
        for _ in range(turn_count):
            for index in range(steps_per_turn):
                angle = index * step
                state, slopes, directions = radius, [], []
                for fraction in (0.0, 0.5, 0.5, 1.0):
                    if slopes:
                        state = radius + fraction * step * slopes[-1]
                    parts = field_parts(state, angle + fraction * step, scale)
                    slopes.append(state * parts[:, 0] / parts[:, 1])
                    directions.append(parts)
                    keeps_sign &= np.isfinite(slopes[-1]) & (np.sign(parts[:, 1]) == start_sign)
                    is_off_axis &= state > 0.0
                for plane in (slice(0, 2), slice(1, 3)):
                    in_plane = np.stack(directions)[..., plane]
                    lengths = np.linalg.norm(in_plane, axis=-1)
                    products = np.einsum("inc,jnc->ijn", in_plane, in_plane)
                    bound = LARGEST_TURN_COSINE * lengths[:, None] * lengths[None]
                    turns_little &= np.all(products >= bound, axis=(0, 1))
                radius = radius + step / 6.0 * (
                    slopes[0] + 2.0 * slopes[1] + 2.0 * slopes[2] + slopes[3]
                )
            radii.append(radius)
            keeps_sign_by_turn.append(keeps_sign.copy())
            turns_little_by_turn.append(turns_little.copy())
            is_off_axis_by_turn.append(is_off_axis.copy())
    return (
        np.stack(radii),
        np.stack(keeps_sign_by_turn),
        np.stack(turns_little_by_turn),
        np.stack(is_off_axis_by_turn),
    )


def field_across(scale: float, along: float = 0.0) -> Callable[[jax.Array], jax.Array]:
    """Return the field of the wire and the uniform field, over the uniform field.

    `along` is a uniform part along z, over the uniform field along x.
    """

    def field_function(position: jax.Array) -> jax.Array:
        squared_radius = position[:, 0] ** 2 + position[:, 1] ** 2
        return jnp.stack(
            [
                1.0 - scale * position[:, 1] / squared_radius,
                scale * position[:, 0] / squared_radius,
                along * jnp.ones_like(squared_radius),
            ],
            axis=-1,
        )

    return field_function


def followed_by_bforge(
    starts: FloatArray, scale: float, steps_per_turn: int, turn_count: int
) -> FloatArray:
    """Radius of every line after each turn from `poincare_section`.

    The shape is ``(turn_count, N)``, and a line that has ended is ``nan``.
    """
    start_position = np.stack([starts, np.zeros_like(starts), np.zeros_like(starts)], axis=1)
    section = np.asarray(
        bforge.poincare_section(field_across(scale), start_position, turn_count, steps_per_turn)
    )
    return np.hypot(section[1:, :, 0], section[1:, :, 1])


def scan() -> None:
    """Print the comparison for both signs of the current and seven numbers of steps."""
    comes_round = np.e * STARTS < 1.0
    back = ~comes_round
    write(
        f"{STARTS.size} lines: {int(np.sum(comes_round))} come round, {int(np.sum(back))} turn back"
    )
    for scale in (1.0, -1.0):
        write(f"a = {scale:+.0f} m")
        for steps_per_turn in STEP_COUNTS:
            free, keeps_sign, turns_little, is_off_axis = followed_in_numpy(
                STARTS, scale, steps_per_turn, 2
            )
            found = followed_by_bforge(STARTS, scale, steps_per_turn, 2)
            goes_on = keeps_sign & turns_little & is_off_axis
            # After the first turn: a line that has a point then was not ended in it.
            round_on = np.isfinite(found[0]) & comes_round
            error = np.abs(found[:, round_on] - STARTS[round_on])
            agreement = np.abs(found[:, round_on] - free[:, round_on])
            write(
                f"  {steps_per_turn:5d} steps: turning lines with a point, without the conditions "
                f"{int(np.sum(np.isfinite(free[0, back])))}, with the sign alone "
                f"{int(np.sum(keeps_sign[0, back]))}, with the directions alone "
                f"{int(np.sum(turns_little[0, back] & np.isfinite(free[0, back])))}, with both "
                f"{int(np.sum((keeps_sign & turns_little)[0, back]))}, from bforge "
                f"{int(np.sum(np.isfinite(found[0, back])))}; bforge ends the lines of the three "
                f"conditions and no other: {bool(np.array_equal(np.isfinite(found), goes_on))}; "
                f"lines that come round: ended {int(np.sum(~np.isfinite(found[0, comes_round])))}, "
                f"largest start that goes on {STARTS[round_on].max():.5f} m, largest error "
                f"{np.nanmax(error):.1e} m, against the NumPy method {np.nanmax(agreement):.1e} m"
            )


def coarse() -> None:
    """Print at which numbers of steps a line that turns back passes the conditions."""
    comes_round = np.e * COARSE_STARTS < 1.0
    back = ~comes_round
    write(
        f"{COARSE_STARTS.size} lines: {int(np.sum(comes_round))} come round, "
        f"{int(np.sum(back))} turn back; {len(COARSE_STEP_COUNTS)} numbers of steps"
    )
    for scale in (1.0, -1.0):
        with_two: dict[int, int] = {}
        with_three: dict[int, int] = {}
        round_ended: dict[int, int] = {}
        passes_above_two = np.zeros(COARSE_STARTS.shape, dtype=bool)
        for steps_per_turn in COARSE_STEP_COUNTS:
            _, keeps_sign, turns_little, is_off_axis = followed_in_numpy(
                COARSE_STARTS, scale, steps_per_turn, 1
            )
            two = (keeps_sign & turns_little)[0]
            if steps_per_turn > 2:
                passes_above_two |= two & back
            for counts, lines in (
                (with_two, two & back),
                (with_three, two & is_off_axis[0] & back),
                (round_ended, two & ~is_off_axis[0] & comes_round),
            ):
                if lines.any():
                    counts[steps_per_turn] = int(np.sum(lines))
        write(
            f"a = {scale:+.0f} m: a turning line passes the sign and the directions in "
            f"{sum(with_two.values())} cases, at {len(with_two)} numbers of steps, the largest "
            f"{max(with_two)}; {with_two.get(2, 0)} of the cases are at 2 steps"
        )
        if passes_above_two.any():
            far = COARSE_STARTS[passes_above_two]
            near = int(np.sum(far <= 30.0))
            write(
                f"  the cases with more than 2 steps are of {far.size} lines, with starts from "
                f"{far.min():.4g} to {far.max():.6g} m, {near} of them within 30 m"
            )
        write(f"  steps a turn and turning lines that pass all three: {with_three}")
        write(
            f"  steps a turn and lines that come round which the radius alone ends: {round_ended}"
        )
    for start, steps_per_turn in FAR_LINES:
        free, keeps_sign, turns_little, _ = followed_in_numpy(
            np.array([start]), -1.0, steps_per_turn, 1
        )
        found = followed_by_bforge(np.array([start]), -1.0, steps_per_turn, 1)
        write(
            f"  a = -1 m, start {start} m, {steps_per_turn} steps: passes the sign and the "
            f"directions {bool((keeps_sign & turns_little)[0, 0])}, radius after a turn without "
            f"the conditions {free[0, 0]:.4f} m, from bforge {found[0, 0]}"
        )


def kinds_by_a_trace(start_position: FloatArray, scale: float) -> NDArray[np.str_]:
    """Tell what each line does by following it along its arc length.

    Each line is followed with `bforge.trace_field_line` in the direction in which its
    toroidal angle grows, for 60 m in steps of 2 mm. It turns back if the toroidal field
    changes its sign before the angle has grown by a full turn, comes round if the angle
    grows by a full turn first, and runs to infinity if neither happens and it ends more
    than 20 m from the wire.
    """
    field_function = field_across(scale)
    radius = np.hypot(start_position[:, 0], start_position[:, 1])
    field = np.asarray(field_function(jnp.asarray(start_position)))
    toroidal = (field[:, 1] * start_position[:, 0] - field[:, 0] * start_position[:, 1]) / radius
    kinds = np.full(radius.shape, "undecided", dtype="U12")
    for sense in (1.0, -1.0):
        chosen = np.sign(toroidal) == sense
        line = np.asarray(
            bforge.trace_field_line(field_function, start_position[chosen], sense * 2.0e-3, 30000)
        )
        along = np.asarray(jax.vmap(field_function)(jnp.asarray(line)))
        line_radius = np.hypot(line[..., 0], line[..., 1])
        line_toroidal = (along[..., 1] * line[..., 0] - along[..., 0] * line[..., 1]) / line_radius
        turned = np.sign(line_toroidal) != sense
        angle = np.unwrap(np.arctan2(line[..., 1], line[..., 0]), axis=0)
        came_round = np.abs(angle - angle[0]) >= 2.0 * np.pi
        count = line.shape[0]
        first_turn = np.where(turned.any(axis=0), turned.argmax(axis=0), count)
        first_round = np.where(came_round.any(axis=0), came_round.argmax(axis=0), count)
        kinds[chosen] = np.where(
            first_turn < first_round,
            "turns back",
            np.where(
                first_round < count,
                "comes round",
                np.where(line_radius[-1] > 20.0, "runs away", "undecided"),
            ),
        )
    return kinds


def around() -> None:
    """Print how many lines keep a point off the x axis and with a part along z."""
    rng = np.random.default_rng(138)
    distance = 0.05 * np.sqrt(rng.uniform(size=30000))
    direction = rng.uniform(0.0, 2.0 * np.pi, size=30000)
    step_counts = (16, 64, 128, 256, 512, 1024)
    for scale in (1.0, -1.0):
        start_position = np.stack(
            [
                distance * np.cos(direction),
                scale + distance * np.sin(direction),
                np.zeros_like(distance),
            ],
            axis=1,
        )
        radius = np.hypot(start_position[:, 0], start_position[:, 1])
        is_outside = radius * np.exp(-start_position[:, 1] / scale) > abs(scale) / np.e
        is_beyond = start_position[:, 1] / scale > 1.0
        runs_away = is_beyond & (~is_outside | (start_position[:, 0] * scale < 0.0))
        turns_back = is_outside & ~runs_away
        comes_round = ~is_outside & ~is_beyond
        write(
            f"a = {scale:+.0f} m, {radius.size} starts within 5 cm of the point without field: "
            f"{int(np.sum(turns_back))} turn back, {int(np.sum(runs_away))} run to infinity "
            f"without turning, {int(np.sum(comes_round))} come round; steps {step_counts}"
        )
        by_the_invariant = np.where(
            turns_back, "turns back", np.where(runs_away, "runs away", "comes round")
        )
        traced = kinds_by_a_trace(start_position[:3000], scale)
        write(
            f"  a trace along the arc length tells the same of "
            f"{int(np.sum(traced == by_the_invariant[:3000]))} of the first 3000 starts"
        )
        for along in (0.0, 1.0):
            with_point: dict[str, list[int]] = {"back": [], "away": [], "round": [], "off": []}
            for steps_per_turn in step_counts:
                section = np.asarray(
                    bforge.poincare_section(
                        field_across(scale, along), start_position, 1, steps_per_turn
                    )
                )
                found = np.hypot(section[1, :, 0], section[1, :, 1])
                goes_on = np.isfinite(found)
                with_point["back"].append(int(np.sum(goes_on & turns_back)))
                with_point["away"].append(int(np.sum(goes_on & runs_away)))
                with_point["round"].append(int(np.sum(goes_on & comes_round)))
                is_off = np.abs(found - radius) > 1.0e-3
                with_point["off"].append(int(np.sum(goes_on & comes_round & is_off)))
            write(
                f"  part along z {along}: with a point, of those that turn back "
                f"{with_point['back']}, of those that run to infinity {with_point['away']}, "
                f"of those that come round {with_point['round']}, of which more than 1 mm "
                f"from the radius of their start {with_point['off']}"
            )
    back = np.e * STARTS > 1.0
    start_position = np.stack([STARTS, np.zeros_like(STARTS), np.zeros_like(STARTS)], axis=1)
    for along in (0.3, 1.0, 10.0):
        for scale in (1.0, -1.0):
            counts = []
            for steps_per_turn in (16, 32, 64, 96):
                section = np.asarray(
                    bforge.poincare_section(
                        field_across(scale, along), start_position, 1, steps_per_turn
                    )
                )
                counts.append(int(np.sum(np.isfinite(section[1, back, 0]))))
            write(
                f"a = {scale:+.0f} m, part along z {along}: of the {int(np.sum(back))} turning "
                f"lines of scan, with a point at 16, 32, 64 and 96 steps: {counts}"
            )


def fields_of_the_tests() -> ModuleType:
    """Load `tests/test_field_line.py`, for the fields that it defines."""
    path = Path(__file__).resolve().parent.parent / "tests" / "test_field_line.py"
    specification = importlib.util.spec_from_file_location("test_field_line", path)
    if specification is None or specification.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


Section = Callable[[jax.Array], jax.Array]


def loop_and_wire(fields: ModuleType) -> Section:
    """Return the field of a loop of 1 m with 20 kA and a wire on its axis with 100 kA."""

    def field(position: jax.Array) -> jax.Array:
        return bforge.loop_magnetic_field(position, 1.0, 2.0e4) + fields.wire_field(position, 1.0e5)

    return field


def cases() -> dict[str, tuple[Section, FloatArray]]:
    """Return the sections that are compared bit for bit, each with the starts of its lines."""
    fields = fields_of_the_tests()
    rng = np.random.default_rng(138)
    about_the_axis = np.stack(
        [rng.uniform(0.4, 2.0, 12), rng.uniform(-1.0, 1.0, 12), rng.uniform(-0.5, 0.5, 12)], axis=1
    )
    in_the_loop = np.stack(
        [rng.uniform(0.5, 0.9, 8), np.zeros(8), rng.uniform(-0.2, 0.2, 8)], axis=1
    )
    coming_round = np.stack([np.linspace(0.05, 0.36, 16), np.zeros(16), np.zeros(16)], axis=1)

    def rising(start: jax.Array) -> jax.Array:
        return bforge.poincare_section(lambda x: fields.rising_field(x, 0.1), start, 5, 12)

    def helix(start: jax.Array) -> jax.Array:
        return bforge.poincare_section(
            lambda x: fields.wire_and_vertical_field(x, 2.0e3, 1.0e-4), start, 5, 24
        )

    return {
        "a rising field, 12 steps": (rising, about_the_axis),
        "a wire and a field along z, 24 steps": (helix, about_the_axis),
        "a loop and a wire, 32 steps": (
            lambda start: bforge.poincare_section(loop_and_wire(fields), start, 4, 32),
            in_the_loop,
        ),
        "a wire and a field across, a = 1 m, 64 steps": (
            lambda start: bforge.poincare_section(field_across(1.0), start, 4, 64),
            coming_round,
        ),
        "a wire and a field across, a = -1 m, 256 steps": (
            lambda start: bforge.poincare_section(field_across(-1.0), start, 3, 256),
            coming_round,
        ),
    }


def write_bits(path: str) -> None:
    """Write the sections of the cases to a file, without and with compilation."""
    dump = {}
    for name, (section, starts) in cases().items():
        for label, followed in (("", section), (", compiled", jax.jit(section))):
            positions = np.asarray(followed(jnp.asarray(starts)), dtype=np.float64)
            dump[name + label] = [float(number).hex() for number in positions.ravel()]
    Path(path).write_text(json.dumps(dump))
    write(f"{sum(len(numbers) for numbers in dump.values())} numbers of {len(dump)} sections")


def difference(first: FloatArray, second: FloatArray) -> tuple[int, int, float, int]:
    """Compare two sets of positions where both are finite.

    Returns how many numbers are finite in both sets, how many of those differ, the
    largest difference among them over the largest of them in the first set, and how many
    numbers are finite in one set alone.
    """
    in_both = np.isfinite(first) & np.isfinite(second)
    differing = int(np.sum(first[in_both] != second[in_both]))
    change = float(
        np.max(np.abs(first[in_both] - second[in_both])) / np.max(np.abs(first[in_both]))
    )
    in_one_alone = int(np.sum(np.isfinite(first) != np.isfinite(second)))
    return int(np.sum(in_both)), differing, change, in_one_alone


def compare(first_path: str, second_path: str) -> None:
    """Print how many numbers of two files of ``bits`` differ, and by how much."""
    first, second = (json.loads(Path(path).read_text()) for path in (first_path, second_path))
    finite_count = differing_count = 0
    largest = 0.0
    for name, numbers in first.items():
        before = np.array([float.fromhex(number) for number in numbers])
        after = np.array([float.fromhex(number) for number in second[name]])
        in_both, differing, change, in_one_alone = difference(before, after)
        finite_count += in_both
        differing_count += differing
        largest = max(largest, change)
        write(
            f"  {name}: {differing} of {in_both} differ, by up to {change:.1e} of "
            f"the largest coordinate; finite in one file alone: {in_one_alone}"
        )
    write(
        f"{differing_count} of {finite_count} numbers differ, by up to {largest:.1e} of the "
        "largest coordinate of their case"
    )


def alone() -> None:
    """Print how many numbers differ between lines followed together and one by one."""
    for name, (section, starts) in list(cases().items())[1:4]:
        for label, followed in (("", section), (", compiled", jax.jit(section))):
            together = np.asarray(followed(jnp.asarray(starts)))
            one_by_one = np.concatenate(
                [
                    np.asarray(followed(jnp.asarray(starts[index : index + 1])))
                    for index in range(len(starts))
                ],
                axis=1,
            )
            in_both, differing, change, in_one_alone = difference(together, one_by_one)
            write(
                f"  {name}{label}: {differing} of {in_both} numbers differ, by up to "
                f"{change:.1e} of the largest coordinate; finite in one of the two alone: "
                f"{in_one_alone}"
            )


def finer() -> None:
    """Print which lines of the loop and the wire have ended, and how right the others are."""
    field = loop_and_wire(fields_of_the_tests())
    starts = cases()["a loop and a wire, 32 steps"][1]
    fine = np.asarray(bforge.poincare_section(field, starts, 4, FINE_STEP_COUNT))[4]
    write(
        f"a loop and a wire, {len(starts)} lines that start at the radii "
        f"{np.round(starts[:, 0], 3).tolist()} m: after 4 turns, ended or the distance from "
        f"the place with {FINE_STEP_COUNT} steps a turn in m"
    )
    for steps_per_turn in (16, 32, 64, 128, 256):
        section = np.asarray(bforge.poincare_section(field, starts, 4, steps_per_turn))[4]
        distances = np.linalg.norm(section - fine, axis=-1)
        places = ", ".join(
            "ended" if np.isnan(distance) else f"{distance:.1e}" for distance in distances
        )
        write(f"  {steps_per_turn:4d} steps: {places}")


if __name__ == "__main__":
    MODES: dict[str, Callable[..., None]] = {
        "scan": scan,
        "coarse": coarse,
        "around": around,
        "bits": write_bits,
        "compare": compare,
        "alone": alone,
        "finer": finer,
    }
    MODES[sys.argv[1]](*sys.argv[2:])
