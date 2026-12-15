"""What STELLOPT reads from coils files of MAKEGRID, for section 15.2 of ``docs/validation.md``.

Run it from the root of the repository, with gfortran on the path::

    python3 validation/stellopt_coils_reader.py

It compiles ``validation/stellopt_coils_reader.f90``, which holds the statements with
which STELLOPT reads a coils file, into ``output/stellopt_coils_reader/``. It writes each
text of `FORMS` to a file there and prints what the program reads from it: the number of
field periods, then for each coil the number of its points, its current, its group
number and its name, and its points. It ends with the first coil of a coils file of
STELLOPT, ``validation/data/coils.COIL_OPT_FREE_first_coil``, of which it prints the
first and the last point. Every printed line is quoted, so that a character that does
not show is seen. The texts are written and the printed lines are read as UTF-8: the tenth
text has digits that are not ASCII. ``tests/test_makegrid.py`` holds the same texts and
the printed values.
The script takes nothing from ``bforge``.
"""

import subprocess
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
PROGRAM_SOURCE = REPOSITORY / "validation" / "stellopt_coils_reader.f90"
STELLOPT_COIL = REPOSITORY / "validation" / "data" / "coils.COIL_OPT_FREE_first_coil"
OUTPUT = REPOSITORY / "output" / "stellopt_coils_reader"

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
# Each text is one coils file. Section 15.2 of docs/validation.md says what each is for.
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


def compile_program() -> Path:
    """Compile the statements of STELLOPT into a program of their own.

    Returns
    -------
    Path
        The compiled program, in ``output/stellopt_coils_reader/``.
    """
    OUTPUT.mkdir(parents=True, exist_ok=True)
    program = OUTPUT / "stellopt_coils_reader"
    subprocess.run(["gfortran", "-o", str(program), str(PROGRAM_SOURCE)], check=True)
    return program


def stellopt_lines(program: Path, coils_file: Path) -> list[str]:
    """Run the program on one coils file.

    Parameters
    ----------
    program : Path
        The compiled program.
    coils_file : Path
        The coils file to read.

    Returns
    -------
    list[str]
        The lines that the program prints. Only a line feed ends a line, so that a
        carriage return that the program printed stays in its line.
    """
    completed = subprocess.run([str(program), str(coils_file)], check=True, capture_output=True)
    return completed.stdout.decode("utf-8").split("\n")[:-1]


def main() -> None:
    """Print what the program reads from each text and from the coil of STELLOPT."""
    program = compile_program()
    for name, text in FORMS.items():
        coils_file = OUTPUT / f"coils.{name}"
        coils_file.write_bytes(text.encode("utf-8"))
        sys.stdout.write(f"{name}\n")
        for line in stellopt_lines(program, coils_file):
            sys.stdout.write(f"    {line!r}\n")
    lines = stellopt_lines(program, STELLOPT_COIL)
    sys.stdout.write(f"{STELLOPT_COIL.name}\n")
    for line in (*lines[:3], lines[-2], lines[-1]):
        sys.stdout.write(f"    {line!r}\n")


if __name__ == "__main__":
    main()
