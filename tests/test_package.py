from importlib.resources import files

import bforge


def test_package_ships_py_typed_marker() -> None:
    assert files("bforge").joinpath("py.typed").is_file()


def test_public_names_are_listed_in_all_and_importable() -> None:
    assert sorted(bforge.__all__) == ["MU_0", "circular_loop_on_axis_field"]
    assert all(hasattr(bforge, public_name) for public_name in bforge.__all__)
