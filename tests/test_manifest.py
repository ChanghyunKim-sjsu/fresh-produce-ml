import pytest

from freshml.manifest import parse_filename, parse_folder


@pytest.mark.parametrize(
    "name, produce, stage, days",
    [
        ("Fresh Banana(1-4)", "banana", "fresh", (1, 4)),
        ("Semi Fresh Bittermelon ( 3-5)", "bittermelon", "semi_fresh", (3, 5)),
        ("Semi_Fresh eggplant(4-8)", "eggplant", "semi_fresh", (4, 8)),
        ("Rotten Tomato(24-35)", "tomato", "rotten", (24, 35)),
    ],
)
def test_parse_folder(name, produce, stage, days):
    parsed = parse_folder(name)
    assert (parsed["produce"], parsed["freshness"]) == (produce, stage)
    assert (parsed["day_min"], parsed["day_max"]) == days


def test_parse_folder_rejects_unknown_names():
    with pytest.raises(ValueError):
        parse_folder("Mystery folder")


def test_parse_filename():
    assert parse_filename("aug_12_IMG_001.jpg") == ("IMG_001.jpg", True)
    assert parse_filename("IMG_001.jpg") == ("IMG_001.jpg", False)
