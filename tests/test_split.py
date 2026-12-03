import pandas as pd

from freshml.split import assign_groups, clean_originals, session_groups


def photo(source, produce="tomato", freshness="fresh", phash=None, md5=None, augmented=False):
    return {
        "source": source,
        "produce": produce,
        "freshness": freshness,
        "phash": phash or source + produce,
        "md5": md5 or source + produce + freshness,
        "is_augmented": augmented,
        "path": f"{freshness} {produce}/{source}",
    }


def test_clean_originals_drops_copies_conflicts_and_repeats():
    manifest = pd.DataFrame(
        [
            photo("a.jpg"),
            photo("aug.jpg", augmented=True),
            photo("b.jpg", md5="same"),
            photo("b.jpg", freshness="rotten", md5="same"),
            photo("c.jpg", md5="twice"),
            photo("d.jpg", md5="twice"),
        ]
    )
    assert clean_originals(manifest)["source"].tolist() == ["a.jpg", "c.jpg"]


def test_session_groups_link_photos_that_belong_together():
    photos = pd.DataFrame(
        [
            photo("IMG_20260101_100000.jpg"),
            photo("IMG_20260101_101000.jpg", freshness="rotten"),
            photo("IMG_20260101_150000.jpg"),
            photo("IMG_20260101_100000.jpg", produce="banana"),
            photo("Banana (1).jpeg", produce="banana"),
            photo("Banana (2).jpeg", produce="banana"),
        ]
    )
    groups = session_groups(photos).tolist()
    assert groups[0] == groups[1]  # ten minutes apart
    assert groups[2] != groups[0]  # five hours later
    assert groups[3] != groups[0]  # another produce
    assert groups[4] == groups[5]  # one numbered series


def test_assign_groups_keeps_groups_whole_and_fills_every_split():
    photos = pd.DataFrame(
        {"produce": "tomato", "freshness": "fresh", "group": [g for g in range(20) for _ in range(5)]}
    )
    photos["split"] = assign_groups(photos)
    assert photos.groupby("group")["split"].nunique().max() == 1
    assert photos["split"].value_counts().to_dict() == {"train": 70, "val": 15, "test": 15}
