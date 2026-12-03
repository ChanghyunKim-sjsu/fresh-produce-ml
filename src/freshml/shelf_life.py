"""Shelf life from a lookup table on (produce, freshness).

The day ranges are the ones in the AgriFreshNET class folder names. We read them
as days since harvest, because they rise as produce decays. "Days remaining" is
our own estimate derived from them: the first rotten day minus the current range.
"""

DAYS_SINCE_HARVEST = {
    "banana": {"fresh": (1, 4), "semi_fresh": (4, 7), "rotten": (7, 13)},
    "bittermelon": {"fresh": (1, 3), "semi_fresh": (3, 5), "rotten": (5, 8)},
    "cucumber": {"fresh": (1, 6), "semi_fresh": (6, 12), "rotten": (12, 20)},
    "eggplant": {"fresh": (1, 4), "semi_fresh": (4, 8), "rotten": (8, 15)},
    "orange": {"fresh": (1, 9), "semi_fresh": (9, 20), "rotten": (20, 35)},
    "papaya": {"fresh": (1, 4), "semi_fresh": (4, 7), "rotten": (7, 12)},
    "pineapple": {"fresh": (1, 15), "semi_fresh": (15, 25), "rotten": (25, 35)},
    "tomato": {"fresh": (1, 10), "semi_fresh": (10, 24), "rotten": (24, 35)},
}


def shelf_life(produce: str, freshness: str) -> dict:
    """Typical days since harvest and estimated days remaining before rotten."""
    stages = DAYS_SINCE_HARVEST[produce]
    since_low, since_high = stages[freshness]
    if freshness == "rotten":
        remaining = (0, 0)
    else:
        rotten_from = stages["rotten"][0]
        remaining = (rotten_from - since_high, rotten_from - since_low)
    return {"days_since_harvest": (since_low, since_high), "days_remaining": remaining}
