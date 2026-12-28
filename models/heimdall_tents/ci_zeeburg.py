"""Exact Zeeburg CI identity. Both objects are exposed. No scientific evaluation."""

from .registry import REGISTRY

PIN = "e455d59ff05c025ba8aaed924749066f0bfe6d5b80a6e3888673be9d8737df84"
LABELS = "68d209d91ba37b1e20b923fe94df53db84672f1aebd51c8ff8d638ab56e8eda3"
CHIPS = "cbecd2adec8b43d05a038b7c14ad2e0a073de6a12c1c49880012bdd2bbd4099b"
# SHA-256 of canonical {XYZ filename: SHA-256 of uint8 HWC RGB bytes} for the unpacked sample.
RGB_ROSTER = "992fec056ef0ab6f6db027bbe778ee668ed7587bce96727f4601c96040aa9724"
BOUNDS = (4.962043762207031, 52.36323148534417, 4.9637603759765625, 52.36427972907347)
SUPPORTED = {"train": "OAM-538743-344632-20.tif", "val": "OAM-538745-344632-20.tif"}
SCOPE = "Zeeburg exposed CI smoke only. Never use for model comparison or scientific selection."


def enabled(hp):
    return hp.get("coverage_sha256") == REGISTRY and hp.get("licensed_complete_grid") is False


def applies(split, hp):
    # The official synthetic integration fixture inherits the same model defaults.
    # Only the preflighted, buffered CI partition has the Zeeburg support mask.
    return enabled(hp) and split.get("strategy") == "proposal_buffered_columns"


def supervised(split, hp, role):
    """Keep split metadata intact. Only the two pinned chips contain supervision."""
    if not applies(split, hp):
        return split[role + "_chip_names"]
    if role not in SUPPORTED or split.get("test_chip_names") != [] or split.get("test_count") != 0:
        raise ValueError("No independent evaluation for the CI fixture")
    for name, columns in (("train", range(538741, 538744)), ("excluded", (538744,)), ("val", (538745,))):
        expected = {f"OAM-{x}-{y}-20.tif" for x in columns for y in range(344630, 344635)}
        rows = split[name + "_chip_names"]
        if len(rows) != len(expected) or set(rows) != expected or split[name + "_count"] != len(rows):
            raise ValueError("Zeeburg CI partition mismatch")
    return [SUPPORTED[role]]
