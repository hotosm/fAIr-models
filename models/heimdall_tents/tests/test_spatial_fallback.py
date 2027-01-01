import pytest

from models.heimdall_tents.fair_data import plan_split


def test_connected_component_is_never_shuffled():
    with pytest.raises(ValueError, match="geographically separated"):
        plan_split(["OAM-0-0-20.tif", "OAM-1-0-20.tif", "OAM-2-1-20.tif"])


def test_touching_neighbors_remain_together():
    names = ["OAM-0-0-20.tif", "OAM-1-1-20.tif", "OAM-8-8-20.tif", "OAM-9-8-20.tif"]
    a = plan_split(names)
    b = plan_split(list(reversed(names)))
    assert a == b and a["train_count"] == a["val_count"] == 2
    for split in ["train_chip_names", "val_chip_names"]:
        selected = set(a[split])
        assert bool(selected & set(names[:2])) != bool(selected & set(names[2:]))


@pytest.mark.parametrize(
    "names", [["a", "b"], ["OAM-1-1-20.tif", "OAM-1-1-19.tif"], ["OAM-999-0-1.tif", "OAM-0-0-1.tif"]]
)
def test_ambiguous_generic_names_rejected(names):
    with pytest.raises(ValueError):
        plan_split(names)
