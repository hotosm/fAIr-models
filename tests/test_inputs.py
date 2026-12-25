from datetime import UTC, datetime

import pystac
import pytest

from fair.stac.inputs import imagery_item_href, require_imagery_for_inputs


def _model(inputs: list[dict]) -> pystac.Item:
    item = pystac.Item("damage", None, None, datetime(2026, 1, 1, tzinfo=UTC), {})
    item.properties["mlm:input"] = inputs
    return item


POST_AND_OPTIONAL_PRE = [{"name": "post"}, {"name": "pre", "fair:optional": True}]


def test_imagery_may_leave_out_an_optional_input():
    assert require_imagery_for_inputs(_model(POST_AND_OPTIONAL_PRE), ["post"]) == ["post"]


def test_imagery_for_every_input_keeps_item_order():
    assert require_imagery_for_inputs(_model(POST_AND_OPTIONAL_PRE), {"pre": "a", "post": "b"}) == ["post", "pre"]


def test_imagery_must_cover_every_required_input():
    with pytest.raises(ValueError, match="reads imagery for inputs"):
        require_imagery_for_inputs(_model(POST_AND_OPTIONAL_PRE), ["pre"])


def test_imagery_must_not_name_an_unknown_input():
    with pytest.raises(ValueError, match="reads imagery for inputs"):
        require_imagery_for_inputs(_model(POST_AND_OPTIONAL_PRE), ["post", "dem"])


def test_an_input_without_fair_optional_is_required():
    with pytest.raises(ValueError, match="reads imagery for inputs"):
        require_imagery_for_inputs(_model([{"name": "post"}, {"name": "pre"}]), ["post"])


@pytest.mark.parametrize(
    ("url", "item_id"),
    [
        ("https://tiles.imagery.hotosm.org/raster/collections/openaerialmap/items/62d8/tiles/W/{z}/{x}/{y}", "62d8"),
        (
            "https://api.imagery.hotosm.org/raster/collections/openaerialmap/tiles/W/{z}/{x}/{y}?assets=visual&ids=6a92",
            "6a92",
        ),
        ("https://api.imagery.hotosm.org/raster/collections/openaerialmap/tiles/W/{z}/{x}/{y}?ids=6a92,6a93", None),
        ("https://tiles.example.org/{z}/{x}/{y}?ids=6a92", None),
    ],
)
def test_imagery_item_href_needs_one_openaerialmap_item(url: str, item_id: str | None):
    expected = f"https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/{item_id}" if item_id else None
    assert imagery_item_href(url) == expected
