from datetime import UTC, datetime

import pystac
import pytest

from fair.stac.inputs import require_imagery_for_inputs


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
