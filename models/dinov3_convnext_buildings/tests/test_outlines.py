"""The outlines: a rectangle stays a rectangle, an L shape keeps its square corners and neighbours do not overlap."""

import numpy as np
import pytest
import shapely
import shapely.affinity
from affine import Affine

from models.dinov3_convnext_buildings import outlines, post


def found(labels: np.ndarray, mode: str = "regular-fill") -> list[shapely.Geometry]:
    return [g for g, _ in outlines.vectorise(labels, np.ones(labels.shape), Affine.identity(), mode)]


def buildings() -> np.ndarray:
    labels = np.zeros((256, 256), np.int32)
    labels[20:60, 20:100] = 1  # a rectangle with a tree's bite out of a corner
    labels[20:28, 20:26] = 0
    labels[100:200, 20:120] = 2  # an L shape
    labels[150:200, 70:120] = 0
    labels[100:140, 130:200] = 3  # two touching buildings
    labels[140:180, 130:200] = 4
    yy, xx = np.mgrid[:256, :256]
    labels[(yy - 220) ** 2 + (xx - 210) ** 2 < 15**2] = 5  # a round hut
    return labels


@pytest.mark.parametrize("mode", list(outlines.OUTLINES))
def test_every_mode_outlines_every_building_without_overlaps(mode: str) -> None:
    g = found(buildings(), mode)
    assert len(g) == 5 and all(p.is_valid and p.geom_type == "Polygon" for p in g)
    assert sum(a.intersection(b).area for i, a in enumerate(g) for b in g[i + 1 :]) < 1e-6


def test_regular_outlines_square_walls_and_keep_huts_round() -> None:
    g = {round(p.area, -2): p for p in found(buildings())}
    assert len(g[3100].exterior.coords) == 5  # the rectangle with the bite squared back
    assert len(g[7400].exterior.coords) == 7  # the L shape
    assert len(g[700].exterior.coords) - 1 == 16  # the hut: an n-gon, not squared


def test_the_corner_fill_completes_a_dented_corner() -> None:
    labels = np.zeros((256, 256), np.int32)
    labels[20:80, 20:140] = 1
    yy, xx = np.mgrid[:256, :256]
    labels[(yy - 20) ** 2 + (xx - 20) ** 2 < 14**2] = 0  # a tree over a corner
    ((filled,), (plain,)) = found(labels), found(labels, "regular")
    assert len(filled.exterior.coords) == 5 and filled.area == pytest.approx(60 * 120, rel=0.02)
    assert len(plain.exterior.coords) > 5 and plain.area < filled.area - 100


def test_rotated_building_follows_its_walls() -> None:
    house = shapely.affinity.rotate(shapely.Polygon([(0, 0), (60, 0), (60, 30), (30, 30), (30, 50), (0, 50)]), 30)
    house = shapely.affinity.translate(house, 100, 100)
    yy, xx = np.mgrid[:256, :256] + 0.5
    labels = shapely.contains_xy(house, xx, yy).astype(np.int32)
    (g,) = found(labels)
    assert len(g.exterior.coords) == 7 and g.symmetric_difference(house).area < 0.1 * house.area


def test_score_is_the_mean_inside_and_the_transform_applies() -> None:
    labels = np.zeros((64, 64), np.int32)
    labels[10:30, 10:30] = 1
    score = np.zeros((64, 64), np.float32)
    score[10:20, 10:30] = 1
    ((g, s),) = outlines.vectorise(labels, score, Affine.scale(0.5), "pixel")
    assert s == pytest.approx(0.5)
    assert g.bounds == pytest.approx((5, 5, 15, 15))


@pytest.mark.parametrize("mode", list(outlines.OUTLINES))
def test_a_building_in_pieces_keeps_its_largest(mode: str) -> None:
    labels = np.zeros((64, 64), np.int32)
    labels[10:30, 10:30] = 1
    labels[40:46, 40:46] = 1  # a speck of the same instance
    (g,) = found(labels, mode)
    assert g.geom_type == "Polygon" and g.area > 300


@pytest.mark.parametrize("mode", list(outlines.OUTLINES))
def test_small_gaps_are_filled_and_courtyards_kept(mode: str) -> None:
    labels = np.zeros((256, 256), np.int32)
    labels[20:120, 20:140] = 1
    labels[40:48, 40:48] = 0  # a gap in the interior map
    labels[60:90, 80:110] = 0  # a courtyard
    (g,) = found(labels, mode)
    (courtyard,) = g.interiors
    assert shapely.Polygon(courtyard).area == pytest.approx(30 * 30, rel=0.1)


def test_settings_read_the_mode() -> None:
    assert post.Settings().outlines == "regular"
    assert post.Settings.from_params({"outlines": "regular-fill"}).outlines == "regular-fill"
    with pytest.raises(ValueError, match="outlines"):
        post.Settings.from_params({"outlines": "squares"})


def test_a_spike_between_two_walls_becomes_a_square_step() -> None:
    """The outline goes up a wall, back down a slant and up the next wall: a step whose corners were cut."""
    outline = shapely.Polygon([(87, 63), (130, 82), (120, 106), (173, 80), (180, 111), (108, 280), (10, 242)])
    yy, xx = np.mgrid[:300, :256] + 0.5
    labels = shapely.contains_xy(outline, xx, yy).astype(np.int32)
    (g,) = found(labels, "regular")
    assert len(g.exterior.coords) == 7  # an L shape
    assert g.area == pytest.approx(outline.area, rel=0.02)


def test_a_slanted_end_of_a_building_stays_slanted() -> None:
    outline = shapely.Polygon([(40, 40), (100, 40), (100, 200), (40, 160)])
    yy, xx = np.mgrid[:256, :256] + 0.5
    labels = shapely.contains_xy(outline, xx, yy).astype(np.int32)
    (g,) = found(labels, "regular")
    assert g.symmetric_difference(outline).area < 0.03 * outline.area
