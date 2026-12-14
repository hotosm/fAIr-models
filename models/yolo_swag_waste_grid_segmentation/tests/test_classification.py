"""Unit tests for the grid-cell labeling rules used before training."""

import geopandas as gpd
import pytest
from shapely.geometry import box

from models.yolo_swag_waste_grid_segmentation.pipeline import (
    align_bounds_to_labels,
    build_grid_gdf,
    classify_cells,
    split_cells,
)


def _grid(cell_count: int) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"cell_id": range(cell_count)},
        geometry=[box(index, 0, index + 1, 1) for index in range(cell_count)],
        crs="EPSG:32645",
    )


def test_cells_at_or_above_the_overlap_threshold_are_waste() -> None:
    grid = _grid(3)
    waste = box(0, 0, 0.5, 1).union(box(1, 0, 2, 1))
    explicit_background = box(2, 0, 3, 1)

    cells = classify_cells(grid, waste, threshold=0.5, background_union=explicit_background)

    assert dict(zip(cells.cell_id, cells.label, strict=True)) == {0: 1, 1: 1, 2: 0}


def test_unlabeled_background_is_balanced_and_deterministic() -> None:
    grid = _grid(5)
    waste = box(0, 0, 2, 1)

    first = classify_cells(grid, waste, threshold=1.0, seed=42)
    second = classify_cells(grid, waste, threshold=1.0, seed=42)

    assert first.cell_id.tolist() == second.cell_id.tolist()
    assert (first.label == 1).sum() == 2
    assert (first.label == 0).sum() == 2


def test_explicit_background_excludes_unlabeled_background_cells() -> None:
    grid = _grid(4)
    waste = box(0, 0, 1, 1)
    explicit_background = box(2, 0, 3, 1)

    cells = classify_cells(grid, waste, threshold=1.0, background_union=explicit_background)

    assert dict(zip(cells.cell_id, cells.label, strict=True)) == {0: 1, 2: 0}


def test_grid_without_background_cells_fails_clearly() -> None:
    grid = _grid(2)

    with pytest.raises(ValueError, match="No background cells available"):
        classify_cells(grid, box(0, 0, 2, 1), threshold=1.0)


def test_cell_sized_labels_off_the_imagery_grid_still_fill_whole_cells() -> None:
    label_square = box(3.57, 4.85, 8.57, 9.85)
    imagery_bounds = (0.0, 0.0, 20.0, 20.0)

    grid_bounds = align_bounds_to_labels(imagery_bounds, label_square.bounds, cell_size=5.0)
    grid = build_grid_gdf(grid_bounds, 5.0, "EPSG:32630")
    cells = classify_cells(grid, label_square, threshold=0.8)

    waste_cells = cells[cells.label == 1]
    assert len(waste_cells) == 1
    assert waste_cells.geometry.iloc[0].equals_exact(label_square, tolerance=1e-9)
    assert grid_bounds[0] <= imagery_bounds[0] and grid_bounds[1] <= imagery_bounds[1]


def test_sampled_background_cells_that_overlap_no_background_polygon_are_split_one_by_one() -> None:
    grid = build_grid_gdf((0, 0, 50, 50), 5.0, "EPSG:32630")
    waste = box(0, 0, 5, 5).union(box(20, 20, 25, 25)).union(box(40, 40, 45, 45))
    small_background = [box(10, 10, 12, 12), box(30, 30, 32, 32), box(5, 40, 7, 42)]
    background_polygons = gpd.GeoDataFrame({"label": [0, 0, 0]}, geometry=small_background, crs="EPSG:32630")

    cells = classify_cells(grid, waste, 0.8, background_union=background_polygons.geometry.union_all(), seed=42)
    background_cells = cells[cells.label == 0]
    assert background_polygons.geometry.union_all().intersection(background_cells.geometry.union_all()).area == 0
    split = split_cells(background_cells, background_polygons, 0.1, 0.1, seed=42)

    assert sorted(split) == sorted(background_cells.index)
    assert sorted(split.values()) == ["test", "train", "val"]
