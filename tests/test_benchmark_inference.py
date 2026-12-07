import importlib.util
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

_spec = importlib.util.spec_from_file_location(
    "benchmark_inference", Path(__file__).parent.parent / "scripts" / "benchmark_inference.py"
)
assert _spec is not None and _spec.loader is not None
benchmark_inference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark_inference)

STEP = 0.001


def write_grid(chips: Path, side: int) -> None:
    chips.mkdir(parents=True)
    for index in range(side * side):
        column, row = index % side, index // side
        west, south = 85.0 + column * STEP, 27.0 + row * STEP
        profile = {"driver": "GTiff", "width": 4, "height": 4, "count": 1, "dtype": "uint8", "crs": "EPSG:4326"}
        transform = from_bounds(west, south, west + STEP, south + STEP, 4, 4)
        with rasterio.open(
            chips / f"chip-{(index * 17) % (side * side):03}.tif", "w", transform=transform, **profile
        ) as dst:
            dst.write(np.zeros((1, 4, 4), dtype="uint8"))


def test_central_chips_picks_the_5x5_block_in_the_middle_of_a_7x7_sample(tmp_path: Path) -> None:
    write_grid(tmp_path / "sample" / "chips-image", side=7)
    out = tmp_path / "out"
    out.mkdir()

    bbox = benchmark_inference.central_chips(tmp_path / "sample", ["image"], out)

    assert len(list((out / "image").glob("*.tif"))) == 25
    assert bbox == pytest.approx([85.0 + STEP, 27.0 + STEP, 85.0 + 6 * STEP, 27.0 + 6 * STEP])


def test_central_chips_rejects_a_sample_with_fewer_than_25_chips(tmp_path: Path) -> None:
    write_grid(tmp_path / "sample" / "chips-image", side=4)

    with pytest.raises(RuntimeError, match="holds 16 chips"):
        benchmark_inference.central_chips(tmp_path / "sample", ["image"], tmp_path)


def test_central_chips_rejects_an_input_missing_a_chip_the_first_input_has(tmp_path: Path) -> None:
    write_grid(tmp_path / "sample" / "chips-post", side=5)
    write_grid(tmp_path / "sample" / "chips-pre", side=5)
    next((tmp_path / "sample" / "chips-pre").glob("*.tif")).unlink()
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(RuntimeError, match="is missing"):
        benchmark_inference.central_chips(tmp_path / "sample", ["post", "pre"], out)


def test_central_chips_reads_a_single_chips_folder_as_the_image_input(tmp_path: Path) -> None:
    write_grid(tmp_path / "sample" / "chips", side=5)
    out = tmp_path / "out"
    out.mkdir()

    benchmark_inference.central_chips(tmp_path / "sample", ["image"], out)

    assert len(list((out / "image").glob("*.tif"))) == 25


def test_item_mismatches_names_a_missing_or_stale_value_and_accepts_matching_ones() -> None:
    measured = {"mlm:total_parameters": 1000, "fair:flops": 2000}

    stale = benchmark_inference.item_mismatches({"mlm:total_parameters": 999}, measured)

    assert stale == [
        "mlm:total_parameters is 999; the model measures 1000",
        "fair:flops is None; the model measures 2000",
    ]
    assert benchmark_inference.item_mismatches(dict(measured), measured) == []
