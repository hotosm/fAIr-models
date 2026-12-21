"""Publish a dataset bundle to the Hugging Face Hub, with a copy of its tiles as one Parquet row each."""

import json
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pystac
import yaml

from fair.bundle import grid_tiles

HF_DATASETS_URL = "https://huggingface.co/datasets"
DATA_FILE = "data/train-00000-of-00001.parquet"
ITEM_FILE = "stac/item.json"
BUNDLE_FILES = {
    "labels_parquet": "bundle/labels.parquet",
    "tiles_parquet": "bundle/tiles.parquet",
    "imagery_pmtiles": "bundle/imagery.pmtiles",
}
OSM_ATTRIBUTION = (
    "Labels © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), "
    "available under the [Open Database License](https://opendatacommons.org/licenses/odbl/)."
)
# Hub ids that are not the lower-cased SPDX id: https://huggingface.co/docs/hub/repositories-licenses
HUB_LICENSE_IDS = {"ODbL-1.0": "odbl", "ODC-By-1.0": "odc-by", "PDDL-1.0": "pddl"}
# Small row groups let the Hub's dataset viewer page through rows of images.
ROW_GROUP_SIZE = 100
# The schema `datasets.load_dataset` reads from the Parquet metadata, so `image` decodes to a PIL image.
HF_FEATURES: dict[str, dict[str, str]] = {
    "image": {"_type": "Image"},
    "tile_id": {"dtype": "string", "_type": "Value"},
    "tile_z": {"dtype": "int32", "_type": "Value"},
    "tile_x": {"dtype": "int32", "_type": "Value"},
    "tile_y": {"dtype": "int32", "_type": "Value"},
    "bbox_west": {"dtype": "float64", "_type": "Value"},
    "bbox_south": {"dtype": "float64", "_type": "Value"},
    "bbox_east": {"dtype": "float64", "_type": "Value"},
    "bbox_north": {"dtype": "float64", "_type": "Value"},
    "num_features": {"dtype": "int32", "_type": "Value"},
    "class_counts": {"dtype": "string", "_type": "Value"},
    "label_geojson": {"dtype": "large_string", "_type": "Value"},
}


def write_tile_parquet(
    bundle: Mapping[str, Path], label_properties: list[str], target: Path
) -> tuple[int, dict[str, int]]:
    """Write one Parquet row per chip (WebP tile, intersecting labels); return the row count and labels per class."""
    import geopandas as gpd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pmtiles.reader import MmapSource, Reader

    tiles = gpd.read_parquet(bundle["tiles_parquet"])
    labels = gpd.read_parquet(bundle["labels_parquet"])
    labels = labels[[*label_properties, labels.geometry.name]]
    grid = grid_tiles(dict(enumerate(tiles.geometry.bounds.itertuples(index=False, name=None))))
    if grid is None:
        raise ValueError(f"{bundle['tiles_parquet']}: the chips are not distinct web-mercator tiles at one zoom")
    tile_of = {index: tile for tile, index in grid.items()}
    tile_rows, label_rows = labels.sindex.query(tiles.geometry, predicate="intersects")
    schema = pa.schema(
        [
            ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            ("tile_id", pa.string()),
            ("tile_z", pa.int32()),
            ("tile_x", pa.int32()),
            ("tile_y", pa.int32()),
            ("bbox_west", pa.float64()),
            ("bbox_south", pa.float64()),
            ("bbox_east", pa.float64()),
            ("bbox_north", pa.float64()),
            ("num_features", pa.int32()),
            ("class_counts", pa.string()),
            ("label_geojson", pa.large_string()),
        ],
        metadata={"huggingface": json.dumps({"info": {"features": HF_FEATURES}})},
    )

    rows: dict[str, list[Any]] = {name: [] for name in HF_FEATURES}
    with bundle["imagery_pmtiles"].open("rb") as handle, pq.ParquetWriter(target, schema) as writer:
        reader = Reader(MmapSource(handle))
        for index, chip in enumerate(tiles.itertuples(index=False)):
            tile = tile_of[index]
            data = reader.get(tile.z, tile.x, tile.y)
            if data is None:
                raise ValueError(f"{bundle['imagery_pmtiles']} has no tile {tile} for chip {chip.chip_id}")
            west, south, east, north = chip.geometry.bounds
            row = {
                "image": {"bytes": data, "path": f"{chip.chip_id}.webp"},
                "tile_id": chip.chip_id,
                "tile_z": tile.z,
                "tile_x": tile.x,
                "tile_y": tile.y,
                "bbox_west": west,
                "bbox_south": south,
                "bbox_east": east,
                "bbox_north": north,
                "num_features": chip.num_features,
                "class_counts": chip.class_counts,
                "label_geojson": labels.iloc[label_rows[tile_rows == index]].to_json(drop_id=True),
            }
            for name, value in row.items():
                rows[name].append(value)
            if len(rows["tile_id"]) == ROW_GROUP_SIZE:
                writer.write_table(pa.table(rows, schema=schema))
                rows = {name: [] for name in HF_FEATURES}
        if rows["tile_id"]:
            writer.write_table(pa.table(rows, schema=schema))

    on_tiles = labels.iloc[sorted(set(label_rows))]
    class_counts: Counter[str] = Counter()
    for name in label_properties:
        class_counts.update(f"{name}={value}" for value in on_tiles[name].dropna())
    return len(tiles), dict(class_counts.most_common())


def dataset_card(item: pystac.Item, repo_id: str, tiles: int, class_counts: dict[str, int]) -> str:
    """A short README for the Hub, from the dataset's STAC item."""
    props = item.properties
    license_id = props["license"]
    front = {
        "license": HUB_LICENSE_IDS.get(license_id, license_id.lower()),
        "pretty_name": props["title"],
        "tags": ["geospatial", "aerial-imagery", *props.get("keywords", [])],
        "configs": [
            {
                "config_name": "labels",
                "default": True,
                "data_files": [{"split": "train", "path": BUNDLE_FILES["labels_parquet"]}],
            },
            {"config_name": "tiles", "data_files": [{"split": "train", "path": BUNDLE_FILES["tiles_parquet"]}]},
            {"config_name": "tile_images", "data_files": [{"split": "train", "path": "data/train-*"}]},
        ],
    }
    imagery = [link for link in item.links if link.rel == "source"]
    credit = ", ".join(
        f"[{provider['name']}]({provider['url']})" if provider.get("url") else provider["name"]
        for provider in props["providers"]
    )
    lines = [
        "---",
        yaml.safe_dump(front, sort_keys=False).rstrip(),
        "---",
        "",
        f"# {props['title']}",
        "",
        props["description"],
        "",
        "| | |",
        "|---|---|",
        f"| Tiles | {tiles:,} |",
        f"| Label license | {license_id} |",
        f"| Built by | {credit} |",
        f"| Version | {props['version']} |",
        "",
        *([OSM_ATTRIBUTION, ""] if license_id == "ODbL-1.0" else []),
        "## Classes",
        "",
        "| Class | Labels |",
        "|---|---|",
        *(f"| `{name}` | {count:,} |" for name, count in class_counts.items()),
        "",
        "## Imagery",
        "",
        "The tiles are copies of this imagery. The license in this card covers the labels only;",
        "the imagery keeps the license of its source:",
        "",
        *(f"- {link.href}" for link in imagery),
        "",
        "## Files",
        "",
        "| File | Content |",
        "|---|---|",
        f"| `{BUNDLE_FILES['labels_parquet']}` | The labels, GeoParquet in EPSG:4326 |",
        f"| `{BUNDLE_FILES['tiles_parquet']}` | One row per tile: its footprint and label counts |",
        f"| `{BUNDLE_FILES['imagery_pmtiles']}` | The imagery tiles, WebP in PMTiles |",
        "| `data/` | A copy of each tile with its labels, one Parquet row per tile |",
        f"| `{ITEM_FILE}` | The dataset's STAC item |",
        "",
        "## Load",
        "",
        "```python",
        "from datasets import load_dataset",
        "",
        f'labels = load_dataset("{repo_id}", "labels", split="train")',
        f'tiles = load_dataset("{repo_id}", "tile_images", split="train")',
        "```",
        "",
        "In `tile_images`, `image` is the tile, `label_geojson` holds the labels that intersect it, whole,",
        "in EPSG:4326, and `class_counts` is a JSON string of label counts per class.",
        "",
    ]
    return "\n".join(lines)


def publish_dataset(
    item: pystac.Item,
    bundle: Mapping[str, Path],
    repo_id: str,
    token: str | None = None,
) -> str:
    """Publish the bundle, its per-tile Parquet copy, a card and the STAC item to a Hub repo tagged with the version."""
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo_id)
    if "/" not in repo_id:
        raise ValueError(f"{repo_id}: the repo id needs a namespace, as owner/name")
    if item.properties.get("label:type") != "vector":
        raise ValueError(f"Dataset {item.id}: only vector labels can be published")
    if not item.properties.get("license"):
        raise ValueError(f"Dataset {item.id} has no license; the card needs the license of its labels")
    missing = sorted(set(BUNDLE_FILES) - set(bundle))
    if missing:
        raise ValueError(f"Dataset {item.id}: the bundle has no {missing}")
    tag = f"v{item.properties['version']}"

    with tempfile.TemporaryDirectory(prefix="fair-hf-") as tmp:
        tile_file = Path(tmp) / "tiles.parquet"
        tiles, class_counts = write_tile_parquet(bundle, item.properties["label:properties"], tile_file)
        operations = [
            CommitOperationAdd(DATA_FILE, tile_file),
            CommitOperationAdd("README.md", dataset_card(item, repo_id, tiles, class_counts).encode()),
            CommitOperationAdd(ITEM_FILE, json.dumps(item.to_dict(transform_hrefs=False), indent=2).encode()),
            *(CommitOperationAdd(name, bundle[key]) for key, name in BUNDLE_FILES.items()),
        ]

        api = HfApi(token=token)
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(repo_id, repo_type="dataset").private:
            raise ValueError(f"{repo_id} already exists and is public")
        if tag in {ref.name for ref in api.list_repo_refs(repo_id, repo_type="dataset").tags}:
            raise ValueError(f"{repo_id} already has {tag}")
        commit = api.create_commit(repo_id, operations, repo_type="dataset", commit_message=f"Publish {item.id} {tag}")
    api.create_tag(repo_id, tag=tag, revision=commit.oid, repo_type="dataset")
    return f"{HF_DATASETS_URL}/{repo_id}"
