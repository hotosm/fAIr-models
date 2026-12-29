"""Write the model's splits.geojson and its fine-tune example, and link both from stac-item.json.

- splits.geojson: one feature per split and imagery layer, the union of its chip tiles, tagged ml-aoi:split
  train / validate / test (the new_split column of chip_geo_split.csv, the split run R5 used).
- finetune-example.json + finetune-labels.geojson: a test area the model didn't train on, with the dataset's own
  water masks (--labels masks, the default) or OSM water polygons (--labels osm), on the imagery the sample used.

Run from a fAIr-models checkout, which provides the environment, after build_sample.py (the
example reuses the sample's imagery URL):

    uv run --extra serve --extra bundle python <model folder>/scripts/build_splits_and_example.py \
        --data <data folder>

--data holds colab_water_strict.zip, data_dictionary.csv and chip_geo_split.csv.
"""

import argparse
import csv
import io
import json
import sys
import zipfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL = MODEL_DIR.name
REPO_RAW = f"https://raw.githubusercontent.com/hotosm/fAIr-models/refs/heads/develop/models/{MODEL}/"
SPLIT_NAMES = {"train": "train", "val": "validate", "test": "test"}  # new_split value -> ml-aoi:split
EXAMPLE_LAYER = "2017-09-27_petrovskoe"  # the largest test area of new_split; R5 did not train on it
CHIP = 256
SIMPLIFY_M = 0.3  # simplify mask polygons by 0.3 m (about one pixel at zoom 19) to drop pixel staircase vertices


def tile_box(x: int, y: int, z: int) -> Any:
    import mercantile
    from shapely.geometry import box

    b = mercantile.bounds(x, y, z)
    return box(b.west, b.south, b.east, b.north)


def rounded(geom: Any, digits: int = 6) -> dict[str, Any]:
    """GeoJSON of a shapely geometry with coordinates rounded (6 digits, about 10 cm)."""
    from shapely import set_precision
    from shapely.geometry import mapping

    return mapping(set_precision(geom, 10**-digits))


def read_split(path: Path) -> dict[str, list[str]]:
    """{train / val / test: chip stems} from the new_split column of chip_geo_split.csv, the split run R5 used."""
    split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            split[row["new_split"]].append(row["stem"])
    return split


def match_rows(data: Path, stems: list[str]) -> dict[str, dict[str, str]]:
    """{stem: its data_dictionary.csv row}. Some chips were renamed to another category, so a stem without a row of
    its own is matched by the tile numbers that end it. Stops if any chip has no row, or more than one."""
    by_stem: dict[str, dict[str, str]] = {}
    by_tile: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(data / "data_dictionary.csv", newline="") as f:
        for row in csv.DictReader(f):
            stem = row["chip"].removesuffix(".png")
            by_stem[stem] = row
            by_tile[stem.rsplit("_", 1)[-1]].append(row)
    rows, unmatched, renamed = {}, [], 0
    for stem in stems:
        found = [by_stem[stem]] if stem in by_stem else by_tile.get(stem.rsplit("_", 1)[-1], [])
        if len(found) != 1:
            unmatched.append(stem)
            continue
        renamed += stem not in by_stem
        rows[stem] = found[0] | {"stem": stem}
    if unmatched:
        sys.exit(f"{len(unmatched)} chips of the split have no single row in data_dictionary.csv: {unmatched[:10]}")
    print(f"matched {len(rows)} chips to data_dictionary.csv ({renamed} of them by tile numbers)")
    return rows


def chip_box(row: dict[str, str]) -> Any:
    """Chip footprint in lon/lat; works for OAM tiles and photo/GPS chips without tile coords."""
    from shapely.geometry import box

    return box(float(row["lon_west"]), float(row["lat_south"]), float(row["lon_east"]), float(row["lat_north"]))


def build_splits(split: dict[str, Any], rows: dict[str, dict[str, str]]) -> dict[str, Any]:
    from shapely.ops import unary_union

    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for key, name in SPLIT_NAMES.items():
        for stem in split[key]:
            groups[(name, rows[stem]["layer_title"])].append(rows[stem])
    features, areas = [], {}
    for (name, layer), chips in sorted(groups.items()):
        area = unary_union([chip_box(r) for r in chips])
        areas[(name, layer)] = area
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "ml-aoi:split": name,
                    "layer": layer,
                    "region": chips[0]["country_region"],
                    "chips": len(chips),
                },
                "geometry": rounded(area),
            }
        )
    # Validation rejects overlapping areas of different splits; shared edges are fine.
    keys = list(areas)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if a[0] != b[0] and areas[a].intersection(areas[b]).area > 0:
                sys.exit(f"split areas overlap: {a} and {b}")
    counts = {
        name: sum(f["properties"]["chips"] for f in features if f["properties"]["ml-aoi:split"] == name)
        for name in SPLIT_NAMES.values()
    }
    print(f"splits: {len(features)} areas, chips per split {counts}")
    return {"type": "FeatureCollection", "features": features}


def mask_polygons(zf: zipfile.ZipFile, folder: str, row: dict[str, str]) -> list[Any]:
    """The chip's water mask as lon/lat polygons."""
    import mercantile
    from PIL import Image
    from rasterio.features import shapes
    from rasterio.transform import from_bounds
    from rasterio.warp import transform_geom
    from shapely.geometry import shape

    mask = np.array(Image.open(io.BytesIO(zf.read(f"{folder}/masks/{row['stem']}.png"))))
    if mask.ndim == 3:
        mask = mask[..., 0]
    water = (mask > 0).astype("uint8")
    if not water.any():
        return []
    b = mercantile.xy_bounds(int(row["tile_x"]), int(row["tile_y"]), int(row["zoom"]))
    transform = from_bounds(b.left, b.bottom, b.right, b.top, water.shape[1], water.shape[0])
    out = []
    for geom, value in shapes(water, mask=water.astype(bool), transform=transform):
        if value == 1:
            out.append(
                shape(transform_geom("EPSG:3857", "EPSG:4326", shape(geom).simplify(SIMPLIFY_M).__geo_interface__))
            )
    return out


def osm_water(area: Any) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """OSM water inside `area`, fetched the way `fair dataset build` fetches sample labels: the raw-data API, filtered
    by the model's fair:osm_tags. Returns the features (matched tags only, clipped to the area), label:properties and
    label:classes."""
    import asyncio
    import os

    from geomltoolkits.downloader import osm
    from shapely.geometry import box, mapping, shape

    from fair.cli import RAW_DATA_API_URL
    from fair.datasets import label_classes_of, model_osm_tags, osm_filters, osm_label_features

    tags = model_osm_tags(json.loads((MODEL_DIR / "stac-item.json").read_text())["properties"])
    aoi = json.dumps(mapping(box(*area.bounds)))
    raw = asyncio.run(
        osm.download_osm_data(
            geojson=aoi,
            api_url=os.environ.get("FAIR_RAW_DATA_API_URL", RAW_DATA_API_URL),
            filters=osm_filters(tags, "polygon"),
            geometry_types=["polygon"],
            use_st_within=False,
        )
    )
    features = []
    for feature in osm_label_features(raw.get("features", []), tags):  # ty:ignore[unresolved-attribute]
        clipped = shape(feature["geometry"]).intersection(area)
        for part in getattr(clipped, "geoms", [clipped]):
            if part.geom_type == "Polygon" and not part.is_empty:
                matched = {k: v for k, v in feature["properties"].items() if k != "tags"}
                features.append({"type": "Feature", "properties": matched, "geometry": rounded(part)})
    if not features:
        sys.exit("OSM has no water matching the model's fair:osm_tags in the example area")
    classes = label_classes_of(features, list(tags))
    return features, [c["name"] for c in classes], classes


def build_example(
    data: Path,
    zip_name: str,
    split: dict[str, Any],
    rows: dict[str, dict[str, str]],
    layer: str,
    imagery: str,
    source: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from shapely.ops import unary_union

    test = set(split["test"])
    chips = [r for stem, r in rows.items() if stem in test and r["layer_title"] == layer]
    if not chips:
        layers = sorted({r["layer_title"] for s, r in rows.items() if s in test})
        sys.exit(f"no test chip on layer {layer!r}; test layers: {layers}")
    zooms = {int(r["zoom"]) for r in chips}
    if len(zooms) != 1:
        sys.exit(f"layer {layer!r} has chips at several zooms {sorted(zooms)}")
    zoom = zooms.pop()
    zf = zipfile.ZipFile(data / zip_name)
    folders = {
        n.rsplit("/masks/", 1)[1]: n.rsplit("/masks/", 1)[0]
        for n in zf.namelist()
        if "/masks/" in n and n.endswith(".png")
    }
    without_mask = [r["stem"] for r in chips if f"{r['stem']}.png" not in folders]
    if without_mask:
        sys.exit(f"{len(without_mask)} chips of layer {layer!r} have no mask in {zip_name}: {without_mask[:10]}")
    area = unary_union(
        [
            tile_box(int(r["tile_x"]), int(r["tile_y"]), zoom) if str(r.get("tile_x", "")).strip() else chip_box(r)
            for r in chips
        ]
    )
    first = chips[0]
    imagery_note = (
        f"OpenAerialMap imagery of {layer} ({first['country_region']}, "
        f"acquired {first['imagery_acquired']}, "
        f"{first['imagery_license']})"
    )
    if source == "osm":
        features, label_properties, label_classes = osm_water(area)
        extra: dict[str, Any] = {"license": "ODbL-1.0"}
        description = (
            f"OpenStreetMap water polygons (ODbL-1.0) over {imagery_note}, inside the dataset's test chips. "
            "The area is in the held-out test split: the base model didn't train on it."
        )
        label_description = "OpenStreetMap natural water polygons matching the model's water class fair:osm_tags."
    else:
        water = unary_union([p for r in chips for p in mask_polygons(zf, folders[f"{r['stem']}.png"], r)])
        parts = list(getattr(water, "geoms", [water])) if not water.is_empty else []
        features = [{"type": "Feature", "properties": {"class": "water"}, "geometry": rounded(p)} for p in parts]
        label_properties, label_classes, extra = ["class"], [{"name": "class", "classes": ["water"]}], {}
        sources = sorted({r["label_source"] for r in chips})
        if any("osm" in s.lower() for s in sources):  # masks drawn from OpenStreetMap keep its licence
            extra = {"license": "ODbL-1.0"}
        description = (
            f"Water polygons over {imagery_note}, from the dataset's water masks ({', '.join(sources)}). "
            "The area is in the held-out test split: the base model didn't train on it."
        )
        label_description = "Natural water polygons from the dataset's per-chip water masks."
    labels = {"type": "FeatureCollection", "features": features}
    example = {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": [
            "https://stac-extensions.github.io/label/v1.0.1/schema.json",
            "https://stac-extensions.github.io/web-map-links/v1.3.0/schema.json",
        ],
        "id": f"{MODEL.replace('_', '-')}-finetune-example",
        "geometry": rounded(area),
        "bbox": [round(v, 7) for v in area.bounds],
        "properties": {
            "title": f"{layer} natural water fine-tune example",
            "description": description,
            "datetime": datetime.now(UTC).strftime("%Y-%m-%dT00:00:00Z"),
            "dataset:zoom": zoom,
            "dataset:labels": len(features),
            "label:description": label_description,
            "label:type": "vector",
            "label:properties": label_properties,
            "label:classes": label_classes,
            "label:tasks": ["segmentation"],
            "label:methods": ["manual"],
            **extra,
        },
        "links": [{"rel": "xyz", "href": imagery, "title": "image"}],
        "assets": {
            "labels": {
                "href": REPO_RAW + "finetune-labels.geojson",
                "type": "application/geo+json",
                "title": "Water labels",
                "roles": ["labels"],
            }
        },
    }
    print(
        f"fine-tune example: {layer}, {len(chips)} chips at zoom {zoom}, "
        f"{len(features)} water polygons ({source} labels)"
    )
    return example, labels


def sample_imagery(override: str | None) -> str:
    if override:
        return override
    path = MODEL_DIR / "sample" / "stac-item.json"
    if not path.is_file():
        sys.exit("no sample/stac-item.json to take the imagery URL from: run build_sample.py first or pass --imagery")
    url = json.loads(path.read_text())["properties"].get("fair:source_imagery")
    if not url:
        sys.exit(f"{path} has no fair:source_imagery; pass --imagery")
    return url


def link_from_item(splits_title: str, example_title: str) -> None:
    """Add (or replace) the splits asset and the fair:finetune-example link in the model's stac-item.json."""
    path = MODEL_DIR / "stac-item.json"
    item = json.loads(path.read_text())
    item["assets"]["splits"] = {
        "href": REPO_RAW + "splits.geojson",
        "type": "application/geo+json",
        "title": splits_title,
        "roles": ["metadata"],
    }
    item["links"] = [link for link in item.get("links", []) if link.get("rel") != "fair:finetune-example"]
    item["links"].append(
        {
            "rel": "fair:finetune-example",
            "href": REPO_RAW + "finetune-example.json",
            "type": "application/geo+json",
            "title": example_title,
        }
    )
    path.write_text(json.dumps(item, indent=2, ensure_ascii=False) + "\n")


def write(path: Path, data: dict[str, Any]) -> None:
    if path.suffix == ".geojson":  # one feature per line keeps big geometry files small and diffable
        lines = ",\n".join(json.dumps(f, separators=(",", ":"), ensure_ascii=False) for f in data["features"])
        path.write_text(f'{{"type":"FeatureCollection","features":[\n{lines}\n]}}\n')
    else:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(MODEL_DIR.parents[1])} ({path.stat().st_size / 1024:.0f} KiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder with the dataset zip and data_dictionary.csv")
    parser.add_argument("--split", type=Path, help="chip_geo_split.csv (default: the one in --data)")
    parser.add_argument("--zip", default="colab_water_strict.zip")
    parser.add_argument("--layer", default=EXAMPLE_LAYER, help="test-split imagery layer for the example")
    parser.add_argument("--imagery", help="imagery tile URL for the example (default: the sample's)")
    parser.add_argument(
        "--labels",
        choices=("masks", "osm"),
        default="masks",
        help="fine-tune example labels: the dataset's own masks (default) or OSM water",
    )
    args = parser.parse_args()

    split = read_split(args.split or args.data / "chip_geo_split.csv")
    rows = match_rows(args.data, [stem for stems in split.values() for stem in stems])
    write(MODEL_DIR / "splits.geojson", build_splits(split, rows))
    example, labels = build_example(
        args.data, args.zip, split, rows, args.layer, sample_imagery(args.imagery), args.labels
    )
    write(MODEL_DIR / "finetune-labels.geojson", labels)
    write(MODEL_DIR / "finetune-example.json", example)
    link_from_item(
        "Water dataset train, validation and test areas, one feature per split and imagery layer",
        example["properties"]["title"],
    )
    print(f"updated {MODEL}/stac-item.json (splits asset, fair:finetune-example link)\nnext: just validate")


if __name__ == "__main__":
    main()
