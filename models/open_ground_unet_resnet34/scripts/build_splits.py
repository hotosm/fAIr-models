"""Export source-area geometry without distributing imagery or annotation records."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import rasterio
from pyproj import Transformer
from shapely import segmentize, transform, union_all
from shapely.geometry import Polygon, mapping


def build(oem_manifest, nepal_manifest, data_root, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output path")
    with Path(oem_manifest).open(newline="", encoding="utf-8-sig") as stream:
        records = [("OpenEarthMap", "pretraining", row) for row in csv.DictReader(stream)]
    sources = json.loads(Path(nepal_manifest).read_text(encoding="utf-8"))["sources"]
    records += [("NAXA", "fine-tuning", row) for row in sources]
    areas = defaultdict(list)
    for dataset, stage, row in records:
        split = {"train": "train", "val": "validate", "test": "test"}[row["split"]]
        with rasterio.open(Path(data_root) / row["image"]) as source:
            if source.crs is None:
                raise ValueError("Every source raster must have a CRS")
            corners = [
                source.transform @ xy
                for xy in ((0, 0), (source.width, 0), (source.width, source.height), (0, source.height))
            ]
            footprint = Polygon(corners)
            step = max(footprint.bounds[2] - footprint.bounds[0], footprint.bounds[3] - footprint.bounds[1]) / 16
            forward = Transformer.from_crs(source.crs, 4326, always_xy=True).transform
            geometry = transform(segmentize(footprint, step), forward, interleaved=False)
            areas[(dataset, stage, split)].append(geometry)
    features = [
        {
            "type": "Feature",
            "geometry": mapping(union_all(geometries)),
            "properties": {"ml-aoi:split": split, "dataset": dataset, "stage": stage, "scene_count": len(geometries)},
        }
        for (dataset, stage, split), geometries in sorted(areas.items())
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return features


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oem-manifest", required=True)
    parser.add_argument("--nepal-manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = build(args.oem_manifest, args.nepal_manifest, args.data_root, args.out)
    print(f"Wrote {len(result)} source/split geometries; no imagery, labels, or source filenames")
