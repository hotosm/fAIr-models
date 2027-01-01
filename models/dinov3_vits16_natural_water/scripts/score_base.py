"""Score the published base model on the dataset's test chips, with the metrics `evaluate_model` reports.

Prints the scores of the checkpoint in stac-item.json at the default inference parameters; --write also stores them as
its fair:metrics. The labels are the dataset's own masks. Needs torch and dinov3, so run it in the model's image:

    docker run --rm -v <data folder>:/data:ro -v <model folder>:/app/models/dinov3_vits16_natural_water \\
        ghcr.io/hotosm/fair-models/dinov3_vits16_natural_water:latest \\
        -m models.dinov3_vits16_natural_water.scripts.score_base --data /data --write

--data holds colab_water_strict.zip and chip_geo_split.csv.
"""

import argparse
import csv
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile

from fair.utils.data import resolve_path
from models.dinov3_vits16_natural_water import data, net, train
from models.dinov3_vits16_natural_water.predict import DEFAULT_PARAMS

ITEM = Path(__file__).resolve().parents[1] / "stac-item.json"
DATASET = "colab_water_strict"


def read_png(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    """A PNG of the dataset zip as (bands, height, width)."""
    with MemoryFile(archive.read(name)) as memory, memory.open() as src:
        return src.read()


def test_samples(folder: Path) -> list[train.Sample]:
    with open(folder / "chip_geo_split.csv", newline="") as f:
        stems = [row["stem"] for row in csv.DictReader(f) if row["new_split"] == "test"]
    samples = []
    with zipfile.ZipFile(folder / f"{DATASET}.zip") as archive:
        for stem in stems:
            rgb = np.ascontiguousarray(np.moveaxis(read_png(archive, f"{DATASET}/chips/{stem}.png")[:3], 0, -1))
            mask = read_png(archive, f"{DATASET}/masks/{stem}.png")[0] > 0
            samples.append(train.Sample(stem, rgb, mask, data.valid_mask(rgb)))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder with the dataset zip and chip_geo_split.csv")
    parser.add_argument("--write", action="store_true", help="store the scores as fair:metrics in stac-item.json")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)  # the dataset's PNG chips have no CRS

    item = json.loads(ITEM.read_text())
    published = item["properties"]["fair:metrics"]
    samples = test_samples(args.data)
    model = net.load(resolve_path(item["assets"]["checkpoint"]["href"]), train.device())
    scores = train.evaluate(
        model, samples, float(DEFAULT_PARAMS["confidence_threshold"]), int(DEFAULT_PARAMS["min_area_px"])
    )
    print(f"{len(samples)} test chips")
    for key, value in scores.items():
        print(f"  {key:18} {value:.4f}   (stac-item.json: {published.get(key, 'missing')})")
    if args.write:
        item["properties"]["fair:metrics"] = {key: round(value, 4) for key, value in scores.items()}
        ITEM.write_text(json.dumps(item, indent=2, ensure_ascii=False) + "\n")
        print(f"updated {ITEM}")


if __name__ == "__main__":
    main()
