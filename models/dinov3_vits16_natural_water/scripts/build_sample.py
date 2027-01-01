"""Build the model's sample dataset (sample/) on held-out test imagery, labelled with the dataset's own water masks.

Picks the wettest square of test-split chips (new_split of chip_geo_split.csv) from the --layer
imagery layer, points a temporary copy of the model's
stac-item.json at it (fair:preview centre, zoom and imagery), runs the official `fair dataset build --from-preview`
to download the chips, then (with the default `--labels masks`) replaces its OSM water labels with polygons traced
from the dataset's masks, keeping OSM water on the tiles that have no mask, compares the labels with the masks, and
fills in the sample item's description. `--labels osm` keeps the OSM labels everywhere. Last, it points the model
item's fair:preview at the window, so that the sample sits at the preview.

Run from a fAIr-models checkout, which provides the environment:

    uv run --extra serve --extra bundle python <model folder>/scripts/build_sample.py --data <data folder>

--data holds colab_water_strict.zip (chips/*.png, masks/*.png), data_dictionary.csv and chip_geo_split.csv.
"""

import argparse
import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1]
CHIP = 256
NODATA_SUM = 3  # same rule as data.valid_mask: R + G + B <= 3 is black fill
WET = 0.01  # a chip with more than 1 % water pixels counts as wet
SAMPLE_LAYER = "2017-09-27_petrovskoe"  # the largest test area of new_split; R5 did not train on it
CC_BY_4 = "https://creativecommons.org/licenses/by/4.0/"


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


def read_dataset(
    data: Path, split: Path, zip_name: str, layer: str
) -> tuple[zipfile.ZipFile, dict[str, str], list[dict[str, str]]]:
    """The zip, {stem: zip folder prefix} of its chips, and the data dictionary rows of the layer's test chips."""
    zf = zipfile.ZipFile(data / zip_name)
    prefixes = {}
    for name in zf.namelist():
        if "/chips/" in name and name.endswith(".png"):
            folder, file = name.rsplit("/chips/", 1)
            prefixes[file[:-4]] = folder
    test = match_rows(data, read_split(split)["test"])
    rows = [row for row in test.values() if row["layer_title"] == layer]
    if not rows:
        sys.exit(f"no test chip on layer {layer!r}; test layers: {sorted({r['layer_title'] for r in test.values()})}")
    not_in_zip = [r["stem"] for r in rows if r["stem"] not in prefixes]
    if not_in_zip:
        sys.exit(f"{len(not_in_zip)} chips of layer {layer!r} are not in {zip_name}: {not_in_zip[:10]}")
    return zf, prefixes, rows


def read_png(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    from PIL import Image

    return np.array(Image.open(io.BytesIO(zf.read(name))))


def mask_and_valid(zf: zipfile.ZipFile, prefixes: dict[str, str], stem: str) -> tuple[np.ndarray, np.ndarray]:
    """Boolean water mask of a chip and where the chip has imagery."""
    folder = prefixes[stem]
    mask = read_png(zf, f"{folder}/masks/{stem}.png")
    if mask.ndim == 3:
        mask = mask[..., 0]
    rgb = read_png(zf, f"{folder}/chips/{stem}.png")[..., :3]
    return mask > 0, rgb.astype(np.int32).sum(axis=-1) > NODATA_SUM


def pick_window(
    zf: zipfile.ZipFile, prefixes: dict[str, str], rows: list[dict[str, str]], side: int
) -> tuple[int, int, int, list[dict[str, str]]]:
    """(x0, y0, zoom, rows inside) of the side x side square with the most wet chips, then the most chips, within one
    imagery layer and zoom."""
    groups: dict[tuple[str, int], dict[tuple[int, int], dict[str, str]]] = defaultdict(dict)
    for row in rows:
        groups[(row["oam_layer_id"], int(row["zoom"]))][(int(row["tile_x"]), int(row["tile_y"]))] = row
    wet: dict[str, bool] = {}
    for row in rows:
        mask, valid = mask_and_valid(zf, prefixes, row["stem"])
        wet[row["stem"]] = bool((mask & valid).mean() > WET)
    best: tuple[int, int] = (-1, -1)
    choice: tuple[int, int, int, list[dict[str, str]]] | None = None
    for (_, zoom), tiles in groups.items():
        corners = {(x - dx, y - dy) for x, y in tiles for dx in range(side) for dy in range(side)}
        for x0, y0 in sorted(corners):
            inside = [tiles[(x, y)] for x in range(x0, x0 + side) for y in range(y0, y0 + side) if (x, y) in tiles]
            score = (sum(wet[r["stem"]] for r in inside), len(inside))
            if score > best:
                best, choice = score, (x0, y0, zoom, inside)
    assert choice is not None
    print(
        f"window: {side}x{side} tiles at x {choice[0]}, y {choice[1]}, zoom {choice[2]}: "
        f"{best[1]} chips with masks, {best[0]} of them wet"
    )
    return choice


def is_image(blob: bytes) -> bool:
    return blob[:8] == b"\x89PNG\r\n\x1a\n" or blob[:3] == b"\xff\xd8\xff" or blob[8:12] == b"WEBP"


def fetch(url: str) -> bytes | None:
    """The body of `url`, or None after printing why it could not be downloaded, so the next candidate is tried."""
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "fair-sample-builder"}), timeout=30
        ) as r:
            return r.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"could not download {url}: {exc}", file=sys.stderr)
        return None


def resolve_tms(layer_id: str, x: int, y: int, zoom: int, override: str | None) -> str:
    """The OpenAerialMap TMS template of a layer, checked by downloading one tile of the window."""
    candidates = [override] if override else []
    if not override:
        meta = fetch(f"https://api.openaerialmap.org/meta/{layer_id}")
        if meta:
            found: list[str] = []

            def walk(value: Any) -> None:
                if isinstance(value, str) and "{z}" in value and value.startswith("http"):
                    found.append(value)
                elif isinstance(value, dict):
                    for v in value.values():
                        walk(v)
                elif isinstance(value, list):
                    for v in value:
                        walk(v)

            walk(json.loads(meta))
            candidates += found
        # OAM's usual layout: tiles.openaerialmap.org/<layer id>/0/<image id>/..., the image id being the layer id + 1
        candidates.append(
            f"https://tiles.openaerialmap.org/{layer_id}/0/{int(layer_id, 16) + 1:024x}/{{z}}/{{x}}/{{y}}"
        )
    for url in dict.fromkeys(candidates):
        blob = fetch(url.format(z=zoom, x=x, y=y))
        if blob and is_image(blob):
            print(f"imagery: {url}")
            return url
    sys.exit(
        f"no working tile URL for OAM layer {layer_id} (tried {list(dict.fromkeys(candidates))}); "
        "find it on map.openaerialmap.org and pass --tms"
    )


def preview_item(x0: int, y0: int, zoom: int, side: int, tms: str, row: dict[str, str]) -> dict[str, Any]:
    """The model item with fair:preview pointed at the window: its centre tile is (x0 + side // 2, y0 + side // 2),
    as fair's preview_sample counts it."""
    import mercantile

    item = json.loads((MODEL_DIR / "stac-item.json").read_text())
    b = mercantile.bounds(x0 + side // 2, y0 + side // 2, zoom)
    preview = item["properties"]["fair:preview"]
    preview["center"] = [(b.west + b.east) / 2, (b.south + b.north) / 2]
    z = preview["zoom"]
    z.update(recommended=zoom, min=min(int(z["min"]), zoom), max=max(int(z["max"]), zoom))
    preview["imagery"] = {
        "url": tms,
        "type": "tms",
        "name": f"OpenAerialMap - {row['layer_title']}",
        "attribution": "OpenAerialMap",
    }
    return item


def clear(out: Path, force: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    existing = [p for p in out.iterdir() if p.name != ".gitkeep"]
    if existing and not force:
        sys.exit(f"{out} is not empty ({[p.name for p in existing]}); pass --force to replace it")
    for p in existing:
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def flatten_alpha(chips_dir: Path) -> None:
    """Rewrite RGBA chips as RGB, black where alpha is 0. Tiles at the edge of an OAM image come back RGBA while the
    rest are RGB, and fair's pack_sample needs one band count. Black is nodata to the model (data.valid_mask)."""
    import rasterio

    for path in sorted(chips_dir.glob("*.tif")):
        with rasterio.open(path) as src:
            if src.count != 4:
                continue
            pixels, profile = src.read(), src.profile
        rgb = np.where(pixels[3] == 0, 0, pixels[:3]).astype(pixels.dtype)
        if profile.get("crs") is None:
            sys.exit(f"{path.name} is not georeferenced")
        profile.update(count=3)
        profile.pop("photometric", None)
        # The downloader keeps some chips' georeference in a .aux.xml sidecar, which GDAL reads before the file's own
        # tags; the rewritten chip carries it inside, so its stale sidecar goes. Other chips keep theirs.
        Path(f"{path}.aux.xml").unlink(missing_ok=True)
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(rgb)
        print(f"flattened RGBA -> RGB: {path.name} ({100 * float((pixels[3] == 0).mean()):.1f} % no imagery)")


def pack(out: Path) -> None:
    """Pack the draft fair dataset build left behind: flatten RGBA chips, then fair's own pack_sample."""
    from fair.sample import pack_sample

    draft = out / "stac-item.json"
    if not draft.is_file():
        sys.exit(f"no draft {draft}: run without --pack-only to download first")
    item = json.loads(draft.read_text())
    chips = [out / a["href"] for k, a in item["assets"].items() if k != "labels" and (out / a["href"]).is_dir()]
    if not chips:
        sys.exit(f"{draft} names no chip folder: is the sample already packed? (rerun with --force to rebuild)")
    for chips_dir in chips:
        flatten_alpha(chips_dir)
    pack_sample(draft)
    print(f"packed {out}")


def check_labels(
    out: Path, zf: zipfile.ZipFile, prefixes: dict[str, str], inside: list[dict[str, str]], report: Path
) -> None:
    """IoU of the sample's labels with the dataset's masks, per chip and over all their valid pixels."""
    import geopandas as gpd
    import mercantile
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    from shapely.geometry import box

    labels = gpd.read_parquet(out / "labels.parquet").to_crs(3857)
    rows_out, inter_all, union_all = [], 0, 0
    for row in sorted(inside, key=lambda r: (int(r["tile_y"]), int(r["tile_x"]))):
        x, y, z = int(row["tile_x"]), int(row["tile_y"]), int(row["zoom"])
        b = mercantile.xy_bounds(x, y, z)
        near = labels[labels.intersects(box(b.left, b.bottom, b.right, b.top))]
        osm = (
            rasterize(
                ((g, 1) for g in near.geometry),
                out_shape=(CHIP, CHIP),
                transform=from_bounds(b.left, b.bottom, b.right, b.top, CHIP, CHIP),
                dtype="uint8",
            ).astype(bool)
            if len(near)
            else np.zeros((CHIP, CHIP), bool)
        )
        mask, valid = mask_and_valid(zf, prefixes, row["stem"])
        inter, union = int((osm & mask & valid).sum()), int(((osm | mask) & valid).sum())
        inter_all, union_all = inter_all + inter, union_all + union
        iou = inter / union if union else 1.0  # both say no water: full agreement
        rows_out.append(
            {
                "chip": row["stem"],
                "label_source": row["label_source"],
                "mask_water_pct": round(100 * float((mask & valid).mean()), 1),
                "osm_water_pct": round(100 * float((osm & valid).mean()), 1),
                "iou": round(iou, 3),
            }
        )
    report.parent.mkdir(parents=True, exist_ok=True)
    with open(report, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    print("\nsample labels vs dataset masks (chips with masks):")
    print(f"  {'chip':32} {'source':10} {'mask %':>7} {'label %':>7} {'IoU':>6}")
    for r in rows_out:
        print(f"  {r['chip']:32} {r['label_source']:10} {r['mask_water_pct']:7} {r['osm_water_pct']:7} {r['iou']:6}")
    for source in sorted({r["label_source"] for r in rows_out}):
        ious = [r["iou"] for r in rows_out if r["label_source"] == source]
        print(f"  mean IoU, {source}: {np.mean(ious):.3f} over {len(ious)} chips")
    print(f"  overall pixel IoU: {inter_all / union_all if union_all else 1.0:.3f}   (report: {report})")


def mask_labels(
    out: Path,
    zf: zipfile.ZipFile,
    prefixes: dict[str, str],
    inside: list[dict[str, str]],
    window: tuple[int, int, int, int],
) -> None:
    """Replace the sample's labels.parquet with the dataset's water masks as EPSG:4326 polygons, merged across chips.
    Tiles of `window` (x0, y0, zoom, side) without a mask keep the OSM water the build downloaded.

    Each mask is placed on its own tile (tile_x, tile_y, zoom), the same grid the downloaded chips use."""
    import geopandas as gpd
    import mercantile
    from rasterio.features import shapes
    from rasterio.transform import from_bounds
    from shapely import make_valid
    from shapely.geometry import box, shape
    from shapely.ops import unary_union

    from fair.bundle import write_labels_parquet

    polygons = []
    for row in inside:
        b = mercantile.xy_bounds(int(row["tile_x"]), int(row["tile_y"]), int(row["zoom"]))
        mask, _ = mask_and_valid(zf, prefixes, row["stem"])
        if mask.shape != (CHIP, CHIP):
            sys.exit(f"{row['stem']}: mask is {mask.shape}, expected {(CHIP, CHIP)}")
        transform = from_bounds(b.left, b.bottom, b.right, b.top, CHIP, CHIP)
        polygons += [shape(g) for g, _ in shapes(mask.astype("uint8"), mask=mask, transform=transform)]
    x0, y0, zoom, side = window
    masked = {(int(r["tile_x"]), int(r["tile_y"])) for r in inside}
    unmasked = [
        mercantile.xy_bounds(x, y, zoom)
        for x in range(x0, x0 + side)
        for y in range(y0, y0 + side)
        if (x, y) not in masked
    ]
    osm = unary_union([make_valid(g) for g in gpd.read_parquet(out / "labels.parquet").to_crs(3857).geometry])
    osm_part = osm.intersection(unary_union([box(b.left, b.bottom, b.right, b.top) for b in unmasked]))
    polygons.append(osm_part)
    merged = gpd.GeoSeries([unary_union(polygons)] if polygons else [], crs=3857)
    merged = merged.explode(index_parts=False).to_crs(4326)
    properties = {"natural": "water"}
    features = [
        {"type": "Feature", "geometry": g.__geo_interface__, "properties": properties}
        for g in merged
        if g.geom_type == "Polygon" and not g.is_empty
    ]
    write_labels_parquet(features, ["natural"], out / "labels.parquet")
    print(f"labels: {len(features)} water polygons, from masks on {len(inside)} chips and OSM on {len(unmasked)}")


def describe(out: Path, side: int, zoom: int, row: dict[str, str], labels: str) -> None:
    """Fill in the sample item's description, label description and imagery licence link."""
    path = out / "stac-item.json"
    item = json.loads(path.read_text())
    p = item["properties"]
    source = (
        "water polygons from the dataset masks and, on tiles without one, OSM" if labels == "masks" else "OSM water"
    )
    p["description"] = (
        f"Sample data for the dinov3_vits16_natural_water pipeline: {side} x {side} zoom {zoom} tiles of OpenAerialMap "
        f"imagery ({row['layer_title']}, {row['country_region']}, acquired {row['imagery_acquired']}, "
        f"{float(row['layer_gsd_m']):.2f} m, {row['imagery_license']}) with "
        f"{source}. "
        "The area is in the model's held-out test split, so the model never trained on it."
    )
    p["label:description"] = (
        "Water polygons traced from the dataset's water masks; OpenStreetMap water on tiles without a mask."
        if labels == "masks"
        else "OSM natural water polygons (natural=water and the water=* types of the model's water class)."
    )
    if labels == "masks":  # mask_labels writes one property
        p["label:properties"] = ["natural"]
        p["label:classes"] = [{"name": "natural", "classes": ["water"]}]
    if row["imagery_license"] == "CC-BY-4.0":
        item.setdefault("links", []).append(
            {"rel": "license", "href": CC_BY_4, "type": "text/html", "title": "Imagery: CC-BY-4.0, OpenAerialMap"}
        )
    path.write_text(json.dumps(item, indent=2) + "\n")


def set_preview(item: dict[str, Any], zoom: int, side: int) -> None:
    """Copy the fair:preview of `preview_item` to the model's stac-item.json."""
    path = MODEL_DIR / "stac-item.json"
    model = json.loads(path.read_text())
    model["properties"]["fair:preview"] = item["properties"]["fair:preview"]
    path.write_text(json.dumps(model, indent=2, ensure_ascii=False) + "\n")
    print(f"updated {path}: fair:preview at the {side} x {side} window, zoom {zoom}; check its `place`")


def summary(out: Path) -> None:
    import rasterio

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    with rasterio.open(out / "image.tif") as src:
        chips = (src.width // CHIP) * (src.height // CHIP)
        black = float((src.read([1, 2, 3]).astype(np.int32).sum(axis=0) <= NODATA_SUM).mean())
    ok = size < 5 * 2**20 and chips >= 25
    print(f"\nsample: {chips} chips, {size / 2**20:.2f} MiB -> {'OK' if ok else 'FAILS'} (needs >= 25 chips, < 5 MiB)")
    print(f"no-imagery (black) pixels: {100 * black:.1f} % of the sample")
    print("next: just validate")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder with the dataset zip and data_dictionary.csv")
    parser.add_argument("--split", type=Path, help="chip_geo_split.csv (default: the one in --data)")
    parser.add_argument("--layer", default=SAMPLE_LAYER, help="test-split imagery layer of the sample")
    parser.add_argument("--zip", default="colab_water_strict.zip", help="dataset zip name inside --data")
    parser.add_argument("--tiles", type=int, default=6, help="side of the tile square (6 -> 36 chips)")
    parser.add_argument(
        "--labels",
        choices=["masks", "osm"],
        default="masks",
        help="masks: the dataset's water masks (default); osm: the OSM water fair downloads",
    )
    parser.add_argument("--tms", help="imagery tile URL template, if the OAM lookup fails")
    parser.add_argument("--out", type=Path, default=MODEL_DIR / "sample")
    parser.add_argument(
        "--report", type=Path, default=Path("logs") / f"sample_label_check_{datetime.now():%F_%H%M%S}.csv"
    )
    parser.add_argument("--force", action="store_true", help="replace an existing sample")
    parser.add_argument(
        "--pack-only",
        action="store_true",
        help="skip the download: pack the chips and draft an earlier run left in --out",
    )
    args = parser.parse_args()

    zf, prefixes, rows = read_dataset(args.data, args.split or args.data / "chip_geo_split.csv", args.zip, args.layer)
    x0, y0, zoom, inside = pick_window(zf, prefixes, rows, args.tiles)
    first = inside[0]
    if args.pack_only:
        pack(args.out)
    else:
        tms = resolve_tms(first["oam_layer_id"], int(first["tile_x"]), int(first["tile_y"]), zoom, args.tms)
        preview = preview_item(x0, y0, zoom, args.tiles, tms, first)
        clear(args.out, args.force)
        with tempfile.TemporaryDirectory() as tmp:
            item_path = Path(tmp) / "stac-item.json"
            item_path.write_text(json.dumps(preview, indent=2))
            cmd = [
                sys.executable,
                "-m",
                "fair.cli",
                "dataset",
                "build",
                "--from-preview",
                str(item_path),
                "--tiles",
                str(args.tiles),
                "--out",
                str(args.out),
            ]
            print("running:", " ".join(cmd))
            result = subprocess.run(cmd)
        if not (args.out / "image.tif").is_file():
            # The build downloads, writes a draft and packs; packing fails on mixed RGB / RGBA chips, so finish it here.
            print(f"fair dataset build exited {result.returncode} before packing; packing here")
            pack(args.out)

    if args.labels == "masks":
        mask_labels(args.out, zf, prefixes, inside, (x0, y0, zoom, args.tiles))
    check_labels(args.out, zf, prefixes, inside, args.report)
    describe(args.out, args.tiles, zoom, first, args.labels)
    if not args.pack_only:
        set_preview(preview, zoom, args.tiles)
    summary(args.out)


if __name__ == "__main__":
    main()
