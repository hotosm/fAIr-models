import copy
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pystac

from fair.bundle import LABELS_LAYER
from fair.stac.constants import (
    BASE_MODEL_EXTENSIONS,
    COG_MEDIA_TYPE,
    CONTAINER_REGISTRIES,
    DATACUBE_SCHEMA,
    DATASET_EXTENSIONS,
    LOCAL_MODEL_EXTENSIONS,
    OCI_IMAGE_INDEX_TYPE,
    PARQUET_MEDIA_TYPE,
    PMTILES_MEDIA_TYPE,
    SCIENTIFIC_SCHEMA,
    TABLE_SCHEMA,
    TILED_ASSETS_SCHEMA,
    WEB_MAP_LINKS_SCHEMA,
)
from fair.stac.inputs import imagery_item_href, input_chips_asset, input_imagery_title
from fair.stac.location import coverage_from_bbox, place_from_center
from fair.stac.validators import GEOMETRY_GEOJSON_TYPES
from fair.stac.versioning import add_version_links


@dataclass
class DatasetItemParams:
    label_type: Literal["vector", "raster"]
    label_tasks: list[str]
    label_classes: list[dict[str, Any]]
    keywords: list[str]
    chips_hrefs: dict[str, str]
    labels_href: str
    title: str
    description: str
    user_id: str
    providers: list[dict[str, Any]]
    item_id: str | None = None
    download_href: str | None = None
    thumbnail_href: str | None = None
    source_imagery: str | None = None
    chip_count: int | None = None
    geometry: dict[str, Any] | None = None
    bbox: list[float] | None = None
    version: str = "1"
    deprecated: bool = False
    license_id: str | None = None
    label_properties: list[str] | None = None
    label_description: str | None = None
    label_methods: list[str] | None = None
    imagery_hrefs: dict[str, str] | None = None
    self_href: str | None = None
    predecessor_version_href: str | None = None
    geometry_types: list[Literal["point", "line", "polygon"]] | None = None
    bundle_hrefs: dict[str, str] | None = None
    label_count: int | None = None
    chip_size: int | None = None
    neighbour_rings: int | None = None
    negative_sample_percent: int | None = None
    labels_outside_imagery: int | None = None
    label_overviews: list[dict[str, Any]] | None = None
    page_url: str | None = None


CheckpointArtifactType = Literal[
    "torch.save",
    "torch.jit.save",
    "torch.export.save",
    "pickle",
    "tf.keras.Model.save",
    "tf.keras.Model.save_weights",
    "tf.keras.Model.export",
]


@dataclass
class BaseModelItemParams:
    item_id: str
    geometry: dict[str, Any]
    mlm_name: str
    mlm_architecture: str
    mlm_tasks: list[str]
    mlm_framework: str
    mlm_framework_version: str
    mlm_input: list[dict[str, Any]]
    mlm_output: list[dict[str, Any]]
    mlm_hyperparameters: dict[str, Any]
    keywords: list[str]
    checkpoint_href: str
    checkpoint_artifact_type: CheckpointArtifactType
    mlm_pretrained: bool
    mlm_pretrained_source: str | None
    source_code_href: str
    source_code_entrypoint: str
    training_runtime_href: str
    inference_runtime_href: str
    title: str
    description: str
    fair_metrics_spec: list[dict[str, Any]]
    providers: list[dict[str, Any]]
    onnx_href: str
    readme_href: str = ""


_SOURCE_CODE_EXTENSIONS = {
    ".py": "text/x-python",
    ".js": "text/javascript",
}


def _infer_source_code_media_type(href: str) -> str:
    lower = href.lower()
    for ext, mime in _SOURCE_CODE_EXTENSIONS.items():
        if lower.endswith(ext):
            return mime
    if any(host in lower for host in ("github.com", "gitlab.com", "bitbucket.org")):
        return "text/html"
    return "text/plain"


def _infer_runtime_media_type(href: str) -> str:
    lower = href.lower()
    if any(r in lower for r in CONTAINER_REGISTRIES):
        return OCI_IMAGE_INDEX_TYPE
    if "dockerfile" in lower:
        return "text/x-dockerfile"
    return "text/plain"


def _bbox_from_coords(coords: list[list[float]]) -> list[float]:
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return [min(lons), min(lats), max(lons), max(lats)]


def _bbox_from_geometry(geometry: dict[str, Any]) -> list[float]:
    return _bbox_from_coords(_flatten_coords(geometry["coordinates"]))


def _flatten_coords(coords: Any) -> list[list[float]]:
    if isinstance(coords[0], (int, float)):
        return [coords]
    result: list[list[float]] = []
    for c in coords:
        result.extend(_flatten_coords(c))
    return result


def geometry_and_bbox_from_geojson(labels_href: str) -> tuple[dict[str, Any], list[float]]:
    labels_path = Path(labels_href)
    if labels_path.is_dir():
        geojson_files = sorted(labels_path.rglob("*.geojson"))
        if not geojson_files:
            msg = f"No .geojson files found in {labels_href}"
            raise ValueError(msg)
        all_coords: list[list[float]] = []
        for gf in geojson_files:
            all_coords.extend(_extract_coords_from_file(gf))
    else:
        all_coords = _extract_coords_from_file(labels_path)

    if not all_coords:
        msg = f"No coordinates found in {labels_href}"
        raise ValueError(msg)

    west, south, east, north = _bbox_from_coords(all_coords)
    geometry = {
        "type": "Polygon",
        "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
    }
    return geometry, [west, south, east, north]


def _extract_coords_from_file(path: Path) -> list[list[float]]:
    with open(path, encoding="utf-8") as f:
        geojson: Any = json.load(f)

    coords: list[list[float]] = []
    features: Any = geojson.get("features", [])
    if features:
        for feat in features:
            coords.extend(_flatten_coords(feat["geometry"]["coordinates"]))
    elif "coordinates" in geojson:
        coords.extend(_flatten_coords(geojson["coordinates"]))
    return coords


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "-", text.lower().strip()).strip("-")


def _validate_providers(providers: list[dict[str, Any]]) -> None:
    if not providers:
        msg = "providers is required and must be a non-empty list of STAC Provider objects"
        raise ValueError(msg)
    for entry in providers:
        if not isinstance(entry, dict) or not entry.get("name") or not entry.get("roles"):
            msg = "each provider must be a dict with non-empty 'name' and 'roles'"
            raise ValueError(msg)


def _raster_bands_from_model_input(mlm_input: list[dict[str, Any]]) -> list[dict[str, str]] | None:
    seen: set[str] = set()
    bands: list[dict[str, str]] = []
    for model_input in mlm_input:
        for band in model_input.get("bands", []):
            name = band if isinstance(band, str) else band.get("name")
            if not name or name in seen:
                continue
            seen.add(name)
            bands.append({"name": name})
    return bands or None


_BUNDLE_ASSETS: dict[str, tuple[str, list[str], str]] = {
    "labels_parquet": (PARQUET_MEDIA_TYPE, ["labels"], "Labels (GeoParquet)"),
    "tiles_parquet": (PARQUET_MEDIA_TYPE, ["metadata"], "Tile index (GeoParquet)"),
    "imagery": (COG_MEDIA_TYPE, ["data"], "Imagery (GeoTIFF)"),
    "imagery_pmtiles": (PMTILES_MEDIA_TYPE, ["data"], "Imagery (PMTiles)"),
    "labels_pmtiles": (PMTILES_MEDIA_TYPE, ["labels", "overview"], "Labels (PMTiles)"),
    "thumbnail": ("image/webp", ["thumbnail"], "Thumbnail"),
}


def add_bundle_links(item: pystac.Item) -> None:
    """Link the bundle's PMTiles assets as Web Map Links, at their final hrefs."""
    for key, asset in item.assets.items():
        if asset.media_type != PMTILES_MEDIA_TYPE:
            continue
        # No link type: stac-pydantic 3.1 (stac-fastapi-pgstac 5.0.2) limits Link.type to its MimeTypes enum.
        link = pystac.Link(rel="pmtiles", target=asset.href, title=asset.title)
        if key == "labels_pmtiles":
            link.extra_fields["pmtiles:layers"] = [LABELS_LAYER]
        item.add_link(link)
    if any(link.rel == "pmtiles" for link in item.links) and WEB_MAP_LINKS_SCHEMA not in item.stac_extensions:
        item.stac_extensions = [*item.stac_extensions, WEB_MAP_LINKS_SCHEMA]


_WEB_MERCATOR_HALF_WIDTH_M = 20037508.342789244
_OGC_STANDARD_PIXEL_M = 0.00028
# A dataset wider than this holds several places, so its centre names none of them.
MAX_PLACE_DEGREES = 0.25
_CHIPS_TILE_MATRIX_SET = "fAIrChips"


def _add_chips_tile_grid(
    item: pystac.Item, chips_hrefs: dict[str, str], chip_size: int, zoom: int, name_template: str
) -> None:
    pixel_m = 2 * _WEB_MERCATOR_HALF_WIDTH_M / (2**zoom * chip_size)
    item.properties["tiles:tile_matrix_set"] = {
        "type": "TileMatrixSetType",
        "identifier": _CHIPS_TILE_MATRIX_SET,
        "supportedCRS": "http://www.opengis.net/def/crs/EPSG/0/3857",
        "tileMatrix": [
            {
                "type": "TileMatrixType",
                "identifier": str(zoom),
                "scaleDenominator": pixel_m / _OGC_STANDARD_PIXEL_M,
                "topLeftCorner": [-_WEB_MERCATOR_HALF_WIDTH_M, _WEB_MERCATOR_HALF_WIDTH_M],
                "tileWidth": chip_size,
                "tileHeight": chip_size,
                "matrixWidth": 2**zoom,
                "matrixHeight": 2**zoom,
            }
        ],
    }
    item.extra_fields["asset_templates"] = {
        input_chips_asset(name): {
            "href": f"{href.rstrip('/')}/{name_template}",
            "roles": ["data"],
            "title": f"Chip for input {name}",
        }
        for name, href in chips_hrefs.items()
    }
    item.stac_extensions.append(TILED_ASSETS_SCHEMA)


def add_citation(item: pystac.Item, year: int, title: str, page_url: str) -> None:
    """Set `sci:citation`, with the item's first provider as the author."""
    author = item.properties["providers"][0]["name"]
    item.properties["sci:citation"] = f"{author} ({year}). {title}. fAIr. {page_url}"
    item.stac_extensions.append(SCIENTIFIC_SCHEMA)


def add_imagery_item_links(item: pystac.Item, imagery_hrefs: dict[str, str]) -> None:
    """Link the STAC item of each input's imagery, when it comes from OpenAerialMap."""
    for input_name, href in imagery_hrefs.items():
        if item_href := imagery_item_href(href):
            item.add_link(pystac.Link(rel="derived_from", target=item_href, title=input_imagery_title(input_name)))


def build_dataset_item(
    label_type: Literal["vector", "raster"],
    label_tasks: list[str],
    label_classes: list[dict[str, Any]],
    keywords: list[str],
    chips_hrefs: dict[str, str],
    labels_href: str,
    title: str,
    description: str,
    user_id: str,
    providers: list[dict[str, Any]],
    item_id: str | None = None,
    download_href: str | None = None,
    thumbnail_href: str | None = None,
    source_imagery: str | None = None,
    chip_count: int | None = None,
    geometry: dict[str, Any] | None = None,
    bbox: list[float] | None = None,
    version: str = "1",
    deprecated: bool = False,
    license_id: str | None = None,
    label_properties: list[str] | None = None,
    label_description: str | None = None,
    label_methods: list[str] | None = None,
    imagery_hrefs: dict[str, str] | None = None,
    self_href: str | None = None,
    predecessor_version_href: str | None = None,
    geometry_types: list[Literal["point", "line", "polygon"]] | None = None,
    bundle_hrefs: dict[str, str] | None = None,
    gsd: float | None = None,
    label_count: int | None = None,
    chip_size: int | None = None,
    chips_zoom: int | None = None,
    chip_name_template: str | None = None,
    neighbour_rings: int | None = None,
    negative_sample_percent: int | None = None,
    labels_outside_imagery: int | None = None,
    label_overviews: list[dict[str, Any]] | None = None,
    page_url: str | None = None,
) -> pystac.Item:
    _validate_providers(providers)
    if not chips_hrefs:
        raise ValueError("chips_hrefs needs the chips of at least one input")

    if geometry is None or bbox is None:
        labels_path = Path(labels_href)
        if labels_path.is_dir() or labels_path.suffix.lower() == ".geojson":
            geometry, bbox = geometry_and_bbox_from_geojson(labels_href)
        else:
            msg = "geometry and bbox are required when labels are not GeoJSON"
            raise ValueError(msg)

    resolved_id = item_id if item_id is not None else _slugify(title)

    if label_type == "vector" and not label_properties:
        # https://github.com/stac-extensions/label#class-object: each class `name` is a feature property.
        label_properties = [cls["name"] for cls in label_classes]
        if not label_properties:
            raise ValueError("vector labels need label_classes naming the feature properties that hold the classes")

    if geometry_types is not None:
        keywords = [k for k in keywords if k not in GEOMETRY_GEOJSON_TYPES] + geometry_types

    properties: dict[str, Any] = {
        "title": title,
        "description": description,
        "label:type": label_type,
        "label:tasks": label_tasks,
        "label:classes": label_classes,
        "label:properties": label_properties,
        "keywords": keywords,
        "fair:user_id": user_id,
        "version": version,
        "deprecated": deprecated,
        "providers": providers,
    }
    west, south, east, north = bbox
    if max(east - west, north - south) <= MAX_PLACE_DEGREES:
        properties["fair:location"] = place_from_center((west + east) / 2, (south + north) / 2)
    if chip_count is not None:
        properties["fair:chip_count"] = chip_count
    if gsd is not None:
        properties["gsd"] = gsd
    if source_imagery is not None:
        properties["fair:source_imagery"] = source_imagery
    if neighbour_rings is not None:
        properties["fair:neighbour_rings"] = neighbour_rings
    if negative_sample_percent is not None:
        properties["fair:negative_sample_percent"] = negative_sample_percent
    if labels_outside_imagery is not None:
        properties["fair:labels_outside_imagery"] = labels_outside_imagery
    if license_id is not None:
        properties["license"] = license_id
    properties["label:description"] = label_description if label_description is not None else description
    if label_methods is not None:
        properties["label:methods"] = label_methods

    now = datetime.now(UTC)
    now_str = now.isoformat()
    properties["created"] = now_str
    properties["updated"] = now_str
    if label_overviews:
        properties["label:overviews"] = label_overviews

    item = pystac.Item(
        id=resolved_id,
        geometry=geometry,
        bbox=bbox,
        datetime=now,
        properties=properties,
        stac_extensions=list(DATASET_EXTENSIONS),
    )
    if page_url is not None:
        add_citation(item, now.year, f"{title}, version {version}", page_url)
    if chip_size is not None and chips_zoom is not None and chip_name_template is not None:
        _add_chips_tile_grid(item, chips_hrefs, chip_size, chips_zoom, chip_name_template)

    for input_name, href in (imagery_hrefs or {}).items():
        item.add_link(pystac.Link(rel="source", target=href, title=input_imagery_title(input_name)))
    add_imagery_item_links(item, imagery_hrefs or {})

    for input_name, href in chips_hrefs.items():
        item.add_asset(
            input_chips_asset(input_name),
            pystac.Asset(
                href=href,
                media_type="image/tiff; application=geotiff",
                roles=["data"],
                title=f"Chips for input {input_name}",
            ),
        )
    item.add_asset(
        "labels",
        pystac.Asset(
            href=labels_href,
            media_type="application/geo+json",
            roles=["labels"],
            title="Training labels",
        ),
    )
    for key, href in (bundle_hrefs or {}).items():
        base = next((name for name in ("imagery_pmtiles", "imagery") if key.startswith(name)), key)
        media_type, roles, asset_title = _BUNDLE_ASSETS[base]
        if key != base:
            asset_title = f"{asset_title}, input {key.removeprefix(f'{base}_')}"
        item.add_asset(key, pystac.Asset(href=href, media_type=media_type, roles=roles, title=asset_title))
    if label_count is not None and "labels_parquet" in item.assets:
        item.assets["labels_parquet"].extra_fields["table:row_count"] = label_count
        item.stac_extensions.append(TABLE_SCHEMA)
    if download_href:
        item.add_asset(
            "download",
            pystac.Asset(
                href=download_href,
                media_type="application/zip",
                roles=["data", "archive"],
                title="Full dataset archive",
            ),
        )

    if thumbnail_href:
        item.add_asset(
            "thumbnail",
            pystac.Asset(
                href=thumbnail_href,
                media_type="image/png",
                roles=["thumbnail"],
                title="Dataset thumbnail",
            ),
        )

    add_version_links(item, self_href, predecessor_version_href)

    return item


def build_base_model_item(
    item_id: str,
    geometry: dict[str, Any],
    mlm_name: str,
    mlm_architecture: str,
    mlm_tasks: list[str],
    mlm_framework: str,
    mlm_framework_version: str,
    mlm_input: list[dict[str, Any]],
    mlm_output: list[dict[str, Any]],
    mlm_hyperparameters: dict[str, Any],
    keywords: list[str],
    checkpoint_href: str,
    checkpoint_artifact_type: CheckpointArtifactType,
    mlm_pretrained: bool,
    mlm_pretrained_source: str | None,
    source_code_href: str,
    source_code_entrypoint: str,
    training_runtime_href: str,
    inference_runtime_href: str,
    title: str,
    description: str,
    fair_metrics_spec: list[dict[str, Any]],
    providers: list[dict[str, Any]],
    onnx_href: str,
    readme_href: str = "",
    predict_endpoint_href: str | None = None,
) -> pystac.Item:
    _validate_providers(providers)
    bbox = _bbox_from_geometry(geometry)

    now = datetime.now(UTC)
    now_str = now.isoformat()

    item = pystac.Item(
        id=item_id,
        geometry=geometry,
        bbox=bbox,
        datetime=now,
        properties={
            "title": title,
            "description": description,
            "created": now_str,
            "updated": now_str,
            "mlm:name": mlm_name,
            "mlm:architecture": mlm_architecture,
            "mlm:tasks": mlm_tasks,
            "mlm:framework": mlm_framework,
            "mlm:framework_version": mlm_framework_version,
            "mlm:pretrained": mlm_pretrained,
            "mlm:pretrained_source": mlm_pretrained_source,
            "mlm:input": mlm_input,
            "mlm:output": mlm_output,
            "mlm:hyperparameters": mlm_hyperparameters,
            "keywords": keywords,
            "version": "1",
            "deprecated": False,
            "fair:metrics_spec": fair_metrics_spec,
            "providers": providers,
        },
        stac_extensions=BASE_MODEL_EXTENSIONS,
    )

    asset_bands = _raster_bands_from_model_input(mlm_input)
    checkpoint_extra = {"mlm:artifact_type": checkpoint_artifact_type}
    if asset_bands:
        checkpoint_extra["raster:bands"] = asset_bands
    item.add_asset(
        "checkpoint",
        pystac.Asset(
            href=checkpoint_href,
            media_type=f"application/octet-stream; framework={mlm_framework}",
            roles=["mlm:model", "mlm:weights"],
            extra_fields=checkpoint_extra,
        ),
    )
    model_extra = {"mlm:artifact_type": "onnx"}
    if asset_bands:
        model_extra["raster:bands"] = asset_bands
    item.add_asset(
        "model",
        pystac.Asset(
            href=onnx_href,
            media_type="application/octet-stream; framework=onnx",
            roles=["mlm:model", "mlm:compiled"],
            extra_fields=model_extra,
        ),
    )
    item.add_asset(
        "source-code",
        pystac.Asset(
            href=source_code_href,
            media_type=_infer_source_code_media_type(source_code_href),
            roles=["code"],
            extra_fields={"mlm:entrypoint": source_code_entrypoint},
        ),
    )
    item.add_asset(
        "mlm:training",
        pystac.Asset(
            href=training_runtime_href,
            media_type=_infer_runtime_media_type(training_runtime_href),
            roles=["mlm:training-runtime"],
        ),
    )
    item.add_asset(
        "mlm:inference",
        pystac.Asset(
            href=inference_runtime_href,
            media_type=_infer_runtime_media_type(inference_runtime_href),
            roles=["mlm:inference-runtime"],
        ),
    )
    if readme_href:
        item.add_asset(
            "readme",
            pystac.Asset(
                href=readme_href,
                media_type="text/markdown",
                roles=["metadata"],
                title="Model README",
            ),
        )
    if predict_endpoint_href:
        item.add_asset(
            "mlm:inference-endpoint",
            pystac.Asset(
                href=predict_endpoint_href,
                media_type="application/json",
                roles=["mlm:inference-endpoint"],
            ),
        )

    return item


def _compose_local_preview(
    base_props: dict[str, Any],
    bbox: list[float],
    source_imagery: str | None,
    thumbnail_href: str | None,
    pre_source_imagery: str | None = None,
) -> dict[str, Any] | None:
    """Compose the local fair:preview from the base preview and the training AOI.

    Returns None when the result lacks a zoom or imagery, since the schema requires both.
    """
    base_preview = base_props.get("fair:preview")
    preview: dict[str, Any] = copy.deepcopy(base_preview) if isinstance(base_preview, dict) else {}
    preview.pop("thumbnail_href", None)

    center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
    preview["center"] = center
    preview["bbox"] = list(bbox)

    if source_imagery is not None:
        # The dataset imagery replaces the base sample, so do not inherit the base's
        # imagery name/attribution which would mislabel the new tiles.
        preview["imagery"] = {"url": source_imagery, "type": "tms"}
    if source_imagery is not None and pre_source_imagery is not None:
        preview["pre_imagery"] = {"url": pre_source_imagery, "type": "tms"}

    if thumbnail_href is not None:
        preview["thumbnail_href"] = thumbnail_href

    if "zoom" not in preview or "imagery" not in preview:
        return None

    preview["place"] = place_from_center(center[0], center[1])
    return preview


def _dimensions_within_bbox(dimensions: dict[str, Any], bbox: list[float]) -> dict[str, Any]:
    # A geometry dimension's bbox bounds the features, which for a local model is its own extent.
    return {
        name: {**dimension, "bbox": bbox} if dimension.get("type") == "geometry" else dimension
        for name, dimension in dimensions.items()
    }


def build_local_model_item(
    base_model_item: pystac.Item,
    checkpoint_href: str,
    onnx_href: str,
    mlm_hyperparameters: dict[str, Any],
    keywords: list[str],
    base_model_href: str,
    dataset_href: str,
    version: str,
    title: str,
    description: str,
    user_id: str,
    providers: list[dict[str, Any]],
    item_id: str | None = None,
    mlm_name: str | None = None,
    geometry: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    baseline_metrics: dict[str, Any] | None = None,
    metric_intervals: dict[str, Any] | None = None,
    labeled_chip_count: int | None = None,
    thumbnail_href: str | None = None,
    predecessor_version_href: str | None = None,
    self_href: str | None = None,
    zenml_artifact_version_id: str | None = None,
    training_started_at: str | None = None,
    training_ended_at: str | None = None,
    training_duration_seconds: float | None = None,
    base_model_id: str | None = None,
    dataset_id: str | None = None,
    dataset_title: str | None = None,
    split_info: dict[str, Any] | None = None,
    training_metrics_href: str | None = None,
    source_imagery: str | None = None,
    splits_href: str | None = None,
    gsd: float | None = None,
    pre_source_imagery: str | None = None,
) -> pystac.Item:
    _validate_providers(providers)
    geom = geometry if geometry is not None else base_model_item.geometry
    if geom is None:
        msg = "geometry must be provided when base_model_item.geometry is None"
        raise ValueError(msg)
    bbox = _bbox_from_geometry(geom)

    resolved_id = item_id if item_id is not None else _slugify(title)
    base_props = base_model_item.properties

    properties: dict[str, Any] = {
        "title": title,
        "description": description,
        "mlm:name": mlm_name if mlm_name is not None else base_props.get("mlm:name"),
        "mlm:architecture": base_props.get("mlm:architecture"),
        "mlm:tasks": base_props.get("mlm:tasks"),
        "mlm:framework": base_props.get("mlm:framework"),
        "mlm:framework_version": base_props.get("mlm:framework_version"),
        "mlm:pretrained": True,
        "mlm:pretrained_source": base_props.get("title"),
        "mlm:input": base_props.get("mlm:input"),
        "mlm:output": base_props.get("mlm:output"),
        "mlm:hyperparameters": mlm_hyperparameters,
        "keywords": keywords,
        "version": version,
        "deprecated": False,
        "fair:user_id": user_id,
        "providers": providers,
    }

    if base_model_id is not None:
        properties["fair:base_model_id"] = base_model_id
    if dataset_id is not None:
        properties["fair:dataset_id"] = dataset_id
    base_model_title = base_props.get("title")
    if base_model_title is not None:
        properties["fair:base_model_title"] = base_model_title
    base_model_name = base_props.get("mlm:name")
    if base_model_name is not None:
        properties["fair:base_model_name"] = base_model_name

    # Copy fields from base model that apply to the finetuned variant
    for field in (
        "license",
        "mlm:accelerator",
        "mlm:accelerator_count",
        "fair:metrics_spec",
        "fair:hyperparameters_spec",
        "fair:category",
        "mlm:total_parameters",
        "fair:flops",
    ):
        if field in base_props:
            properties[field] = base_props[field]
    if gsd is not None:
        properties["gsd"] = gsd
    if "cube:variables" in base_props:
        properties["cube:variables"] = base_props["cube:variables"]
        properties["cube:dimensions"] = _dimensions_within_bbox(base_props["cube:dimensions"], bbox)

    # The dataset's imagery is used because the chips were cut from it.
    properties["fair:coverage"] = coverage_from_bbox(bbox)
    preview = _compose_local_preview(base_props, bbox, source_imagery, thumbnail_href, pre_source_imagery)
    if preview is not None:
        properties["fair:preview"] = preview

    if metrics:
        properties["fair:metrics"] = dict(metrics)
    if baseline_metrics:
        properties["fair:baseline_metrics"] = dict(baseline_metrics)
    if metric_intervals:
        properties["fair:metrics_interval"] = dict(metric_intervals)

    if training_started_at:
        properties["fair:training_started_at"] = training_started_at
    if training_ended_at:
        properties["fair:training_ended_at"] = training_ended_at
    if training_duration_seconds is not None:
        properties["fair:training_duration_seconds"] = training_duration_seconds

    if labeled_chip_count is not None:
        properties["fair:labeled_chip_count"] = labeled_chip_count
    if split_info:
        properties["fair:split"] = split_info

    now = datetime.now(UTC)
    now_str = now.isoformat()
    properties["created"] = now_str
    properties["updated"] = now_str

    item = pystac.Item(
        id=resolved_id,
        geometry=geom,
        bbox=bbox,
        datetime=now,
        properties=properties,
        stac_extensions=LOCAL_MODEL_EXTENSIONS + ([DATACUBE_SCHEMA] if "cube:variables" in properties else []),
    )

    base_mlm_name = base_props.get("mlm:name", "")
    item.add_link(
        pystac.Link(
            rel="derived_from",
            target=base_model_href,
            media_type="application/geo+json",
            extra_fields={"mlm:name": base_mlm_name},
        )
    )
    dataset_link_extra: dict[str, Any] = {}
    if dataset_title:
        dataset_link_extra["title"] = dataset_title
    item.add_link(
        pystac.Link(
            rel="derived_from",
            target=dataset_href,
            media_type="application/geo+json",
            extra_fields=dataset_link_extra,
        )
    )
    add_version_links(item, self_href, predecessor_version_href)
    for license_link in base_model_item.get_links("license"):
        item.add_link(pystac.Link.from_dict(license_link.to_dict(transform_href=False)))

    base_framework = base_model_item.properties.get("mlm:framework", "PyTorch")
    base_checkpoint = base_model_item.assets.get("checkpoint")
    checkpoint_artifact_type = (
        base_checkpoint.extra_fields.get("mlm:artifact_type", "torch.save") if base_checkpoint else "torch.save"
    )

    asset_bands = _raster_bands_from_model_input(base_props.get("mlm:input", []))

    checkpoint_extra: dict[str, Any] = {"mlm:artifact_type": checkpoint_artifact_type}
    if zenml_artifact_version_id:
        checkpoint_extra["zenml:artifact_version_id"] = zenml_artifact_version_id
    if asset_bands:
        checkpoint_extra["raster:bands"] = asset_bands
    item.add_asset(
        "checkpoint",
        pystac.Asset(
            href=checkpoint_href,
            media_type=f"application/octet-stream; framework={base_framework}",
            roles=["mlm:model", "mlm:weights"],
            extra_fields=checkpoint_extra,
        ),
    )

    onnx_extra: dict[str, Any] = {"mlm:artifact_type": "onnx"}
    if zenml_artifact_version_id:
        onnx_extra["zenml:artifact_version_id"] = zenml_artifact_version_id
    if asset_bands:
        onnx_extra["raster:bands"] = asset_bands
    item.add_asset(
        "model",
        pystac.Asset(
            href=onnx_href,
            media_type="application/octet-stream; framework=onnx",
            roles=["mlm:model", "mlm:compiled"],
            extra_fields=onnx_extra,
        ),
    )

    for key in ("source-code", "readme", "mlm:training", "mlm:inference", "mlm:inference-endpoint"):
        if key in base_model_item.assets:
            item.add_asset(key, base_model_item.assets[key].clone())

    if thumbnail_href:
        item.add_asset(
            "thumbnail",
            pystac.Asset(
                href=thumbnail_href,
                media_type="image/png",
                roles=["thumbnail"],
                title="Model thumbnail",
            ),
        )

    if training_metrics_href:
        item.add_asset(
            "training-metrics",
            pystac.Asset(
                href=training_metrics_href,
                media_type="application/json",
                roles=["metadata"],
                title="Per-epoch training metrics",
            ),
        )

    if splits_href:
        item.add_asset(
            "splits",
            pystac.Asset(
                href=splits_href,
                media_type="application/geo+json",
                roles=["metadata"],
                title="Train, validation and test areas",
            ),
        )

    return item
