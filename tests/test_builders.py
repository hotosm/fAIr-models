import json
from importlib.resources import files
from pathlib import Path
from typing import Any

import jsonschema
import pystac
import pytest

from fair.stac.builders import (
    _infer_runtime_media_type,
    _slugify,
    build_base_model_item,
    build_dataset_item,
    build_local_model_item,
)
from fair.stac.constants import DATACUBE_SCHEMA, TILED_ASSETS_SCHEMA
from fair.stac.validators import validate_item

_GEOM = {"type": "Polygon", "coordinates": [[[0, -90], [180, -90], [180, 90], [0, 90], [0, -90]]]}
_MLM_INPUT = [
    {
        "name": "image",
        "bands": [{"name": "red"}, {"name": "green"}, {"name": "blue"}],
        "input": {
            "shape": [-1, 3, 512, 512],
            "dim_order": ["batch", "bands", "height", "width"],
            "data_type": "float32",
        },
        "pre_processing_function": {"format": "python", "expression": "mod:preprocess"},
    }
]
_MLM_OUTPUT = [
    {
        "name": "mask",
        "tasks": ["semantic-segmentation"],
        "result": {
            "shape": [-1, 2, 512, 512],
            "dim_order": ["batch", "channel", "height", "width"],
            "data_type": "float32",
        },
        "classification:classes": [{"name": "background", "value": 0}, {"name": "building", "value": 1}],
        "post_processing_function": {"format": "python", "expression": "mod:postprocess"},
    }
]


@pytest.fixture()
def geojson_path(tmp_path):
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[85.51, 27.63], [85.53, 27.63], [85.53, 27.64], [85.51, 27.64], [85.51, 27.63]]],
                },
                "properties": {},
            }
        ],
    }
    path = tmp_path / "labels.geojson"
    path.write_text(json.dumps(geojson))
    return str(path)


_METRICS_SPEC = [
    {"name": "accuracy", "description": "Pixel accuracy", "higher_is_better": True},
]

_PROVIDERS = [{"name": "HOTOSM", "roles": ["producer"], "url": "https://www.hotosm.org"}]
_OSM_LABEL_CLASSES = [
    {"name": "building", "classes": ["house", "yes"]},
    {"name": "highway", "classes": ["residential"]},
]

_BASE_DEFAULTS: dict[str, Any] = {
    "item_id": "example-unet",
    "geometry": _GEOM,
    "mlm_name": "example-unet",
    "mlm_architecture": "UNet",
    "mlm_tasks": ["semantic-segmentation"],
    "mlm_framework": "pytorch",
    "mlm_framework_version": "2.1.0",
    "mlm_input": _MLM_INPUT,
    "mlm_output": _MLM_OUTPUT,
    "mlm_hyperparameters": {"epochs": 15, "batch_size": 4, "learning_rate": 0.0001},
    "keywords": ["building", "semantic-segmentation", "polygon"],
    "checkpoint_href": "https://example.com/weights.pt",
    "onnx_href": "https://example.com/model.onnx",
    "checkpoint_artifact_type": "torch.save",
    "mlm_pretrained": True,
    "mlm_pretrained_source": "OAM-TCD",
    "source_code_href": "https://github.com/example",
    "source_code_entrypoint": "mod:train",
    "training_runtime_href": "local",
    "inference_runtime_href": "local",
    "title": "Example UNet",
    "description": "A UNet model for building segmentation.",
    "fair_metrics_spec": _METRICS_SPEC,
    "providers": _PROVIDERS,
}


def _base_model(**kw: Any) -> pystac.Item:
    return build_base_model_item(**{**_BASE_DEFAULTS, **kw})


class TestDatasetLabelSemantics:
    def _item(self, geojson_path, **kw: Any) -> pystac.Item:
        kwargs: dict[str, Any] = {
            "label_type": "vector",
            "label_tasks": ["segmentation"],
            "label_classes": _OSM_LABEL_CLASSES,
            "label_properties": ["building", "highway"],
            "keywords": ["building"],
            "chips_hrefs": {"image": "chips/"},
            "labels_href": geojson_path,
            "title": "Labelled dataset",
            "description": "Chips and labels.",
            "user_id": "osm-user-42",
            "providers": _PROVIDERS,
        }
        kwargs.update(kw)
        return build_dataset_item(**kwargs)

    def test_label_classes_and_properties_are_written_as_given(self, geojson_path):
        properties = self._item(geojson_path).properties
        assert properties["label:properties"] == ["building", "highway"]
        assert properties["label:classes"] == _OSM_LABEL_CLASSES

    def test_label_properties_default_to_the_class_names(self, geojson_path):
        assert self._item(geojson_path, label_properties=None).properties["label:properties"] == [
            "building",
            "highway",
        ]

    def test_vector_labels_need_label_classes(self, geojson_path):
        with pytest.raises(ValueError, match="label_classes"):
            self._item(geojson_path, label_classes=[], label_properties=None)

    def test_label_description_falls_back_to_the_description(self, geojson_path):
        assert self._item(geojson_path).properties["label:description"] == "Chips and labels."
        assert self._item(geojson_path, label_description="OSM").properties["label:description"] == "OSM"

    def test_overviews_and_citation_make_a_valid_item(self, geojson_path):
        overviews = [{"property_key": "building", "counts": [{"name": "yes", "count": 3}]}]
        item = self._item(geojson_path, label_overviews=overviews, page_url="https://fair.example/datasets/7")
        assert item.properties["label:overviews"] == overviews
        assert item.properties["sci:citation"] == (
            f"{_PROVIDERS[0]['name']} ({item.properties['created'][:4]}). Labelled dataset, version 1. fAIr. "
            "https://fair.example/datasets/7"
        )
        assert validate_item(item) == []

    def test_openaerialmap_imagery_links_its_stac_item(self, geojson_path):
        tiles = "https://tiles.imagery.hotosm.org/raster/collections/openaerialmap/items/62d8/tiles/W/{z}/{x}/{y}"
        item = self._item(geojson_path, imagery_hrefs={"post": tiles, "pre": "https://t.example/{z}/{x}/{y}"})
        links = [(link.target, link.title) for link in item.links if link.rel == "derived_from"]
        assert links == [
            ("https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/62d8", "Imagery for input post")
        ]

    def test_raster_labels_declare_no_properties(self, geojson_path):
        properties = self._item(geojson_path, label_type="raster", label_properties=None).properties
        assert properties["label:properties"] is None


class TestBuildDatasetItem:
    def test_properties_assets_bbox(self, geojson_path):
        item = build_dataset_item(
            label_type="vector",
            label_tasks=["segmentation"],
            label_classes=[{"name": "building", "classes": ["building"]}],
            keywords=["building"],
            chips_hrefs={"image": "chips/"},
            labels_href=geojson_path,
            title="Test Dataset",
            description="Chips for testing.",
            user_id="osm-user-42",
            providers=_PROVIDERS,
            download_href="s3://bucket/data.zip",
        )
        assert item.properties["label:type"] == "vector"
        assert item.properties["title"] == "Test Dataset"
        assert item.properties["fair:user_id"] == "osm-user-42"
        assert item.assets["chips-image"].href == "chips/"
        assert item.assets["download"].media_type == "application/zip"
        assert "chips" not in item.assets
        bbox = item.bbox
        assert bbox is not None
        assert pytest.approx(bbox[0], abs=0.01) == 85.51

    def test_each_input_gets_its_chips_asset_and_imagery_link(self, geojson_path):
        item = build_dataset_item(
            label_type="vector",
            label_tasks=["segmentation"],
            label_classes=[{"name": "damage", "classes": ["destroyed"]}],
            keywords=["building"],
            chips_hrefs={"post": "chips-post/", "pre": "chips-pre/"},
            labels_href=geojson_path,
            title="Damage Dataset",
            description="Pre and post chips.",
            user_id="osm-user-42",
            providers=_PROVIDERS,
            imagery_hrefs={
                "post": "https://tiles.example.com/post/{z}/{x}/{y}",
                "pre": "https://tiles.example.com/pre/{z}/{x}/{y}",
            },
        )
        assert {key: item.assets[key].href for key in ("chips-post", "chips-pre")} == {
            "chips-post": "chips-post/",
            "chips-pre": "chips-pre/",
        }
        assert item.assets["chips-pre"].title == "Chips for input pre"
        sources = {link.title: link.get_href() for link in item.links if link.rel == "source"}
        assert sources == {
            "Imagery for input post": "https://tiles.example.com/post/{z}/{x}/{y}",
            "Imagery for input pre": "https://tiles.example.com/pre/{z}/{x}/{y}",
        }
        assert validate_item(item) == []

    def test_chips_grid_is_described_with_tiled_assets(self, geojson_path):
        item = build_dataset_item(
            label_type="vector",
            label_tasks=["segmentation"],
            label_classes=[{"name": "building", "classes": ["building"]}],
            keywords=["building"],
            chips_hrefs={"image": "s3://bucket/chips/"},
            labels_href=geojson_path,
            title="Tiled Dataset",
            description="Chips on a web mercator grid.",
            user_id="osm-user-42",
            providers=_PROVIDERS,
            chip_size=1024,
            chips_zoom=20,
            chip_name_template="OAM-{TileCol}-{TileRow}-{TileMatrix}.tif",
        )

        assert TILED_ASSETS_SCHEMA in item.stac_extensions
        (matrix,) = item.properties["tiles:tile_matrix_set"]["tileMatrix"]
        assert (matrix["identifier"], matrix["tileWidth"], matrix["matrixWidth"]) == ("20", 1024, 2**20)
        assert matrix["scaleDenominator"] * 0.00028 == pytest.approx(0.0373, abs=1e-4)
        href = item.extra_fields["asset_templates"]["chips-image"]["href"]
        assert href.format(TileCol=5, TileRow=6, TileMatrix=20) == "s3://bucket/chips/OAM-5-6-20.tif"
        assert validate_item(item) == []

    def test_without_a_chip_size_the_grid_is_left_out(self, geojson_path):
        item = build_dataset_item(
            label_type="vector",
            label_tasks=["segmentation"],
            label_classes=[{"name": "building", "classes": ["building"]}],
            keywords=["building"],
            chips_hrefs={"image": "chips/"},
            labels_href=geojson_path,
            title="Untiled Dataset",
            description="Chips of unknown size.",
            user_id="osm-user-42",
            providers=_PROVIDERS,
            chips_zoom=20,
            chip_name_template="OAM-{TileCol}-{TileRow}-{TileMatrix}.tif",
        )

        assert TILED_ASSETS_SCHEMA not in item.stac_extensions
        assert "tiles:tile_matrix_set" not in item.properties
        assert "asset_templates" not in item.extra_fields

    def test_slug_generated_when_item_id_none(self, geojson_path):
        item = build_dataset_item(
            label_type="vector",
            label_tasks=["segmentation"],
            label_classes=[{"name": "building", "classes": ["yes"]}],
            keywords=["building"],
            chips_hrefs={"image": "c/"},
            labels_href=geojson_path,
            title="Buildings Banepa",
            description="D",
            user_id="u",
            providers=_PROVIDERS,
        )
        assert item.id == "buildings-banepa"

    def test_empty_geojson_raises(self, tmp_path):
        path = tmp_path / "empty.geojson"
        path.write_text('{"type": "FeatureCollection", "features": []}')
        with pytest.raises(ValueError, match="No coordinates"):
            build_dataset_item(
                label_type="vector",
                label_tasks=["segmentation"],
                label_classes=[{"name": "building", "classes": ["yes"]}],
                keywords=["building"],
                chips_hrefs={"image": "c/"},
                labels_href=str(path),
                title="T",
                description="D",
                user_id="u",
                providers=_PROVIDERS,
            )

    def test_versioning_and_enriched_metadata(self, geojson_path):
        providers = [{"name": "HOTOSM", "roles": ["producer"], "url": "https://www.hotosm.org"}]
        item = build_dataset_item(
            label_type="vector",
            label_tasks=["segmentation"],
            label_classes=[{"name": "building", "classes": ["yes"]}],
            keywords=["building"],
            chips_hrefs={"image": "c/"},
            labels_href=geojson_path,
            title="T",
            description="D",
            user_id="u",
            version="2",
            deprecated=False,
            license_id="CC-BY-4.0",
            providers=providers,
            label_description="Manually labeled buildings",
            label_methods=["manual"],
            imagery_hrefs={"image": "https://tiles.oam.org/{z}/{x}/{y}"},
            self_href="https://api/collections/datasets/items/t",
            predecessor_version_href="https://api/collections/datasets/items/t-v1",
        )
        assert item.properties["version"] == "2"
        assert item.properties["deprecated"] is False
        assert item.properties["license"] == "CC-BY-4.0"
        assert item.properties["providers"] == providers
        assert item.properties["label:description"] == "Manually labeled buildings"
        assert item.properties["label:methods"] == ["manual"]
        source_links = [lnk for lnk in item.links if lnk.rel == "source"]
        assert len(source_links) == 1
        assert source_links[0].get_href() == "https://tiles.oam.org/{z}/{x}/{y}"
        pred = [lnk for lnk in item.links if lnk.rel == "predecessor-version"]
        assert len(pred) == 1
        self_links = [lnk for lnk in item.links if lnk.rel == "self"]
        assert len(self_links) == 1

    def test_geometry_types_replace_the_geometry_keywords(self, geojson_path):
        item = build_dataset_item(
            label_type="vector",
            label_tasks=["object-detection"],
            label_classes=[{"name": "highway", "classes": ["primary"]}],
            keywords=["road", "polygon"],
            chips_hrefs={"image": "c/"},
            labels_href=geojson_path,
            title="T",
            description="D",
            user_id="u",
            providers=_PROVIDERS,
            geometry_types=["line", "point"],
        )
        assert item.properties["keywords"] == ["road", "line", "point"]

    def test_keywords_are_kept_without_geometry_types(self, geojson_path):
        item = build_dataset_item(
            label_type="vector",
            label_tasks=["segmentation"],
            label_classes=[{"name": "building", "classes": ["yes"]}],
            keywords=["building"],
            chips_hrefs={"image": "c/"},
            labels_href=geojson_path,
            title="T",
            description="D",
            user_id="u",
            providers=_PROVIDERS,
        )
        assert item.properties["keywords"] == ["building"]

    def test_tile_selection_is_recorded_when_provided(self, geojson_path):
        item = build_dataset_item(
            label_type="vector",
            label_tasks=["segmentation"],
            label_classes=[{"name": "building", "classes": ["yes"]}],
            keywords=["building"],
            chips_hrefs={"image": "c/"},
            labels_href=geojson_path,
            title="T",
            description="D",
            user_id="u",
            providers=_PROVIDERS,
            neighbour_rings=1,
            negative_sample_percent=10,
            labels_outside_imagery=3,
        )
        assert item.properties["fair:neighbour_rings"] == 1
        assert item.properties["fair:negative_sample_percent"] == 10
        assert item.properties["fair:labels_outside_imagery"] == 3
        schema = json.loads(files("fair.schemas").joinpath("v1.0.0/dataset/schema.json").read_text())
        jsonschema.validate(item.to_dict(), schema)
        item.properties["fair:negative_sample_percent"] = 101
        with pytest.raises(jsonschema.ValidationError, match="101 is greater than the maximum of 100"):
            jsonschema.validate(item.to_dict(), schema)
        item.properties["fair:negative_sample_percent"] = 10
        item.properties["fair:labels_outside_imagery"] = -1
        with pytest.raises(jsonschema.ValidationError, match="-1 is less than the minimum of 0"):
            jsonschema.validate(item.to_dict(), schema)


class TestBuildBaseModelItem:
    def test_mlm_fields_and_assets(self):
        item = _base_model()
        assert item.properties["mlm:name"] == "example-unet"
        assert item.properties["mlm:hyperparameters"]["epochs"] == 15
        assert item.properties["version"] == "1"
        assert item.properties["title"] == "Example UNet"
        assert item.properties["fair:metrics_spec"] == _METRICS_SPEC
        assert item.assets["checkpoint"].extra_fields["mlm:artifact_type"] == "torch.save"
        assert "readme" not in item.assets  # readme_href defaults to empty string
        bbox = item.bbox
        assert bbox is not None
        assert bbox[0] == 0 and bbox[2] == 180

    def test_readme_asset_present_when_href_given(self):
        item = _base_model(readme_href="https://example.com/README.md")
        assert "readme" in item.assets
        assert item.assets["readme"].media_type == "text/markdown"

    def test_framework_in_media_type(self):
        item = _base_model(mlm_framework="tensorflow")
        media_type = item.assets["checkpoint"].media_type
        assert media_type is not None
        assert "framework=tensorflow" in media_type


class TestBuildLocalModelItem:
    def test_links_the_base_model_readme(self):
        base = _base_model(readme_href="https://example.com/README.md")
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/finetuned.pt",
            onnx_href="https://example.com/finetuned.onnx",
            mlm_hyperparameters={"epochs": 1},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="1",
            title="Local UNet v1",
            description="Finetuned model.",
            user_id="osm-42",
            providers=_PROVIDERS,
        )
        assert local.assets["readme"].href == "https://example.com/README.md"

    def test_names_the_base_model_as_its_pretraining_source(self):
        base = _base_model()
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/finetuned.pt",
            onnx_href="https://example.com/finetuned.onnx",
            mlm_hyperparameters={"epochs": 1},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="1",
            title="Local UNet v1",
            description="Finetuned model.",
            user_id="osm-42",
            providers=_PROVIDERS,
        )
        assert local.properties["mlm:pretrained_source"] == "Example UNet"

    def test_inherits_base_and_overrides(self):
        base = _base_model()
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/finetuned.pt",
            onnx_href="https://example.com/finetuned.onnx",
            mlm_hyperparameters={"epochs": 1},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="2",
            title="Local UNet v2",
            description="Finetuned model.",
            user_id="osm-42",
            providers=_PROVIDERS,
            predecessor_version_href="../local-models/local-v0/local-v0.json",
            base_model_id="example-unet",
            dataset_id="ds-1",
            dataset_title="Buildings Banepa",
        )
        assert local.properties["mlm:architecture"] == "UNet"
        assert local.properties["title"] == "Local UNet v2"
        assert local.properties["fair:user_id"] == "osm-42"
        assert local.properties["fair:base_model_id"] == "example-unet"
        assert local.properties["fair:base_model_title"] == "Example UNet"
        assert local.properties["fair:base_model_name"] == "example-unet"
        assert local.properties["fair:dataset_id"] == "ds-1"
        assert local.assets["checkpoint"].href == "https://example.com/finetuned.pt"
        assert local.assets["model"].href == "https://example.com/finetuned.onnx"
        assert local.assets["source-code"].href == base.assets["source-code"].href
        derived_hrefs = {lnk.get_href() for lnk in local.links if lnk.rel == "derived_from"}
        assert "../base-models/example-unet/example-unet.json" in derived_hrefs
        assert "../datasets/ds-1/ds-1.json" in derived_hrefs
        assert any(lnk.rel == "predecessor-version" for lnk in local.links)
        dataset_links = [
            lnk for lnk in local.links if lnk.rel == "derived_from" and "datasets" in (lnk.get_href() or "")
        ]
        assert dataset_links[0].extra_fields.get("title") == "Buildings Banepa"

    def test_local_model_copies_the_base_model_license_link(self):
        base = _base_model()
        license_link = pystac.Link(
            rel="license",
            target="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode",
            title="CC BY-NC-SA 4.0",
            extra_fields={"hreflang": "en"},
        )
        base.add_link(license_link)
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/finetuned.pt",
            onnx_href="https://example.com/finetuned.onnx",
            mlm_hyperparameters={"epochs": 1},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="2",
            title="Local UNet v2",
            description="Finetuned model.",
            user_id="osm-42",
            providers=_PROVIDERS,
        )
        assert [link.to_dict(transform_href=False) for link in local.get_links("license")] == [
            license_link.to_dict(transform_href=False)
        ]

    def test_local_model_carries_the_base_model_parameters_and_flops_and_its_dataset_gsd(self):
        base = _base_model()
        base.properties["mlm:total_parameters"] = 32174509
        base.properties["fair:flops"] = 233656732964
        base.properties["gsd"] = 0.3
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/finetuned.pt",
            onnx_href="https://example.com/finetuned.onnx",
            mlm_hyperparameters={"epochs": 1},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="1",
            title="Local UNet v1",
            description="Finetuned model.",
            user_id="osm-42",
            providers=_PROVIDERS,
            gsd=0.15,
        )
        assert local.properties["mlm:total_parameters"] == 32174509
        assert local.properties["fair:flops"] == 233656732964
        assert local.properties["gsd"] == 0.15

    @pytest.mark.parametrize("splits_href", [None, "https://example.com/splits.geojson"])
    def test_the_local_model_schema_requires_the_splits_asset(self, splits_href: str | None):
        base = _base_model()
        base.properties["fair:flops"] = 233656732964
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/finetuned.pt",
            onnx_href="https://example.com/finetuned.onnx",
            mlm_hyperparameters={"training.epochs": 1, "inference.confidence_threshold": 0.5},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="1",
            title="Local UNet v1",
            description="Finetuned model.",
            user_id="osm-42",
            providers=_PROVIDERS,
            splits_href=splits_href,
        )
        schema = json.loads(files("fair.schemas").joinpath("v1.1.0/local-model/schema.json").read_text())
        if splits_href is None:
            with pytest.raises(jsonschema.ValidationError, match="'splits' is a required property"):
                jsonschema.validate(local.to_dict(), schema)
        else:
            jsonschema.validate(local.to_dict(), schema)

    @pytest.mark.parametrize(("interval", "valid"), [([0.61, 0.74], True), ([0.61], False)])
    def test_the_local_model_schema_checks_metric_intervals(self, interval: list[float], valid: bool):
        intervals = {"method": "block jackknife", "level": 0.95, "blocks": 4, "metrics": {"f1": interval}, "change": {}}
        local = build_local_model_item(
            base_model_item=_base_model(),
            item_id="local-v1",
            checkpoint_href="https://example.com/finetuned.pt",
            onnx_href="https://example.com/finetuned.onnx",
            mlm_hyperparameters={"training.epochs": 1, "inference.confidence_threshold": 0.5},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="1",
            title="Local UNet v1",
            description="Finetuned model.",
            user_id="osm-42",
            providers=_PROVIDERS,
            splits_href="https://example.com/splits.geojson",
            metrics={"f1": 0.68},
            metric_intervals=intervals,
        )
        assert local.properties["fair:metrics_interval"] == intervals
        schema = json.loads(files("fair.schemas").joinpath("v1.1.0/local-model/schema.json").read_text())
        if valid:
            jsonschema.validate(local.to_dict(), schema)
        else:
            with pytest.raises(jsonschema.ValidationError, match="too short"):
                jsonschema.validate(local.to_dict(), schema)

    def test_prediction_variables_inherited_with_local_extent(self):
        base = _base_model()
        base.properties["cube:dimensions"] = {"features": {"type": "geometry", "bbox": [-180, -90, 180, 90]}}
        base.properties["cube:variables"] = {"class": {"dimensions": ["features"], "type": "data", "values": [1]}}
        dataset_geometry = {
            "type": "Polygon",
            "coordinates": [[[85.51, 27.63], [85.53, 27.63], [85.53, 27.65], [85.51, 27.65], [85.51, 27.63]]],
        }
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/finetuned.pt",
            onnx_href="https://example.com/finetuned.onnx",
            mlm_hyperparameters={"epochs": 1},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="2",
            title="Local UNet v2",
            description="Finetuned model.",
            user_id="osm-42",
            providers=_PROVIDERS,
            geometry=dataset_geometry,
        )

        assert local.properties["cube:variables"] == base.properties["cube:variables"]
        assert local.properties["cube:dimensions"]["features"]["bbox"] == local.bbox
        assert DATACUBE_SCHEMA in local.stac_extensions

    def test_no_datacube_extension_without_prediction_variables(self):
        base = _base_model()
        base.properties["cube:dimensions"] = {"features": {"type": "geometry", "bbox": [-180, -90, 180, 90]}}
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/finetuned.pt",
            onnx_href="https://example.com/finetuned.onnx",
            mlm_hyperparameters={"epochs": 1},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="2",
            title="Local UNet v2",
            description="Finetuned model.",
            user_id="osm-42",
            providers=_PROVIDERS,
        )

        assert DATACUBE_SCHEMA not in local.stac_extensions
        assert "cube:dimensions" not in local.properties

    def test_fair_preview_composed_from_base_and_training_aoi(self):
        base = _base_model()
        base.properties["fair:preview"] = {
            "center": [-13.2, 8.4],
            "zoom": {"recommended": 19, "min": 14, "max": 22},
            "imagery": {"url": "https://base/{z}/{x}/{y}", "type": "tms"},
        }
        dataset_geometry = {
            "type": "Polygon",
            "coordinates": [[[85.51, 27.63], [85.53, 27.63], [85.53, 27.65], [85.51, 27.65], [85.51, 27.63]]],
        }
        tms = "https://tiles.openaerialmap.org/abc/0/def/{z}/{x}/{y}"
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/finetuned.pt",
            onnx_href="https://example.com/finetuned.onnx",
            mlm_hyperparameters={"epochs": 1},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="2",
            title="Local UNet v2",
            description="Finetuned model.",
            user_id="osm-42",
            providers=_PROVIDERS,
            geometry=dataset_geometry,
            source_imagery=tms,
        )
        preview = local.properties["fair:preview"]
        assert preview["center"] == pytest.approx([85.52, 27.64])
        assert preview["bbox"] == pytest.approx([85.51, 27.63, 85.53, 27.65])
        assert preview["zoom"] == {"recommended": 19, "min": 14, "max": 22}
        assert preview["imagery"]["url"] == tms

    def test_fair_preview_absent_when_base_lacks_zoom_and_imagery(self):
        base = _base_model()
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/finetuned.pt",
            onnx_href="https://example.com/finetuned.onnx",
            mlm_hyperparameters={"epochs": 1},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="2",
            title="Local UNet v2",
            description="Finetuned model.",
            user_id="osm-42",
            providers=_PROVIDERS,
        )
        assert "fair:preview" not in local.properties

    def test_zenml_artifact_version_id_stored_on_asset(self):
        base = _base_model()
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/model.pt",
            onnx_href="https://example.com/model.onnx",
            mlm_hyperparameters={},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="1",
            title="T",
            description="D",
            user_id="u",
            providers=_PROVIDERS,
            zenml_artifact_version_id="aaaa-bbbb-cccc",
        )
        assert local.assets["checkpoint"].extra_fields["zenml:artifact_version_id"] == "aaaa-bbbb-cccc"

    def test_zenml_artifact_version_id_absent_when_none(self):
        base = _base_model()
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-v1",
            checkpoint_href="https://example.com/weights.pt",
            onnx_href="https://example.com/weights.onnx",
            mlm_hyperparameters={},
            keywords=["building"],
            base_model_href="../base-models/example-unet/example-unet.json",
            dataset_href="../datasets/ds-1/ds-1.json",
            version="1",
            title="T",
            description="D",
            user_id="u",
            providers=_PROVIDERS,
        )
        assert "zenml:artifact_version_id" not in local.assets["checkpoint"].extra_fields

    def test_none_geometry_raises(self):
        base = _base_model()
        base.geometry = None
        with pytest.raises(ValueError, match="geometry must be provided"):
            build_local_model_item(
                base_model_item=base,
                item_id="bad",
                checkpoint_href="w.pth",
                onnx_href="w.onnx",
                mlm_hyperparameters={},
                keywords=["building"],
                base_model_href="../base-models/b/b.json",
                dataset_href="../datasets/d/d.json",
                version="1",
                title="T",
                description="D",
                user_id="u",
                providers=_PROVIDERS,
            )


@pytest.mark.parametrize(
    ("href", "expected"),
    [
        ("ghcr.io/hotosm/fair:v1", "application/vnd.oci.image.index.v1+json"),
        ("docker.io/library/python:3.12", "application/vnd.oci.image.index.v1+json"),
        ("models/ramp/Dockerfile", "text/x-dockerfile"),
        ("local", "text/plain"),
    ],
)
def test_infer_runtime_media_type(href, expected):
    assert _infer_runtime_media_type(href) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Buildings Banepa", "buildings-banepa"),
        ("My Dataset (v2)", "my-dataset-v2"),
        ("  simple  ", "simple"),
        ("UPPER-case_Mix", "upper-case_mix"),
    ],
)
def test_slugify(text, expected):
    assert _slugify(text) == expected


class TestLocalModelMetricsAndTiming:
    def test_fair_metrics_nested_under_fair_metrics(self):
        base = _base_model()
        metrics = {"accuracy": 0.95, "mean_iou": 0.72, "per_class_iou": {"building": 0.81}}
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-m",
            checkpoint_href="https://example.com/w.pt",
            onnx_href="https://example.com/w.onnx",
            mlm_hyperparameters={},
            keywords=["building"],
            base_model_href="../base-models/b/b.json",
            dataset_href="../datasets/d/d.json",
            version="1",
            title="T",
            description="D",
            user_id="u",
            providers=_PROVIDERS,
            metrics=metrics,
        )
        # Metrics live in one nested bag, keys stripped of the fair: prefix.
        assert local.properties["fair:metrics"] == {
            "accuracy": 0.95,
            "mean_iou": 0.72,
            "per_class_iou": {"building": 0.81},
        }
        assert "accuracy" not in local.properties

    def test_training_timing_stored(self):
        base = _base_model()
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-t",
            checkpoint_href="https://example.com/w.pt",
            onnx_href="https://example.com/w.onnx",
            mlm_hyperparameters={},
            keywords=["building"],
            base_model_href="../base-models/b/b.json",
            dataset_href="../datasets/d/d.json",
            version="1",
            title="T",
            description="D",
            user_id="u",
            providers=_PROVIDERS,
            training_started_at="2024-01-01T00:00:00+00:00",
            training_ended_at="2024-01-01T01:30:00+00:00",
            training_duration_seconds=5400.0,
        )
        assert local.properties["fair:training_started_at"] == "2024-01-01T00:00:00+00:00"
        assert local.properties["fair:training_ended_at"] == "2024-01-01T01:30:00+00:00"
        assert local.properties["fair:training_duration_seconds"] == 5400.0

    def test_self_link_present(self):
        base = _base_model()
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-s",
            checkpoint_href="https://example.com/w.pt",
            onnx_href="https://example.com/w.onnx",
            mlm_hyperparameters={},
            keywords=["building"],
            base_model_href="../base-models/b/b.json",
            dataset_href="../datasets/d/d.json",
            version="1",
            title="T",
            description="D",
            user_id="u",
            providers=_PROVIDERS,
            self_href="https://api.example.com/collections/local-models/items/local-s",
        )
        self_links = [lnk for lnk in local.links if lnk.rel == "self"]
        assert len(self_links) == 1
        assert self_links[0].get_href() == "https://api.example.com/collections/local-models/items/local-s"

    def test_training_metrics_asset_present(self):
        base = _base_model()
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-tm",
            checkpoint_href="https://example.com/w.pt",
            onnx_href="https://example.com/w.onnx",
            mlm_hyperparameters={},
            keywords=["building"],
            base_model_href="../base-models/b/b.json",
            dataset_href="../datasets/d/d.json",
            version="1",
            title="T",
            description="D",
            user_id="u",
            providers=_PROVIDERS,
            training_metrics_href="https://example.com/training-metrics.json",
        )
        assert "training-metrics" in local.assets
        asset = local.assets["training-metrics"]
        assert asset.href == "https://example.com/training-metrics.json"
        assert asset.media_type == "application/json"

    def test_training_metrics_asset_absent_when_none(self):
        base = _base_model()
        local = build_local_model_item(
            base_model_item=base,
            item_id="local-no-tm",
            checkpoint_href="https://example.com/w.pt",
            onnx_href="https://example.com/w.onnx",
            mlm_hyperparameters={},
            keywords=["building"],
            base_model_href="../base-models/b/b.json",
            dataset_href="../datasets/d/d.json",
            version="1",
            title="T",
            description="D",
            user_id="u",
            providers=_PROVIDERS,
        )
        assert "training-metrics" not in local.assets


class TestSlugifyUnderscores:
    def test_underscores_and_spaces_produce_different_ids(self) -> None:
        assert _slugify("my_model") != _slugify("my model")
        assert _slugify("my model") == "my-model"


class TestDeriveLocationProps:
    def test_prefers_fair_preview_then_falls_back_to_legacy_point(self) -> None:
        from fair.stac.location import derive_location_props

        bbox = [85.51, 27.63, 85.53, 27.65]
        modern = derive_location_props({"fair:preview": {"center": [85.52, 27.64]}}, bbox)
        legacy = derive_location_props(
            {"fair:preview_location": {"type": "Point", "coordinates": [85.52, 27.64]}}, bbox
        )
        assert modern["fair:preview_place"] == legacy["fair:preview_place"]
        assert modern["fair:preview_country"] == legacy["fair:preview_country"]
        assert modern["fair:preview_country"]

    def test_a_bbox_spanning_several_regions_is_global(self) -> None:
        from fair.stac.location import coverage_from_bbox

        assert coverage_from_bbox([-154.9327, -34.5324, 138.9175, 40.0249]) == "global"
        assert coverage_from_bbox([-20.0, -35.0, 50.0, 70.0]) == "global"
        assert coverage_from_bbox([80.0, 26.3, 88.2, 30.5]) == "Nepal"

    def test_no_preview_yields_only_coverage(self) -> None:
        from fair.stac.location import derive_location_props

        props = derive_location_props({}, [85.51, 27.63, 85.53, 27.65])
        assert "fair:preview_place" not in props
        assert "fair:coverage" in props

    def test_far_point_yields_country_without_a_place(self) -> None:
        from fair.stac.location import derive_location_props

        props = derive_location_props({"fair:preview": {"center": [85.135, 27.89]}}, [85.13, 27.88, 85.14, 27.90])
        assert "fair:preview_place" not in props
        assert props["fair:preview_country"] == "Nepal"


class TestPlaceFromCenter:
    def test_names_no_city_far_from_the_point(self) -> None:
        from fair.stac.location import place_from_center

        # Trishuli valley; the nearest listed city, Kirtipur, is 27 km away.
        assert place_from_center(85.135, 27.89) == {"country": "Nepal", "country_code": "NP"}

    def test_drops_stray_combining_marks(self) -> None:
        from fair.stac.location import place_from_center

        assert place_from_center(85.276, 27.679)["name"] == "Kirtipur"

    def test_keeps_letters_with_accents(self) -> None:
        from fair.stac.location import place_from_center

        assert place_from_center(85.314, 27.677)["name"] == "Pātan"


def test_base_model_without_training_runtime_is_valid() -> None:
    item = json.loads((Path(__file__).parents[1] / "models/dinov3_convnext_buildings/stac-item.json").read_text())
    del item["assets"]["mlm:training"]
    schema = json.loads(files("fair.schemas").joinpath("v1.0.0/base-model/schema.json").read_text())

    jsonschema.validate(item, schema)


def test_local_preview_takes_pre_imagery_from_the_training_dataset() -> None:
    base = _base_model()
    base.properties["fair:preview"] = {
        "center": [85.15, 27.93],
        "zoom": {"recommended": 18},
        "imagery": {"url": "https://base-post/{z}/{x}/{y}", "type": "tms"},
        "pre_imagery": {"url": "https://base-pre/{z}/{x}/{y}", "type": "tms"},
    }
    local = build_local_model_item(
        base_model_item=base,
        item_id="local-v1",
        checkpoint_href="https://example.com/finetuned.pt",
        onnx_href="https://example.com/finetuned.onnx",
        mlm_hyperparameters={"epochs": 1},
        keywords=["building"],
        base_model_href="../base-models/example-unet/example-unet.json",
        dataset_href="../datasets/ds-1/ds-1.json",
        version="1",
        title="Local damage v1",
        description="Finetuned model.",
        user_id="osm-42",
        providers=_PROVIDERS,
        source_imagery="https://area-post/{z}/{x}/{y}",
        pre_source_imagery="https://area-pre/{z}/{x}/{y}",
    )

    preview = local.properties["fair:preview"]
    assert preview["imagery"]["url"] == "https://area-post/{z}/{x}/{y}"
    assert preview["pre_imagery"]["url"] == "https://area-pre/{z}/{x}/{y}"


@pytest.mark.parametrize(("splits_type", "valid"), [("application/geo+json", True), ("application/json", False)])
def test_base_model_splits_asset_must_be_geojson(splits_type: str, valid: bool) -> None:
    item = json.loads((Path(__file__).parents[1] / "models/dinov3_convnext_buildings/stac-item.json").read_text())
    item["assets"]["splits"] = {"href": "https://example.com/splits.geojson", "type": splits_type}
    schema = json.loads(files("fair.schemas").joinpath("v1.0.0/base-model/schema.json").read_text())

    if valid:
        jsonschema.validate(item, schema)
    else:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(item, schema)
