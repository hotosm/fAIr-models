from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import pystac
import pytest

from fair.stac.builders import build_base_model_item, build_dataset_item
from fair.stac.constants import FAIR_LOCAL_MODEL_SCHEMAS
from fair.stac.validators import (
    batch_runtime,
    required_model_asset_keys,
    validate_compatibility,
    validate_hyperparameters,
    validate_item,
    validate_metrics_against_spec,
    validate_mlm_schema,
    validate_pipeline_config,
    validate_predictions_geojson,
)

_BUILDINGS_STAC_ITEM = Path(__file__).parents[1] / "models" / "dinov3_convnext_buildings" / "stac-item.json"
_DAMAGE_STAC_ITEM = Path(__file__).parents[1] / "models" / "dinov3_damage" / "stac-item.json"

_MLM_INPUT = [
    {
        "name": "image",
        "bands": [{"name": "red"}, {"name": "green"}, {"name": "blue"}],
        "input": {
            "shape": [-1, 3, 256, 256],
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
            "shape": [-1, 2, 256, 256],
            "dim_order": ["batch", "channel", "height", "width"],
            "data_type": "float32",
        },
        "classification:classes": [
            {"name": "background", "value": 0, "description": "Background pixels"},
            {"name": "building", "value": 1, "description": "Building footprint pixels"},
        ],
        "post_processing_function": {"format": "python", "expression": "mod:postprocess"},
    }
]


def _model(keywords=None, tasks=None):
    return build_base_model_item(
        item_id="m",
        geometry={"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
        mlm_name="m",
        mlm_architecture="UNet",
        mlm_tasks=tasks or ["semantic-segmentation"],
        mlm_framework="PyTorch",
        mlm_framework_version="2.1.0",
        mlm_input=[],
        mlm_output=[],
        mlm_hyperparameters={},
        keywords=keywords or ["building", "semantic-segmentation"],
        checkpoint_href="w.pt",
        onnx_href="https://example.com/model.onnx",
        checkpoint_artifact_type="torch.save",
        mlm_pretrained=False,
        mlm_pretrained_source=None,
        source_code_href="https://example.com",
        source_code_entrypoint="mod:train",
        training_runtime_href="local",
        inference_runtime_href="local",
        title="Validator test model",
        description="Model used in validator tests.",
        fair_metrics_spec=[{"key": "accuracy", "name": "Pixel accuracy", "higher_is_better": True}],
        providers=[{"name": "HOTOSM", "roles": ["producer"]}],
    )


def _dataset(tmp_path, keywords=None, label_tasks=None):
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
                "properties": {},
            }
        ],
    }
    path = tmp_path / "labels.geojson"
    path.write_text(json.dumps(geojson))
    item = build_dataset_item(
        item_id="d",
        label_type="vector",
        label_tasks=label_tasks or ["segmentation"],
        label_classes=[{"name": "building", "classes": ["building"]}],
        keywords=keywords or ["building", "semantic-segmentation"],
        chips_hrefs={"image": "chips/"},
        labels_href=str(path),
        title="Validator test dataset",
        description="Dataset used in validator tests.",
        user_id="osm-test",
        providers=[{"name": "osm-test", "roles": ["producer"]}],
    )
    item.properties["label:properties"] = ["class"]
    item.properties["label:description"] = "Test labels"
    return item


def _schema_with_allowed_keywords(value):
    """Override the shipped vocabulary; `fair/schemas/keywords.json` allows everything."""
    from fair.stac.validators import _load_keywords_schema

    return {**_load_keywords_schema(), "allowed_keywords": value}


_RESTRICTED_VOCABULARY = _schema_with_allowed_keywords(["building", "road", "tree", "water", "landuse"])


def test_compatible_pair(tmp_path):
    assert validate_compatibility(_model(), _dataset(tmp_path)) == []


@pytest.mark.parametrize(
    ("accepted", "dataset_geometry", "compatible"),
    [
        (["point", "polygon"], "point", True),
        (["point", "polygon"], "line", False),
        (None, "point", False),
    ],
)
def test_declared_label_geometry_types_decide_compatibility(tmp_path, accepted, dataset_geometry, compatible):
    model = _model(keywords=["building", "polygon"])
    if accepted:
        model.properties["fair:label_geometry_types"] = accepted
    dataset = _dataset(tmp_path, keywords=["building", "polygon"])
    dataset.properties["fair:geometry_type"] = dataset_geometry

    mismatch = any("Geometry type mismatch" in e for e in validate_compatibility(model, dataset))

    assert mismatch is not compatible


def test_dataset_without_geometry_field_falls_back_to_its_keywords(tmp_path):
    model = _model(keywords=["building", "polygon"])
    model.properties["fair:label_geometry_types"] = ["point", "polygon"]
    dataset = _dataset(tmp_path, keywords=["building", "line"])
    dataset.properties.pop("fair:geometry_type", None)

    assert any("Geometry type mismatch" in e for e in validate_compatibility(model, dataset))


def test_label_geometry_types_must_include_the_geometry_keyword():
    model = _model(keywords=["building", "polygon"])
    model.properties["fair:label_geometry_types"] = ["point"]

    with patch.object(model, "validate", return_value=None):
        errors = validate_item(model)

    assert any("must include the geometry keyword" in e for e in errors)


@pytest.mark.parametrize("name", ["RGB chips", "pre/event", "Pre"])
def test_input_names_must_be_slugs(name):
    model = _model()
    model.properties["mlm:input"] = [{"name": "post"}, {"name": name}]
    assert any(f"input name {name!r}" in error for error in validate_item(model))


def test_a_slug_input_name_is_accepted():
    model = _model()
    model.properties["mlm:input"] = [{"name": "post"}, {"name": "pre-event_1"}]
    assert not any("input name" in error for error in validate_item(model))


@pytest.mark.parametrize("schema", FAIR_LOCAL_MODEL_SCHEMAS, ids=["v1.0.0", "v1.1.0"])
def test_a_local_model_keeps_a_free_text_input_name(schema: str):
    model = _model()
    model.properties["mlm:input"] = [{"name": "RGB chips"}]
    model.stac_extensions = [*model.stac_extensions, schema]
    assert not any("input name" in error for error in validate_item(model))


def _damage_model_with_optional_pre(value: object) -> pystac.Item:
    model = pystac.Item.from_file(str(_DAMAGE_STAC_ITEM))
    model.properties["mlm:input"][1]["fair:optional"] = value
    return model


def test_fair_optional_on_an_input_must_be_a_boolean():
    assert any(
        "'yes' is not of type 'boolean'" in error for error in validate_item(_damage_model_with_optional_pre("yes"))
    )


def test_fair_optional_on_the_first_input_is_rejected():
    model = pystac.Item.from_file(str(_DAMAGE_STAC_ITEM))
    model.properties["mlm:input"][0]["fair:optional"] = True
    assert "the first mlm:input can't be fair:optional" in validate_item(model)


def test_input_names_must_be_unique():
    model = _model()
    model.properties["mlm:input"] = [{"name": "post"}, {"name": "post"}]
    assert any("repeated: post" in error for error in validate_item(model))


def test_a_dataset_needs_a_chips_asset(tmp_path):
    dataset = _dataset(tmp_path)
    del dataset.assets["chips-image"]
    assert any("dataset/schema.json" in error for error in validate_item(dataset))


def test_a_dataset_with_one_chips_asset_is_valid(tmp_path):
    dataset = _dataset(tmp_path)
    dataset.assets["chips"] = dataset.assets.pop("chips-image")
    assert validate_item(dataset) == []


def test_a_dataset_chips_asset_must_carry_a_slug_input_name(tmp_path):
    dataset = _dataset(tmp_path)
    dataset.add_asset("chips-../pre", pystac.Asset(href=str(tmp_path), roles=["data"]))
    assert any("input name '../pre'" in error for error in validate_item(dataset))


def test_model_input_needs_a_dataset_with_its_chips(tmp_path):
    model = _model()
    model.properties["mlm:input"] = [{"name": "post"}, {"name": "pre"}]
    errors = validate_compatibility(model, _dataset(tmp_path))
    assert any("chips-pre" in e for e in errors)


def test_model_inputs_accept_a_dataset_with_chips_for_each(tmp_path):
    model = _model()
    model.properties["mlm:input"] = [{"name": "post"}, {"name": "pre"}]
    dataset = _dataset(tmp_path)
    dataset.add_asset("chips-post", pystac.Asset(href="post/"))
    dataset.add_asset("chips-pre", pystac.Asset(href="pre/"))
    assert validate_compatibility(model, dataset) == []


def test_a_single_input_model_accepts_a_legacy_chips_asset(tmp_path):
    dataset = _dataset(tmp_path)
    dataset.add_asset("chips", dataset.assets.pop("chips-image"))
    assert validate_compatibility(_model(), dataset) == []


def test_disjoint_keywords_and_tasks(tmp_path):
    """Disjoint keywords + disjoint tasks should produce multiple errors."""
    errors = validate_compatibility(
        _model(tasks=["object-detection"], keywords=["road"]),
        _dataset(tmp_path, label_tasks=["segmentation"], keywords=["tree"]),
    )
    assert any("No keywords in common" in e for e in errors)
    assert any("No task overlap" in e for e in errors)


@pytest.mark.parametrize(
    ("model_task", "label_task"),
    [
        ("semantic-segmentation", "segmentation"),
        ("instance-segmentation", "segmentation"),
        ("object-detection", "detection"),
    ],
)
def test_task_label_mapping(tmp_path, model_task, label_task):
    errors = validate_compatibility(
        _model(tasks=[model_task], keywords=["building"]),
        _dataset(tmp_path, label_tasks=[label_task], keywords=["building"]),
    )
    assert not any("No task overlap" in e for e in errors)


def test_unknown_keywords(tmp_path):
    with patch("fair.stac.validators._load_keywords_schema", return_value=_RESTRICTED_VOCABULARY):
        errors = validate_compatibility(
            _model(keywords=["alien"]),
            _dataset(tmp_path, keywords=["alien"]),
        )
    assert any("Unknown" in e for e in errors)


def test_geometry_and_task_keywords_are_valid(tmp_path):
    """polygon, semantic-segmentation etc. count as vocabulary, not unknown keywords."""
    with patch("fair.stac.validators._load_keywords_schema", return_value=_RESTRICTED_VOCABULARY):
        errors = validate_compatibility(
            _model(keywords=["building", "polygon", "semantic-segmentation"]),
            _dataset(tmp_path, keywords=["building", "polygon", "semantic-segmentation"]),
        )
    assert not any("Unknown" in e for e in errors)


def test_validate_mlm_schema_delegates_to_pystac():
    item = _valid_base_model()
    with patch.object(item, "validate", return_value=None):
        assert validate_mlm_schema(item) == []
    with patch.object(item, "validate", side_effect=pystac.errors.STACValidationError(message="bad")):
        assert "bad" in validate_mlm_schema(item)[0]


def _valid_base_model():
    item = build_base_model_item(
        item_id="test-model",
        geometry={"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
        mlm_name="test-model",
        mlm_architecture="UNet",
        mlm_tasks=["semantic-segmentation"],
        mlm_framework="PyTorch",
        mlm_framework_version="2.1.0",
        mlm_input=copy.deepcopy(_MLM_INPUT),
        mlm_output=copy.deepcopy(_MLM_OUTPUT),
        mlm_hyperparameters={
            "training.epochs": 10,
            "training.batch_size": 4,
            "training.learning_rate": 0.001,
            "inference.confidence_threshold": 0.5,
        },
        keywords=["building", "semantic-segmentation", "polygon"],
        checkpoint_href="https://example.com/weights.pt",
        onnx_href="https://example.com/model.onnx",
        checkpoint_artifact_type="torch.save",
        mlm_pretrained=True,
        mlm_pretrained_source="imagenet",
        source_code_href="https://github.com/example",
        source_code_entrypoint="mod:train",
        training_runtime_href="ghcr.io/hotosm/test:v1",
        inference_runtime_href="ghcr.io/hotosm/test:v1",
        title="Valid test model",
        description="A valid base model for validator tests.",
        fair_metrics_spec=[{"key": "accuracy", "name": "Pixel accuracy", "higher_is_better": True}],
        providers=[{"name": "HOTOSM", "roles": ["producer"], "url": "https://www.hotosm.org"}],
        readme_href="https://example.com/README.md",
    )
    item.properties["license"] = "AGPL-3.0-only"
    item.properties["fair:split_spec"] = {
        "strategy": "random",
        "default_ratio": 0.2,
        "seed": 42,
        "description": "Random split for testing",
    }
    item.properties["fair:hyperparameters_spec"] = [
        {"key": "epochs", "type": "int", "default": 10, "description": "Training epochs"},
        {"key": "batch_size", "type": "int", "default": 4, "description": "Training batch size"},
        {"key": "learning_rate", "type": "float", "default": 0.001, "description": "Optimizer learning rate"},
        {
            "key": "confidence_threshold",
            "type": "float",
            "default": 0.5,
            "min": 0.0,
            "max": 1.0,
            "description": "Confidence threshold",
        },
    ]
    item.properties["fair:preview"] = {
        "center": [0.5, 0.5],
        "zoom": {"recommended": 18, "min": 17, "max": 19},
        "imagery": {"url": "https://example.com/{z}/{x}/{y}.png", "type": "tms"},
    }
    item.assets["checkpoint"].extra_fields["raster:bands"] = [
        {"name": "red"},
        {"name": "green"},
        {"name": "blue"},
    ]
    return item


class TestValidateBaseModelItem:
    def test_valid_item_passes(self):
        assert validate_item(_valid_base_model()) == []

    def test_missing_property(self):
        item = _valid_base_model()
        del item.properties["mlm:name"]
        errors = validate_item(item)
        assert any("mlm:name" in e for e in errors)

    def test_missing_asset(self):
        item = _valid_base_model()
        del item.assets["source-code"]
        errors = validate_item(item)
        assert any("source-code" in e for e in errors)

    def test_readme_asset_is_optional(self):
        item = _valid_base_model()
        del item.assets["readme"]
        errors = validate_item(item)
        assert not any("readme" in e for e in errors)

    def test_missing_asset_field(self):
        item = _valid_base_model()
        del item.assets["checkpoint"].extra_fields["mlm:artifact_type"]
        errors = validate_item(item)
        assert any("mlm:artifact_type" in e for e in errors)

    def test_empty_tasks_list(self):
        item = _valid_base_model()
        item.properties["mlm:tasks"] = []
        errors = validate_item(item)
        assert any("non-empty" in e for e in errors)

    def test_unknown_keyword(self):
        item = _valid_base_model()
        item.properties["keywords"] = ["alien"]
        with patch("fair.stac.validators._load_keywords_schema", return_value=_RESTRICTED_VOCABULARY):
            errors = validate_item(item)
        assert any("Unknown keywords" in e for e in errors)

    def test_unknown_task(self):
        item = _valid_base_model()
        item.properties["mlm:tasks"] = ["time-travel"]
        errors = validate_item(item)
        assert any("time-travel" in e for e in errors)

    def test_missing_pre_processing_function(self):
        item = _valid_base_model()
        del item.properties["mlm:input"][0]["pre_processing_function"]
        errors = validate_item(item)
        assert any("pre_processing_function" in e for e in errors)

    def test_missing_post_processing_function(self):
        item = _valid_base_model()
        del item.properties["mlm:output"][0]["post_processing_function"]
        errors = validate_item(item)
        assert any("post_processing_function" in e for e in errors)

    def test_missing_classification_classes(self):
        item = _valid_base_model()
        del item.properties["mlm:output"][0]["classification:classes"]
        errors = validate_item(item)
        assert any("classification:classes" in e for e in errors)

    def test_processing_fn_missing_format(self):
        item = _valid_base_model()
        del item.properties["mlm:input"][0]["pre_processing_function"]["format"]
        errors = validate_item(item)
        assert any("format" in e for e in errors)

    def test_missing_extensions_skips_schema_validation(self):
        item = _valid_base_model()
        item.stac_extensions = []
        errors = validate_item(item)
        # With no extensions declared, PySTAC skips extension schema validation.
        # Only keyword vocabulary check still runs.
        assert not any("required property" in e for e in errors)

    def test_missing_license(self):
        item = _valid_base_model()
        del item.properties["license"]
        errors = validate_item(item)
        assert any("license" in e for e in errors)

    @pytest.mark.parametrize(
        "license_id", ["CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "CC0-1.0", "ODbL-1.0"]
    )
    def test_accepts_open_content_licenses(self, license_id):
        item = _valid_base_model()
        item.properties["license"] = license_id
        assert validate_item(item) == []

    def test_invalid_license(self):
        item = _valid_base_model()
        item.properties["license"] = "WTFPL"
        errors = validate_item(item)
        assert any("WTFPL" in e for e in errors)

    def test_invalid_framework(self):
        item = _valid_base_model()
        item.properties["mlm:framework"] = "jax"
        errors = validate_item(item)
        assert any("jax" in e for e in errors)

    def test_valid_keywords(self):
        item = _valid_base_model()
        item.properties["keywords"] = ["building", "semantic-segmentation", "polygon"]
        assert validate_item(item) == []

    def test_line_geometry_keyword(self):
        item = _valid_base_model()
        item.properties["keywords"] = ["road", "semantic-segmentation", "line"]
        assert validate_item(item) == []

    def test_point_geometry_keyword(self):
        item = _valid_base_model()
        item.properties["keywords"] = ["tree", "object-detection", "point"]
        item.properties["mlm:tasks"] = ["object-detection"]
        assert validate_item(item) == []


class TestMandatoryHyperparameters:
    @pytest.mark.parametrize("key", ["epochs", "batch_size", "learning_rate"])
    def test_a_trainable_model_must_declare_the_training_basics(self, key):
        item = _valid_base_model()
        del item.properties["mlm:hyperparameters"][f"training.{key}"]
        errors = validate_item(item)
        assert any(f"training.{key}" in e for e in errors)

    def test_more_than_ten_hyperparameters_flagged(self):
        item = _valid_base_model()
        for n in range(7):
            item.properties["mlm:hyperparameters"][f"training.extra_{n}"] = 1
            item.properties["fair:hyperparameters_spec"].append(
                {"key": f"extra_{n}", "type": "int", "default": 1, "description": "Extra"}
            )
        errors = validate_item(item)
        assert any("more than 10" in e for e in errors)

    def test_confidence_threshold_needs_a_range(self):
        item = _valid_base_model()
        del item.properties["fair:hyperparameters_spec"][3]["min"]
        errors = validate_item(item)
        assert any("min and max" in e for e in errors)

    def test_preview_zoom_needs_a_range(self):
        item = _valid_base_model()
        del item.properties["fair:preview"]["zoom"]["max"]
        assert any("'max' is a required property" in e for e in validate_item(item))

    def test_a_non_integer_zoom_is_reported(self):
        item = _valid_base_model()
        item.properties["fair:preview"]["zoom"]["min"] = "17"
        assert any("is not of type 'integer'" in e for e in validate_item(item))

    def test_preview_is_required(self):
        item = _valid_base_model()
        del item.properties["fair:preview"]
        assert any("'fair:preview' is a required property" in e for e in validate_item(item))

    def test_preview_zoom_recommended_must_sit_inside_the_range(self):
        item = _valid_base_model()
        item.properties["fair:preview"]["zoom"] = {"recommended": 20, "min": 17, "max": 19}
        errors = validate_item(item)
        assert any("min <= recommended <= max" in e for e in errors)

    def test_missing_inference_confidence_threshold_flagged(self):
        item = _valid_base_model()
        hp = dict(item.properties["mlm:hyperparameters"])
        del hp["inference.confidence_threshold"]
        item.properties["mlm:hyperparameters"] = hp
        errors = validate_item(item)
        assert any("inference.confidence_threshold" in e for e in errors)

    def test_confidence_threshold_out_of_range_flagged(self):
        item = _valid_base_model()
        item.properties["mlm:hyperparameters"]["inference.confidence_threshold"] = 1.5
        errors = validate_item(item)
        assert any("1.5" in e or "maximum" in e for e in errors)


class TestSplitSpecValidation:
    def test_missing_split_spec_flagged(self):
        item = _valid_base_model()
        del item.properties["fair:split_spec"]
        errors = validate_item(item)
        assert any("fair:split_spec" in e for e in errors)

    def test_split_spec_missing_keys(self):
        item = _valid_base_model()
        item.properties["fair:split_spec"] = {"strategy": "random"}
        errors = validate_item(item)
        assert any("default_ratio" in e or "seed" in e or "description" in e for e in errors)

    def test_split_spec_invalid_ratio(self):
        item = _valid_base_model()
        item.properties["fair:split_spec"]["default_ratio"] = 1.5
        errors = validate_item(item)
        assert any("1.5" in e or "exclusiveMaximum" in e for e in errors)

    def test_valid_split_spec_passes(self):
        item = _valid_base_model()
        assert not any("split_spec" in e for e in validate_item(item))


class TestGeometryTypeCompatibility:
    def test_matching_geometry_types(self, tmp_path):
        errors = validate_compatibility(
            _model(keywords=["building", "polygon", "semantic-segmentation"]),
            _dataset(tmp_path, keywords=["building", "polygon", "semantic-segmentation"]),
        )
        assert not any("Geometry type mismatch" in e for e in errors)

    def test_mismatched_geometry_types(self, tmp_path):
        errors = validate_compatibility(
            _model(keywords=["building", "polygon", "semantic-segmentation"]),
            _dataset(tmp_path, keywords=["building", "point", "semantic-segmentation"]),
        )
        assert any("Geometry type mismatch" in e for e in errors)

    def test_no_geometry_in_either_skips_check(self, tmp_path):
        errors = validate_compatibility(
            _model(keywords=["building", "semantic-segmentation"]),
            _dataset(tmp_path, keywords=["building", "semantic-segmentation"]),
        )
        assert not any("Geometry type mismatch" in e for e in errors)


class TestValidatePipelineConfig:
    def test_valid_training_config(self):
        config = {
            "parameters": {
                "base_model_weights": "w.pt",
                "dataset_chips": "chips/",
                "dataset_labels": "labels.geojson",
                "hyperparameters": {"epochs": 10, "batch_size": 4},
            }
        }
        assert validate_pipeline_config(config, is_training=True) == []

    def test_missing_training_parameter(self):
        config = {"parameters": {"base_model_weights": "w.pt"}}
        errors = validate_pipeline_config(config, is_training=True)
        assert any("dataset_chips" in e for e in errors)
        assert any("hyperparameters" in e for e in errors)

    def test_missing_epochs_in_hyperparameters(self):
        config = {
            "parameters": {
                "base_model_weights": "w.pt",
                "dataset_chips": "chips/",
                "dataset_labels": "labels.geojson",
                "hyperparameters": {"batch_size": 4},
            }
        }
        errors = validate_pipeline_config(config, is_training=True)
        assert any("epochs" in e for e in errors)

    def test_valid_inference_config(self):
        config = {"parameters": {"model_uri": "s3://model.pt", "input_images": "/data/"}}
        assert validate_pipeline_config(config, is_training=False) == []

    def test_missing_inference_parameter(self):
        config = {"parameters": {"model_uri": "s3://model.pt"}}
        errors = validate_pipeline_config(config, is_training=False)
        assert any("input_images" in e for e in errors)


class TestValidatePredictionsGeojson:
    def test_valid_feature_collection(self):
        geojson = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [0, 0]},
                    "properties": {"class": 1},
                }
            ],
        }
        assert validate_predictions_geojson(geojson) == []

    def test_wrong_type(self):
        errors = validate_predictions_geojson({"type": "Feature"})
        assert any("FeatureCollection" in e for e in errors)

    def test_features_not_list(self):
        errors = validate_predictions_geojson({"type": "FeatureCollection", "features": "bad"})
        assert any("list" in e for e in errors)

    def test_feature_missing_geometry(self):
        geojson = {
            "type": "FeatureCollection",
            "features": [{"type": "Feature", "properties": {}}],
        }
        errors = validate_predictions_geojson(geojson)
        assert any("geometry" in e for e in errors)


def _model_with_prediction_variables() -> pystac.Item:
    return pystac.Item.from_file(str(_BUILDINGS_STAC_ITEM))


def _polygon_predictions(*properties: dict) -> dict:
    square = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
    return {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": square, "properties": props} for props in properties],
    }


class TestPredictionVariables:
    def test_item_with_declared_variables_is_valid(self):
        assert validate_item(_model_with_prediction_variables()) == []

    def test_base_model_without_a_confidence_output_is_rejected(self):
        model = _model_with_prediction_variables()
        output = next(o for o in model.properties["mlm:output"] if o.get("variables"))
        output["variables"] = ["class"]
        del model.properties["cube:variables"]["confidence"]

        assert "mlm:output 'buildings' must declare a 'confidence' variable" in validate_item(model)

    def test_base_model_confidence_outside_zero_to_one_is_rejected(self):
        model = _model_with_prediction_variables()
        model.properties["cube:variables"]["confidence"]["extent"] = [0, 100]

        assert "cube:variables 'confidence' must have an extent of [0, 1]" in validate_item(model)

    def test_item_rejects_output_variable_missing_from_cube_variables(self):
        model = _model_with_prediction_variables()
        del model.properties["cube:variables"]["confidence"]

        assert "mlm:output 'buildings' variable 'confidence' has no entry in cube:variables" in validate_item(model)

    def test_predictions_carrying_every_declared_variable_pass(self):
        model = _model_with_prediction_variables()
        model.properties["cube:variables"]["class"]["nodata"] = -1
        predictions = _polygon_predictions({"class": 1, "confidence": 0.9}, {"class": -1, "confidence": 0.1})

        assert validate_predictions_geojson(predictions, model) == []

    def test_predictions_missing_a_declared_variable_fail(self):
        predictions = _polygon_predictions({"class": 1})

        assert validate_predictions_geojson(predictions, _model_with_prediction_variables()) == [
            "features[0].properties missing declared variable 'confidence'"
        ]

    def test_predictions_with_null_properties_fail(self):
        predictions = _polygon_predictions({"class": 1, "confidence": 0.5})
        predictions["features"][0]["properties"] = None

        assert validate_predictions_geojson(predictions, _model_with_prediction_variables()) == [
            "features[0].properties missing declared variable 'class'",
            "features[0].properties missing declared variable 'confidence'",
        ]

    def test_predictions_with_undeclared_class_value_fail(self):
        predictions = _polygon_predictions({"class": 7, "confidence": 0.5})

        assert validate_predictions_geojson(predictions, _model_with_prediction_variables()) == [
            "features[0].properties.class=7 not in declared values [1]"
        ]


class TestValidateMetricsAgainstSpec:
    def test_all_metrics_present(self):
        model = _model()
        errors = validate_metrics_against_spec({"accuracy": 0.95}, model)
        assert errors == []

    def test_missing_declared_metric(self):
        model = _model()
        errors = validate_metrics_against_spec({}, model)
        assert errors == ["Missing declared metric: accuracy"]

    def test_no_spec_allows_any_metrics(self):
        model = _model()
        model.properties["fair:metrics_spec"] = []
        assert validate_metrics_against_spec({"anything": 1.0}, model) == []


class TestValidatePredictionsGeojsonGeometryType:
    def _polygon_model(self):
        m = _model(keywords=["building", "semantic-segmentation", "polygon"])
        return m

    def test_polygon_keyword_accepts_polygon(self):
        geojson = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
                    "properties": {},
                }
            ],
        }
        assert validate_predictions_geojson(geojson, self._polygon_model()) == []

    def test_polygon_keyword_accepts_multipolygon(self):
        geojson = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "MultiPolygon",
                        "coordinates": [[[[0, 0], [1, 0], [1, 1], [0, 0]]]],
                    },
                    "properties": {},
                }
            ],
        }
        assert validate_predictions_geojson(geojson, self._polygon_model()) == []

    def test_polygon_keyword_rejects_point(self):
        geojson = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [0, 0]},
                    "properties": {},
                }
            ],
        }
        errors = validate_predictions_geojson(geojson, self._polygon_model())
        assert any("not allowed" in e for e in errors)

    def test_no_base_model_skips_geometry_check(self):
        geojson = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [0, 0]},
                    "properties": {},
                }
            ],
        }
        assert validate_predictions_geojson(geojson) == []


class TestValidateHyperparameters:
    def _model_with_spec(self):
        m = _model()
        m.properties["fair:hyperparameters_spec"] = [
            {
                "key": "epochs",
                "type": "int",
                "default": 5,
                "min": 1,
                "max": 500,
                "description": "Number of training epochs",
            },
            {
                "key": "learning_rate",
                "type": "float",
                "default": 0.001,
                "min": 1e-7,
                "max": 1.0,
                "description": "Optimizer learning rate",
            },
            {
                "key": "optimizer",
                "type": "str",
                "default": "AdamW",
                "values": ["AdamW", "Adam", "SGD"],
                "description": "Optimizer algorithm",
            },
            {
                "key": "freeze_backbone",
                "type": "bool",
                "default": False,
                "description": "Whether to freeze backbone weights",
            },
        ]
        return m

    def test_valid_hyperparameters(self):
        m = self._model_with_spec()
        hp = {"epochs": 10, "learning_rate": 0.01, "optimizer": "Adam", "freeze_backbone": True}
        assert validate_hyperparameters(hp, m) == []

    def test_wrong_type_int(self):
        m = self._model_with_spec()
        errors = validate_hyperparameters({"epochs": "five"}, m)
        assert any("expected type 'int'" in e for e in errors)

    def test_wrong_type_float(self):
        m = self._model_with_spec()
        errors = validate_hyperparameters({"learning_rate": "fast"}, m)
        assert any("expected type 'float'" in e for e in errors)

    def test_int_accepted_as_float(self):
        m = self._model_with_spec()
        assert validate_hyperparameters({"learning_rate": 1}, m) == []

    def test_wrong_type_bool(self):
        m = self._model_with_spec()
        errors = validate_hyperparameters({"freeze_backbone": 1}, m)
        assert any("expected type 'bool'" in e for e in errors)

    def test_bool_is_not_accepted_as_a_number(self):
        m = self._model_with_spec()
        errors = validate_hyperparameters({"epochs": True, "learning_rate": False}, m)
        assert sum("expected type" in e for e in errors) == 2

    def test_non_finite_number_is_rejected(self):
        m = self._model_with_spec()
        errors = validate_hyperparameters({"learning_rate": float("nan")}, m)
        assert any("not a finite number" in e for e in errors)

    def test_invalid_enum_value(self):
        m = self._model_with_spec()
        errors = validate_hyperparameters({"optimizer": "RMSprop"}, m)
        assert any("not in allowed values" in e for e in errors)

    def test_unknown_key_ignored(self):
        m = self._model_with_spec()
        assert validate_hyperparameters({"custom_param": 42}, m) == []

    def test_no_spec_skips_validation(self):
        m = _model()
        assert validate_hyperparameters({"anything": "goes"}, m) == []

    def test_below_minimum(self):
        m = self._model_with_spec()
        errors = validate_hyperparameters({"epochs": 0}, m)
        assert any("below minimum" in e for e in errors)

    def test_above_maximum(self):
        m = self._model_with_spec()
        errors = validate_hyperparameters({"epochs": 999}, m)
        assert any("above maximum" in e for e in errors)

    def test_float_below_minimum(self):
        m = self._model_with_spec()
        errors = validate_hyperparameters({"learning_rate": 1e-9}, m)
        assert any("below minimum" in e for e in errors)

    def test_float_above_maximum(self):
        m = self._model_with_spec()
        errors = validate_hyperparameters({"learning_rate": 5.0}, m)
        assert any("above maximum" in e for e in errors)

    def test_at_boundary_values(self):
        m = self._model_with_spec()
        assert validate_hyperparameters({"epochs": 1}, m) == []
        assert validate_hyperparameters({"epochs": 500}, m) == []
        assert validate_hyperparameters({"learning_rate": 1e-7}, m) == []
        assert validate_hyperparameters({"learning_rate": 1.0}, m) == []


class TestHyperparametersSpecCoverage:
    _FULL_SPEC: ClassVar[list[dict]] = [
        {"key": "epochs", "type": "int", "default": 10, "description": "Number of training epochs"},
        {"key": "batch_size", "type": "int", "default": 4, "description": "Samples per batch"},
        {"key": "learning_rate", "type": "float", "default": 0.001, "description": "Optimizer LR"},
        {"key": "confidence_threshold", "type": "float", "default": 0.5, "description": "Inference threshold"},
    ]

    def _item_with_full_spec(self) -> pystac.Item:
        item = _valid_base_model()
        item.properties["fair:hyperparameters_spec"] = copy.deepcopy(self._FULL_SPEC)
        return item

    def test_valid_coverage_passes(self):
        item = self._item_with_full_spec()
        errors = validate_item(item)
        assert not any("has no matching entry in fair:hyperparameters_spec" in e for e in errors)
        assert not any("missing required fields" in e for e in errors)

    def test_training_key_missing_from_spec(self):
        item = self._item_with_full_spec()
        item.properties["mlm:hyperparameters"]["training.custom_param"] = 99
        errors = validate_item(item)
        assert any("training.custom_param" in e and "has no matching entry" in e for e in errors)

    def test_inference_key_missing_from_spec(self):
        item = self._item_with_full_spec()
        item.properties["mlm:hyperparameters"]["inference.new_param"] = 0.9
        errors = validate_item(item)
        assert any("inference.new_param" in e and "has no matching entry" in e for e in errors)

    def test_spec_entry_missing_type(self):
        item = self._item_with_full_spec()
        del item.properties["fair:hyperparameters_spec"][0]["type"]
        errors = validate_item(item)
        assert any("missing required fields" in e and "type" in e for e in errors)

    def test_spec_entry_missing_default(self):
        item = self._item_with_full_spec()
        del item.properties["fair:hyperparameters_spec"][0]["default"]
        errors = validate_item(item)
        assert any("missing required fields" in e and "default" in e for e in errors)

    def test_spec_entry_missing_description(self):
        item = self._item_with_full_spec()
        del item.properties["fair:hyperparameters_spec"][0]["description"]
        errors = validate_item(item)
        assert any("missing required fields" in e and "description" in e for e in errors)

    def test_no_spec_skips_coverage_check(self):
        item = _valid_base_model()
        item.properties.pop("fair:hyperparameters_spec", None)
        errors = validate_item(item)
        assert not any("has no matching entry in fair:hyperparameters_spec" in e for e in errors)


class TestRegisterFairSchemas:
    def test_returns_early_when_validator_is_not_jsonschema(self, monkeypatch) -> None:
        from pystac.validation import RegisteredValidator

        from fair.schemas import register_fair_schemas

        class _NonJsonValidator:
            def __init__(self) -> None:
                self.schema_cache: dict[str, object] = {}

        instance = _NonJsonValidator()
        monkeypatch.setattr(RegisteredValidator, "get_validator", staticmethod(lambda: instance))
        register_fair_schemas()
        assert instance.schema_cache == {}


@pytest.mark.parametrize("wildcard", ["*", ["*"]])
def test_wildcard_vocabulary_accepts_any_keyword(wildcard):
    item = _valid_base_model()
    item.properties["keywords"] = ["alien", "spaceport"]
    with patch("fair.stac.validators._load_keywords_schema", return_value=_schema_with_allowed_keywords(wildcard)):
        assert validate_item(item) == []


@pytest.mark.parametrize("wildcard", ["*", ["*"]])
def test_wildcard_vocabulary_accepts_any_keyword_in_compatibility(tmp_path, wildcard):
    with patch("fair.stac.validators._load_keywords_schema", return_value=_schema_with_allowed_keywords(wildcard)):
        errors = validate_compatibility(
            _model(keywords=["alien"]),
            _dataset(tmp_path, keywords=["alien"]),
        )
    assert errors == []


def test_wildcard_vocabulary_still_requires_a_shared_keyword(tmp_path):
    """`*` opens the vocabulary; it does not waive model/dataset overlap."""
    with patch("fair.stac.validators._load_keywords_schema", return_value=_schema_with_allowed_keywords("*")):
        errors = validate_compatibility(
            _model(keywords=["alien"]),
            _dataset(tmp_path, keywords=["spaceport"]),
        )
    assert any("No keywords in common" in e for e in errors)
    assert not any("Unknown" in e for e in errors)


def _prediction_only_base_model():
    item = _valid_base_model()
    batch_runtime = item.assets.pop("mlm:training")
    batch_runtime.roles = ["mlm:inference-runtime"]
    item.add_asset("batch-inference", batch_runtime)
    del item.assets["checkpoint"]
    del item.properties["fair:metrics_spec"]
    del item.properties["fair:split_spec"]
    return item


class TestPredictionOnlyBaseModel:
    def test_a_model_without_training_runtime_or_checkpoint_is_valid(self):
        assert validate_item(_prediction_only_base_model()) == []

    def test_a_prediction_only_model_needs_no_training_keys(self):
        item = _prediction_only_base_model()
        for key in ("epochs", "batch_size", "learning_rate"):
            del item.properties["mlm:hyperparameters"][f"training.{key}"]
            item.properties["fair:hyperparameters_spec"] = [
                s for s in item.properties["fair:hyperparameters_spec"] if s["key"] != key
            ]
        assert validate_item(item) == []

    def test_a_prediction_only_model_still_needs_its_onnx(self):
        item = _prediction_only_base_model()
        item.add_asset("onnx", item.assets.pop("model"))

        assert any("'model' is a required property" in error for error in validate_item(item))

    def test_a_trainable_model_still_needs_its_checkpoint(self):
        item = _valid_base_model()
        del item.assets["checkpoint"]

        assert any("'checkpoint' is a required property" in error for error in validate_item(item))

    @pytest.mark.parametrize("training_spec", ["fair:metrics_spec", "fair:split_spec"])
    def test_a_trainable_model_still_needs_its_training_specs(self, training_spec):
        item = _valid_base_model()
        del item.properties[training_spec]

        assert any(f"'{training_spec}' is a required property" in error for error in validate_item(item))

    @pytest.mark.parametrize(
        ("asset_keys", "expected"),
        [
            (("mlm:training", "batch-inference"), "mlm:training"),
            (("batch-inference", "mlm:inference"), "batch-inference"),
            (("mlm:inference",), None),
        ],
    )
    def test_batch_runtime_prefers_the_training_image_and_never_the_serving_image(self, asset_keys, expected):
        assets = {key: key for key in asset_keys}

        assert batch_runtime(assets) == expected

    def test_only_the_onnx_url_is_required_without_a_training_runtime(self):
        assert required_model_asset_keys(_prediction_only_base_model()) == ("model",)
        assert required_model_asset_keys(_valid_base_model()) == ("checkpoint", "model")


@pytest.mark.parametrize(
    ("tags", "valid"),
    [({"natural": ["tree"]}, True), ({"natural": "tree"}, False), ({"natural": []}, False), (["tree"], False)],
)
def test_osm_tags_map_each_key_to_a_list_of_values(tags, valid):
    model = _model()
    model.properties["mlm:output"] = [{"classification:classes": [{"name": "tree", "value": 1, "fair:osm_tags": tags}]}]

    with patch.object(model, "validate", return_value=None):
        errors = validate_item(model)

    assert any("fair:osm_tags must map" in e for e in errors) is not valid


@pytest.mark.parametrize(("tags", "valid"), [({"building": ["*"]}, True), ({"building": "*"}, False)])
def test_parameter_osm_tags_map_each_key_to_a_list_of_values(tags, valid):
    model = _model()
    model.properties["fair:hyperparameters_spec"] = [
        {"key": "buildings_geojson_uri", "type": "str", "default": "", "fair:osm_tags": tags}
    ]

    with patch.object(model, "validate", return_value=None):
        errors = validate_item(model)

    assert any("parameter 'buildings_geojson_uri': fair:osm_tags must map" in e for e in errors) is not valid


_BASE_MODEL_ITEM = Path(__file__).parents[1] / "models" / "dinov3_convnext_buildings" / "stac-item.json"


def _model_declaring(resources: dict[str, str]) -> pystac.Item:
    model = pystac.Item.from_file(str(_BASE_MODEL_ITEM))
    for key in ("fair:cpu_request", "fair:cpu_limit", "fair:memory_request", "fair:memory_limit"):
        model.properties.pop(key, None)
    model.properties.update(resources)
    return model


@pytest.mark.parametrize(
    "resources",
    [
        {"fair:cpu_request": "500m", "fair:cpu_limit": "4"},
        {"fair:cpu_request": "0.5", "fair:cpu_limit": "4000m"},
        {"fair:memory_request": "4Gi", "fair:memory_limit": "8Gi"},
        {"fair:memory_request": "0.5Gi", "fair:memory_limit": "16Gi", "fair:cpu_limit": "1"},
    ],
)
def test_resources_within_the_accepted_range_are_valid(resources):
    assert validate_item(_model_declaring(resources)) == []


@pytest.mark.parametrize(
    ("resources", "key"),
    [
        ({"fair:memory_request": "4Gi", "fair:memory_limit": "32Gi"}, "32Gi"),
        ({"fair:memory_request": "100Mi", "fair:memory_limit": "1Gi"}, "100Mi"),
        ({"fair:cpu_limit": "8"}, "'8'"),
        ({"fair:cpu_limit": "4001m"}, "4001m"),
        ({"fair:cpu_limit": "50m"}, "50m"),
        ({"fair:cpu_limit": "1.0005"}, "1.0005"),
    ],
)
def test_resources_outside_the_accepted_range_are_rejected(resources, key):
    assert any(key in error for error in validate_item(_model_declaring(resources)))


@pytest.mark.parametrize(
    ("resources", "missing"),
    [
        ({"fair:memory_request": "4Gi"}, "fair:memory_limit"),
        ({"fair:memory_limit": "4Gi"}, "fair:memory_request"),
        ({"fair:cpu_request": "1"}, "fair:cpu_limit"),
    ],
)
def test_a_paired_resource_needs_its_pair(resources, missing):
    assert any(missing in error for error in validate_item(_model_declaring(resources)))


@pytest.mark.parametrize(
    "resources",
    [
        {"fair:memory_request": "8Gi", "fair:memory_limit": "4Gi"},
        {"fair:cpu_request": "2", "fair:cpu_limit": "500m"},
    ],
)
def test_a_limit_below_its_request_is_rejected(resources):
    assert any("below" in error for error in validate_item(_model_declaring(resources)))


def test_both_local_model_schema_versions_are_bundled_under_their_own_url():
    from fair.schemas import load_fair_schemas

    schemas = load_fair_schemas()
    assert [schemas[url]["$id"] for url in FAIR_LOCAL_MODEL_SCHEMAS] == list(FAIR_LOCAL_MODEL_SCHEMAS)
    assert (
        "splits" not in schemas[FAIR_LOCAL_MODEL_SCHEMAS[0]]["oneOf"][0]["allOf"][1]["properties"]["assets"]["required"]
    )
    assert "splits" in schemas[FAIR_LOCAL_MODEL_SCHEMAS[1]]["oneOf"][0]["allOf"][1]["properties"]["assets"]["required"]
