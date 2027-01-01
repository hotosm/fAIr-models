"""Serving imports and integration fixtures work without training dependencies."""

import json
import os
import subprocess
import sys
from pathlib import Path


def test_predict_without_torch(generate_toy_dataset) -> None:
    script = """
import sys
from types import SimpleNamespace

sys.modules['zenml'] = None
sys.modules['mlflow'] = None
sys.modules['torch'] = None
sys.modules['terratorch'] = None
import numpy as np
from models.roof_material_segmentation.predict import predict

class Session:
    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={
            'model_id': 'test', 'class_set': '[]', 'weight_provenance': '[]',
        })

    def get_inputs(self):
        return [SimpleNamespace(name=n) for n in ('image', 'footprint', 'has_footprint')]

    def run(self, outputs, inputs):
        assert outputs == ['logits']
        logits = np.zeros((1, 6, 256, 256), dtype=np.float32)
        logits[:, 3] = 10
        return [logits]

for footprints in (sys.argv[2],):
    result = predict(Session(), {'image': sys.argv[1]}, {'footprints_geojson_uri': open(footprints).read()})
    assert len(result['features']) == 3
    assert all(f['geometry']['type'] == 'Polygon' for f in result['features'])
    assert all(f['properties']['class'] == 3 for f in result['features'])
    assert all(0 <= f['properties']['confidence'] <= 1 for f in result['features'])
assert sys.modules['torch'] is None
assert sys.modules['terratorch'] is None
"""
    subprocess.run(
        [sys.executable, "-c", script, generate_toy_dataset["chips"], generate_toy_dataset["footprints"]],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_integration_fixture(generate_toy_dataset) -> None:
    import jsonschema
    import pystac

    from fair.schemas import load_fair_schemas
    from fair.stac.constants import FAIR_DATASET_SCHEMA
    from fair.stac.validators import validate_compatibility, validate_predictions_geojson
    from models.roof_material_segmentation.pipeline import predict, split_dataset

    from .test_footprint import FakeSession

    path = generate_toy_dataset["dataset_stac_item"]
    item = json.loads(path.read_text())
    jsonschema.validate(item, load_fair_schemas()[FAIR_DATASET_SCHEMA])
    model = pystac.Item.from_file(str(Path(__file__).parents[1] / "stac-item.json"))
    assert validate_compatibility(model, pystac.Item.from_dict(item)) == []
    labels = json.loads(Path(generate_toy_dataset["labels"]).read_text())["features"]
    names = {c["value"]: c["name"] for c in model.properties["mlm:output"][0]["classification:classes"]}
    assert all(f["properties"]["roof_material"] == names[f["properties"]["class"]] for f in labels)
    info = split_dataset.entrypoint({"image": generate_toy_dataset["chips"]}, generate_toy_dataset["labels"], {})
    assert info["train_count"] and info["val_count"]
    predictions = predict(
        FakeSession(),
        {"image": generate_toy_dataset["chips"]},
        {"footprints_geojson_uri": Path(generate_toy_dataset["footprints"]).read_text()},
    )
    assert validate_predictions_geojson(predictions, model) == []
