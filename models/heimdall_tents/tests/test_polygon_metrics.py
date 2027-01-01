"""Synthetic objects only; no unseen project imagery or accuracy scores."""

import hashlib
import json
from pathlib import Path

import pytest
from shapely.geometry import box

from models.heimdall_tents.object_eval import OBJECT_KEYS, compare_objects, object_metrics, score_objects


def row(g, cls=1):
    return {"geometry": g, "class": cls}


DOMAIN = box(0, 0, 20, 20)


def test_perfect_polygon():
    r = compare_objects([row(box(2, 2, 6, 6))], [row(box(2, 2, 6, 6))], DOMAIN)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 0, 0)
    assert object_metrics(r)[OBJECT_KEYS[2]] == 1


def test_wrong_class_does_not_match():
    r = compare_objects([row(box(2, 2, 6, 6))], [row(box(2, 2, 6, 6), 2)], DOMAIN)
    assert (r["tp"], r["fp"], r["fn"]) == (0, 1, 1)


def test_split_penalized_once():
    r = compare_objects([row(box(2, 2, 6, 6))], [row(box(2, 2, 4, 6)), row(box(4, 2, 6, 6))], DOMAIN)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 0)


def test_merge_penalized_once():
    r = compare_objects([row(box(2, 2, 4, 6)), row(box(4, 2, 6, 6))], [row(box(2, 2, 6, 6))], DOMAIN)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 0, 1)


def test_empty_is_undefined_not_perfect():
    r = compare_objects([], [], DOMAIN)
    assert object_metrics(r) == {}
    assert r["tp"] == r["fp"] == r["fn"] == 0


def test_empty_predictions_counts_missed_truth():
    r = compare_objects([row(box(2, 2, 6, 6))], [], DOMAIN)
    assert r["fn"] == 1
    assert object_metrics(r)[OBJECT_KEYS[2]] == 0


def test_negative_with_prediction_counts_false_positive():
    r = compare_objects([], [row(box(2, 2, 6, 6))], DOMAIN)
    assert r["fp"] == 1
    assert object_metrics(r) == {}


def test_ignore_censors_whole_objects_without_clipping():
    r = compare_objects([row(box(2, 2, 6, 6))], [row(box(2, 2, 6, 6))], DOMAIN, box(5, 5, 7, 7))
    assert r["censored_truth"] == r["censored_predictions"] == 1
    assert r["tp"] == r["fp"] == r["fn"] == 0


def test_roi_edge_censored():
    r = compare_objects([row(box(0, 2, 6, 6))], [row(box(0, 2, 6, 6))], DOMAIN)
    assert r["censored_truth"] == 1 and r["censored_predictions"] == 1


def test_invalid_instance_refused():
    with pytest.raises(ValueError):
        compare_objects([row(box(1, 1, 2, 2), True)], [], DOMAIN)


def test_semantic_only_truth_abstains(tmp_path):
    labels = tmp_path / "labels.geojson"
    labels.write_text("{}")
    scores, record = score_objects(None, [], labels, [], {})
    assert scores == {} and record["status"] == "abstain"


def test_tampered_instance_review_refused(tmp_path):
    labels = tmp_path / "labels.geojson"
    labels.write_text("{}")
    (tmp_path / "instance_review.json").write_text("{}")
    with pytest.raises(ValueError, match="fingerprint"):
        score_objects(None, [], labels, [], {"instance_review_sha256": "0" * 64})


def test_schema_declares_conditional_object_metrics():
    item = json.loads((Path(__file__).parents[1] / "stac-item.json").read_text())
    # A partial dataset must be promotable without manufacturing object scores.
    import pystac as stac_api

    from fair.stac.validators import validate_metrics_against_spec as check

    props = item["properties"]
    declared = {field["key"] for field in props["fair:metrics_spec"]}
    assert declared == {"tent_iou", "tent_dice", "tent_recall"}
    pixel = {key: 0.5 for key in declared}
    assert check(pixel, stac_api.Item.from_dict(item)) == []
    conditional = props["heimdall:conditional_metrics"]["spec"]
    assert {field["key"] for field in conditional} == set(OBJECT_KEYS)
    # Preserve the stricter contract when activating the complete-instance profile.
    props["fair:metrics_spec"] = props["fair:metrics_spec"] + conditional
    keys = {x["key"] for x in item["properties"]["fair:metrics_spec"]}
    assert set(OBJECT_KEYS) <= keys
    assert "abstain" in item["properties"]["heimdall:conditional_metrics"]["missing"]
    import pystac

    from fair.stac.validators import validate_metrics_against_spec

    stac = pystac.Item.from_dict(item)
    complete = {key: 0.5 for key in keys}
    assert validate_metrics_against_spec(complete, stac) == []
    abstained = {key: v for key, v in complete.items() if key not in OBJECT_KEYS}
    assert len(validate_metrics_against_spec(abstained, stac)) == 3


def test_actual_model_polygons_and_pipeline_logging(tmp_path, monkeypatch):
    import torch

    from models.heimdall_tents import pipeline as module
    from models.heimdall_tents.fair_data import plan_split
    from models.heimdall_tents.tests.conftest import create_toy_data

    class Toy(torch.nn.Module):
        def forward(self, x):
            logits = torch.zeros((1, 2, 256, 256))
            logits[:, 0] = 10
            logits[:, 1, 80:160, 72:152] = 20
            return logits

    fixture = create_toy_data(tmp_path)
    labels = fixture["labels"] / "labels.geojson"
    doc = json.loads(labels.read_text())
    for i, f in enumerate(doc["features"]):
        f["properties"]["instance_id"] = "synthetic-" + str(i)
    labels.write_text(json.dumps(doc))
    paths = sorted(fixture["chips"].glob("*.tif"))
    names = [x.name for x in paths]
    sidecar = fixture["labels"] / "instance_review.json"
    sidecar.write_text(
        json.dumps(
            {
                "accepted": True,
                "labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
                "complete_chip_names": names,
            }
        )
    )
    hp = {"instance_review_sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest()}
    from models.heimdall_tents import coverage_adapter as ca

    monkeypatch.setattr(ca, "COMPLETE", frozenset({(ca.digest(labels.read_bytes()), ca.roster(paths))}))
    ca.preflight(paths, labels, hp)
    actual, record = score_objects(Toy(), paths, labels, names, hp)
    assert actual[OBJECT_KEYS[2]] == 1 and record["counts"]["tp"] == 4
    base = tmp_path / "checkpoint.pt"
    base.write_bytes(b"synthetic-unpacked-by-test-only")
    logged = []
    baseline = []
    evaluated = []
    monkeypatch.setattr(module, "verify_split", lambda *a: None)
    monkeypatch.setattr("models.heimdall_tents.fusion_model.unpack_checkpoint", lambda *a: (Toy(), {}))
    monkeypatch.setattr(module, "log_metadata", lambda **kw: logged.append(kw))
    monkeypatch.setattr(module, "log_baseline_metrics", lambda m: baseline.append(m))
    monkeypatch.setattr(module, "log_evaluation_results", lambda m: evaluated.append(m))
    split = plan_split(names, val_ratio=0.5)
    result = module.evaluate_model.entrypoint(
        b"test", {"image": str(fixture["chips"])}, str(labels), hp, split, str(base)
    )
    assert set(OBJECT_KEYS) <= result.keys() and set(OBJECT_KEYS) <= baseline[0].keys()
    assert evaluated[0] == result
    assert any("heimdall/polygon_evaluation" in x.get("metadata", {}) for x in logged)


def test_linked_metrics_cover_both_promotion_arms():
    import pystac

    from fair.stac.validators import validate_metrics_against_spec
    from models.heimdall_tents.native import pool

    item = pystac.Item.from_file(str(Path(__file__).parents[1] / "stac-item.json"))
    required = {field["key"] for field in item.properties["fair:metrics_spec"]}
    assert set(item.properties["fair:metrics"]) == required | set(OBJECT_KEYS)
    for hits in (0, 1):
        row = dict(
            tp=hits, fp=0, fn=1 - hits, total_predictions=hits, censored_predictions=0, pixels=[8, 0, 1 - hits, hits]
        )
        scores = pool([row])["metrics"]
        assert set(scores) == required | set(OBJECT_KEYS)
        assert scores["tent_object_f1"] == hits
        assert validate_metrics_against_spec(scores, item) == []
        with pytest.raises(ValueError, match="no eligible validation instances"):
            pool([{**row, "tp": 0, "fn": 0}])
