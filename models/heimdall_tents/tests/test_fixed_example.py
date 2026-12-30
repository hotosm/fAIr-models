"""Synthetic checks only. Never read weights, fit the correction or predict."""

import ast
import contextlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from models.heimdall_tents import linked, pipeline, reviewed
from models.heimdall_tents.registry import NIJMEGEN, REGISTRY, ROOT
from models.heimdall_tents.reviewed import digest, profile, stable


def inputs():
    hp = {
        k[9:]: v
        for k, v in json.loads((ROOT / "stac-item.json").read_bytes())["properties"]["mlm:hyperparameters"].items()
        if k.startswith("training.")
    }
    p = profile(hp)
    info = dict(
        **p["buffered_split"],
        profile_sha256=NIJMEGEN,
        coverage_registry=REGISTRY,
        linked_recipe=p["recipe"],
        complete_instances={"train": 14, "val": 5},
    )
    return info, hp


def test_default_scope_fails_closed():
    info, hp = inputs()
    linked.validate_scope(info, hp)
    for patch in (
        {"coverage_registry": "0" * 64},
        {"val_chip_names": info["train_chip_names"]},
        {"complete_instances": {"train": 14, "val": 4}},
        {"linked_recipe": {**info["linked_recipe"], "steps": 25}},
    ):
        with pytest.raises(ValueError):
            linked.validate_scope({**info, **patch}, hp)
    with pytest.raises(ValueError):
        linked.validate_scope(info, {**hp, "learning_rate": 0.003})


def test_order_and_no_reselection():
    text = (ROOT / "native.py").read_text()
    assert (
        text.index("winner = FIXED_EPOCH")
        < text.index('rows("train")')
        < text.index("validate_export(state, proof)")
        < text.index('rows("val")')
    )
    for name in ["pipeline.py", "native.py", "linked.py"]:
        tree = ast.parse((ROOT / name).read_text())
        assert not any(
            isinstance(n, ast.Name) and n.id in ("choose", "reserve", "reproduction") for n in ast.walk(tree)
        )


@pytest.mark.parametrize("fault", ["arm", "state_sha256", "onnx", "threshold_disagreements", "pixels"])
def test_bad_export_rejected(fault):
    proof = dict(arm="train-only", state_sha256="1" * 64, pixels=65536, onnx="a" * 64, threshold_disagreements=0)
    proof[fault] = "invalid"
    with pytest.raises(ValueError):
        linked.validate_export("1" * 64, proof)


@pytest.mark.parametrize("value", [0.2, 0.5, 0.8])
def test_steps_without_external_receipts(value, tmp_path, monkeypatch):
    info, hp = inputs()
    raw = b"synthetic base fixture"
    state = b"synthetic correction"
    base = tmp_path / "base"
    base.write_bytes(raw)
    real_profile = profile(hp)
    monkeypatch.setattr(linked, "profile", lambda _: real_profile)
    hp["base_checkpoint_sha256"] = digest(raw)
    monkeypatch.setattr(reviewed, "BASE", digest(raw))
    monkeypatch.setattr(linked, "BASE", digest(raw))
    assert real_profile["recipe"]["steps"] == 24
    proof = dict(
        arm="train-only", state_sha256=digest(state), pixels=65536, onnx=digest(b"abc"), threshold_disagreements=0
    )
    parameter = Mock()
    parameter.detach.return_value.contiguous.return_value.numpy.return_value.tobytes.return_value = state
    fake = Mock()
    fake.correction.parameters.return_value = [parameter]
    saved = {}

    def pack(_, training_record, sealed_onnx):
        assert sealed_onnx == b"abc"
        saved.update(training_record)
        return b"test result"

    def synth_run(model, paths, split, params, seal):
        linked.validate_scope(split, params)
        linked.validate_export(digest(state), seal(fake, b"", digest(state)))
        endpoint = {"metrics": {"tent_object_f1": value}}
        return dict(
            mode=linked.SCOPE,
            checkpoint=digest(raw),
            endpoint_sha256=digest(state),
            provenance=stable(info),
            frozen_sha256=linked.FROZEN_STATE,
            curve=[0.5] * 24,
            updates=24,
            parameters=1873,
            selected_epoch=1,
            train_loss=0.25,
            validation_loss=0.2,
            baseline={"metrics": {"tent_object_f1": 0.5}},
            endpoint=endpoint,
            selected=endpoint,
            scored_once=True,
        )

    for m, v in {
        "fusion_model": dict(
            file_sha=lambda f: digest(f.read_bytes()),
            unpack_checkpoint=lambda _: (fake, {"training_record": saved}),
            pack_checkpoint=pack,
        ),
        "train_combined": dict(score=Mock(side_effect=AssertionError), fit=Mock(side_effect=AssertionError)),
        "native": dict(run=synth_run, frozen_hash=lambda m: linked.FROZEN_STATE),
        "endpoint": dict(
            verify_endpoint=lambda *args: (proof, b"abc"),
            sealed_export=lambda _, payload: linked.validate_record(payload["training_record"]) or b"abc",
        ),
        "compatible_export": dict(export_compatible_onnx=Mock(side_effect=AssertionError("second export"))),
    }.items():
        monkeypatch.setitem(sys.modules, "models.heimdall_tents." + m, SimpleNamespace(**v))
    monkeypatch.setitem(sys.modules, "torch", Mock())
    monkeypatch.setitem(sys.modules, "mlflow", Mock())
    monkeypatch.setattr(pipeline, "verify_split", lambda *args: None)
    monkeypatch.setattr(pipeline, "chip_paths", lambda *args: [])
    monkeypatch.setattr(pipeline, "mlflow_training_context", lambda *args: contextlib.nullcontext())
    baseline_log, endpoint_log = Mock(), Mock()
    monkeypatch.setattr(pipeline, "log_baseline_metrics", baseline_log)
    monkeypatch.setattr(pipeline, "log_evaluation_results", endpoint_log)
    for name in ("log_loss_history", "log_metadata"):
        monkeypatch.setattr(pipeline, name, Mock())
    payload = pipeline.train_model.entrypoint({}, "unused", str(base), hp, info)
    assert payload == b"test result"
    assert saved["effective_recipe"]["learning_rate"] == 0.003 and saved["effective_recipe"]["steps"] == 24
    result = pipeline.evaluate_model.entrypoint(payload, {}, "unused", hp, info, str(base))
    assert result == {"tent_object_f1": value}
    baseline_log.assert_called_once_with({"tent_object_f1": 0.5})
    endpoint_log.assert_called_once_with(result)
    assert pipeline.export_onnx.entrypoint(payload) == b"abc"
    saved["selected_epoch"] = 0
    with pytest.raises(ValueError):
        pipeline.evaluate_model.entrypoint(payload, {}, "unused", hp, info, str(base))
    saved["selected_epoch"] = 1
    saved["baseline"]["metrics"]["tent_object_f1"] = 0.99
    with pytest.raises(ValueError):
        pipeline.export_onnx.entrypoint(payload)
