"""A separate worker must publish the exact graph checked by the fitting process."""

import io
from unittest.mock import Mock

import pytest
import torch

from models.heimdall_tents import compatible_export, endpoint, fusion_model, linked, native, pipeline
from models.heimdall_tents.reviewed import digest, stable


class Tiny(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder_config_json = "{}"
        self.lineage = {}
        self.register_buffer("frozen", torch.ones(1))

    def add_residual(self):
        self.correction = torch.nn.Linear(1, 1)


@pytest.fixture
def sealed(monkeypatch):
    monkeypatch.setattr(fusion_model, "CombinedTentModel", Tiny)
    monkeypatch.setattr(compatible_export, "export_compatible_onnx", Mock(side_effect=AssertionError("re-export")))
    model = Tiny({})
    model.add_residual()
    state = digest(b"".join(v.detach().numpy().tobytes() for v in model.correction.parameters()))
    monkeypatch.setattr(linked, "FROZEN_STATE", native.frozen_hash(model))
    blob = b"synthetic training artifact"
    proof = dict(
        state_sha256=state,
        arm="train-only",
        model_sha256=endpoint.state_digest(model.state_dict(), model.encoder_config_json),
        pixels=65536,
        threshold_disagreements=0,
        onnx=digest(blob),
    )
    record = dict(
        mode=linked.SCOPE,
        selected_epoch=1,
        selected={},
        endpoint={},
        updates=24,
        curve=[0.1] * 24,
        parameters=1873,
        checkpoint=linked.BASE,
        frozen_sha256=linked.FROZEN_STATE,
        endpoint_sha256=state,
        scored_once=True,
        export=proof,
    )
    record["record_digest"] = stable(record)
    return fusion_model.pack_checkpoint(model, training_record=record, sealed_onnx=blob), blob


def test_returns_the_sealed_bytes_without_exporting(sealed):
    raw, blob = sealed
    assert pipeline.export_onnx.entrypoint(raw) == blob


@pytest.mark.parametrize(
    "mutation", ["missing", "byte", "dtype", "shape", "frozen", "correction", "cast", "config", "receipt"]
)
def test_reject_changed_artifact(sealed, mutation):
    raw, _ = sealed
    p = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if mutation == "missing":
        del p["sealed_onnx"]
    elif mutation == "byte":
        p["sealed_onnx"][0] ^= 1
    elif mutation == "dtype":
        p["sealed_onnx"] = p["sealed_onnx"].to(torch.int32)
    elif mutation == "shape":
        p["sealed_onnx"] = p["sealed_onnx"].unsqueeze(0)
    elif mutation == "frozen":
        p["state_dict"]["frozen"] += 1
    elif mutation == "correction":
        p["state_dict"]["correction.bias"] += 1
    elif mutation == "cast":
        p["state_dict"]["frozen"] = p["state_dict"]["frozen"].double()
    elif mutation == "config":
        p["encoder_config_json"] = '{"different":true}'
    else:
        p["training_record"]["export"]["onnx"] = "0" * 64
    buf = io.BytesIO()
    torch.save(p, buf)
    with pytest.raises(ValueError):
        pipeline.export_onnx.entrypoint(buf.getvalue())
