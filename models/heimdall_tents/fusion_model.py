"""Combined architecture and portable checkpoints. Training-side imports only."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import torch
from transformers import Dinov2Config, Dinov2Model

from .model.core import IMAGE_MEAN, IMAGE_STD, build_model

SCHEMA = "heimdall-fusion-checkpoint-v1"
ADAPTED = "heimdall-native-correction-v1"


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CombinedTentModel(torch.nn.Module):
    def __init__(self, config, *, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.original = build_model(pretrained=False)
        cfg = Dinov2Config.from_dict(config)
        cfg._attn_implementation = "eager"
        self.encoder = Dinov2Model(cfg)
        self.head = torch.nn.Sequential(torch.nn.Conv2d(1536, 64, 1), torch.nn.GELU(), torch.nn.Conv2d(64, 1, 1))
        for name, values in [
            ("base_mean", IMAGE_MEAN),
            ("base_std", IMAGE_STD),
            ("dino_mean", mean),
            ("dino_std", std),
        ]:
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32).reshape(1, 3, 1, 1))
        self.encoder_config_json = json.dumps(config, sort_keys=True)
        self.lineage = {}
        self.eval().requires_grad_(False)

    def add_residual(self):
        from .native import Correction

        if hasattr(self, "correction"):
            raise ValueError("Already adapted")
        with torch.random.fork_rng():
            torch.manual_seed(42)
            self.correction = Correction()
        self.eval().requires_grad_(False)

    def frozen_maps(self, x):
        a = self.original(x).softmax(1)[:, 1]
        normalized = (x * self.base_std + self.base_mean - self.dino_mean) / self.dino_std
        padded = torch.nn.functional.pad(normalized, (5, 5, 5, 5), mode="reflect")
        states = self.encoder(padded, output_hidden_states=True).hidden_states
        f = (
            torch.cat([self.encoder.layernorm(states[i])[:, 1:] for i in (3, 6, 9, 12)], 2)
            .transpose(1, 2)
            .reshape(1, 1536, 19, 19)
        )
        z = torch.nn.functional.interpolate(self.head(f), size=(266, 266), mode="bilinear", align_corners=False)[
            :, 0, 5:261, 5:261
        ]
        return a, z.sigmoid()

    def forward(self, x):
        a, other = self.frozen_maps(x)
        if hasattr(self, "correction"):
            return self.correction(x, a, other)
        p = (a + other) * 0.5
        return torch.stack((1 - p, p), 1).clamp_min(1e-30).log()


def pack_checkpoint(model, *, training_record=None, sealed_onnx=None):
    # Keep binary payloads out of metadata and use tensor storage with weights_only=True.
    extra = {}
    if sealed_onnx is not None:
        if not hasattr(model, "correction") or not isinstance(sealed_onnx, bytes) or not sealed_onnx:
            raise ValueError("Expected a linked correction and a nonempty ONNX artifact")
        extra["sealed_onnx"] = torch.frombuffer(bytearray(sealed_onnx), dtype=torch.uint8)
    buffer = BytesIO()
    torch.save(
        {
            "schema": ADAPTED if hasattr(model, "correction") else SCHEMA,
            "encoder_config_json": model.encoder_config_json,
            "state_dict": model.state_dict(),
            "lineage": model.lineage,
            "training_record": training_record or {},
            "confidence_threshold": 0.5,
            **extra,
        },
        buffer,
    )
    return buffer.getvalue()


def unpack_checkpoint(encoded):
    value = torch.load(BytesIO(encoded), map_location="cpu", weights_only=True)
    if value.get("schema") not in (SCHEMA, ADAPTED) or value.get("confidence_threshold") != 0.5:
        raise ValueError("Expected the fixed combined checkpoint schema and threshold")
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = CombinedTentModel(json.loads(value["encoder_config_json"]))
    if value["schema"] == ADAPTED:
        model.add_residual()
    model.load_state_dict(value["state_dict"], strict=True)
    model.lineage = value["lineage"]
    return model.eval().requires_grad_(False), value
