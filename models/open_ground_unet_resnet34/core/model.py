import io
from pathlib import Path

import segmentation_models_pytorch as smp
import torch

from .config import CLASS_NAMES, NUM_CLASSES, SCHEMA


def make_model():
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
    )


def checkpoint_bytes(model):
    output = io.BytesIO()
    torch.save(
        {
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "architecture": "unet_resnet34",
            "schema_id": SCHEMA["schema_id"],
            "class_names": CLASS_NAMES,
        },
        output,
    )
    return output.getvalue()


def load_model(source, trusted_legacy=False):
    handle = io.BytesIO(source) if isinstance(source, bytes) else Path(source)
    checkpoint = torch.load(handle, map_location="cpu", weights_only=not trusted_legacy)
    architecture = checkpoint.get("architecture", checkpoint.get("config", {}).get("architecture"))
    if architecture != "unet_resnet34" or checkpoint.get("class_names") != CLASS_NAMES:
        raise ValueError("Checkpoint architecture or class order does not match this model")
    if not trusted_legacy and checkpoint.get("schema_id", SCHEMA["schema_id"]) != SCHEMA["schema_id"]:
        raise ValueError("Checkpoint label schema does not match")
    model = make_model()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval()


def export_model(model):
    import onnx

    output = io.BytesIO()
    torch.onnx.export(
        model.cpu().eval(),
        torch.zeros(1, 3, 256, 256),
        output,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    result = output.getvalue()
    onnx.checker.check_model(onnx.load_from_string(result))
    return result
