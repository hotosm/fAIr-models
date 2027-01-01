"""Export the single-pass tent segmenter as self-contained ONNX bytes."""

from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from typing import Any

from .core import CHANNELS, CLASSES

CHIP_SIZE = 256


def _shape(value: Any) -> tuple[int, ...]:
    dimensions = value.type.tensor_type.shape.dim
    if any(not dim.HasField("dim_value") for dim in dimensions):
        raise ValueError("ONNX model has an unexpected dynamic dimension")
    return tuple(dim.dim_value for dim in dimensions)


def export_onnx(model: Any) -> bytes:
    """Return a checked, embedded-weight ONNX model for 256-pixel RGB chips."""
    import torch

    if not isinstance(model, torch.nn.Module):
        raise TypeError("A PyTorch model is required")
    import onnx

    export_model = deepcopy(model).cpu().eval()
    sample = torch.zeros((1, CHANNELS, CHIP_SIZE, CHIP_SIZE), dtype=torch.float32)
    with torch.inference_mode():
        actual = export_model(sample)
        if not isinstance(actual, torch.Tensor) or actual.shape != (1, CLASSES, CHIP_SIZE, CHIP_SIZE):
            raise ValueError("Model must return [1,2,256,256] logits")
        output = BytesIO()
        torch.onnx.export(
            export_model,
            sample,
            output,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["image"],
            output_names=["logits"],
            dynamo=False,
        )
    encoded = output.getvalue()
    graph = onnx.load_from_string(encoded)
    onnx.checker.check_model(graph)
    if len(graph.graph.input) != 1 or len(graph.graph.output) != 1:
        raise ValueError("ONNX model must expose one input and one output")
    if _shape(graph.graph.input[0]) != (1, CHANNELS, CHIP_SIZE, CHIP_SIZE):
        raise ValueError("ONNX RGB input shape changed")
    if _shape(graph.graph.output[0]) != (1, CLASSES, CHIP_SIZE, CHIP_SIZE):
        raise ValueError("ONNX two-logit output shape changed")
    if any(onnx.external_data_helper.uses_external_data(weight) for weight in graph.graph.initializer):
        raise ValueError("ONNX export depends on external weight files")
    return encoded


def export_synthetic_core() -> bytes:
    """Build an untrained model without downloading encoder weights for checks."""
    from .core import build_model

    return export_onnx(build_model(pretrained=False))
