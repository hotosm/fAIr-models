"""Build the base model's checkpoint and ONNX export from DINOv3's ConvNeXt-T and the decoder of
LundAISociety/hot-models v1.1-a. The ConvNeXt is gated, so the HF token must have accepted its licence. Upload both
files to where the `checkpoint` and `model` assets of stac-item.json point.

    uv run python models/lundai_convnext_buildings/scripts/build_checkpoint.py OUT_DIR
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.lundai_convnext_buildings import net


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, onnx = out / "lundai_convnext_buildings.pt", out / "lundai_convnext_buildings.onnx"
    convnext = net.new_convnext()
    convnext.load_state_dict(
        AutoModel.from_pretrained("facebook/dinov3-convnext-tiny-pretrain-lvd1689m", dtype=torch.float32).state_dict()
    )
    decoder = torch.load(
        hf_hub_download("LundAISociety/hot-models", "v1.1-a/decoder.pt"), map_location="cpu", weights_only=True
    )
    model = net.BuildingNet(convnext, net.Decoder.from_state(decoder)).eval()
    net.save(model, checkpoint)
    net.export_onnx(net.load(checkpoint), onnx)

    x = torch.randn(2, 3, net.CHIP, net.CHIP)
    with torch.no_grad():
        ref = model.probabilities(x).numpy()
    got = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    print(f"ONNX vs PyTorch: max |diff| {np.abs(got - ref).max():.2e}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
