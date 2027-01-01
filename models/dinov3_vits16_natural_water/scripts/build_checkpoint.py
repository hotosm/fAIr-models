"""Build the base model's published weights from its training output (run R5).

best_ema.pt, the training output, holds only what training changed (decoder and the last 4 ViT blocks). This
script loads the pretrained DINOv3 ViT-S/16 encoder, overlays best_ema.pt, checks that nothing is missing or left over,
and writes:

    <out-dir>/dinov3_vits16_natural_water.pt    full checkpoint (the STAC item's `checkpoint` asset)
    <out-dir>/dinov3_vits16_natural_water.onnx  ONNX graph, opset 18 (the STAC item's `model` asset)

Run from the repository root:

    python -m models.dinov3_vits16_natural_water.scripts.build_checkpoint --ema path/to/best_ema.pt --out-dir weights
"""

import argparse
import tempfile
import urllib.request
from pathlib import Path

import torch

from models.dinov3_vits16_natural_water import net


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ema", type=Path, required=True, help="best_ema.pt from the R5 run")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, help="local DINOv3 ViT-S/16 weights; downloaded when omitted")
    args = parser.parse_args()

    encoder_path = args.encoder
    if encoder_path is None:
        encoder_path = Path(tempfile.gettempdir()) / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
        if not encoder_path.exists():
            urllib.request.urlretrieve(net.ENCODER_URL, encoder_path)

    model = net.WaterSegmenter(net.new_encoder(encoder_path))
    ema = torch.load(args.ema, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ema, strict=False)
    if unexpected:
        raise SystemExit(f"best_ema.pt has keys the network does not: {unexpected[:5]}")
    not_loaded = model.trainable_names() & set(missing)
    if not_loaded:
        raise SystemExit(f"best_ema.pt lacks trained weights: {sorted(not_loaded)[:5]}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out_dir / "dinov3_vits16_natural_water.pt"
    onnx_path = args.out_dir / "dinov3_vits16_natural_water.onnx"
    model.eval()
    net.save(model, checkpoint)
    net.export_onnx(model, onnx_path)

    reloaded = net.load(checkpoint)
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        diff = (reloaded.probabilities(x) - model.probabilities(x)).abs().max().item()
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"wrote {checkpoint} ({checkpoint.stat().st_size / 1e6:.1f} MB) and {onnx_path} "
        f"({onnx_path.stat().st_size / 1e6:.1f} MB) | parameters {n_params} | reload max diff {diff:.2e}"
    )


if __name__ == "__main__":
    main()
