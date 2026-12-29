"""The network: DINOv3 ViT-S/16 (last 4 blocks trainable) -> fixed multi-scale neck -> UPerNet with mask, boundary and
signed-distance heads, plus an aux head. Same layers as the base model's training run (R5).

Training and export only; serving runs the ONNX graph and never imports this module.
"""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ENCODER_URL = "https://huggingface.co/kshitijrajsharma/dinov3/resolve/main/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
CONFIG: dict[str, Any] = {
    "taps": (2, 5, 8, 11),  # ViT blocks (0-based) whose outputs feed the neck
    "neck_scales": (4.0, 2.0, 1.0, 0.5),  # 16x16 grid -> 64, 32, 16, 8
    "unfreeze_last": 4,  # ViT blocks trained (at encoder_lr_mult x the decoder learning rate)
    "decoder_channels": 128,
}
N_TASKS = 3  # mask, boundary, signed distance
INPUT_NAME, OUTPUT_NAME = "image", "water_prob"


def _up(x: torch.Tensor, size: Any) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def cbr(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


def _pool_matrix(n_out: int, n_in: int, like: torch.Tensor) -> torch.Tensor:
    """(n_out, n_in) averaging matrix with PyTorch's adaptive pooling bins:
    [floor(i*n_in/n_out), ceil((i+1)*n_in/n_out))."""
    m = torch.zeros(n_out, n_in, dtype=like.dtype, device=like.device)
    for i in range(n_out):
        start, end = (i * n_in) // n_out, -(-((i + 1) * n_in) // n_out)
        m[i, start:end] = 1.0 / (end - start)
    return m


class AdaptiveAvgPool(nn.Module):
    """Same output as nn.AdaptiveAvgPool2d(bins), written as two matrix products so the legacy ONNX exporter can
    convert it when the input's spatial size is unknown to the tracer (it is fixed in practice: 8x8 for 256 px input).
    No parameters, so checkpoints are unchanged."""

    def __init__(self, bins: int) -> None:
        super().__init__()
        self.bins = bins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = int(x.shape[-2]), int(x.shape[-1])
        return _pool_matrix(self.bins, h, x) @ x @ _pool_matrix(self.bins, w, x).T


class PyramidPooling(nn.Module):
    def __init__(self, in_ch: int, mid_ch: int, bins: tuple[int, ...] = (1, 2, 3, 6)) -> None:
        super().__init__()
        self.stages = nn.ModuleList(
            nn.Sequential(
                AdaptiveAvgPool(b),
                nn.Conv2d(in_ch, mid_ch, 1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
            )
            for b in bins
        )
        self.bottleneck = cbr(in_ch + len(bins) * mid_ch, in_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bottleneck(torch.cat([x] + [_up(s(x), x.shape[-2:]) for s in self.stages], 1))


class UperNet(nn.Module):
    """UPerNet on a 4-scale pyramid [64, 32, 16, 8]: PPM on the coarsest map, FPN top-down, all levels fused at the
    finest scale, then upsampled x2 twice. Returns (main, aux), N_TASKS channels each."""

    def __init__(self, in_ch: int = 384, mid_ch: int = 128, n_tasks: int = N_TASKS) -> None:
        super().__init__()
        self.ppm = PyramidPooling(in_ch, mid_ch)
        self.laterals = nn.ModuleList(nn.Conv2d(in_ch, mid_ch, 1) for _ in range(4))
        self.smooths = nn.ModuleList(cbr(mid_ch, mid_ch) for _ in range(4))
        self.fuse = cbr(4 * mid_ch, mid_ch)
        self.ups = nn.ModuleList(cbr(mid_ch, mid_ch) for _ in range(2))
        self.head = nn.Conv2d(mid_ch, n_tasks, 3, padding=1)
        self.aux = nn.Sequential(cbr(in_ch, mid_ch), nn.Dropout2d(0.1), nn.Conv2d(mid_ch, n_tasks, 1))

    def forward(self, feats: list[torch.Tensor], out_size: Any) -> tuple[torch.Tensor, torch.Tensor]:
        feats = list(feats)
        feats[-1] = self.ppm(feats[-1])
        lat = [lateral(x) for lateral, x in zip(self.laterals, feats, strict=True)]
        for i in (2, 1, 0):
            lat[i] = lat[i] + _up(lat[i + 1], lat[i].shape[-2:])
        size = lat[0].shape[-2:]
        x = self.fuse(torch.cat([_up(s(level), size) for s, level in zip(self.smooths, lat, strict=True)], 1))
        for up in self.ups:
            x = up(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        if tuple(x.shape[-2:]) != tuple(out_size):
            x = _up(x, out_size)
        return self.head(x), _up(self.aux(feats[2]), out_size)


def new_encoder(weights: str | Path | None) -> nn.Module:
    """DINOv3 ViT-S/16 from the official repo; pretrained LVD-1689M weights from `weights` (path or URL), or random
    weights when None (tests, and before a full checkpoint is loaded)."""
    from dinov3.hub.backbones import dinov3_vits16

    if weights is None:
        return dinov3_vits16(pretrained=False)
    return dinov3_vits16(pretrained=True, weights=str(weights))


class WaterSegmenter(nn.Module):
    def __init__(self, encoder: nn.Module, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        cfg = {**CONFIG, **(config or {})}
        self.config = cfg
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        for blk in self.encoder.blocks[-cfg["unfreeze_last"] :] if cfg["unfreeze_last"] else []:
            blk.requires_grad_(True)
        self.taps, self.scales = tuple(cfg["taps"]), tuple(cfg["neck_scales"])
        self.decoder = UperNet(in_ch=getattr(self.encoder, "embed_dim", 384), mid_ch=cfg["decoder_channels"])

    def train(self, mode: bool = True) -> "WaterSegmenter":
        super().train(mode)
        self.encoder.eval()  # keeps the pretrained ViT deterministic (no dropout, normalisation in eval mode)
        for m in self.decoder.modules():  # small fine-tuning batches give noisy statistics: keep the base model's
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def neck(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        out = []
        for f, s in zip(feats, self.scales, strict=True):
            if s > 1:
                f = F.interpolate(f, scale_factor=s, mode="bilinear", align_corners=False)
            elif s < 1:
                f = F.max_pool2d(f, kernel_size=round(1 / s))
            out.append(f)
        return out  # [64x64, 32x32, 16x16, 8x8], embed_dim channels each

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.encoder.get_intermediate_layers(x, n=list(self.taps), reshape=True, norm=True)
        return self.decoder(self.neck(list(feats)), x.shape[-2:])

    def probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Water probability (B, 1, H, W) from the main head's mask channel."""
        return torch.sigmoid(self(x)[0][:, :1])

    def trainable_names(self) -> set[str]:
        """Parameters and buffers that training changes: what a fine-tuned checkpoint must carry."""
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return names | {n for n, _ in self.named_buffers() if n.startswith("decoder.")}


def save(model: WaterSegmenter, path: Path) -> None:
    """A full checkpoint: every weight (encoder included) and the network config."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "config": dict(model.config)}, path)


def load(path: str | Path, device: str = "cpu") -> WaterSegmenter:
    """A model from a full checkpoint written by `save`."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = WaterSegmenter(new_encoder(None), ckpt.get("config"))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def to_bytes(model: WaterSegmenter) -> bytes:
    import io

    buffer = io.BytesIO()
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "config": dict(model.config)}, buffer)
    return buffer.getvalue()


def from_bytes(blob: bytes, device: str = "cpu") -> WaterSegmenter:
    import io

    ckpt = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
    model = WaterSegmenter(new_encoder(None), ckpt.get("config"))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


class _Probabilities(nn.Module):
    def __init__(self, model: WaterSegmenter) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.probabilities(x)


def export_onnx(model: WaterSegmenter, path: Path) -> None:
    """`image` float32 (B, 3, 256, 256), ImageNet-normalised -> `water_prob` float32 (B, 1, 256, 256); dynamic batch,
    opset 18, single file, checked with the ONNX checker."""
    import onnx

    model = model.cpu().eval()
    dummy = torch.zeros(1, 3, 256, 256)
    with torch.no_grad():
        torch.onnx.export(
            _Probabilities(model),
            (dummy,),
            str(path),
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )
    onnx.save(onnx.load(str(path)), str(path), save_as_external_data=False)
    onnx.checker.check_model(str(path))
