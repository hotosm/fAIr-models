"""DINOv3 roof segmentation and weight provenance helpers."""

import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def file_sha256(path: str | Path) -> str:
    """Hash a file incrementally."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record_provenance(source_url: str, licence: str, path: str | Path) -> dict[str, str]:
    """Record the origin and exact digest of weights."""
    return {"source_url": source_url, "licence": licence, "sha256": file_sha256(path)}


def load_state_dict_recorded(module: Any, state_dict: dict[str, Any]) -> dict[str, list[str]]:
    """Load compatible supplied keys and record skipped keys."""
    current = module.state_dict()
    compatible = {
        k: v
        for k, v in state_dict.items()
        if k in current and isinstance(v, torch.Tensor) and v.shape == current[k].shape
    }
    if any(not torch.isfinite(value).all() for value in compatible.values()):
        raise ValueError("Checkpoint contains non-finite weights")
    module.load_state_dict(compatible, strict=False)
    return {"loaded": list(compatible), "skipped": [k for k in state_dict if k not in compatible]}


def apply_footprint_clip(
    logits: torch.Tensor,
    footprint: torch.Tensor,
    has_footprint: torch.Tensor,
    big: float = 30.0,
) -> torch.Tensor:
    """Force non-roof outside supplied footprints."""
    outside = (has_footprint[:, None, None, None] == 1) & (footprint == 0)
    values = torch.cat((torch.full_like(logits[:, :1], big), torch.full_like(logits[:, 1:], -big)), dim=1)
    return torch.where(outside, values, logits)


class RoofNet(nn.Module):
    """Frozen DINOv3 encoder with UperNet and optional footprint fusion."""

    def __init__(
        self,
        ckpt_path: str | None = "checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        fusion: bool = True,
        unfreeze_last_blocks: int = 0,
    ) -> None:
        super().__init__()
        from terratorch.models.decoders.upernet_decoder import UperNetDecoder
        from terratorch.models.necks import LearnedInterpolateToPyramidal
        from terratorch.registry import BACKBONE_REGISTRY

        self.backbone = BACKBONE_REGISTRY.build("terratorch_dinov3_vits16", ckpt_path=ckpt_path).dinov3
        if not 0 <= unfreeze_last_blocks <= len(self.backbone.blocks):
            raise ValueError("unfreeze_last_blocks must be between 0 and 12")
        self.backbone.requires_grad_(False)
        if unfreeze_last_blocks:
            for block in self.backbone.blocks[-unfreeze_last_blocks:]:
                block.requires_grad_(True)
        self.backbone.eval()
        self.neck = LearnedInterpolateToPyramidal(channel_list=[384] * 4)
        self.decoder = UperNetDecoder(embed_dim=list(self.neck.embedding_dim), channels=512, pool_scales=(1, 2, 3, 6))
        self.fusion = nn.Conv2d(2, 512, 1) if fusion else None
        self.head = nn.Conv2d(512, 6, 1)

    def train(self, mode: bool = True) -> "RoofNet":
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(
        self,
        image: torch.Tensor,
        footprint: torch.Tensor | None = None,
        has_footprint: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if footprint is None:
            footprint = torch.zeros_like(image[:, :1])
        if has_footprint is None:
            has_footprint = image.new_zeros(image.shape[0])
        feats = self.backbone.get_intermediate_layers(
            image,
            n=[2, 5, 8, 11],
            reshape=True,
            norm=True,
            return_class_token=False,
        )
        decoded = self.decoder(self.neck(tuple(feats)))
        if self.fusion is not None:
            mask = F.interpolate(footprint, size=decoded.shape[-2:], mode="nearest")
            flag = has_footprint[:, None, None, None].expand_as(mask)
            decoded = decoded + self.fusion(torch.cat((mask * flag, flag), dim=1))
        logits = F.interpolate(self.head(decoded), size=image.shape[-2:], mode="bilinear", align_corners=False)
        return apply_footprint_clip(logits, footprint, has_footprint)

    def parameter_count(self, trainable_only: bool = False) -> int:
        """Count all parameters or only trainable ones."""
        return sum(p.numel() for p in self.parameters() if not trainable_only or p.requires_grad)
