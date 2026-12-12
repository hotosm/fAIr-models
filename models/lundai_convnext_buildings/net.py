"""The network of LundAISociety/hot-models v1.1-a: the frozen DINOv3 ConvNeXt-T and the decoder trained on its features.

The ConvNeXt sees the 256 px chip. The decoder fuses its four stages, the deepest first, and predicts 4 maps at 256 px:
the building interior, the building perimeter, and the unit vector towards the building's centre, stored as
(v + 1) / 2. The decoder's attribute names match the keys of the published checkpoints. The ConvNeXt is built from its
config, and its weights come with the checkpoint, so nothing gated is downloaded.
"""

from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import CHIP

SIZE = 512  # px of the maps the post-processing gets
MAPS = 4  # interior, perimeter, vector x, vector y
STAGE_DIMS = (768, 384, 192, 96)  # the ConvNeXt-T's stages, the deepest first: the maps the decoder fuses, in order
# facebook/dinov3-convnext-tiny-pretrain-lvd1689m's config.json is the same as transformers' defaults, so
# DINOv3ConvNextConfig() builds it


class ConvBlock(nn.Module):
    def __init__(self, inp: int, out: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(inp, out, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, out), out),
            nn.GELU(),
            nn.Conv2d(out, out, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, out), out),
        )
        self.act = nn.GELU()
        self.shortcut = nn.Conv2d(inp, out, 1, bias=False) if inp != out else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.block(x) + self.shortcut(x))


class Up(nn.Module):
    def __init__(self, inp: int, out: int) -> None:
        super().__init__()
        self.conv = ConvBlock(inp, out)

    def forward(self, x: Tensor, size: tuple[int, int]) -> Tensor:
        return self.conv(F.interpolate(x, size=size, mode="bilinear", align_corners=False))


def _normalised(norm: nn.Module, x: Tensor) -> Tensor:
    # In eval mode the BatchNorm is written out by hand: the ONNX exporter refuses a BatchNorm whose input lost its
    # channel count in the trace.
    if isinstance(norm, nn.BatchNorm2d) and not norm.training:
        mean, var = norm.running_mean, norm.running_var
        if mean is not None and var is not None:
            return (x - mean.view(1, -1, 1, 1)) * torch.rsqrt(var.view(1, -1, 1, 1) + norm.eps)
    return norm(x)


class Decoder(nn.Module):
    """The encoder's maps (B, dims[i], g_i, g_i) -> logits (B, out, H, W).

    Each map is normalised by a BatchNorm without parameters. It is then added to the result of fusing the maps before
    it, enlarged to its size. `fine` widens the 1/4, 1/2 and full-size stages (it is 2 in v1.1-a)."""

    def __init__(self, dims: Sequence[int] = STAGE_DIMS, hidden: int = 128, fine: int = 2, out: int = MAPS) -> None:
        super().__init__()
        c1, c2, c3 = 64 * fine, 32 * fine, 16 * fine
        self.input_norms = nn.ModuleList(nn.BatchNorm2d(d, affine=False) for d in dims)
        self.projections = nn.ModuleList(nn.Conv2d(d, hidden, 1, bias=False) for d in dims)
        self.fusion_blocks = nn.ModuleList(ConvBlock(hidden, hidden) for _ in dims)
        self.trunk = nn.Sequential(ConvBlock(hidden, hidden), ConvBlock(hidden, hidden))
        self.up1 = Up(hidden, c1)
        self.up2 = Up(c1, c2)
        self.final_up = Up(c2, c3)
        self.head = nn.Conv2d(c3, out, 1)
        self.stem1 = nn.Sequential(nn.Conv2d(3, c3, 3, 2, 1, bias=False), nn.GroupNorm(8, c3), nn.GELU())
        self.stem2 = nn.Sequential(nn.Conv2d(c3, c2, 3, 2, 1, bias=False), nn.GroupNorm(8, c2), nn.GELU())
        self.merge1 = ConvBlock(c1 + c2, c1)
        self.merge2 = ConvBlock(c2 + c3, c2)

    @classmethod
    def from_state(cls, state: dict[str, Tensor]) -> "Decoder":
        n = sum(k.startswith("projections.") for k in state)
        dims = [state[f"projections.{i}.weight"].shape[1] for i in range(n)]
        hidden, fine = state["projections.0.weight"].shape[0], state["stem1.0.weight"].shape[0] // 16
        decoder = cls(dims, hidden, fine, state["head.weight"].shape[0])
        decoder.load_state_dict(state)
        return decoder

    def forward(self, features: Sequence[Tensor], size: tuple[int, int], image: Tensor) -> Tensor:
        """`features` in the order of `dims`, `size` the (H, W) of the logits, `image` (B, 3, H, W) normalised."""
        maps = [p(_normalised(n, f)) for n, p, f in zip(self.input_norms, self.projections, features, strict=True)]
        y = self.fusion_blocks[0](maps[0])
        for block, x in zip(list(self.fusion_blocks)[1:], maps[1:], strict=True):
            if y.shape[-2:] != x.shape[-2:]:
                y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
            y = block(y + x)
        y = self.trunk(y)
        height, width = size
        y = self.up1(y, (height // 4, width // 4))
        half = self.stem1(image)
        y = self.merge1(torch.cat([y, self.stem2(half)], 1))
        y = self.up2(y, (height // 2, width // 2))
        y = self.merge2(torch.cat([y, half], 1))
        return self.head(self.final_up(y, (height, width)))


def new_convnext() -> nn.Module:
    from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel

    return DINOv3ConvNextModel(DINOv3ConvNextConfig())


class BuildingNet(nn.Module):
    """Normalised chips (B, 3, 256, 256) -> logits (B, 4, 256, 256). The encoder and the BatchNorms in front of the
    decoder stay frozen in eval mode."""

    def __init__(self, convnext: nn.Module, decoder: Decoder) -> None:
        super().__init__()
        self.convnext = convnext.eval().requires_grad_(False)
        self.decoder = decoder

    def train(self, mode: bool = True) -> "BuildingNet":
        super().train(mode)
        self.convnext.eval()
        self.decoder.input_norms.eval()
        return self

    def features(self, x: Tensor) -> list[Tensor]:
        """The ConvNeXt's four stages for the chips `x`, the deepest first (the order of STAGE_DIMS)."""
        # the stages are run directly: output_hidden_states would make transformers install output-capturing
        # forward hooks, which hold a ContextVar that ZenML's PyTorch materializer cannot pickle
        out = []
        for stage in self.convnext.model.stages:
            x = stage(x)
            out.append(x)
        return out[::-1]

    def forward(self, x: Tensor) -> Tensor:
        with torch.no_grad():
            features = self.features(x)
        # fp32 for the decoder; no cast when already fp32, which keeps the channel sizes in the ONNX trace
        return self.decoder([f if f.dtype == torch.float32 else f.float() for f in features], (CHIP, CHIP), x)

    def probabilities(self, x: Tensor) -> Tensor:
        """Normalised chips -> probabilities (B, 4, 512, 512), the resolution of the post-processing."""
        p = torch.sigmoid(self(x).float())
        return F.interpolate(p, size=(SIZE, SIZE), mode="bilinear", align_corners=False)


class Exported(nn.Module):
    def __init__(self, net: BuildingNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, image: Tensor) -> Tensor:
        return self.net.probabilities(image)


def _part(state: dict[str, Tensor], prefix: str) -> dict[str, Tensor]:
    return {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}


def load(checkpoint: str | Path) -> BuildingNet:
    """A BuildingNet from its state_dict, as `save` and ZenML's PyTorch materializer write it."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    convnext = new_convnext()
    convnext.load_state_dict(_part(state, "convnext."))
    return BuildingNet(convnext, Decoder.from_state(_part(state, "decoder.")))


def save(net: BuildingNet, path: str | Path) -> None:
    torch.save(net.state_dict(), path)


def export_onnx(net: BuildingNet, path: str | Path) -> None:
    """One self-contained ONNX file: `image` float32 (B, 3, 256, 256), normalised -> `maps` float32 (B, 4, 512, 512),
    probabilities."""
    import onnx

    convnext = new_convnext()
    convnext.load_state_dict(net.convnext.state_dict())
    model = Exported(BuildingNet(convnext, Decoder.from_state(net.decoder.state_dict()))).eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            (torch.zeros(1, 3, CHIP, CHIP),),
            str(path),
            input_names=["image"],
            output_names=["maps"],
            dynamic_axes={"image": {0: "batch"}, "maps": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    onnx.save(onnx.load(str(path)), str(path), save_as_external_data=False)  # weights inline: one file
    onnx.checker.check_model(str(path))
