"""Unit tests of the fine-tuning: what trains, the choice of the epoch, the augmentation and the metrics. A tiny
network stands in for the real one."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import shapely
import torch
from torch import Tensor, nn

from models.dinov3_convnext_buildings import train
from models.dinov3_convnext_buildings.net import CHIP, BuildingNet, Decoder
from models.dinov3_convnext_buildings.targets import targets


class TinyNet(nn.Module):
    """A BuildingNet in miniature: a frozen encoder and a small decoder of the same kind."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.encoder = nn.Conv2d(3, 8, 16, stride=16).requires_grad_(False)
        self.decoder = Decoder(dims=(8, 8), hidden=16, fine=1)

    def train(self, mode: bool = True) -> "TinyNet":
        super().train(mode)
        self.decoder.input_norms.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        f = self.encoder(x)
        return self.decoder([f, f], (CHIP, CHIP), x)


def house_samples(n: int = 2) -> train.Samples:
    rgb = np.random.default_rng(0).integers(40, 90, (CHIP, CHIP, 3), dtype=np.uint8)
    rgb[60:140, 70:200] = 220
    maps = targets([shapely.box(70, 60, 200, 140)], CHIP)
    return train.Samples(np.repeat(rgb[None], n, 0), np.repeat(maps[None], n, 0), np.ones((n, CHIP, CHIP), np.uint8))


def test_fit_trains_only_the_decoder_and_keeps_the_epoch_with_the_lowest_val_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(train, "device", lambda: torch.device("cpu"))
    script = iter([1.0, 0.9, 0.8, 0.85, 0.95])
    decoders: list[dict[str, Tensor]] = []

    def fake_validate(model: Any, val: object, dev: object) -> float:
        decoders.append({k: v.clone() for k, v in model.decoder.state_dict().items()})
        return next(script)

    monkeypatch.setattr(train, "validate", fake_validate)
    net = cast(BuildingNet, TinyNet())
    before = {k: v.clone() for k, v in net.state_dict().items()}
    result = train.fit(net, house_samples(), house_samples(1), epochs=4, samples_per_epoch=4, batch_size=2)
    assert result.chosen == 2 and result.validations == [1.0, 0.9, 0.8, 0.85, 0.95]
    assert [len(e) for e in result.losses] == [2] * 4
    changed = {k for k in before if not torch.equal(before[k], net.state_dict()[k])}
    assert {"decoder.head.weight", "decoder.head.bias"} < changed
    assert all(k.startswith("decoder.") for k in changed)
    assert all(torch.equal(v, net.decoder.state_dict()[k]) for k, v in decoders[2].items())
    assert train.loss_history(result) == ([pytest.approx(np.mean(e)) for e in result.losses], [0.9, 0.8, 0.85, 0.95])


@pytest.mark.parametrize(("patience", "epochs_run", "chosen"), [(2, 4, 2), (0, 6, 6)])
def test_fit_stops_after_patience_epochs_without_a_lower_val_loss(
    monkeypatch: pytest.MonkeyPatch, patience: int, epochs_run: int, chosen: int
) -> None:
    monkeypatch.setattr(train, "device", lambda: torch.device("cpu"))
    script = iter([1.0, 0.9, 0.8, 0.85, 0.95, 0.9, 0.7])
    monkeypatch.setattr(train, "validate", lambda model, val, dev: next(script))
    net, val = cast(BuildingNet, TinyNet()), house_samples(1)
    result = train.fit(net, house_samples(), val, epochs=6, samples_per_epoch=2, batch_size=2, patience=patience)
    assert result.chosen == chosen and len(result.losses) == epochs_run
    assert result.validations == [1.0, 0.9, 0.8, 0.85, 0.95, 0.9, 0.7][: epochs_run + 1]


def test_fit_without_val_keeps_the_last_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "device", lambda: torch.device("cpu"))
    result = train.fit(cast(BuildingNet, TinyNet()), house_samples(), None, epochs=2, samples_per_epoch=2, batch_size=2)
    assert result.chosen == 2 and result.validations == []
    assert train.loss_history(result)[1] == []


def test_fit_trains_the_decoder_below_the_head_at_a_tenth_of_the_learning_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "device", lambda: torch.device("cpu"))
    groups: list[list[dict[str, Any]]] = []
    adamw = torch.optim.AdamW

    def recording_adamw(params: Any, **kwargs: Any) -> torch.optim.AdamW:
        optimizer = adamw(params, **kwargs)
        groups.append(optimizer.param_groups)
        return optimizer

    monkeypatch.setattr(torch.optim, "AdamW", recording_adamw)
    net = cast(BuildingNet, TinyNet())
    train.fit(net, house_samples(), None, 1, 2, 2, learning_rate=1e-3)
    head, rest = groups[0]
    assert head["initial_lr"] == pytest.approx(1e-3) and rest["initial_lr"] == pytest.approx(1e-4)
    assert {id(p) for p in head["params"]} == {id(p) for p in net.decoder.head.parameters()}
    assert len(head["params"]) + len(rest["params"]) == len(list(net.decoder.parameters()))


def test_base_l2_keeps_the_decoder_near_the_base_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "device", lambda: torch.device("cpu"))

    def moved(l2_to_base: float) -> float:
        net = cast(BuildingNet, TinyNet())
        base = [p.detach().clone() for p in net.decoder.parameters()]
        train.fit(net, house_samples(), None, 3, 4, 2, learning_rate=1e-2, l2_to_base=l2_to_base)
        return train.distance_to_base(list(net.decoder.parameters()), base).item()

    assert 0 < moved(10.0) < moved(0.0)


def test_bfloat16_only_on_gpus_that_run_it_natively(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert not train.bfloat16(torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert train.bfloat16(torch.device("cuda"))
    assert not train.bfloat16(torch.device("cpu"))


def test_distance_to_base() -> None:
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([[3.0]])
    assert train.distance_to_base([a + 1, b - 2], [a, b]).item() == 2 + 4


class Coins:
    def __init__(self, *flips: bool) -> None:
        self.flips = iter(flips)

    def random(self) -> float:
        return 0.0 if next(self.flips) else 1.0


@pytest.mark.parametrize("flips", [(True, False, False), (False, True, False), (False, False, True)])
def test_the_targets_flip_and_turn_with_the_image(flips: tuple[bool, bool, bool]) -> None:
    box = (70.0, 60.0, 151.0, 141.0)  # an odd number of px a side: its centre is one pixel after any flip or rotation
    lr, tb, tr = flips
    x0, y0, x1, y1 = box
    if lr:
        x0, x1 = CHIP - x1, CHIP - x0
    if tb:
        y0, y1 = CHIP - y1, CHIP - y0
    if tr:
        x0, y0, x1, y1 = y0, x0, y1, x1
    maps = torch.from_numpy(targets([shapely.box(*box)], CHIP)[None]).float() / 255
    x = torch.rand(1, 3, CHIP, CHIP)
    _, got, _ = train.augment(x, maps, torch.ones(1, 1, CHIP, CHIP), cast(Any, Coins(*flips)))
    want = targets([shapely.box(x0, y0, x1, y1)], CHIP).astype(int)
    assert np.abs(np.rint(got[0].numpy() * 255).astype(int) - want).max() <= 1


def test_evaluate_matches_instances(monkeypatch: pytest.MonkeyPatch, toy_chips: Path, toy_labels: Path) -> None:
    """The prediction is the truth with one building of the second chip missing: 5 of 6 found, none wrong."""
    from models.dinov3_convnext_buildings import data, post

    names = sorted(p.name for p in toy_chips.iterdir())[:2]
    labels = data.Labels(data.read_labels(data.labels_file(toy_labels)))
    preds = []
    for i, name in enumerate(names):
        image = data.at_model_gsd(data.read(toy_chips / name))
        h, w, _ = image.rgb.shape
        preds.append(train.instance_ids(labels.in_pixels(image, 2.0)[i:], 2 * h, 2 * w))
    shapes = iter(preds)
    monkeypatch.setattr(post, "predict_maps", lambda run, rgb, stride: np.zeros((4, *next(shapes).shape)))
    found = iter(preds)
    monkeypatch.setattr(train.outlines, "instance_map", lambda maps, **_: next(found))
    settings = post.Settings()
    metrics = train.score(train.chip_maps(cast(Any, None), toy_chips, names, labels, settings.sliding_stride), settings)
    assert metrics["instance_precision"] == 1.0
    assert metrics["instance_recall"] == pytest.approx(5 / 6)
    assert metrics["panoptic_quality"] == pytest.approx(5 / (5 + 0.5))
    assert 0.8 < metrics["pixel_iou"] < 1.0


def test_interval_scores_raise_without_a_true_building() -> None:
    counts = {"inter": 5, "union": 8, "tp": 1, "iou_sum": 0.6, "n_pred": 2, "n_true": 2}
    assert train.interval_scores(counts) == train.pooled_scores(counts)
    with pytest.raises(ZeroDivisionError):
        train.interval_scores({**counts, "tp": 0, "iou_sum": 0, "n_true": 0})
