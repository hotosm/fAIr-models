"""Small CPU checks for class weighting, footprint loss and batch norm."""

import numpy as np
import pytest
import torch
from torch import nn

from models.roof_material_segmentation.training import (
    TrainingSettings,
    class_weights_from_counts,
    loss_target,
    train,
)


def test_class_weights() -> None:
    weights = class_weights_from_counts([1000, 1, 0, 2], cap=10)
    assert weights[1] == 10 and weights[2] == 0
    assert weights[0] == pytest.approx(1003 / 3000)
    assert (class_weights_from_counts([0, 0]) == 0).all()
    with pytest.raises(ValueError):
        class_weights_from_counts([-1])


def test_loss_masking() -> None:
    batch = {
        "target": torch.ones(1, 2, 2, dtype=torch.long),
        "footprint": torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]]),
        "has_footprint": torch.ones(1),
    }
    logits = torch.zeros(1, 6, 2, 2)
    first = nn.functional.cross_entropy(logits, loss_target(batch), ignore_index=255)
    logits[:, 4, :, 1] = 50
    second = nn.functional.cross_entropy(logits, loss_target(batch), ignore_index=255)
    assert first == second
    batch["has_footprint"].zero_()
    assert nn.functional.cross_entropy(logits, loss_target(batch)) > first


class TinyNet(nn.Module):
    """Exercise the shared loop without spending time in the backbone."""

    def __init__(self, **kwargs):
        super().__init__()
        self.head = nn.Conv2d(3, 6, 1)

    def forward(self, image, footprint, has_footprint):
        return self.head(image)


def test_train_reproducible_loss_decreases() -> None:
    torch.set_num_threads(2)
    dataset = [
        {
            "image": torch.ones(3, 8, 8),
            "footprint": torch.ones(1, 8, 8),
            "has_footprint": torch.tensor(1.0),
            "target": torch.ones(8, 8, dtype=torch.long),
        }
    ]
    histories = []
    for _ in range(2):
        torch.manual_seed(4)
        model = TinyNet()
        result = train(model, dataset, TrainingSettings(epochs=2, learning_rate=0.1), "cpu")
        histories.append(result["loss_history"])
    assert histories[0] == histories[1]
    assert histories[0][1] < histories[0][0]
    assert np.isfinite(histories).all()


@pytest.mark.parametrize("pretrained", [True, False])
def test_batch_norm_statistics(pretrained) -> None:
    model = TinyNet()
    model.head = nn.Sequential(nn.BatchNorm2d(3), model.head)
    if pretrained:
        model.head[0](torch.rand(2, 3, 8, 8))
    before = model.head[0].running_mean.clone()
    item = {
        "image": torch.ones(3, 8, 8),
        "footprint": torch.ones(1, 8, 8),
        "has_footprint": torch.tensor(1.0),
        "target": torch.ones(8, 8, dtype=torch.long),
    }
    train(model, [item, item], TrainingSettings(epochs=1, batch_size=2), "cpu")
    assert torch.equal(model.head[0].running_mean, before) == pretrained


def test_checkpoint_rejects_nonfinite_weights() -> None:
    from models.roof_material_segmentation.network import load_state_dict_recorded

    model = nn.Linear(2, 3)
    before = model.weight.detach().clone()
    with pytest.raises(ValueError, match="non-finite"):
        load_state_dict_recorded(model, {"weight": torch.full((3, 2), float("nan"))})
    assert torch.equal(model.weight, before)
    result = load_state_dict_recorded(model, {"weight": "not a tensor"})
    assert result == {"loaded": [], "skipped": ["weight"]}
