"""Exercise snapshot selection, metadata and byte-for-byte fallback, without fitting a model."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from models.heimdall_tents import pipeline
from models.heimdall_tents.selection import select_head


class Head:
    def __init__(self):
        self.state = {"weights": [0]}

    def state_dict(self):
        return self.state

    def load_state_dict(self, state):
        self.state = state

    def advance(self):
        self.state["weights"][0] += 1
        return 1 / self.state["weights"][0]


@pytest.mark.parametrize(
    ("losses", "expected"),
    [
        ([1.0, 0.7, 0.4, 0.8], 2),
        ([1.0, 0.4, 0.4, 0.6], 1),
        ([1.0, 1.2, 1.0, 1.3], 0),
        ([1.0, 1.3, 1.5], 0),
        ([1.0, 0.9, 0.2], 2),
    ],
)
def test_earliest_strict_minimum(losses, expected):
    head = Head()
    seen = []

    def validate():
        epoch = head.state["weights"][0]
        seen.append(epoch)
        return losses[epoch]

    record = select_head(head, len(losses) - 1, head.advance, validate)
    assert seen == list(range(len(losses)))
    assert record["selected_epoch"] == expected == head.state["weights"][0]
    assert record["base_val_loss"] == losses[0]
    assert record["best_val_loss"] == min(losses)
    assert record["val_losses"] == losses[1:]
    assert record["losses"] == [1 / n for n in range(1, len(losses))]


@pytest.mark.parametrize("values", [[float("nan"), 0.1], [0.1, float("inf")]])
def test_nonfinite_validation_is_rejected(values):
    head = Head()
    with pytest.raises(ValueError, match="Nonfinite"):
        select_head(head, 1, head.advance, iter(values).__next__)


@pytest.mark.parametrize("losses", [[0.5, 0.5, 0.8], [0.5, 0.2, 0.4]])
def test_step_preserves_original_or_packs_selected(monkeypatch, tmp_path, losses):
    base = tmp_path / "base.bin"
    base.write_bytes(b"immutable synthetic checkpoint")
    chip = tmp_path / "OAM-1-1-12.tif"
    chip.touch()
    head = Head()
    pack = Mock(return_value=b"adapted synthetic checkpoint")
    monkeypatch.setitem(
        sys.modules,
        "models.heimdall_tents.fusion_model",
        SimpleNamespace(file_sha=Mock(), unpack_checkpoint=lambda b: (head, {}), pack_checkpoint=pack),
    )

    def mock_fit(model, *args):
        return model, select_head(model, 2, model.advance, iter(losses).__next__)

    monkeypatch.setitem(sys.modules, "models.heimdall_tents.train_combined", SimpleNamespace(fit=mock_fit))
    monkeypatch.setattr(pipeline, "verify_split", lambda *args: None)
    history = Mock()
    metadata = Mock()
    monkeypatch.setattr(pipeline, "log_loss_history", history)
    monkeypatch.setattr(pipeline, "log_metadata", metadata)
    result = pipeline.train_model.entrypoint({"image": str(tmp_path)}, str(tmp_path), str(base), {"epochs": 2}, {})
    history.assert_called_once_with([1.0, 0.5], losses[1:])
    record = metadata.call_args.kwargs["metadata"]["heimdall/training_record"]
    assert record["selected_epoch"] == losses.index(min(losses))
    if record["selected_epoch"]:
        pack.assert_called_once_with(head, training_record=record)
        assert result == b"adapted synthetic checkpoint"
    else:
        pack.assert_not_called()
        assert result == base.read_bytes()
    assert base.read_bytes() == b"immutable synthetic checkpoint"
