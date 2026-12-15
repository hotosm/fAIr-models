"""tune.tune with the network and scoring stubbed: the val check decides between the best trial and the defaults."""

import json
from pathlib import Path
from typing import Any

import pytest

from models.dinov3_convnext_buildings import post, train, tune

DEFAULTS = {k: getattr(post.Settings(), k) for k in tune.SEARCH}


def stub(monkeypatch: pytest.MonkeyPatch, val_best_confidence: float) -> None:
    """Train PQ peaks at confidence_threshold 0.4; val PQ peaks at `val_best_confidence`."""
    monkeypatch.setattr(train, "chip_maps", lambda run, chips_dir, names, labels, stride: list(names))
    peak = {"train": 0.4, "val": val_best_confidence}

    def score(chips: list[str], settings: post.Settings) -> dict[str, float]:
        return {"panoptic_quality": 1 - abs(settings.confidence_threshold - peak[chips[0]])}

    monkeypatch.setattr(train, "score", score)


def run(n_trials: int = 20, **kwargs: Any) -> dict[str, Any]:
    args: dict[str, Any] = {"train_chip_names": ["train"], "val_chip_names": ["val"], "labels": None, **kwargs}
    return tune.tune(lambda x: x, Path(), n_trials=n_trials, l2_to_default=0.0, **args)


def test_keeps_the_best_trial_when_it_beats_the_defaults_on_val(monkeypatch: pytest.MonkeyPatch) -> None:
    stub(monkeypatch, val_best_confidence=0.4)
    result = run()
    assert result["best_params"]["confidence_threshold"] < DEFAULTS["confidence_threshold"]
    assert result["val_best"]["panoptic_quality"] > result["val_default"]["panoptic_quality"]
    assert result["train_best"]["panoptic_quality"] > result["train_default"]["panoptic_quality"]


def test_keeps_the_defaults_when_the_best_trial_loses_on_val(monkeypatch: pytest.MonkeyPatch) -> None:
    stub(monkeypatch, val_best_confidence=DEFAULTS["confidence_threshold"])
    assert run()["best_params"] == DEFAULTS


def test_keeps_the_defaults_without_trials_or_chips(monkeypatch: pytest.MonkeyPatch) -> None:
    stub(monkeypatch, val_best_confidence=0.4)
    assert run(n_trials=0) == {"best_params": DEFAULTS}
    assert run(val_chip_names=[]) == {"best_params": DEFAULTS}


def test_searched_parameters_are_declared_with_the_code_defaults() -> None:
    """Promotion writes the tuned or default value over the item's inference.* default, so the two must agree."""
    item = json.loads((Path(tune.__file__).parent / "stac-item.json").read_text())
    declared = item["properties"]["mlm:hyperparameters"]
    assert {k: declared.get(f"inference.{k}") for k in tune.SEARCH} == DEFAULTS
