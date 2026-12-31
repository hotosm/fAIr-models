from __future__ import annotations

from unittest.mock import patch

import pytest

from fair.zenml.metrics import (
    log_baseline_metrics,
    log_fair_metrics,
    log_loss_history,
    log_metric_intervals,
    log_training_wall_time,
    read_baseline_metrics,
    read_fair_metrics,
    read_loss_history,
    read_metric_intervals,
    read_training_wall_time,
)


@patch("fair.zenml.metrics.log_metadata")
def test_log_fair_metrics_prefixes_keys(mock_log):
    log_fair_metrics({"accuracy": 0.95, "mean_iou": 0.80})
    mock_log.assert_called_once_with(
        metadata={"fair/accuracy": 0.95, "fair/mean_iou": 0.80},
        infer_model=True,
    )


@patch("fair.zenml.metrics.log_metadata")
def test_log_fair_metrics_respects_infer_model_flag(mock_log):
    log_fair_metrics({"accuracy": 0.5}, infer_model=False)
    mock_log.assert_called_once_with(
        metadata={"fair/accuracy": 0.5},
        infer_model=False,
    )


def test_read_fair_metrics_strips_zenml_prefix():
    raw = {"fair/accuracy": 0.95, "fair/mean_iou": 0.80, "other_key": "ignored"}
    result = read_fair_metrics(raw)
    assert result == {"accuracy": 0.95, "mean_iou": 0.80}


def test_read_fair_metrics_excludes_wall_time():
    raw = {"fair/accuracy": 0.95, "fair/training_wall_seconds": 42.5}
    result = read_fair_metrics(raw)
    assert result == {"accuracy": 0.95}


@patch("fair.zenml.metrics.log_metadata")
def test_metric_intervals_round_trip_and_stay_out_of_fair_metrics(mock_log):
    log_metric_intervals({"metrics": {"accuracy": [0.8, 0.9]}})
    logged = {"fair/accuracy": 0.85, **mock_log.call_args.kwargs["metadata"]}
    assert read_metric_intervals(logged) == {"metrics": {"accuracy": [0.8, 0.9]}}
    assert read_fair_metrics(logged) == {"accuracy": 0.85}


@patch("fair.zenml.metrics.log_metadata")
def test_baseline_metrics_round_trip_and_stay_out_of_fair_metrics(mock_log):
    log_baseline_metrics({"accuracy": 0.9})
    logged = {"fair/accuracy": 0.95, **mock_log.call_args.kwargs["metadata"]}
    assert read_baseline_metrics(logged) == {"accuracy": 0.9}
    assert read_fair_metrics(logged) == {"accuracy": 0.95}


def test_read_baseline_metrics_returns_none_when_not_logged():
    assert read_baseline_metrics({"fair/accuracy": 0.95}) is None
    assert read_baseline_metrics(None) is None


def test_read_fair_metrics_returns_none_for_empty():
    assert read_fair_metrics(None) is None
    assert read_fair_metrics({}) is None


def test_read_fair_metrics_returns_none_when_no_fair_keys():
    assert read_fair_metrics({"some_other": 1}) is None


@patch("fair.zenml.metrics.log_metadata")
def test_log_training_wall_time(mock_log):
    log_training_wall_time(123.456)
    mock_log.assert_called_once_with(
        metadata={"fair/training_wall_seconds": 123.456},
        infer_model=True,
    )


def test_read_training_wall_time():
    assert read_training_wall_time({"fair/training_wall_seconds": 42.5}) == 42.5


def test_read_training_wall_time_returns_none():
    assert read_training_wall_time(None) is None
    assert read_training_wall_time({}) is None
    assert read_training_wall_time({"fair/accuracy": 0.9}) is None


@pytest.mark.parametrize("value", [42, "42.5", 42.5])
def test_read_training_wall_time_coerces_to_float(value):
    assert read_training_wall_time({"fair/training_wall_seconds": value}) == float(value)


@patch("fair.zenml.metrics.log_metadata")
def test_log_loss_history(mock_log):
    log_loss_history([0.5, 0.3], [0.6, 0.4])
    mock_log.assert_called_once_with(
        metadata={"fair/loss_history": {"train_loss": [0.5, 0.3], "val_loss": [0.6, 0.4]}},
        infer_model=True,
    )


def test_read_loss_history():
    raw = {"fair/loss_history": {"train_loss": [0.5, 0.3], "val_loss": [0.6, 0.4]}}
    result = read_loss_history(raw)
    assert result == {"train_loss": [0.5, 0.3], "val_loss": [0.6, 0.4]}


def test_read_loss_history_returns_none_when_absent():
    assert read_loss_history(None) is None
    assert read_loss_history({}) is None
    assert read_loss_history({"fair/accuracy": 0.9}) is None


def test_read_loss_history_returns_none_for_malformed():
    assert read_loss_history({"fair/loss_history": {"train_loss": [0.5]}}) is None
    assert read_loss_history({"fair/loss_history": "not a dict"}) is None


def test_read_fair_metrics_excludes_loss_history():
    raw = {"fair/accuracy": 0.95, "fair/loss_history": {"train_loss": [0.5], "val_loss": [0.6]}}
    result = read_fair_metrics(raw)
    assert result == {"accuracy": 0.95}
