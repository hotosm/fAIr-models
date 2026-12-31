from __future__ import annotations

from typing import Any

from zenml import get_step_context, log_metadata

_ZENML_PREFIX = "fair/"
_WALL_TIME_KEY = f"{_ZENML_PREFIX}training_wall_seconds"
_SPLIT_KEY = f"{_ZENML_PREFIX}split"
_LOSS_HISTORY_KEY = f"{_ZENML_PREFIX}loss_history"
_BASELINE_KEY = f"{_ZENML_PREFIX}baseline_metrics"
_INTERVALS_KEY = f"{_ZENML_PREFIX}metric_intervals"
_NON_METRIC_KEYS = frozenset({_WALL_TIME_KEY, _SPLIT_KEY, _LOSS_HISTORY_KEY, _BASELINE_KEY, _INTERVALS_KEY})


def log_fair_metrics(metrics: dict[str, Any], *, infer_model: bool = True) -> None:
    prefixed = {f"{_ZENML_PREFIX}{k}": v for k, v in metrics.items()}
    log_metadata(metadata=prefixed, infer_model=infer_model)


def read_fair_metrics(run_metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    if not run_metadata:
        return None
    converted = {
        k.removeprefix(_ZENML_PREFIX): v
        for k, v in run_metadata.items()
        if k.startswith(_ZENML_PREFIX) and k not in _NON_METRIC_KEYS
    }
    return converted or None


def log_baseline_metrics(metrics: dict[str, Any]) -> None:
    """The base model's metrics on the same val split as the fine-tuned model's."""
    log_metadata(metadata={_BASELINE_KEY: metrics}, infer_model=True)


def read_baseline_metrics(run_metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    value = (run_metadata or {}).get(_BASELINE_KEY)
    return value if isinstance(value, dict) else None


def log_metric_intervals(intervals: dict[str, Any]) -> None:
    """Test-metric intervals from `fair.stac.splits.block_intervals`."""
    log_metadata(metadata={_INTERVALS_KEY: intervals}, infer_model=True)


def read_metric_intervals(run_metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    value = (run_metadata or {}).get(_INTERVALS_KEY)
    return value if isinstance(value, dict) else None


def log_loss_history(train_losses: list[float], val_losses: list[float]) -> None:
    log_metadata(
        metadata={_LOSS_HISTORY_KEY: {"train_loss": train_losses, "val_loss": val_losses}},
        infer_model=True,
    )


def read_loss_history(run_metadata: dict[str, Any] | None) -> dict[str, list[float]] | None:
    if not run_metadata:
        return None
    value = run_metadata.get(_LOSS_HISTORY_KEY)
    if isinstance(value, dict) and "train_loss" in value and "val_loss" in value:
        return value
    return None


def log_training_wall_time(seconds: float) -> None:
    log_metadata(metadata={_WALL_TIME_KEY: seconds}, infer_model=True)


def log_run_metadata(metadata: dict[str, Any]) -> None:
    log_metadata(
        metadata=metadata,
        run_id_name_or_prefix=get_step_context().pipeline_run.id,
    )


def read_training_wall_time(run_metadata: dict[str, Any] | None) -> float | None:
    if not run_metadata:
        return None
    value = run_metadata.get(_WALL_TIME_KEY)
    return float(value) if value is not None else None
