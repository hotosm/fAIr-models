"""Fitting the inference parameters to a new area after fine-tuning: Optuna TPE on the train chips, checked on val.

The network runs once per chip (`train.chip_maps`); each trial only re-runs the post-processing with other settings and
scores it with `train.score`. The objective is panoptic quality on the train chips, the metric the model was published
with, minus `L2_TO_DEFAULT` times the sum over the searched settings of ((value - default) / range)², which keeps the
settings near the defaults. The defaults are the first trial and have no penalty. The best settings are then scored on
the val chips, which the search never saw, and kept only if they beat the defaults there.
"""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import data, post, train

OBJECTIVE = "panoptic_quality"
# Chosen on held-out projects: without it, tuning overfits small pools and can lose PQ on new tiles.
L2_TO_DEFAULT = 0.1
# The searched inference parameters: (low, high). `min_area_px` and `keep_max_area_px` stay at their defaults,
# `outlines` only changes how the found buildings are drawn, and `sliding_stride` changes the maps themselves.
SEARCH: dict[str, tuple[float, float]] = {
    "confidence_threshold": (0.3, 0.9),
    "border_threshold": (0.0, 0.3),
    "flow_steps": (16, 104),  # capped at the default: more steps are slower
    "flow_min_px": (4, 30),
}


def tune(
    run: post.Run,
    chips_dir: Path,
    train_chip_names: Sequence[str],
    val_chip_names: Sequence[str],
    labels: data.Labels,
    n_trials: int,
    seed: int = 42,
    search: dict[str, tuple[float, float]] = SEARCH,
    l2_to_default: float = L2_TO_DEFAULT,
) -> dict[str, Any]:
    """The values of the `search` parameters to use (`best_params`): the best on the train chips if they beat the
    defaults on val, else the defaults. Also the metrics of the defaults and of the best settings on the train chips
    (`train_default`, `train_best`) and on val (`val_default`, `val_best`)."""
    import optuna

    base = post.Settings()
    defaults = {k: getattr(base, k) for k in search}
    if n_trials <= 0 or not train_chip_names or not val_chip_names:
        return {"best_params": defaults}
    tune_chips = train.chip_maps(run, chips_dir, train_chip_names, labels, base.sliding_stride)

    def objective(trial: optuna.Trial) -> float:
        suggest = {float: trial.suggest_float, int: trial.suggest_int}
        settings = replace(base, **{k: suggest[type(v)](k, *search[k]) for k, v in defaults.items()})
        metrics = train.score(tune_chips, settings)
        trial.set_user_attr("metrics", metrics)
        distance = sum(((getattr(settings, k) - v) / (search[k][1] - search[k][0])) ** 2 for k, v in defaults.items())
        return metrics[OBJECTIVE] - l2_to_default * distance

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(defaults)
    study.optimize(objective, n_trials=n_trials)

    val_chips = train.chip_maps(run, chips_dir, val_chip_names, labels, base.sliding_stride)
    val_default = train.score(val_chips, base)
    val_best = train.score(val_chips, replace(base, **study.best_params))
    return {
        "best_params": study.best_params if val_best[OBJECTIVE] > val_default[OBJECTIVE] else defaults,
        "train_default": study.trials[0].user_attrs["metrics"],
        "train_best": study.best_trial.user_attrs["metrics"],
        "val_default": val_default,
        "val_best": val_best,
    }
