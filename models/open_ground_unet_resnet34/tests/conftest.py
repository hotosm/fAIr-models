import os
from pathlib import Path

import pytest


def create_toy_data(root):
    """fAIr's fixture name is retained; the data is the real OEM sample."""
    from models.open_ground_unet_resnet34.scripts.sample_data import prepare_sample

    return prepare_sample(root)


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory):
    return create_toy_data(tmp_path_factory.mktemp("oem_sample"))


@pytest.fixture(scope="session")
def sample_data(generate_toy_dataset):
    return generate_toy_dataset


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    original = os.environ.get("FAIR_FORCE_CPU")
    os.environ["FAIR_FORCE_CPU"] = "1"
    yield
    torch.set_num_threads(previous)
    if original is None:
        os.environ.pop("FAIR_FORCE_CPU", None)
    else:
        os.environ["FAIR_FORCE_CPU"] = original


@pytest.fixture(scope="session")
def base_weights(tmp_path_factory):
    import torch

    from models.open_ground_unet_resnet34.core.model import checkpoint_bytes, make_model

    supplied = os.environ.get("OPEN_GROUND_CHECKPOINT")
    if supplied:
        return Path(supplied)
    torch.manual_seed(42)
    path = tmp_path_factory.mktemp("checkpoint") / "checkpoint.pt"
    path.write_bytes(checkpoint_bytes(make_model()))
    return path


@pytest.fixture(scope="session")
def split_info(sample_data):
    from fair.stac.splits import spatial_split
    from models.open_ground_unet_resnet34.predict import chip_paths

    return spatial_split(
        [path.name for path in chip_paths(sample_data["chips"])],
        0.2,
        0.1,
        42,
        labels=str(sample_data["labels"]),
    )


@pytest.fixture(scope="session")
def datasets(sample_data, split_info):
    from models.open_ground_unet_resnet34.core.dataset import ChipDataset

    train = ChipDataset(sample_data["chips"], sample_data["labels"], split_info["train_chip_names"])
    val = ChipDataset(sample_data["chips"], sample_data["labels"], split_info["val_chip_names"])
    return train, val


@pytest.fixture(scope="session")
def onnx_bytes(base_weights):
    from models.open_ground_unet_resnet34.core.model import export_model, load_model

    return export_model(load_model(base_weights))


@pytest.fixture(scope="session")
def telemetry():
    from contextlib import ExitStack, nullcontext
    from unittest.mock import patch

    pytest.importorskip("fair")
    from models.open_ground_unet_resnet34 import pipeline

    with ExitStack() as stack:
        for name in (
            "log_metadata",
            "log_loss_history",
            "log_baseline_metrics",
            "log_evaluation_results",
            "log_metric_intervals",
        ):
            stack.enter_context(patch.object(pipeline, name))
        stack.enter_context(patch.object(pipeline, "mlflow_training_context", lambda *a, **kw: nullcontext()))
        stack.enter_context(patch("mlflow.log_metric"))
        yield pipeline
