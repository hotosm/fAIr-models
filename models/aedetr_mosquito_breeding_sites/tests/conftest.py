from pathlib import Path

import pytest


def create_toy_data(root: Path) -> dict[str, Path]:
    # Must return {"chips": <folder>, "labels": <folder>, "dataset_stac_item": <file>}
    raise NotImplementedError("TODO: write toy OAM-x-y-z.tif chips, labels.geojson and a dataset STAC item to root")


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return create_toy_data(tmp_path_factory.mktemp("toy_mosquito_breeding_sites"))


@pytest.fixture(scope="session")
def pretrained_weights() -> str:
    raise NotImplementedError("TODO: return the path of a small checkpoint to train from")
