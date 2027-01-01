import shutil
from pathlib import Path
from unittest.mock import Mock

import mercantile
import numpy as np
import pytest
from shapely.geometry import shape

from models.aedetr_mosquito_breeding_sites.predict import predict


def test_predict_merges_the_overlapping_windows(toy_chips: Path, tmp_path: Path) -> None:
    shutil.copy(next(toy_chips.iterdir()), tmp_path / "OAM-201-401-22.tif")
    # A water tank as large as the chip, which is at the lower right of the first window and the upper left of the
    # shifted one, and a tire box below the confidence threshold.
    logits = np.array([[[-9, -9, 3, 0], [-1, -9, -9, 0]]], dtype=np.float32)
    first = np.array([[[0.75, 0.75, 0.5, 0.5], [0.2, 0.2, 0.1, 0.1]]], dtype=np.float32)
    shifted = np.array([[[0.25, 0.25, 0.5, 0.5], [0.2, 0.2, 0.1, 0.1]]], dtype=np.float32)
    session = Mock(run=Mock(side_effect=[[first, logits], [shifted, logits]]))

    [feature] = predict(session, {"image": str(tmp_path)}, {"confidence_threshold": 0.5})["features"]

    assert feature["properties"] == {"class": 2, "confidence": 0.9526}
    assert shape(feature["geometry"]).bounds == pytest.approx(mercantile.bounds(201, 401, 22), abs=1e-9)
