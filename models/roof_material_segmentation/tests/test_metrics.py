"""Hand-checked object matching and pixel metrics."""

import numpy as np
import pytest

from models.roof_material_segmentation.metrics import (
    confusion_matrix,
    mean_iou_present,
    per_class_iou,
)


def test_confusion_iou() -> None:
    target = np.array([[0, 1, 1], [2, 2, 255]])
    pred = np.array([[0, 1, 2], [2, 0, 255]])
    cm = confusion_matrix(pred, target)
    expected = np.zeros((6, 6), dtype=int)
    expected[:3, :3] = [[1, 0, 0], [0, 1, 1], [1, 0, 1]]
    np.testing.assert_array_equal(cm, expected)
    iou, absent = per_class_iou(cm)
    assert iou == {0: 0.5, 1: 0.5, 2: 1 / 3, 3: None, 4: None, 5: None}
    assert absent == [3, 4, 5]
    assert mean_iou_present(cm) == pytest.approx((0.5 + 1 / 3) / 2)
    cm[0, 3] = 1
    assert per_class_iou(cm)[0][3] == 0
    assert 3 not in per_class_iou(cm)[1]
    assert mean_iou_present(cm) == pytest.approx((0.5 + 1 / 3) / 2)
    assert mean_iou_present(np.zeros((6, 6))) is None
    with pytest.raises(ValueError, match="range"):
        confusion_matrix(np.array([6]), np.array([1]))
    with pytest.raises(ValueError, match="shapes"):
        confusion_matrix(np.zeros(2), np.zeros(3))
