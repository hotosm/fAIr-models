from types import SimpleNamespace

import numpy as np

from models.aedetr_mosquito_breeding_sites.evaluate import find_threshold, match_groups

PILE = np.array([[0, 0, 20, 10]])
OBJECTS = np.array([[0, 0, 10, 10], [10, 0, 20, 10]])
ELSEWHERE = np.array([[50, 50, 60, 60]])
NOTHING = np.empty((0, 4))


def test_match_groups_accepts_a_pile_as_one_box_or_object_by_object() -> None:
    assert match_groups(predicted=PILE, labeled=OBJECTS) == [1, 1, 2, 2]
    assert match_groups(predicted=OBJECTS, labeled=PILE) == [2, 2, 1, 1]


def test_match_groups_counts_wrong_predictions_and_missed_labels() -> None:
    assert match_groups(predicted=ELSEWHERE, labeled=PILE) == [0, 1, 0, 1]
    assert match_groups(predicted=PILE, labeled=NOTHING) == [0, 1, 0, 0]
    assert match_groups(predicted=NOTHING, labeled=PILE) == [0, 0, 0, 1]


def test_find_threshold_drops_wrong_predictions() -> None:
    detections = SimpleNamespace(
        xyxy=np.concatenate([PILE, ELSEWHERE]), class_id=np.array([1, 1]), confidence=np.array([0.62, 0.42])
    )
    labels = SimpleNamespace(xyxy=PILE, class_id=np.array([1]))

    images = [(detections, labels)]
    assert find_threshold(images) == {"threshold": 0.6, "f1": 1.0, "labels": 1}
    assert find_threshold(images, class_ids=[1]) == {"threshold": 0.6, "f1": 1.0, "labels": 1}
    assert find_threshold(images, class_ids=[0])["labels"] == 0
