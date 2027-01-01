import numpy as np
import pytest

from models.heimdall_tents.fusion import combine_probabilities


def test_probability_mean_is_not_logit_or_mask_voting():
    a = np.full((256, 256), 0.9, np.float32)
    b = np.full_like(a, 0.2)
    out = combine_probabilities(a, b)
    assert out.dtype == np.float64
    assert np.all(out > 0.5) and np.array_equal(a, np.full_like(a, 0.9))


@pytest.mark.parametrize("other", [np.zeros((255, 256)), np.full((256, 256), np.nan), np.full((256, 256), 1.1)])
def test_invalid_alignment_or_probability_rejected(other):
    with pytest.raises(ValueError):
        combine_probabilities(np.zeros((256, 256)), other)
