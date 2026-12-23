import numpy as np
import pytest


@pytest.fixture
def blobs():
    """Two well separated 2-D gaussian blobs."""
    rng = np.random.RandomState(0)
    return np.r_[rng.randn(30, 2), rng.randn(30, 2) + 5]


@pytest.fixture
def labeled_data():
    """Data matrix with a ground truth partition into two clusters."""
    rng = np.random.RandomState(0)
    X = np.r_[rng.randn(20, 3), rng.randn(20, 3) + 4]
    labels = np.array([0] * 20 + [1] * 20)
    return X, labels
