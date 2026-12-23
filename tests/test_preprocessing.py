import numpy as np
import pytest

from kemlglearn.preprocessing import Discretizer, KnnImputer


def test_discretizer_equal():
    X = np.arange(20, dtype=float).reshape(10, 2)
    disc = Discretizer(method='equal', bins=4)
    Y = disc.fit_transform(X, copy=True)

    assert Y.shape == X.shape
    assert Y.max() <= 4
    assert Y.min() >= 0
    # the maximum value of each attribute must fall in the last bin
    assert Y[np.argmax(X[:, 0]), 0] == 3


def test_discretizer_frequency():
    rng = np.random.RandomState(0)
    X = rng.randn(100, 3)
    disc = Discretizer(method='frequency', bins=5)
    Y = disc.fit_transform(X.copy())

    for i in range(3):
        counts = np.bincount(Y[:, i].astype(int), minlength=5)
        assert np.all(counts >= 10) and np.all(counts <= 30)


def test_discretizer_transform_requires_fit():
    with pytest.raises(Exception):
        Discretizer().transform(np.zeros((3, 2)))


def test_knn_imputer():
    rng = np.random.RandomState(0)
    X = rng.randn(30, 3)
    X[5, 1] = np.nan
    X[10, 0] = np.nan

    imp = KnnImputer(n_neighbors=2)
    Y = imp.fit_transform(X.copy())

    assert not np.isnan(Y).any()
    assert imp.miss_ind_ == [5, 10]
