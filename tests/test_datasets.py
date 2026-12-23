import numpy as np

from kemlglearn.datasets import make_blobs


def test_make_blobs_list_of_samples():
    X, y = make_blobs(n_samples=[10, 20], centers=[[0, 0], [5, 5]], random_state=0)

    assert X.shape == (30, 2)
    assert np.bincount(y).tolist() == [10, 20]


def test_make_blobs_per_cluster_std():
    X, y = make_blobs(n_samples=[50, 50], centers=[[0, 0], [20, 20]],
                      cluster_std=[0.1, 2.0], random_state=0)

    assert X[y == 0].std(0).max() < X[y == 1].std(0).max()
