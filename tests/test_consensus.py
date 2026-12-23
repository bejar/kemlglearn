import numpy as np

from kemlglearn.cluster.consensus import SimpleConsensusClustering, MeanPartitionClustering


def test_simple_consensus_clustering():
    rng = np.random.RandomState(0)
    X = np.r_[rng.randn(20, 2), rng.randn(20, 2) + 4]

    cons = SimpleConsensusClustering(n_clusters=2, n_clusters_base=3, n_components=3)
    cons.fit(X)

    assert cons.labels_.shape == (40,)
    assert len(np.unique(cons.labels_)) == 2


def test_mean_partition_clustering():
    rng = np.random.RandomState(0)
    X = np.r_[rng.randn(20, 2), rng.randn(20, 2) + 4]
    y = np.array([0] * 20 + [1] * 20)

    mp = MeanPartitionClustering(n_clusters=2, n_components=3, n_neighbors=2)
    assert mp.fit(X, y) is mp
    assert mp.embedding_.shape == (4, 2)  # reference partition + 3 base clusterings
    assert mp.partition_sources_ == ['r', 'b', 'b', 'b']

    mp2 = MeanPartitionClustering(n_clusters=2, n_components=3, n_neighbors=2)
    mp2.fit(X)  # y is optional
    assert mp2.embedding_.shape == (3, 2)
