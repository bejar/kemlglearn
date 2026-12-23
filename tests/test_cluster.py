import numpy as np

from kemlglearn.cluster import GlobalKMeans, Leader, KernelKMeans, KModes, KPrototypes, KMedoidsFlexible


def test_kernel_kmeans_fit_predict(blobs):
    km = KernelKMeans(n_clusters=2, max_iter=10, random_state=0)
    labels = km.fit_predict(blobs)
    assert labels.shape == (blobs.shape[0],)
    assert len(np.unique(labels)) == 2
    assert km.predict(blobs).shape == (blobs.shape[0],)


def test_global_kmeans_fit_predict(blobs):
    gkm = GlobalKMeans(n_clusters=2)
    gkm.fit(blobs)
    labels = gkm.predict(blobs)
    assert len(labels) == blobs.shape[0]
    assert min(labels) >= 0


def test_global_kmeans_predict_radius(blobs):
    gkm = GlobalKMeans(n_clusters=2, radius=0.5)
    gkm.fit(blobs)
    labels = gkm.predict(blobs)
    assert len(labels) == blobs.shape[0]
    assert -1 in labels  # points farther than the radius from every center


def test_leader(blobs):
    ld = Leader(radius=1.0)
    ld.fit(blobs)
    ncl = ld.num_clusters()
    assert ncl >= 2
    assert ld.cluster_centers_.shape == (ncl, 2)
    labels = ld.predict(blobs)
    assert len(labels) == blobs.shape[0]
    assert set(labels) <= set(range(ncl)) | {-1}


def test_kmodes():
    np.random.seed(0)
    X = np.array([['a', 'x'], ['a', 'y'], ['b', 'x'], ['b', 'y']] * 5, dtype=object)
    km = KModes(n_clusters=2, n_init=2)
    km.fit(X)
    assert km.labels_.shape == (20,)
    assert km.predict(X).shape == (20,)


def test_kprototypes():
    np.random.seed(0)
    rng = np.random.RandomState(0)
    n = 40
    Xnum = np.r_[rng.randn(n // 2, 2), rng.randn(n // 2, 2) + 3]
    Xcat = np.array([['a', 'w']] * (n // 2) + [['b', 'x']] * (n // 2), dtype=object)
    Xcat[:, 0] = rng.choice(list('abcd'), n)
    kp = KPrototypes(n_clusters=2, n_init=2)
    kp.fit([Xnum, Xcat])
    assert kp.labels_.shape == (n,)
    assert len(kp.predict([Xnum, Xcat])) == n


def test_kmedoids_flexible(blobs):
    np.random.seed(0)
    km = KMedoidsFlexible(n_clusters=2)
    labels = km.fit_predict(blobs)
    assert labels.shape == (blobs.shape[0],)
    assert km.cluster_medoids_.shape == (2, 2)
    assert len(km.predict(blobs)) == blobs.shape[0]
