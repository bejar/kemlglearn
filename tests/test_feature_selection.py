import numpy as np

from kemlglearn.feature_selection.unsupervised import LaplacianScore


def test_laplacian_score_ranks_informative_feature_first():
    rng = np.random.RandomState(0)
    structure = np.repeat([0.0, 10.0], 30)
    # feature 0 follows the cluster structure, feature 1 is noise
    X = np.column_stack([structure + rng.randn(60) * 0.1, rng.randn(60)])

    ls = LaplacianScore(n_neighbors=5, bandwidth=0.5, k=1)
    Y = ls.fit_transform(X)

    assert Y.shape == (60, 1)
    assert np.allclose(Y[:, 0], X[:, 0])
    assert np.all(np.isfinite(ls.scores_))
    assert np.all(ls.scores_ >= 0)  # Gaussian kernel gives non-negative scores
    assert ls._best_k_scores(1)[0] == int(np.argmin(ls.scores_))
