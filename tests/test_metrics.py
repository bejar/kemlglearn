import numpy as np
import pytest

from kemlglearn.metrics import (within_scatter_matrix_score, between_scatter_matrix_score,
                                calinski_harabasz_score, zhao_chu_franti_score, scatter_matrices_scores,
                                davies_bouldin_score, jeffrey_divergence_score, bhattacharyya_distance,
                                hellinger_distance, jensen_shannon_divergence, kullback_leibler_divergence,
                                simetrized_kullback_leibler_divergence, renyi_half_divergence,
                                square_frobenius_distance)


def test_within_scatter_matrix_score(labeled_data):
    X, labels = labeled_data
    val = within_scatter_matrix_score(X, labels)
    manual = sum(((X[labels == c] - X[labels == c].mean(0)) ** 2).sum() for c in (0, 1))
    assert np.isclose(val, manual / len(labels))


def test_between_scatter_matrix_score(labeled_data):
    X, labels = labeled_data
    centroid = X.mean(0)
    manual = sum(((X[labels == c].mean(0) - centroid) ** 2).sum() * (labels == c).sum()
                 for c in (0, 1))
    assert np.isclose(between_scatter_matrix_score(X, labels), manual / len(labels))


def test_scatter_indices_consistent(labeled_data):
    X, labels = labeled_data
    vals = scatter_matrices_scores(X, labels, ['CH', 'ZCF', 'Xu', 'SSW', 'SSB', 'Inertia'])
    assert np.isclose(vals['CH'], calinski_harabasz_score(X, labels))
    assert np.isclose(vals['ZCF'], zhao_chu_franti_score(X, labels))
    assert np.isclose(vals['Inertia'], vals['SSW'] * len(labels))


def test_davies_bouldin(labeled_data):
    X, labels = labeled_data
    assert davies_bouldin_score(X, labels) > 0


def test_jeffrey_divergence(labeled_data):
    X, labels = labeled_data
    assert np.isfinite(jeffrey_divergence_score(X, labels))


def test_divergences():
    p = np.array([0.4, 0.6])
    q = np.array([0.5, 0.5])

    assert np.isclose(kullback_leibler_divergence(p, q),
                      0.4 * np.log(0.4 / 0.5) + 0.6 * np.log(0.6 / 0.5))
    assert np.isclose(simetrized_kullback_leibler_divergence(p, q),
                      kullback_leibler_divergence(p, q) + kullback_leibler_divergence(q, p))
    assert jensen_shannon_divergence(p, p) == 0
    assert renyi_half_divergence(p, p) == pytest.approx(0)
    assert square_frobenius_distance(p, p) == 0
    assert bhattacharyya_distance(p, p) == pytest.approx(0)
    assert hellinger_distance(p, p) == pytest.approx(0)


def test_xu_and_quantization_error_run(capsys):
    from kemlglearn.metrics.Xu import Xu
    from kemlglearn.metrics.quantization_error import quantization_error

    rng = np.random.RandomState(0)
    X = np.r_[rng.randn(30, 2), rng.randn(30, 2) + 4]
    Xu(maxc=3).fit(X)
    quantization_error(maxc=3).fit(X)
    capsys.readouterr()
