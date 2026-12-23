import numpy as np

from kemlglearn.time_series.decomposition import mft, stft
from kemlglearn.time_series.discretization import SAX, Boss
from kemlglearn.time_series.smoothing.Smoothing import tvdip


def test_mft_matches_fft():
    rng = np.random.RandomState(0)
    X = rng.randn(100)
    coef = mft(X, sampling=10, ncoef=3, wsize=16)

    assert coef.shape == (84, 3)
    assert np.allclose(coef[0], np.fft.rfft(X[:16])[:3])


def test_stft_shape():
    rng = np.random.RandomState(0)
    r = stft(rng.randn(500), fftsize=64, overlap=4)

    assert r.ndim == 2
    assert r.shape[1] == 33


def test_sax_does_not_mutate_input():
    X = np.sin(np.arange(300) * 0.1) + 0.01
    Xcopy = X.copy()

    res = SAX(window_length=100, step=10, word_length=10, voc_size=3).transform(X)

    assert np.array_equal(X, Xcopy)
    assert res.shape == (21, 10)


def test_boss_discretize():
    rng = np.random.RandomState(0)
    d = {'s1': np.sin(np.arange(200) * 0.1) + rng.randn(200) * 0.05,
         's2': np.cos(np.arange(200) * 0.2)}

    b = Boss(d, sampling=10, butfirst=True)
    b.discretization_intervals(ncoef=3, wsize=32, vsize=3)
    b.discretize()

    assert set(b.codes) == {'s1', 's2'}
    assert all(sum(c.values()) > 0 for c in b.codes.values())


def test_tvdip_runs(capsys):
    rng = np.random.RandomState(0)
    y = (np.sin(np.arange(100) * 0.2) + rng.randn(100) * 0.2).reshape(-1, 1)

    x, E, s, lmax = tvdip(y, np.array([1.0, 0.1]), display=1)

    out = capsys.readouterr().out
    assert "Solved to precision" in out
    assert x.shape == (100, 2)
    assert set(np.unique(s)) <= {0.0, 1.0}
