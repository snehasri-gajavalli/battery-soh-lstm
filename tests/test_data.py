import numpy as np, pytest
from scipy.io import savemat
from soh.data import load_soh, chrono_split, windows, synthetic_soh, MinMax, delta_windows


def _fake_mat(path, caps):
    dt = np.dtype([("type", "O"), ("data", "O")])
    ddt = np.dtype([("Capacity", "O")])
    cyc = np.empty((1, len(caps) * 2), dtype=dt)
    for i, c in enumerate(caps):
        cyc[0, 2 * i] = ("charge", np.array([(np.array([1.0]),)], dtype=ddt))
        cyc[0, 2 * i + 1] = ("discharge", np.array([(np.array([[c]]),)], dtype=ddt))
    savemat(path, {"B0005": {"cycle": cyc}})


def test_loader_reads_discharge_capacity(tmp_path):
    caps = [1.85, 1.80, 1.75]
    p = tmp_path / "B0005.mat"; _fake_mat(p, caps)
    np.testing.assert_allclose(load_soh(p, "B0005"), np.array(caps) / 2.0)


def test_windows_shapes_and_alignment():
    s = np.arange(20, dtype=float)
    X, y = windows(s, 5)
    assert X.shape == (15, 5, 1) and y.shape == (15,)
    assert X[0, :, 0].tolist() == [0, 1, 2, 3, 4] and y[0] == 5


@pytest.mark.parametrize("L", [5, 10, 30])
def test_split_is_chronological_and_test_region_fixed(L):
    soh = synthetic_soh(168)
    sp = chrono_split(soh, L)
    n_train = round(0.7 * 168)
    assert len(sp.yte) == 168 - n_train          # same test set for every seq_len
    assert sp.scaler.lo == pytest.approx(soh[:n_train].min())  # scaler fitted on train only
    assert len(sp.Xtr) + len(sp.Xva) == n_train - L
    # first test window's last input is cycle n_train-1
    np.testing.assert_allclose(sp.Xte[0, -1, 0], sp.scaler.fwd(soh[n_train - 1]), rtol=1e-5)


def test_minmax_roundtrip():
    m = MinMax(0.7, 1.0); x = np.array([0.7, 0.85, 1.0])
    np.testing.assert_allclose(m.inv(m.fwd(x)), x)


@pytest.mark.parametrize("rep", ["rel", "diff"])
def test_delta_target_reconstructs_series_without_leakage(rep):
    soh = synthetic_soh(168)
    sp = chrono_split(soh, 10, target="delta", rep=rep)
    n_train = round(0.7 * 168)
    assert len(sp.yte) == 168 - n_train
    np.testing.assert_allclose(soh[n_train - 1:-1] + sp.scaler.inv(sp.yte), soh[n_train:], atol=1e-6)
    # changing the future must not change the scale or the first test inputs
    other = soh.copy(); other[n_train:] += 0.1
    sp2 = chrono_split(other, 10, target="delta", rep=rep)
    assert sp2.scaler.span == sp.scaler.span
    np.testing.assert_array_equal(sp2.Xte[0], sp.Xte[0])
    assert delta_windows(soh, 10, 1.0, rep)[0].shape == (158, 10, 1)


def test_rest_gap_channel_alignment():
    soh = synthetic_soh(168)
    gap = np.arange(168, dtype=float); gap[0] = np.nan
    X, _ = delta_windows(soh, 10, 1.0, "rel", gap=gap, gap_stats=(0.0, 1.0))
    assert X.shape == (158, 10, 2)
    assert X[0, :, 1].tolist() == list(range(1, 11))   # last step = gap before target cycle 10
    assert X[-1, -1, 1] == 167
    sp = chrono_split(soh, 10, target="delta", gap=gap)
    assert sp.gap_stats[0] == pytest.approx(np.mean(gap[1:118]))  # training region only
