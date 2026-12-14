import pytest
torch = pytest.importorskip("torch")
from soh.models import ANFIS, HybridLSTMANFIS, LSTMRegressor


def test_anfis_rule_count_and_shapes():
    a = ANFIS(3, 3); assert a.n_rules == 27 and a.rule_idx.shape == (27, 3)
    assert a(torch.rand(8, 3) * 2 - 1).shape == (8,)


def test_anfis_normalised_weights_sum_to_one_and_constant_consequent():
    a = ANFIS(2, 3)
    with torch.no_grad(): a.P.zero_(); a.q.fill_(0.5)
    assert torch.allclose(a(torch.rand(10, 2) * 2 - 1), torch.full((10,), 0.5), atol=1e-5)


def test_models_forward_and_backward():
    x = torch.rand(4, 10, 1)
    for m in (LSTMRegressor(16), HybridLSTMANFIS(16)):
        y = m(x); assert y.shape == (4,); y.sum().backward()
    h = HybridLSTMANFIS(16); h(x).sum().backward()
    assert h.anfis.centers.grad is not None


def test_frozen_mf_has_no_grad():
    h = HybridLSTMANFIS(16, learnable_mf=False); h(torch.rand(2, 5, 1)).sum().backward()
    assert h.anfis.centers.grad is None
