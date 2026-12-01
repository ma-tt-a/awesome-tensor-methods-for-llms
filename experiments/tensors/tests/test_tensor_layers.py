import pytest
import torch as t
from torch import nn

from tensors.tensor_layers import TensorLinear, TensorLinearConfig
from tensors.utils import MATRIX_CLS

DECOMPOSITIONS = ["kron", "tt", "ttm"]
IN_MODES, OUT_MODES = (3, 4), (4, 5)


def make_cfg(decomposition: str, rank: int = 3, **kwargs) -> TensorLinearConfig:
    return TensorLinearConfig(decomposition, IN_MODES, OUT_MODES, rank, **kwargs)


def make_layer(decomposition: str, rank: int = 3, bias: bool = True) -> TensorLinear:
    return TensorLinear(
        12, 20, make_cfg(decomposition, rank, bias=bias), dtype=t.float64
    )


@pytest.fixture(params=DECOMPOSITIONS)
def decomposition(request) -> str:
    return request.param


@pytest.fixture
def X():
    t.manual_seed(0)
    return t.randn(2, 3, 12, dtype=t.float64)


class TestTensorLinear:
    def test_structure(self, decomposition):
        layer = make_layer(decomposition)
        assert isinstance(layer.weight, MATRIX_CLS[decomposition])
        assert (layer.in_features, layer.out_features) == (12, 20)
        assert layer.bias is not None and layer.bias.shape == (20,)
        assert layer.weight.to_matrix().dtype == t.float64

    def test_init_std(self, decomposition):
        t.manual_seed(1)
        std = 0.02
        cfg = make_cfg(decomposition, rank=4, std=std)
        var = [
            TensorLinear(12, 20, cfg, dtype=t.float64)
            .to_matrix()
            .detach()
            .pow(2)
            .mean()
            for _ in range(500)
        ]
        assert t.stack(var).mean().item() == pytest.approx(std**2, rel=1e-1)

    def test_forward(self, decomposition, X):
        layer = make_layer(decomposition)
        with t.no_grad():
            layer.bias.normal_()
        Y = layer(X)
        assert Y.shape == (2, 3, 20)
        assert t.allclose(Y, X @ layer.to_matrix() + layer.bias)

    def test_no_bias(self, decomposition, X):
        layer = make_layer(decomposition, bias=False)
        assert layer.bias is None
        assert t.allclose(layer(X), X @ layer.to_matrix())

    def test_backward(self, decomposition, X):
        layer = make_layer(decomposition)
        layer(X).pow(2).sum().backward()
        for name, p in layer.named_parameters():
            assert p.grad is not None, name
            assert (p.grad != 0).any(), name

    def test_training_step(self, decomposition, X):
        # it can be trained as a part of a model
        t.manual_seed(2)
        model = nn.Sequential(
            make_layer(decomposition), nn.ReLU(), nn.Linear(20, 1, dtype=t.float64)
        )
        target = t.randn(2, 3, 1, dtype=t.float64)
        opt = t.optim.SGD(model.parameters(), lr=0.01)
        losses = []
        for _ in range(5):
            opt.zero_grad()
            loss = (model(X) - target).pow(2).mean()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[-1] < losses[0]
