from collections.abc import Callable, Sequence
from typing import NamedTuple

import pytest
import torch as t

from tensors.tensor_decompositions import (
    KronMatrix,
    TensorizedMatrix,
    TTMatrix,
    TTMMatrix,
)


class TestTensorizedConfig(NamedTuple):
    name: str
    cls: type[TensorizedMatrix]
    in_modes: Sequence[int]
    out_modes: Sequence[int]

    def make(self, R, **kwargs) -> TensorizedMatrix:
        make: Callable[..., TensorizedMatrix] = self.cls
        return make(self.in_modes, self.out_modes, R, **kwargs)


CONFIGS = [
    TestTensorizedConfig("kron", KronMatrix, (3, 4), (4, 5)),
    TestTensorizedConfig("kron_sq", KronMatrix, (4, 4), (4, 4)),
    TestTensorizedConfig("tt_1", TTMatrix, (6,), (8,)),
    TestTensorizedConfig("tt_2", TTMatrix, (3, 4), (4, 5)),
    TestTensorizedConfig("tt_3", TTMatrix, (2, 3, 2), (2, 3, 2)),
    TestTensorizedConfig("ttm_1", TTMMatrix, (6,), (8,)),
    TestTensorizedConfig("ttm_2", TTMMatrix, (3, 4), (4, 5)),
    TestTensorizedConfig("ttm_3", TTMMatrix, (2, 3, 2), (2, 3, 2)),
]


class TestTensorizedMatrix:
    @pytest.fixture(params=CONFIGS, ids=lambda c: c.name)
    def cfg(self, request) -> TestTensorizedConfig:
        return request.param

    @pytest.fixture
    def ten_matrix(self, cfg) -> TensorizedMatrix:
        t.manual_seed(0)
        return cfg.make(3, dtype=t.float64)

    @pytest.fixture
    def X(self, ten_matrix):
        t.manual_seed(1)
        return t.randn(
            2, 3, ten_matrix.in_features, dtype=t.float64, requires_grad=True
        )

    def test_shapes(self, ten_matrix):
        W = ten_matrix.to_matrix()
        assert W.shape == (ten_matrix.in_features, ten_matrix.out_features)
        assert W.dtype == t.float64
        assert ten_matrix.num_parameters == sum(G.numel() for G in ten_matrix.cores)
        assert {id(G) for G in ten_matrix.cores} == {
            id(p) for p in ten_matrix.parameters()
        }

    def test_init_normal_std(self, cfg):
        t.manual_seed(2)
        matrix = cfg.make(4, dtype=t.float64)
        std = 0.02
        var = []
        for _ in range(500):
            matrix.init_normal(std)
            var.append(matrix.to_matrix().detach().pow(2).mean())
        assert t.stack(var).mean().item() == pytest.approx(std**2, rel=1e-1)

    def test_forward(self, ten_matrix, X):
        W = ten_matrix.to_matrix()
        assert t.allclose(ten_matrix(X), X @ W)
        assert t.allclose(ten_matrix.matvec(X[0, 0]), X[0, 0] @ W)

    def test_backward(self, ten_matrix, X):
        t.manual_seed(3)
        inputs = [X, *ten_matrix.parameters()]
        Y = ten_matrix(X)
        g_Y = t.randn_like(Y)
        grads = t.autograd.grad(Y, inputs, g_Y)
        grads_dummy = t.autograd.grad(X @ ten_matrix.to_matrix(), inputs, g_Y)
        for g, g_d in zip(grads, grads_dummy):
            assert t.allclose(g, g_d)
