from collections.abc import Sequence
from functools import reduce
from itertools import product
from math import prod
from typing import NamedTuple

import pytest
import torch as t

from tensors.tensor_algebra import (
    kron_2_matrix,
    kron_matvec,
    tt_2_matrix,
    tt_2_tensor,
    tt_matvec,
    ttm_2_matrix,
    ttm_matvec,
)


class TestKronConfig(NamedTuple):
    I_1: int
    J_1: int
    I_2: int
    J_2: int
    R: int
    B: int

    @property
    def A_shape(self):
        return self.I_1, self.J_1

    @property
    def B_shape(self):
        return self.I_2, self.J_2

    @property
    def W_shape(self):
        return self.I_1 * self.I_2, self.J_1 * self.J_2


class TestKron:
    @pytest.fixture(
        params=[
            TestKronConfig(16, 16, 16, 16, 1, 4),
            TestKronConfig(16, 16, 16, 16, 8, 4),
            TestKronConfig(32, 16, 16, 32, 8, 4),
            TestKronConfig(32, 16, 16, 8, 8, 4),
        ],
        ids=lambda s: f"A={s.A_shape}, B={s.B_shape}, rank={s.R}",
    )
    def cfg(self, request):
        return request.param

    @pytest.fixture
    def factors(self, cfg: TestKronConfig) -> tuple[t.Tensor, t.Tensor]:
        t.manual_seed(1)
        return (
            t.randn(cfg.R, *cfg.A_shape, dtype=t.float64),
            t.randn(cfg.R, *cfg.B_shape, dtype=t.float64),
        )

    @pytest.fixture
    def X(self, cfg: TestKronConfig):
        t.manual_seed(1)
        return t.randn(cfg.B, cfg.W_shape[0], dtype=t.float64)

    def test_kron_2_matrix(self, cfg, factors):
        W_dummy = t.zeros(cfg.W_shape, dtype=t.float64)
        A, B = factors
        for r in range(cfg.R):
            W_dummy += t.kron(A[r, :, :], B[r, :, :])
        W = kron_2_matrix(A, B)
        assert W.shape == W_dummy.shape
        assert t.allclose(W_dummy, W)

    def test_kron_matvec(self, cfg, factors, X):
        W_dummy = t.zeros(cfg.W_shape, dtype=t.float64)
        A, B = factors
        for r in range(cfg.R):
            W_dummy += t.kron(A[r, :, :], B[r, :, :])
        Y_dummy = X @ W_dummy
        Y = kron_matvec(X, A, B)
        assert Y_dummy.shape == Y.shape
        assert t.allclose(Y_dummy, Y)


class TestTTConfig(NamedTuple):
    N: int
    modes: Sequence[int]
    R: Sequence[int]
    B: int

    @property
    def W_shape(self):
        return prod(self.modes[: self.N]), prod(self.modes[self.N :])

    @property
    def cores_shapes(self):
        shapes = []
        for n in range(1, 2 * self.N + 1):
            shapes += [(self.R[n - 1], self.modes[n - 1], self.R[n])]
        return shapes


class TestTT:
    @pytest.fixture(
        params=[
            TestTTConfig(1, (32, 32), (1, 16, 1), 4),
            TestTTConfig(2, (16, 16, 16, 16), (1, 8, 8, 8, 1), 4),
            TestTTConfig(3, (4, 4, 4, 4, 4, 4), (1, 4, 4, 4, 4, 4, 1), 4),
            TestTTConfig(3, (2, 3, 4, 4, 3, 2), (1, 4, 4, 4, 4, 4, 1), 4),
            TestTTConfig(3, (4, 4, 4, 4, 4, 4), (1, 2, 4, 8, 4, 2, 1), 4),
        ]
    )
    def cfg(self, request):
        return request.param

    @pytest.fixture
    def cores(self, cfg):
        t.manual_seed(0)
        return [
            t.randn(c_shape, dtype=t.float64, requires_grad=True)
            for c_shape in cfg.cores_shapes
        ]

    @pytest.fixture
    def X(self, cfg: TestKronConfig):
        t.manual_seed(1)
        return t.randn(cfg.B, cfg.W_shape[0], dtype=t.float64)

    def to_dense(self, modes, cores):
        W_dummy = t.empty(*modes, dtype=t.float64)
        gather = lambda A, B: A @ B
        # slow, but true :)
        for index in product(*(range(mode) for mode in modes)):
            W_dummy[index] = reduce(
                gather, [cores[n][:, i, :] for n, i in enumerate(index)]
            )
        return W_dummy

    def test_tt_2_tensor(self, cfg, cores):
        W_ten_dummy = self.to_dense(cfg.modes, cores)
        W_ten = tt_2_tensor(cores)
        assert W_ten.ndim == len(cores)
        assert W_ten.shape == W_ten_dummy.shape
        assert t.allclose(W_ten_dummy, W_ten)

    def test_tt_2_matrix(self, cfg, cores):
        W_dummy = self.to_dense(cfg.modes, cores).reshape(cfg.W_shape)
        W = tt_2_matrix(cores)
        assert W.shape == W_dummy.shape
        assert t.allclose(W_dummy, W)

    def test_tt_matvec(self, cfg, cores, X):
        W_dummy = self.to_dense(cfg.modes, cores).reshape(cfg.W_shape)
        Y_dummy = X @ W_dummy
        Y = tt_matvec(X, cores)
        assert Y.shape == Y_dummy.shape
        assert t.allclose(Y_dummy, Y)


class TestTTMConfig(NamedTuple):
    N: int
    in_modes: Sequence[int]
    out_modes: Sequence[int]
    R: Sequence[int]
    B: int

    @property
    def W_shape(self):
        return (prod(self.in_modes), prod(self.out_modes))

    @property
    def cores_shapes(self):
        shapes = []
        for n in range(1, self.N + 1):
            shapes += [
                (self.R[n - 1], self.in_modes[n - 1], self.out_modes[n - 1], self.R[n])
            ]
        return shapes


class TestTTM:
    @pytest.fixture(
        params=[
            TestTTMConfig(1, [64], [64], [1, 1], 4),
            TestTTMConfig(2, [16, 16], [16, 16], [1, 16, 1], 4),
            TestTTMConfig(3, [8, 8, 8], [8, 8, 8], [1, 8, 8, 1], 4),
            TestTTMConfig(
                4,
                [4, 4, 4, 4],
                [4, 4, 4, 4],
                [1, 4, 4, 4, 1],
                4,
            ),
            TestTTMConfig(
                4,
                [2, 3, 3, 2],
                [3, 4, 4, 3],
                [1, 4, 4, 4, 1],
                4,
            ),
            TestTTMConfig(
                4,
                [4, 4, 4, 4],
                [4, 4, 4, 4],
                [1, 2, 4, 2, 1],
                4,
            ),
            TestTTMConfig(
                4,
                [2, 3, 3, 2],
                [3, 4, 4, 4],
                [1, 2, 4, 2, 1],
                4,
            ),
        ]
    )
    def cfg(self, request):
        return request.param

    @pytest.fixture
    def cores(self, cfg):
        t.manual_seed(0)
        return [
            t.randn(c_shape, dtype=t.float64, requires_grad=True)
            for c_shape in cfg.cores_shapes
        ]

    @pytest.fixture
    def X(self, cfg: TestKronConfig):
        t.manual_seed(1)
        return t.randn(cfg.B, cfg.W_shape[0], dtype=t.float64)

    def to_dense(self, in_modes, out_modes, cores):
        modes = in_modes + out_modes
        W_dummy = t.empty(*modes, dtype=t.float64)
        gather = lambda A, B: A @ B
        # very very slow, but still true :)
        for in_index in product(*(range(in_mode) for in_mode in in_modes)):
            for out_index in product(*(range(out_mode) for out_mode in out_modes)):
                index = in_index + out_index
                W_dummy[index] = reduce(
                    gather,
                    [
                        cores[n][:, i, j, :]
                        for n, (i, j) in enumerate(zip(in_index, out_index))
                    ],
                )
        return W_dummy

    def test_ttm_2_matrix(self, cfg, cores):
        W_dummy = self.to_dense(cfg.in_modes, cfg.out_modes, cores)
        W_dummy = W_dummy.reshape(cfg.W_shape)
        W = ttm_2_matrix(cores)
        assert W_dummy.shape == W.shape
        assert t.allclose(W_dummy, W)

    def test_ttm_matvec(self, cfg, cores, X):
        W_dummy = self.to_dense(cfg.in_modes, cfg.out_modes, cores)
        W_dummy = W_dummy.reshape(cfg.W_shape)
        Y_dummy = X @ W_dummy
        Y = ttm_matvec(X, cores)
        assert Y_dummy.shape == Y.shape
        assert t.allclose(Y_dummy, Y)
