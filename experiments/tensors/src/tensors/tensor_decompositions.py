import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from math import prod

import torch as t
from torch import nn

from tensors.tensor_algebra import (
    kron_2_matrix,
    kron_matvec,
    tt_2_matrix,
    tt_matvec,
    ttm_2_matrix,
    ttm_matvec,
)

Device = t.device | str | None


class TensorizedMatrix(nn.Module, ABC):
    def __init__(
        self, in_modes: Sequence[int], out_modes: Sequence[int], std: float | None
    ) -> None:
        super().__init__()
        self.in_features = prod(in_modes)
        self.out_features = prod(out_modes)
        self.in_modes = in_modes
        self.out_modes = out_modes
        self.std = self.in_features**-0.5 if std is None else std

    @property
    @abstractmethod
    def cores(self) -> list[nn.Parameter]:
        """Factors in chain order"""

    @property
    @abstractmethod
    def rank_product(self) -> int:
        """Product of the internal ranks"""

    @t.no_grad()
    def init_normal(self, std: float) -> None:
        """Restored matrix has variance std^2: std_factor = (std / sqrt(prod R_n))^(1/N)."""
        cores = self.cores
        std_core = (std / math.sqrt(self.rank_product)) ** (1 / len(cores))
        for G in cores:
            G.normal_(0.0, std_core)

    def reset_parameters(self) -> None:
        self.init_normal(self.std)

    @abstractmethod
    def to_matrix(self) -> t.Tensor:
        """Materialize dense (in_features, out_features) matrix"""

    @abstractmethod
    def matvec(self, X: t.Tensor) -> t.Tensor:
        """X @ W without materializing W"""

    def forward(self, X: t.Tensor) -> t.Tensor:
        return self.matvec(X)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"in_modes={self.in_modes}, out_modes={self.out_modes}"
        )


def _new_param(
    shape: Sequence[int], device: Device, dtype: t.dtype | None
) -> nn.Parameter:
    return nn.Parameter(t.empty(tuple(shape), device=device, dtype=dtype))


def _check_kron_matrix(
    in_modes: Sequence[int], out_modes: Sequence[int], rank: int
) -> None:
    if len(in_modes) != 2 or len(out_modes) != 2:
        raise ValueError(
            f"Kronecker decomposition needs 2 modes per side, got {tuple(in_modes)}, {tuple(out_modes)}"
        )
    if not isinstance(rank, int):
        raise TypeError(f"Kronecker rank must be int, got {rank}")
    if rank < 1:
        raise ValueError(f"Invalid rank: {rank}")


def _check_tt_matrix(in_modes: Sequence[int], out_modes: Sequence[int]) -> None:
    if len(in_modes) == 0 or len(in_modes) != len(out_modes):
        raise ValueError(
            f"Expected equal positive number of modes, got {tuple(in_modes)}, {tuple(out_modes)}"
        )


def _tt_ranks(R: int | Sequence[int], N: int) -> tuple[int, ...]:
    if isinstance(R, int):
        ranks = (1, *[R] * (N - 1), 1)
    else:
        ranks = tuple(R)
    if len(ranks) != N + 1:
        raise ValueError(f"Expected {N + 1} ranks, got {len(ranks)}")
    if ranks[0] != 1 or ranks[-1] != 1:
        raise ValueError(f"Boundary ranks must be 1, got {ranks}")
    if min(ranks) < 1:
        raise ValueError(f"Ranks must be positive, got {ranks}")
    return ranks


class KronMatrix(TensorizedMatrix):
    def __init__(
        self,
        in_modes: Sequence[int],
        out_modes: Sequence[int],
        R: int,
        *,
        std: float | None = None,
        device: Device = None,
        dtype: t.dtype | None = None,
    ) -> None:
        _check_kron_matrix(in_modes, out_modes, R)
        super().__init__(in_modes, out_modes, std)
        (I_1, I_2), (J_1, J_2) = in_modes, out_modes
        self.A_shape = (I_1, J_1)
        self.B_shape = (I_2, J_2)
        self.R = R
        self.A = _new_param((R, I_1, J_1), device, dtype)
        self.B = _new_param((R, I_2, J_2), device, dtype)
        self.reset_parameters()

    @property
    def cores(self) -> list[nn.Parameter]:
        return [self.A, self.B]

    @property
    def rank_product(self) -> int:
        return self.R

    def matvec(self, X: t.Tensor) -> t.Tensor:
        return kron_matvec(X, self.A, self.B)

    def to_matrix(self) -> t.Tensor:
        return kron_2_matrix(self.A, self.B)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, R={self.R}"


class TTMatrix(TensorizedMatrix):
    def __init__(
        self,
        in_modes: Sequence[int],
        out_modes: Sequence[int],
        R: int | Sequence[int],
        *,
        std: float | None = None,
        device: Device = None,
        dtype: t.dtype | None = None,
    ) -> None:
        """
        TT decomposition of the matrix with shape (I_1 ... I_N) x (I_[N+1] ... I_2N),
        Each core has shape (R_[k-1] x I_k x R_k).
        """
        _check_tt_matrix(in_modes, out_modes)
        super().__init__(in_modes, out_modes, std)
        self.modes: Sequence[int] = (*in_modes, *out_modes)
        self.R = _tt_ranks(R, len(self.modes))
        self.G = nn.ParameterList(
            _new_param((self.R[n], I_n, self.R[n + 1]), device, dtype)
            for n, I_n in enumerate(self.modes)
        )
        self.reset_parameters()

    @property
    def cores(self) -> list[nn.Parameter]:
        return list(self.G)

    @property
    def rank_product(self) -> int:
        return prod(self.R)

    def matvec(self, X: t.Tensor) -> t.Tensor:
        lead = X.shape[:-1]
        y = tt_matvec(X, list(self.cores))
        return y.reshape(*lead, self.out_features)

    def to_matrix(self) -> t.Tensor:
        return tt_2_matrix(list(self.cores))

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, ranks={self.R}"


class TTMMatrix(TensorizedMatrix):
    def __init__(
        self,
        in_modes: Sequence[int],
        out_modes: Sequence[int],
        rank: int | Sequence[int],
        *,
        std: float | None = None,
        device: Device = None,
        dtype: t.dtype | None = None,
    ) -> None:
        """
        TTM decomposition of the matrix with shape (I_1 ... I_N) x (J_1 ... J_N),
        Each core has shape (R_[k-1] x I_k x J_k x R_k).
        """
        _check_tt_matrix(in_modes, out_modes)
        super().__init__(in_modes, out_modes, std)
        self.R = _tt_ranks(rank, len(in_modes))
        self.G = nn.ParameterList(
            _new_param((self.R[n], I_n, J_n, self.R[n + 1]), device, dtype)
            for n, (I_n, J_n) in enumerate(zip(in_modes, out_modes))
        )
        self.reset_parameters()

    @property
    def cores(self) -> list[nn.Parameter]:
        return list(self.G)

    @property
    def rank_product(self) -> int:
        return prod(self.R)

    def matvec(self, X: t.Tensor) -> t.Tensor:
        return ttm_matvec(X, list(self.cores))

    def to_matrix(self) -> t.Tensor:
        return ttm_2_matrix(list(self.cores))

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, ranks={self.R}"
