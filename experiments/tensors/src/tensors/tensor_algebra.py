from math import prod
from typing import Any

import torch as t


def _check_kron_factors(A: t.Tensor, B: t.Tensor) -> None:
    if A.ndim != 3 or B.ndim != 3:
        raise ValueError(
            f"Kronecker factors must be 3D (R, I, J), got {tuple(A.shape)} and {tuple(B.shape)}"
        )
    if A.shape[0] != B.shape[0]:
        raise ValueError(f"Mismatched Kronecker rank: {A.shape[0]} and {B.shape[0]}")


def kron_2_matrix(A: t.Tensor, B: t.Tensor) -> t.Tensor:
    _check_kron_factors(A, B)
    _, I_1, J_1 = A.shape
    _, I_2, J_2 = B.shape
    return t.einsum("rac, rbd -> abcd", A, B).reshape(I_1 * I_2, J_1 * J_2)


def kron_matvec(X: t.Tensor, A: t.Tensor, B: t.Tensor) -> t.Tensor:
    _check_kron_factors(A, B)
    _, I_1, J_1 = A.shape
    _, I_2, J_2 = B.shape
    lead = X.shape[:-1]
    Y = t.einsum("...ac, rad, rce -> ...de", X.reshape(*lead, I_1, I_2), A, B)
    return Y.reshape(*lead, J_1 * J_2)


def _check_tt_cores(cores: list[t.Tensor], is_matrix: bool = True) -> None:
    if not cores:
        raise ValueError("Empty list of cores")
    if is_matrix and len(cores) % 2 != 0:
        raise ValueError(f"Order of tensor is odd: {len(cores)}")
    for G in cores:
        if G.ndim != 3:
            raise ValueError(f"TT core must be 3D, got {tuple(G.shape)}")
    for n in range(1, len(cores)):
        if cores[n - 1].shape[-1] != cores[n].shape[0]:
            raise ValueError(
                f"Given cores with mismatched rank: {cores[n - 1].shape} and {cores[n].shape}"
            )
    if cores[0].shape[0] != 1 or cores[-1].shape[-1] != 1:
        raise ValueError(
            f"Boundary ranks must be 1, got {cores[0].shape[0]} and {cores[-1].shape[-1]}"
        )


def tt_2_tensor(cores: list[t.Tensor], is_matrix: bool = False) -> t.Tensor:
    _check_tt_cores(cores, is_matrix=is_matrix)
    N = len(cores)
    offset = N + 1
    expr = []
    for n, G in enumerate(cores):
        expr += [G, (n, n + offset, n + 1)]
    return t.einsum(*expr, [n + offset for n in range(len(cores))])


def tt_2_matrix(cores: list[t.Tensor]) -> t.Tensor:
    ten = tt_2_tensor(cores, is_matrix=True)
    N = len(cores)
    I, J = ten.shape[: N // 2].numel(), ten.shape[N // 2 :].numel()
    return ten.reshape(I, J)


def tt_matvec(X: t.Tensor, cores: list[t.Tensor]) -> t.Tensor:
    _check_tt_cores(cores, is_matrix=True)
    N = len(cores)
    I_n = [G.shape[1] for G in cores[: N // 2]]
    I = prod(I_n)
    J = prod([G.shape[1] for G in cores[N // 2 :]])
    if X.shape[-1] != I:
        raise ValueError(f"Input dim {X.shape[-1]} doesn't match TT input mode {I}")
    lead = X.shape[:-1]
    offset = N + 1
    expr = [X.reshape(*lead, *I_n), [..., *(offset + n for n in range(N // 2))]]
    for n, G in enumerate(cores):
        expr += [G, [n, offset + n, n + 1]]
    Y = t.einsum(*expr, [..., *(offset + n for n in range(N // 2, N))])
    return Y.reshape(*lead, J)


def _check_ttm_cores(cores: list[t.Tensor]) -> None:
    if not cores:
        raise ValueError("Empty list of cores")
    for G in cores:
        if G.ndim != 4:
            raise ValueError(f"TTM core must be 4D, got {tuple(G.shape)}")
    for n in range(1, len(cores)):
        if cores[n - 1].shape[-1] != cores[n].shape[0]:
            raise ValueError(
                f"Given cores with mismatched rank: {cores[n - 1].shape} and {cores[n].shape}"
            )
    if cores[0].shape[0] != 1 or cores[-1].shape[-1] != 1:
        raise ValueError(
            f"Boundary ranks must be 1, got {cores[0].shape[0]} and {cores[-1].shape[-1]}"
        )


def ttm_2_matrix(cores: list[t.Tensor]) -> t.Tensor:
    _check_ttm_cores(cores)
    N = len(cores)
    i, j = N + 1, 2 * N + 1
    expr: list[Any] = []
    for n, G in enumerate(cores):
        expr += [G, [n, i + n, j + n, n + 1]]
    W = t.einsum(*expr, [i + n for n in range(N)] + [j + n for n in range(N)])
    I = prod([G.shape[1] for G in cores])
    J = prod([G.shape[2] for G in cores])
    return W.reshape(I, J)


def ttm_matvec(X: t.Tensor, cores: list[t.Tensor]) -> t.Tensor:
    _check_ttm_cores(cores)
    N = len(cores)
    I_n, J_n = [G.shape[1] for G in cores], [G.shape[2] for G in cores]
    I, J = prod(I_n), prod(J_n)
    if X.shape[-1] != I:
        raise ValueError(f"Input dim {X.shape[-1]} doesn't match TTM input mode {I}")
    lead = X.shape[:-1]
    i, j = N + 1, 2 * N + 1
    expr = [X.reshape(*lead, *I_n), [..., *(i + n for n in range(N))]]
    for n, G in enumerate(cores):
        expr += [G, [n, i + n, j + n, n + 1]]
    Y = t.einsum(*expr, [..., *(j + n for n in range(N))])
    return Y.reshape(*lead, J)
