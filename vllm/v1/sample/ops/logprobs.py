# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Some utilities for logprobs, including logits."""

import sys

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

# Every call into a torch.compile'd function installs and removes Dynamo's
# interpreter-wide frame evaluator, and free-threaded CPython stops all threads
# for each change. Free-threaded builds count with a plain Triton kernel instead.
_FREE_THREADED = not getattr(sys, "_is_gil_enabled", lambda: True)()

if HAS_TRITON:

    @triton.jit
    def _count_ge_kernel(
        x_ptr, v_ptr, out_ptr, n_cols, stride_xr, stride_xc, stride_vr, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        v = tl.load(v_ptr + row * stride_vr)
        acc = tl.zeros([BLOCK], dtype=tl.int32)
        for start in range(0, n_cols, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < n_cols
            xv = tl.load(x_ptr + row * stride_xr + offs * stride_xc, mask=mask, other=0.0)
            acc += ((xv >= v) & mask).to(tl.int32)
        tl.store(out_ptr + row, tl.sum(acc, axis=0).to(tl.int64))


def _batched_count_ge_triton(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    if x.shape[0]:
        _count_ge_kernel[(x.shape[0],)](
            x, values, out, x.shape[1], x.stride(0), x.stride(1), values.stride(0),
            BLOCK=1024,
        )
    return out


def batched_count_greater_than(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    if _FREE_THREADED and HAS_TRITON and x.is_cuda:
        assert x.dim() == 2 and values.shape == (x.shape[0], 1)
        assert values.dtype == x.dtype
        return _batched_count_ge_triton(x, values)
    return _batched_count_greater_than_compiled(x, values)


@torch.compile(backend=current_platform.simple_compile_backend)
def _batched_count_greater_than_compiled(
    x: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    """
    Counts elements in each row of x that are greater than the corresponding
    value in values.  Use torch.compile to generate an optimized kernel for
    this function. otherwise, it will create additional copies of the input
    tensors and cause memory issues.

    Args:
        x (torch.Tensor): A 2D tensor of shape (batch_size, n_elements).
        values (torch.Tensor): A 2D tensor of shape (batch_size, 1).

    Returns:
        torch.Tensor: A 1D tensor of shape (batch_size,) with the counts.
    """
    torch._check(x.shape[0] >= 1)
    torch._check(x.shape[0] == values.shape[0])
    return (x >= values).sum(-1)
