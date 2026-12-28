# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Some utilities for logprobs, including logits."""

import sysconfig

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

_FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))

if HAS_TRITON:

    @triton.jit
    def _count_greater_than_kernel(
        output_ptr,
        x_ptr,
        x_stride,
        values_ptr,
        values_stride,
        num_columns,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        x_row_ptr = x_ptr + row * x_stride
        value = tl.load(values_ptr + row * values_stride)
        count = 0
        for start in range(0, num_columns, BLOCK_SIZE):
            offsets = start + tl.arange(0, BLOCK_SIZE)
            in_row = offsets < num_columns
            x = tl.load(x_row_ptr + offsets, mask=in_row, other=0.0)
            count += tl.sum(((x >= value) & in_row).to(tl.int32))
        tl.store(output_ptr + row, count)


def count_greater_than(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """`batched_count_greater_than` for code that several threads can run.

    Every call into a function that `torch.compile` made installs a frame evaluator for
    the whole interpreter and removes it again. Free-threaded Python stops all threads
    each time. https://github.com/pytorch/pytorch/pull/209595 removes the reason for
    this kernel, which gives the same result."""
    if not (_FREE_THREADED and HAS_TRITON and x.is_cuda and x.stride(1) == 1):
        return batched_count_greater_than(x, values)

    counts = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    if x.shape[0] > 0:
        _count_greater_than_kernel[(x.shape[0],)](
            counts,
            x,
            x.stride(0),
            values,
            values.stride(0),
            x.shape[1],
            BLOCK_SIZE=8192,
        )
    return counts


@torch.compile(backend=current_platform.simple_compile_backend)
def batched_count_greater_than(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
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
