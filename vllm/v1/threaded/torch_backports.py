# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixes from newer PyTorch versions that engines on threads of one process need.

Each one says which versions it is for, does nothing in others, and can be deleted
when vLLM requires a version that has it."""

import torch
from packaging.version import Version
from torch._C._dynamo.eval_frame import _set_lru_cache
from torch._inductor.runtime.static_triton_launcher import StaticallyLaunchedCudaKernel

from vllm.logger import init_logger

logger = init_logger(__name__)

_run_kernel = StaticallyLaunchedCudaKernel.run


def _run_kernel_with_addresses(
    self: StaticallyLaunchedCudaKernel,
    grid_x: int,
    grid_y: int,
    grid_z: int,
    stream: int,
    *args: object,
) -> None:
    addresses = [
        arg.data_ptr() if isinstance(arg, torch.Tensor) and arg.is_cuda else arg
        for arg in args
    ]
    _run_kernel(self, grid_x, grid_y, grid_z, stream, *addresses)


def install(engines: int) -> None:
    if Version(torch.__version__).release[:2] != (2, 11):
        logger.warning(
            "The fixes for PyTorch 2.11 are not used with %s.", torch.__version__
        )
        return
    _launch_kernels_without_lookups()
    if engines > 1:
        _share_compiled_functions(engines)


def _launch_kernels_without_lookups() -> None:
    """https://github.com/pytorch/pytorch/pull/210098, merged in December 2026.

    A step without a CUDA graph launches each kernel from Python. PyTorch's launcher
    then asks every tensor for `data_ptr`, with a new string each time. CPython keeps
    such lookups in a cache that all threads share and compares the names by address,
    so each lookup misses, takes the slow way and replaces an entry. That makes a step
    of a single engine a tenth longer. With several engines the entry often belongs to
    another one, and only that engine's thread may free it, so they also wait for each
    other. The launcher takes addresses as well, and those need no lookup."""
    StaticallyLaunchedCudaKernel.run = _run_kernel_with_addresses  # type: ignore[method-assign]


def _share_compiled_functions(engines: int) -> None:
    """For helpers that are decorated with `torch.compile` and called by every engine.

    Dynamo keeps the compiled versions of a function in a list, one for each GPU among
    others. Each call moves the version it used to the front, without a lock: with
    several threads the list can turn into a circle, and one of them searches it for
    ever. Without reordering the list only changes when a version is added, usually
    while the engines warm up one after another. Each engine needs its own versions, so
    there must be room for more of them.

    A helper that is compiled while the engines serve sets a flag for all threads, and
    calls of compiled functions on other threads would fail until it is done. They run
    the original function instead. The flag belongs to one thread since
    https://github.com/pytorch/pytorch/pull/168999, merged in July 2026."""
    _set_lru_cache(False)
    torch._dynamo.config.recompile_limit *= engines
    torch._dynamo.config.error_on_nested_fx_trace = False
