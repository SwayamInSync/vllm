# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch kernels from several threads without shared Python state.

A step that is too large for a CUDA graph launches each kernel from Python.
torch then looks up ``data_ptr`` and ``__torch_function__`` with a new string
every time. CPython's attribute cache is shared by all threads and compares
names by address, so each lookup misses and replaces an entry. Two engines of
one process kept evicting each other's names, which only their owner may free.
"""

from contextlib import AbstractContextManager, nullcontext
from itertools import chain
from typing import Any

import torch

_installed = False


def pass_addresses_to_static_launcher() -> None:
    """Give torch's kernel launcher addresses, which need no lookup."""
    global _installed
    if _installed:
        return
    _installed = True
    try:
        from torch._inductor.runtime.static_triton_launcher import (
            StaticallyLaunchedTritonKernel,
        )
    except ImportError:
        return
    launch = StaticallyLaunchedTritonKernel.run
    Tensor = torch.Tensor

    def run(self, grid_x, grid_y, grid_z, stream, *args) -> None:
        # The launcher translates the addresses of host tensors itself.
        args = [
            a.data_ptr() if isinstance(a, Tensor) and a.is_cuda else a for a in args
        ]
        launch(self, grid_x, grid_y, grid_z, stream, *args)

    StaticallyLaunchedTritonKernel.run = run


def _overrides_torch_functions(tensor: torch.Tensor) -> bool:
    from vllm.model_executor.parameter import BasevLLMParameter

    if type(tensor) is torch.Tensor:
        return False
    function = type(tensor).__torch_function__
    return getattr(function, "__func__", function) not in (
        torch.nn.Parameter.__torch_function__,
        BasevLLMParameter.__torch_function__.__func__,
    )


def skip_torch_function_checks(module: torch.nn.Module) -> AbstractContextManager:
    """For a forward pass whose parameters do not override torch functions.

    vLLM's parameters behave as plain tensors in every function, but torch looks
    that up again for each use. Subclasses that do override functions, such as
    torchao's, keep the checks.
    """
    plain: Any = module.__dict__.get("_ft_plain_tensors")
    if plain is None:
        tensors = chain(module.parameters(), module.buffers())
        plain = not any(map(_overrides_torch_functions, tensors))
        module.__dict__["_ft_plain_tensors"] = plain
    return torch._C.DisableTorchFunctionSubclass() if plain else nullcontext()
