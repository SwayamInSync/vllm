# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The thread that runs the model, and what is changed in torch for several engines."""

import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.compilation.piecewise_backend import as_plain_tensors
from vllm.model_executor.parameter import BasevLLMParameter
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import GrammarOutput, NewRequestData
from vllm.v1.executor import UniProcExecutor
from vllm.v1.outputs import AsyncModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.threaded import executor as executor_module
from vllm.v1.threaded import torch_backports
from vllm.v1.threaded.executor import (
    ModelThread,
    ModelThreadExecutor,
    StepFuture,
    executor_class_for,
)


class Output(AsyncModelRunnerOutput):
    def get_output(self):
        return "tokens", threading.current_thread().name


class Worker:
    def __init__(self):
        self.calls, self.built_on = [], threading.current_thread().name

    def execute_model(self, output):
        self.calls.append(threading.current_thread().name)
        if output == "bad":
            raise ValueError("bad step")
        return Output()

    def sample_tokens(self, grammar_output):
        time.sleep(0.05)
        return grammar_output.grammar_bitmask.tolist()

    def ping(self, x):
        return x

    def shutdown(self):
        self.calls.append("shutdown")


@pytest.fixture
def executor(monkeypatch):
    def init_worker(self):
        self.driver_worker = Worker()

    monkeypatch.setattr(UniProcExecutor, "_init_executor", init_worker)
    result = object.__new__(ModelThreadExecutor)
    result.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_index=3)
    )
    result._init_executor()
    yield result
    result.shutdown()
    assert not result.model_thread._thread.is_alive()


def test_the_engine_sleeps_until_the_gpu_has_finished(monkeypatch):
    looks = iter([False, False, True])

    class OnTheGPU(Output):
        def is_ready(self):
            return next(looks)

        def get_output(self):
            assert next(looks, None) is None  # it never waits inside
            return "tokens"

    sleeps = []
    monkeypatch.setattr(executor_module, "time", SimpleNamespace(sleep=sleeps.append))
    call = Future()
    call.set_result(OnTheGPU())
    assert StepFuture(call, single_value=True).result() == "tokens"
    assert len(sleeps) == 2


def test_the_model_is_built_and_run_on_one_thread(executor):
    worker = executor.driver_worker
    step = executor.execute_model("step", non_block=True)
    # The GPU is waited for on the thread that asks for the result.
    assert step.result() == ("tokens", threading.current_thread().name)
    assert worker.built_on == worker.calls[0] == "model-3"
    assert executor.collective_rpc("ping", args=(5,)) == [5]
    with pytest.raises(ValueError, match="bad step"):
        executor.execute_model("bad", non_block=True).result()


def test_a_grammar_mask_survives_the_next_step(executor):
    mask = np.zeros((1, 2), dtype=np.int32)
    step = executor.sample_tokens(GrammarOutput(["a"], mask), non_block=True)
    mask[:] = 7  # the scheduler fills it for the next step
    assert step.result() == [[0, 0]]


@pytest.mark.parametrize("gil", [False, True])
def test_calls_run_in_order_and_report_errors(monkeypatch, gil):
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: gil, raising=False)
    monkeypatch.setattr(executor_module, "_POLL_S", 0.005)
    thread, order = ModelThread("model"), []

    def call(i):
        order.append(i)
        if i == 3:
            raise ValueError(i)
        return i

    futures = []
    for i in range(6):
        futures.append(thread.submit(call, i))
        if i % 2:
            time.sleep(0.02)  # longer than the thread looks for work
    with pytest.raises(ValueError):
        futures.pop(3).result(10)
    assert [f.result(10) for f in futures] == [0, 1, 2, 4, 5]
    assert order == list(range(6))
    thread.shutdown()


@pytest.mark.parametrize(
    "async_scheduling, speculation, own_thread",
    [(True, None, True), (False, None, False), (True, "eagle", False)],
)
def test_only_overlapping_steps_need_the_thread(
    async_scheduling, speculation, own_thread
):
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        speculative_config=speculation,
    )
    assert (executor_class_for(config) is ModelThreadExecutor) == own_thread


@pytest.mark.parametrize("resumable", [False, True])
def test_the_model_thread_reads_its_own_copy_of_a_session(resumable):
    request = Request("a", [1, 2], SamplingParams(), None, resumable=resumable)
    data = NewRequestData.from_request(request, ([],), request._all_token_ids)
    request.prompt_token_ids.append(3)
    request._all_token_ids.append(3)
    expected = [1, 2] if resumable else [1, 2, 3]
    assert data.prompt_token_ids == data.prefill_token_ids == expected


def test_kernels_are_launched_with_addresses(monkeypatch):
    launched = []
    monkeypatch.setattr(
        torch_backports, "_run_kernel", lambda *args: launched.append(args)
    )

    class OnGpu(torch.Tensor):
        is_cuda = True

    host = torch.arange(6.0)
    gpu = host[2:].as_subclass(OnGpu)
    torch_backports._run_kernel_with_addresses("self", 1, 2, 3, 4, gpu, 5, host)
    (*grid, address, number, tensor) = launched[0]
    assert grid == ["self", 1, 2, 3, 4]
    assert address == host.data_ptr() + 8 and number == 5 and tensor is host


def test_backports_are_for_one_version_of_torch(monkeypatch):
    calls = []
    for name in ("_launch_kernels_without_lookups", "_share_compiled_functions"):
        monkeypatch.setattr(torch_backports, name, lambda *args: calls.append(args))
    monkeypatch.setattr(torch, "__version__", "2.12.0+cu130")
    torch_backports.install(2)
    assert calls == []
    monkeypatch.setattr(torch, "__version__", "2.11.1+cu130")
    torch_backports.install(2)
    assert calls == [(), (2,)]
    torch_backports.install(1)  # one engine also launches kernels
    assert calls == [(), (2,), ()]


def test_vllm_s_parameters_are_plain_tensors_for_torch():
    weight = torch.Tensor._make_subclass(BasevLLMParameter, torch.zeros(2, 2))
    plain = torch.nn.Parameter(torch.zeros(2, 2))
    has_override = torch.overrides.has_torch_function
    assert has_override((weight,)) == has_override((plain,))
    assert type(weight + 1) is torch.Tensor


def test_compiled_code_gets_plain_tensors():
    class Override(torch.nn.Parameter):
        """Another library's parameter, which is not vLLM's to replace."""

    weight = torch.Tensor._make_subclass(BasevLLMParameter, torch.zeros(2, 2))
    other = torch.Tensor._make_subclass(Override, torch.zeros(2))
    hidden = torch.zeros(2)
    plain = as_plain_tensors((weight, other, hidden, 5))
    assert type(plain[0]) is torch.Tensor
    assert plain[1] is other and plain[2] is hidden and plain[3] == 5
    weight.fill_(1)  # an update in place, and one that replaces the memory
    assert plain[0].sum() == 4
    weight.data = torch.full((2, 2), 3.0)
    assert as_plain_tensors((weight,))[0].sum() == 12


def test_compiled_functions_work_while_another_engine_compiles(monkeypatch):
    config = torch._dynamo.config
    for name in ("recompile_limit", "error_on_nested_fx_trace"):
        monkeypatch.setattr(config, name, getattr(config, name))
    monkeypatch.setattr(torch_backports, "_set_lru_cache", lambda on: None)
    torch_backports._share_compiled_functions(2)
    tracing, done = threading.Event(), threading.Event()

    def slow(x):
        tracing.set()
        done.wait(10)
        return x + 1

    helper = torch.compile(lambda x: x * 2, backend="eager")
    with ThreadPoolExecutor(1) as pool:
        trace = pool.submit(torch.fx.symbolic_trace, slow)
        assert tracing.wait(10)
        try:
            assert helper(torch.tensor(3)) == 6
        finally:
            done.set()
        trace.result(10)
