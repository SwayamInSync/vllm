# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import replace
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.utils import sched_yield
from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.executor import Executor
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.outputs import AsyncModelRunnerOutput
from vllm.v1.serial_utils import run_method

# How long the model thread looks for the next step before it sleeps. While an engine
# is busy, the next step comes within this time. A thread that sleeps in between lets
# its core clock down, and the forward pass after that takes up to 1.7 times as long.
# Workers of several GPUs wait in the same way, see SpinCondition in shm_broadcast.py.
_POLL_S = 0.05

# How long the engine sleeps between two looks at the GPU. CUDA's own wait looks all the
# time, which slows down the threads that launch steps and answer requests.
_GPU_POLL_S = 50e-6


class ModelThread:
    """Runs calls one after another on a thread of its own."""

    def __init__(self, name: str) -> None:
        self._calls: deque[tuple[Future, Callable, tuple] | None] = deque()
        self._changed = threading.Condition()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, fn: Callable, *args: Any) -> Future:
        """`args` must not change before the call has ended."""
        future: Future = Future()
        self._put((future, fn, args))
        return future

    def shutdown(self) -> None:
        self._put(None)
        self._thread.join()

    def _put(self, call: tuple[Future, Callable, tuple] | None) -> None:
        with self._changed:
            self._calls.append(call)
            self._changed.notify()

    def _wait(self) -> None:
        deadline = time.perf_counter() + _POLL_S
        # With the GIL, polling would keep the other threads from running.
        while not sys._is_gil_enabled() and time.perf_counter() < deadline:
            if self._calls:
                return
            sched_yield()
        with self._changed:
            while not self._calls:
                self._changed.wait()

    def _run(self) -> None:
        while True:
            self._wait()
            call = self._calls.popleft()
            if call is None:
                return
            future, fn, args = call
            try:
                future.set_result(fn(*args))
            except BaseException as exc:  # noqa: BLE001 - raised by future.result()
                future.set_exception(exc)
            del call, future, fn, args  # nothing is kept alive while waiting


class StepFuture(Future):
    """Result of a step. The thread that asks for it waits for the GPU."""

    def __init__(self, call: Future, single_value: bool) -> None:
        super().__init__()
        self._call = call
        self._single_value = single_value

    def result(self, timeout: float | None = None) -> Any:
        if timeout is not None:
            raise RuntimeError("timeout not implemented")
        if not self.done():
            try:
                output = self._call.result()
                if isinstance(output, AsyncModelRunnerOutput):
                    while not output.is_ready():
                        time.sleep(_GPU_POLL_S)
                    output = output.get_output()
                self.set_result(output if self._single_value else [output])
            except Exception as exc:
                self.set_exception(exc)
        return super().result()


class ModelThreadExecutor(UniProcExecutor):
    """UniProcExecutor with the worker on a thread of its own.

    `execute_model` returns at once, so the engine schedules the next step while the
    current one is launched."""

    def _init_executor(self) -> None:
        index = self.vllm_config.parallel_config.data_parallel_index
        self.model_thread = ModelThread(f"model-{index}")
        # The thread that builds the model also runs it: streams, the current device
        # and the captured CUDA graphs belong to a thread.
        self.model_thread.submit(super()._init_executor).result()

    def collective_rpc(  # type: ignore[override]
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        single_value: bool = False,
    ) -> Any:
        call = self.model_thread.submit(
            run_method, self.driver_worker, method, args, kwargs or {}
        )
        if non_block:
            return StepFuture(call, single_value)
        result = call.result()
        return result if single_value else [result]

    def sample_tokens(  # type: ignore[override]
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> Any:
        if grammar_output is not None:
            # The scheduler fills the same array again for the next step.
            grammar_output = replace(
                grammar_output, grammar_bitmask=grammar_output.grammar_bitmask.copy()
            )
        return super().sample_tokens(grammar_output, non_block)

    def shutdown(self) -> None:
        if self.driver_worker:
            self.model_thread.submit(self.driver_worker.shutdown).result()
        self.model_thread.shutdown()


def executor_class_for(vllm_config: VllmConfig) -> type[Executor]:
    """Use a model thread where the scheduler can work ahead of it.

    Without asynchronous scheduling, as for embeddings, the next step waits for the
    results of the current one. Speculative decoding also needs them in between."""
    if (
        vllm_config.scheduler_config.async_scheduling
        and vllm_config.speculative_config is None
    ):
        return ModelThreadExecutor
    return UniProcExecutor
