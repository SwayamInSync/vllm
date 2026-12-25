# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from functools import cached_property
from multiprocessing import Lock
from typing import Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_distributed_init_method, get_ip, get_open_port
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.abstract import Executor
from vllm.v1.outputs import AsyncModelRunnerOutput, DraftTokenIds, ModelRunnerOutput
from vllm.v1.serial_utils import run_method
from vllm.v1.worker.worker_base import WorkerWrapperBase

logger = init_logger(__name__)


# Asking the GPU more often slows the thread that launches kernels meanwhile.
_QUERY_INTERVAL_S = 20e-6


def _get_output(
    output: AsyncModelRunnerOutput, while_waiting: Callable[[], None] | None
) -> ModelRunnerOutput:
    """Wait for the step and call ``while_waiting`` until it is done."""
    if while_waiting is not None:
        event = getattr(output, "copy_event", None) or getattr(
            output, "async_copy_ready_event", None
        )
        while event is not None and not event.query():
            next_query = time.perf_counter() + _QUERY_INTERVAL_S
            while_waiting()
            while time.perf_counter() < next_query:
                while_waiting()
    return output.get_output()


class AsyncOutputFuture(Future):
    def __init__(
        self,
        async_output: AsyncModelRunnerOutput,
        single_value: bool,
        while_waiting: Callable[[], None] | None = None,
    ):
        self.async_output = async_output
        self.single_value = single_value
        self.while_waiting = while_waiting
        super().__init__()

    def result(self, timeout=None):
        if timeout is not None:
            raise RuntimeError("timeout not implemented")

        if not super().done():
            try:
                output = _get_output(self.async_output, self.while_waiting)
                self.set_result(output if self.single_value else [output])
            except Exception as e:
                self.set_exception(e)
        return super().result()


class ModelThread:
    """Runs submitted calls in order on one thread.

    The thread keeps polling for a while after each call instead of sleeping:
    waking a sleeping core that has clocked down made the next forward pass up
    to 1.7x slower.
    """

    def __init__(self, name: str):
        gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
        poll_ms = float(os.environ.get("VLLM_FT_MODEL_THREAD_POLL_MS", "50"))
        self._poll_s = 0.0 if gil_enabled else poll_ms / 1e3
        self._calls: deque = deque()
        self._ready = threading.Condition()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, fn: Callable, *args: Any) -> Future:
        future: Future = Future()
        self._put((future, fn, args))
        return future

    def shutdown(self) -> None:
        self._put(None)
        self._thread.join()

    def _put(self, call: tuple | None) -> None:
        with self._ready:
            self._calls.append(call)
            self._ready.notify()

    def _wait(self) -> None:
        deadline = time.perf_counter() + self._poll_s
        while not self._calls:
            if time.perf_counter() >= deadline:
                with self._ready:
                    while not self._calls:
                        self._ready.wait()

    def _run(self) -> None:
        while True:
            self._wait()
            call = self._calls.popleft()
            if call is None:
                return
            future, fn, args = call
            try:
                future.set_result(fn(*args))
            except BaseException as exc:  # noqa: BLE001 - raised by result()
                future.set_exception(exc)
            del call, future, fn, args


class ModelThreadFuture(Future):
    def __init__(
        self,
        inner: Future,
        single_value: bool,
        while_waiting: Callable[[], None] | None = None,
    ):
        self.inner = inner
        self.single_value = single_value
        self.while_waiting = while_waiting
        super().__init__()

    def result(self, timeout=None):
        if timeout is not None:
            raise RuntimeError("timeout not implemented")

        if not super().done():
            try:
                output = self.inner.result()
                if isinstance(output, AsyncModelRunnerOutput):
                    output = _get_output(output, self.while_waiting)
                self.set_result(output if self.single_value else [output])
            except Exception as e:
                self.set_exception(e)
        return super().result()


class UniProcExecutor(Executor):
    # Called again and again while a thread waits for the GPU to end a step.
    while_waiting: Callable[[], None] | None = None

    def _init_executor(self) -> None:
        """Initialize the worker and load the model."""
        self.model_thread: ModelThread | None = None
        if os.environ.get("VLLM_FT_MODEL_THREAD", "0") == "1":
            if self.vllm_config.speculative_config is not None:
                raise ValueError("VLLM_FT_MODEL_THREAD does not support speculative decoding")
            device = str(self.vllm_config.device_config.device).replace(":", "")
            self.model_thread = ModelThread(f"ft-model-{device}")
            self.model_thread.submit(self._init_worker_and_model).result()
        else:
            self._init_worker_and_model()

    def _init_worker_and_model(self) -> None:
        self.driver_worker = WorkerWrapperBase(rpc_rank=0)
        distributed_init_method, rank, local_rank = self._distributed_args()
        kwargs = dict(
            vllm_config=self.vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=True,
            shared_worker_lock=Lock(),
        )

        self.driver_worker.init_worker(all_kwargs=[kwargs])
        self.driver_worker.init_device()

        if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
            self.driver_worker.elastic_ep_execute("load_model")
        else:
            self.driver_worker.load_model()
        current_platform.update_block_size_for_backend(self.vllm_config)

    def _distributed_args(self) -> tuple[str, int, int]:
        """Return (distributed_init_method, rank, local_rank)."""
        distributed_init_method = get_distributed_init_method(get_ip(), get_open_port())
        # set local rank as the device index if specified
        device_info = self.vllm_config.device_config.device.__str__().split(":")
        local_rank = int(device_info[1]) if len(device_info) > 1 else 0
        return distributed_init_method, 0, local_rank

    @cached_property
    def max_concurrent_batches(self) -> int:
        return 2 if self.scheduler_config.async_scheduling else 1

    def collective_rpc(  # type: ignore[override]
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        single_value: bool = False,
    ) -> Any:
        if kwargs is None:
            kwargs = {}

        if self.model_thread is not None:
            inner = self.model_thread.submit(
                run_method, self.driver_worker, method, args, kwargs
            )
            if non_block:
                return ModelThreadFuture(inner, single_value, self.while_waiting)
            result = inner.result()
            return result if single_value else [result]

        if not non_block:
            result = run_method(self.driver_worker, method, args, kwargs)
            return result if single_value else [result]

        try:
            result = run_method(self.driver_worker, method, args, kwargs)
            if isinstance(result, AsyncModelRunnerOutput):
                return AsyncOutputFuture(result, single_value, self.while_waiting)
            future = Future[Any]()
            future.set_result(result if single_value else [result])
        except Exception as e:
            future = Future[Any]()
            future.set_exception(e)
        return future

    def execute_model(  # type: ignore[override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        output = self.collective_rpc(
            "execute_model",
            args=(scheduler_output,),
            non_block=non_block,
            single_value=True,
        )
        # In non-blocking mode, surface any exception as early as possible.
        if non_block and output.done():
            # Raise the exception in-line if the task failed.
            output.result()
        return output

    def sample_tokens(  # type: ignore[override]
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        return self.collective_rpc(
            "sample_tokens",
            args=(grammar_output,),
            non_block=non_block,
            single_value=True,
        )

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.collective_rpc("take_draft_token_ids", single_value=True)

    def check_health(self) -> None:
        # UniProcExecutor will always be healthy as long as
        # it's running.
        return

    def shutdown(self) -> None:
        if worker := self.driver_worker:
            if self.model_thread is not None:
                self.model_thread.submit(worker.shutdown).result()
            else:
                worker.shutdown()
        if self.model_thread is not None:
            self.model_thread.shutdown()

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        return True


class ExecutorWithExternalLauncher(UniProcExecutor):
    """An executor that uses external launchers to launch engines,
    specially designed for torchrun-compatible launchers, for
    offline inference with tensor parallelism.

    see https://github.com/vllm-project/vllm/issues/11400 for
    the motivation, and examples/features/torchrun/torchrun_example_offline.py
    for the usage example.

    The key idea: although it is tensor-parallel inference, we only
    create one worker per executor, users will launch multiple
    engines with torchrun-compatible launchers, and all these engines
    work together to process the same prompts. When scheduling is
    deterministic, all the engines will generate the same outputs,
    and they don't need to synchronize the states with each other.
    """

    def _init_executor(self) -> None:
        """Initialize the worker and load the model."""
        assert not envs.VLLM_ENABLE_V1_MULTIPROCESSING, (
            "To get deterministic execution, "
            "please set VLLM_ENABLE_V1_MULTIPROCESSING=0"
        )
        super()._init_executor()

    def _distributed_args(self) -> tuple[str, int, int]:
        # engines are launched in torchrun-compatible launchers
        # so we can use the env:// method.
        # required env vars:
        # - RANK
        # - LOCAL_RANK
        # - MASTER_ADDR
        # - MASTER_PORT
        distributed_init_method = "env://"
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        return distributed_init_method, rank, local_rank

    def determine_available_memory(self) -> list[int]:  # in bytes
        # we need to get the min across all ranks.
        memory = super().determine_available_memory()
        from vllm.distributed.parallel_state import get_world_group

        cpu_group = get_world_group().cpu_group
        memory_tensor = torch.tensor([memory], device="cpu", dtype=torch.int64)
        dist.all_reduce(memory_tensor, group=cpu_group, op=dist.ReduceOp.MIN)
        return [memory_tensor.item()]
