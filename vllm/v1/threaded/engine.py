# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import queue
import threading
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    EngineCoreRequestType,
    FinishReason,
)
from vllm.v1.engine.core import EngineCore, EngineCoreProc, EngineShutdownState
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.executor import Executor

from . import torch_backports

if TYPE_CHECKING:
    from .client import ThreadedEngineClient

logger = init_logger(__name__)

Message = tuple[EngineCoreRequestType, Any]


class RequestQueue:
    """The input queue of an engine. It keeps the order of arrival.

    Other threads prepare the requests, which takes milliseconds for a long prompt. A
    request gets its place before that and nothing overtakes it: to the engine the queue
    is empty until its first entry is ready."""

    class Place:
        __slots__ = ("message",)

        def __init__(self, message: Message | None = None) -> None:
            self.message = message  # None until it is ready

    def __init__(self) -> None:
        self._places: deque[RequestQueue.Place] = deque()
        self._changed = threading.Condition()

    def put_nowait(self, message: Message) -> None:
        with self._changed:
            self._places.append(self.Place(message))
            self._changed.notify()

    def reserve(self) -> Place:
        """Take the next place for a message that `fill` provides later."""
        place = self.Place()
        self._places.append(place)
        return place

    def fill(self, place: Place, message: Message) -> None:
        with self._changed:
            place.message = message
            self._changed.notify()

    def wait(self, timeout: float) -> None:
        """Return as soon as the first entry is ready, or after `timeout` seconds."""
        with self._changed:
            self._changed.wait_for(lambda: not self.empty(), timeout)

    def empty(self) -> bool:
        # Only the engine takes messages out, and it is the one that asks.
        return not self._places or self._places[0].message is None

    def get(self, block: bool = True) -> Message:
        with self._changed:
            while self.empty():
                if not block:
                    raise queue.Empty
                self._changed.wait()
            message = self._places.popleft().message
        assert message is not None
        return message

    def get_nowait(self) -> Message:
        return self.get(block=False)


class OutputQueue:
    """Hands the outputs of an engine to the API server they are for."""

    def __init__(self, deliver: Callable[[int, EngineCoreOutputs], None]) -> None:
        self._deliver = deliver

    def put_nowait(self, item: tuple[int, EngineCoreOutputs]) -> None:
        self._deliver(*item)


class ThreadedEngineCore(EngineCoreProc):
    """EngineCoreProc between two queues of this process instead of sockets."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        engine_index: int,
        deliver: Callable[[int, EngineCoreOutputs], None],
    ) -> None:
        self.input_queue: RequestQueue = RequestQueue()  # type: ignore[assignment]
        self.output_queue = OutputQueue(deliver)  # type: ignore[assignment]
        self.engine_index = engine_index
        self.engines_running = False
        self.shutdown_state = EngineShutdownState.RUNNING
        self.tensor_ipc_receiver = None
        self.has_coordinator = False
        self.publish_dp_lb_stats = False
        self.process_input_queue_block = True
        # EngineCoreProc.__init__ opens the sockets and starts their threads.
        EngineCore.__init__(
            self,
            vllm_config,
            executor_class,
            log_stats,
            executor_fail_callback=lambda: self.input_queue.put_nowait(
                (EngineCoreRequestType.EXECUTOR_FAILED, b"")
            ),
            include_finished_set=True,
        )

    def prepare(self, request: EngineCoreRequest) -> Message:
        """What EngineCoreProc's input thread does with a request it has received."""
        try:
            return EngineCoreRequestType.ADD, self.preprocess_add_request(request)
        except BaseException:  # noqa: BLE001 - also a panic in a Rust library
            self._handle_request_preproc_error(request)
            return EngineCoreRequestType.WAKEUP, None

    def _process_engine_step(self) -> bool:
        """EngineCoreProc sleeps for 1 ms after a step that starts nothing on the GPU,
        to hand over the GIL. Often the step has returned a result, and the requests
        that came meanwhile can start at once."""
        outputs, model_executed = self.step_fn()
        for output in outputs.items() if outputs else ():
            self.output_queue.put_nowait(output)
        self.post_step(model_executed)
        if not model_executed and not outputs and self.scheduler.has_requests():
            # They can not run yet, for example while their grammar is compiled.
            self.input_queue.wait(0.001)
        return model_executed

    def _send_finish_outputs_to_client(
        self, req_ids: list[str], client_index: int, finish_reason: FinishReason
    ) -> None:
        # Refusing one chunk of a streaming input session does not end the session.
        finished = {r for r in req_ids if r not in self.scheduler.requests}
        outputs = [
            EngineCoreOutput(r, [], finish_reason=finish_reason) for r in req_ids
        ]
        self.output_queue.put_nowait(
            (
                client_index,
                EngineCoreOutputs(finished_requests=finished, outputs=outputs),
            )
        )


class EngineThread:
    """One engine, built and run on a thread of its own."""

    def __init__(self, pool: "EnginePool", index: int) -> None:
        self.index = index
        self.core: ThreadedEngineCore
        self.error: BaseException | None = None
        self._pool = pool
        self._built = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"engine-{index}", daemon=True
        )

    def start(self) -> None:
        """Return when the engine is ready."""
        self._thread.start()
        self._built.wait()
        if self.error is not None:
            raise RuntimeError(f"Engine {self.index} failed to start") from self.error

    def stop(self, timeout: float) -> bool:
        """End the loop when its requests have ended. Returns whether it has."""
        self.core.shutdown_state = EngineShutdownState.REQUESTED
        self.core.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self) -> None:
        try:
            config = self._pool.config_for(self.index)
            if config.device_config.device_type == "cuda":
                torch.cuda.set_device(config.device_config.device)
            self.core = ThreadedEngineCore(
                config,
                self._pool.executor_class,
                self._pool.log_stats,
                self.index,
                self._deliver,
            )
            self._built.set()
            self.core.run_busy_loop()
        except SystemExit:
            logger.debug("Engine %d has stopped.", self.index)
        except BaseException as exc:  # noqa: BLE001 - reported to every API server
            logger.exception("Engine %d has failed.", self.index)
            self.error = exc
            self._pool.report_death()
        finally:
            self._built.set()

    def _deliver(self, client_index: int, outputs: EngineCoreOutputs) -> None:
        outputs.engine_index = self.index
        # An API server that has stopped does not wait for its requests any more.
        if client := self._pool.clients.get(client_index):
            client.deliver(outputs)


class EnginePool:
    """The engines of a process, shared by its API servers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
    ) -> None:
        assert vllm_config.threaded_layout is not None
        self.vllm_config = vllm_config
        self.executor_class = executor_class
        self.log_stats = log_stats
        self.clients: dict[int, ThreadedEngineClient] = {}
        self.engines = [
            EngineThread(self, i) for i in range(vllm_config.threaded_layout.engines)
        ]
        # Requests that each engine has and has not finished.
        self._load = [0] * len(self.engines)
        self._load_lock = threading.Lock()
        self._unprepared: queue.SimpleQueue[
            tuple[ThreadedEngineCore, RequestQueue.Place, EngineCoreRequest] | None
        ] = queue.SimpleQueue()
        self._prepare_threads = [
            threading.Thread(target=self._prepare, name=f"prepare-{i}", daemon=True)
            for i in range(vllm_config.threaded_layout.hash_threads)
        ]

    def config_for(self, index: int) -> VllmConfig:
        """As in EngineCoreProc.run_engine_core. Every engine works on its own."""
        config = copy.deepcopy(self.vllm_config)
        if config.device_config.device_type == "cuda":
            config.device_config.device = torch.device("cuda", index)
        parallel_config = config.parallel_config
        parallel_config.data_parallel_index = index
        parallel_config.data_parallel_size = 1
        parallel_config.data_parallel_size_local = 1
        parallel_config.data_parallel_rank = 0
        # It would be added to the index of the device above.
        parallel_config.data_parallel_rank_local = 0
        return config

    def start(self) -> None:
        if len(self.engines) > 1:
            torch_backports.install(len(self.engines))
        # One after another: some state is still global while a model is loaded, for
        # example the default data type.
        for engine in self.engines:
            engine.start()
        for thread in self._prepare_threads:
            thread.start()
        # The engines can shorten the context and know the size of their KV cache.
        configs = [engine.core.vllm_config for engine in self.engines]
        self.vllm_config.model_config.max_model_len = min(
            config.model_config.max_model_len for config in configs
        )
        self.vllm_config.cache_config.num_gpu_blocks = sum(
            config.cache_config.num_gpu_blocks or 0 for config in configs
        )

    def shutdown(self, timeout: float) -> bool:
        """Stop the engines. Returns False if one does not stop in time."""
        stopped = [engine.stop(timeout) for engine in self.engines]
        for _ in self._prepare_threads:
            self._unprepared.put(None)
        if not all(stopped):
            return False
        # Only now, because this also ends what the engines share, such as the state
        # of torch.distributed.
        for engine in self.engines:
            engine.core.shutdown()
        return True

    @property
    def engine_dead(self) -> bool:
        return any(engine.error is not None for engine in self.engines)

    def ensure_alive(self) -> None:
        if self.engine_dead:
            raise EngineDeadError()

    def report_death(self) -> None:
        for client in list(self.clients.values()):
            client.on_engine_death()

    def add_request(self, engine: int, request: EngineCoreRequest) -> None:
        core = self.engines[engine].core
        self._unprepared.put((core, core.input_queue.reserve(), request))

    def _prepare(self) -> None:
        while (job := self._unprepared.get()) is not None:
            core, place, request = job
            core.input_queue.fill(place, core.prepare(request))
            del job, core, place, request  # nothing is kept alive while waiting

    def acquire(self, engine: int | None = None) -> int:
        """Count one more request for the engine, or for the least busy one."""
        with self._load_lock:
            if engine is None:
                engine = self._load.index(min(self._load))
            self._load[engine] += 1
            return engine

    def release(self, engine: int, count: int) -> None:
        with self._load_lock:
            self._load[engine] -= count
