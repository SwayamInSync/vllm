# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import copy
import itertools
from collections import defaultdict
from contextvars import ContextVar
from typing import Any

from vllm.v1.engine import (
    EngineCoreOutputs,
    EngineCoreRequest,
    EngineCoreRequestType,
    UtilityOutput,
)
from vllm.v1.engine.core_client import AsyncMPClient, _process_utility_output
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.pool.late_interaction import get_late_interaction_engine_index

from .engine import EnginePool
from .output import OutputThread

# The engine that got the last prompt of the current HTTP request, if any.
_last_engine: ContextVar[list[int] | None] = ContextVar("last_engine", default=None)


class SpreadPrompts:
    """ASGI middleware that divides the prompts of one request over the engines.

    The answer is complete when the last prompt is, so every engine should get an equal
    part. How busy an engine is does not tell: that changes by hundreds of requests
    when a large step ends, and all prompts would follow it to one engine."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            _last_engine.set([])  # shared by all tasks of this request
        await self.app(scope, receive, send)


class ThreadedEngineClient(AsyncMPClient):
    """Connects one API server to the engines of its process.

    AsyncMPClient's interface on top of queues instead of sockets."""

    def __init__(self, pool: EnginePool, client_index: int, client_count: int) -> None:
        # AsyncMPClient.__init__ starts engine processes and connects to them.
        self.vllm_config = pool.vllm_config
        self.client_index = client_index
        self.client_count = client_count
        self.engine_ranks_managed = list(range(len(pool.engines)))
        self.resources = pool  # type: ignore[assignment]  # tells `engine_dead`
        self.utility_results = {}
        self.output_threads: list[OutputThread] = []
        self._pool = pool
        self._loop = asyncio.get_running_loop()
        self._call_ids = itertools.count()
        # Requests of this API server that have not finished.
        self._engine_of: dict[str, int] = {}
        pool.clients[client_index] = self

    def shutdown(self, timeout: float | None = None) -> None:
        self._pool.clients.pop(self.client_index, None)

    # Called by the API server

    def assign_engine(self, request: EngineCoreRequest) -> int:
        """Choose the engine for a request. All chunks of a session go to the same."""
        engine = self._engine_of.get(request.request_id)
        if engine is None:
            engine = self._pool.acquire(self._preferred_engine(request))
            if (last := _last_engine.get()) is not None:
                last[:] = [engine]
            self._engine_of[request.request_id] = engine
        return engine

    def _preferred_engine(self, request: EngineCoreRequest) -> int | None:
        if (engine := request.data_parallel_rank) is not None:
            return engine
        num_engines = len(self._pool.engines)
        engine = get_late_interaction_engine_index(request.pooling_params, num_engines)
        if engine is None and (last := _last_engine.get()):
            engine = (last[0] + 1) % num_engines
        return engine

    async def add_request_async(self, request: EngineCoreRequest) -> None:
        self._pool.ensure_alive()
        request.client_index = self.client_index
        if request.resumable:
            # The output thread and the engine both extend the prompt of a session. The
            # output thread may not have seen this request yet, so it keeps the list.
            request = copy.copy(request)
            request.prompt_token_ids = copy.copy(request.prompt_token_ids)
        self._pool.add_request(self.assign_engine(request), request)

    async def abort_requests_async(self, request_ids: list[str]) -> None:
        self.abort_requests(request_ids)

    def abort_requests(self, request_ids: list[str]) -> None:
        """Can be called from any thread."""
        by_engine: dict[int, list[str]] = defaultdict(list)
        for request_id in request_ids:
            engine = self._engine_of.pop(request_id, None)
            if engine is not None:
                by_engine[engine].append(request_id)
        for engine, ids in by_engine.items():
            self._pool.release(engine, len(ids))
            core = self._pool.engines[engine].core
            # As EngineCoreProc's input thread: at once if the engine is busy, and in
            # order for requests that it has not seen yet.
            core.aborts_queue.put_nowait(ids)
            core.input_queue.put_nowait((EngineCoreRequestType.ABORT, ids))

    async def call_utility_async(self, method: str, *args: Any) -> Any:
        # Only the result from the first engine is returned, as in DPLBAsyncMPClient.
        calls = [
            self._call_utility_async(method, *args, engine=engine)
            for engine in self.engine_ranks_managed
        ]
        return (await asyncio.gather(*calls))[0]

    async def _call_utility_async(  # type: ignore[override]
        self, method: str, *args: Any, engine: int
    ) -> Any:
        call_id = next(self._call_ids)
        future = self.utility_results[call_id] = self._loop.create_future()
        self._pool.engines[engine].core.input_queue.put_nowait(
            (EngineCoreRequestType.UTILITY, (self.client_index, call_id, method, args))
        )
        if self._pool.engine_dead:
            self._fail_calls()
        return await future

    async def profile_async(
        self, is_start: bool = True, profile_prefix: str | None = None
    ) -> None:
        # torch has one profiling session per process. That of the first engine records
        # every thread, see TorchProfilerWrapper.
        await self._call_utility_async("profile", is_start, profile_prefix, engine=0)

    def dp_engines_running(self) -> bool:
        return False

    # Called on the thread of an engine

    def deliver(self, outputs: EngineCoreOutputs) -> None:
        for request_id in outputs.finished_requests or ():
            if self._engine_of.pop(request_id, None) is not None:
                self._pool.release(outputs.engine_index, 1)
        if outputs.utility_output is not None:
            self._call_soon(self._finish_call, outputs.utility_output)
        elif outputs.outputs or outputs.scheduler_stats:
            self.output_threads[outputs.engine_index].put_outputs(outputs)

    def on_engine_death(self) -> None:
        for thread in self.output_threads:
            thread.fail(EngineDeadError())
        self._call_soon(self._fail_calls)

    def _call_soon(self, fn: Any, *args: Any) -> None:
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(fn, *args)

    def _finish_call(self, output: UtilityOutput) -> None:
        if output.call_id in self.utility_results:
            _process_utility_output(output, self.utility_results)

    def _fail_calls(self) -> None:
        while self.utility_results:
            _, future = self.utility_results.popitem()
            if not future.done():
                future.set_exception(EngineDeadError())
