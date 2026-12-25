# SPDX-License-Identifier: Apache-2.0
"""Async in-process EngineCore client (free-threading research).

vLLM's stock ``EngineCoreClient.make_client`` refuses ``asyncio_mode`` without
``multiprocess_mode`` (core_client.py: "Running EngineCore in asyncio without
multiprocessing is not currently supported"). That forces the online serving
path (AsyncLLM / OpenAI server) to run the EngineCore in a separate process and
pay ZMQ + msgpack (de)serialization on every request and every decode step.

Under free-threaded CPython we don't need a separate process. This client runs
one or more EngineCores **in the same process**, each on its own engine-step
thread. Because PyTorch releases the GIL during CUDA work, those threads run
their GPU steps in parallel with each other and with the asyncio event loop
(which handles HTTP + tokenize + detokenize). Requests and outputs cross thread
boundaries **by reference** through queues -- no serialization, no ZMQ.

Single engine (``VLLM_FT_INPROC_ENGINES=1``):

    asyncio loop thread                 engine-step thread
    ------------------                  ------------------
    add_request_async -- input_q -->    drain -> engine.add_request
                                        engine.step_fn()  (GPU, GIL released)
    get_output_async <- output_q --     call_soon_threadsafe(output_q.put, eco)

Multi engine (``VLLM_FT_INPROC_ENGINES=M``): M EngineCores, each pinned to
``cuda:i`` and driven by its own step thread, all funnelling their
``EngineCoreOutputs`` into ONE shared asyncio output queue -- i.e. one frontend
output_handler / OutputProcessor serving M engines. A request goes to the
least-loaded engine, and the rest of its prompts take the engines in turn. This
is the regime that puts the single-threaded frontend under aggregate load;
combined with ``VLLM_FT_THREADED_OUTPUT=1`` the frontend output processing is
itself threaded.

The in-process placement replicates the mechanism vLLM's ``UniProcExecutor``
already uses: ``device_config.device = cuda:i`` makes the worker bind ``cuda:i``
(uniproc_executor.py ``_distributed_args``). ``forward_context`` is a module
global carrying per-step attention/KV metadata, so it is made thread-local
before any concurrent stepping. ``_ROPE_DICT`` is cleared per engine to avoid
cross-device cache contamination. For TP=1/PP=1/DP=1 engines the
``parallel_state`` groups are trivial (world_size=1, collectives are identity),
so no parallel_state patch is required.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import os
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.profiler.ipc_trace import trace_span
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    FinishReason,
    UtilityOutput,
)
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.engine.core_client import AsyncMPClient
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.metrics.loggers import StatLoggerManager
from vllm.v1.pool.late_interaction import get_late_interaction_engine_index
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)

# Input-queue message kinds.
_ADD = "add"
_ABORT = "abort"
_CALL = "call"
_HASHING = "hashing"
_HASHED = "hashed"
_BUILT = "built"

_FWD_CTX_PATCHED = False

# The engine that got the last prompt of the current HTTP request, or empty.
_last_engine: ContextVar[list[int] | None] = ContextVar("last_engine", default=None)


class SpreadPrompts:
    """ASGI middleware that divides the prompts of a request over the engines.

    The answer waits for the last prompt, so every engine gets an equal part.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            _last_engine.set([])  # shared by the tasks of this request
        await self.app(scope, receive, send)


def apply_forward_context_tls_patch() -> None:
    """Make ``vllm.forward_context`` globals thread-local (idempotent).

    ``get/set/override_forward_context`` use a module-level ``_forward_context``
    global. When multiple engine threads step concurrently, each needs its own
    forward context (it carries this step's attention metadata and KV cache
    bindings), so route the accessors through ``threading.local()``. Patches
    every module that imported the originals, matching the technique proven in
    the nascheme vllm_ft_bench experiments.
    """
    global _FWD_CTX_PATCHED
    if _FWD_CTX_PATCHED:
        return
    import sys

    import vllm.forward_context as _fc

    tls = threading.local()
    orig_get = _fc.get_forward_context
    orig_avail = _fc.is_forward_context_available
    orig_override = _fc.override_forward_context

    def _get():
        ctx = getattr(tls, "ctx", None)
        assert ctx is not None, (
            "Forward context is not set. Use set_forward_context to set it."
        )
        return ctx

    def _avail():
        return getattr(tls, "ctx", None) is not None

    @contextmanager
    def _override(forward_context):
        prev = getattr(tls, "ctx", None)
        tls.ctx = forward_context
        try:
            yield
        finally:
            tls.ctx = prev

    patches = [
        ("get_forward_context", orig_get, _get),
        ("is_forward_context_available", orig_avail, _avail),
        ("override_forward_context", orig_override, _override),
    ]
    for attr, _orig, new in patches:
        setattr(_fc, attr, new)
    for mod in list(sys.modules.values()):
        if mod is None or mod is _fc:
            continue
        for attr, orig, new in patches:
            try:
                if getattr(mod, attr, None) is orig:
                    setattr(mod, attr, new)
            except (TypeError, AttributeError):
                pass
    _FWD_CTX_PATCHED = True


class InprocEngineCore(EngineCore):
    """EngineCore that pauses and reports idleness as the engine process does."""

    engines_running = False
    finish_early: Callable[[int, list[str], FinishReason], None]

    has_work = EngineCoreProc.has_work
    pause_scheduler = EngineCoreProc.pause_scheduler
    _pause_complete = EngineCoreProc._pause_complete
    _notify_idle_state_callbacks = EngineCoreProc._notify_idle_state_callbacks
    _send_abort_outputs = EngineCoreProc._send_abort_outputs
    _send_abort_outputs_to_client = EngineCoreProc._send_abort_outputs_to_client

    def _send_finish_outputs_to_client(
        self, req_ids: list[str], client_index: int, finish_reason: FinishReason
    ) -> None:
        self.finish_early(client_index, req_ids, finish_reason)


class _Engine:
    """One in-process EngineCore plus its step thread and bookkeeping."""

    def __init__(self, index: int, engine_core: EngineCore):
        self.index = index
        self.core = engine_core
        self.input_q: queue.Queue = queue.Queue()
        self.thread: threading.Thread | None = None
        self.inflight = 0  # requests routed here and not yet finished
        self.submitted = 0
        # Requests being hashed off-thread, with the messages that arrived for
        # them meanwhile. Touched only by the step thread.
        self.hashing: dict[str, list[tuple[str, Any]]] = {}
        self.backlog: deque[tuple[str, Any]] = deque()  # read before input_q
        self.calls: set[Future] = set()  # started and not finished
        self.exc: BaseException | None = None
        self.aborted_all = False
        self.drained = threading.Event()


class _InprocEnginePool:
    """Process-wide EngineCore pool shared by loop-local async clients."""

    def __init__(
        self,
        vllm_config,
        executor_class,
        log_stats: bool,
        expected_clients: int,
    ):
        num_engines = int(os.environ.get("VLLM_FT_INPROC_ENGINES", "1") or "1")
        num_engines = max(1, num_engines)
        if num_engines > 1:
            apply_forward_context_tls_patch()

        self.expected_clients = expected_clients
        self._engines: list[_Engine] = []
        for index in range(num_engines):
            core = self._build_engine_core(
                vllm_config, executor_class, log_stats, index, num_engines
            )
            eng = _Engine(index, core)
            core.finish_early = partial(self._finish_early, eng)
            core.model_executor.while_waiting = partial(self._build_ahead, eng)
            self._engines.append(eng)

        self._prehash_min_tokens = int(
            os.environ.get("VLLM_FT_PREHASH_MIN_TOKENS", "2048")
        )
        prehash_threads = int(
            os.environ.get("VLLM_FT_PREHASH_THREADS", str(4 * num_engines))
        )
        self._prehash_pool = (
            ThreadPoolExecutor(prehash_threads, thread_name_prefix="ft-prehash")
            if prehash_threads > 0
            else None
        )

        self._clients: dict[int, AsyncInprocClient] = {}
        self._client_lock = threading.Lock()
        self._route_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._req_engine: dict[str, int] = {}
        self._req_owner: dict[str, int] = {}
        self._owner_submitted = {index: 0 for index in range(expected_clients)}
        self._supported_tasks: tuple | None = None
        self._started = False
        self._closed = False
        self._draining = False  # refuse new requests
        self._aborting = False  # abort the running ones as well

    @property
    def num_engines(self) -> int:
        return len(self._engines)

    def register_client(self, client: AsyncInprocClient) -> None:
        index = client.client_index
        if not 0 <= index < self.expected_clients:
            raise ValueError(
                f"frontend client index {index} is outside [0, {self.expected_clients})"
            )
        with self._client_lock:
            if index in self._clients:
                raise ValueError(f"frontend client index {index} is already registered")
            self._clients[index] = client

    def unregister_client(self, client: AsyncInprocClient) -> int:
        with self._client_lock:
            if self._clients.get(client.client_index) is client:
                del self._clients[client.client_index]
            return len(self._clients)

    def _build_engine_core(
        self, vllm_config, executor_class, log_stats, index, num_engines
    ) -> InprocEngineCore:
        if num_engines == 1:
            return InprocEngineCore(
                vllm_config,
                executor_class,
                log_stats,
                include_finished_set=True,
            )

        from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT

        cfg = copy.deepcopy(vllm_config)
        cfg.device_config.device = torch.device(f"cuda:{index}")
        # As run_engine_core does. The local rank would be added to the device.
        cfg.parallel_config.data_parallel_index = index
        cfg.parallel_config.data_parallel_rank_local = 0
        torch.cuda.set_device(index)
        _ROPE_DICT.clear()
        core = InprocEngineCore(
            cfg,
            executor_class,
            log_stats,
            include_finished_set=True,
        )
        self._fix_async_output_thread(core, index)
        return core

    @staticmethod
    def _fix_async_output_thread(core: EngineCore, device_index: int) -> None:
        executor = getattr(core, "model_executor", None)
        if executor is None:
            return
        pool = getattr(executor, "async_output_thread", None)
        if pool is None:
            return
        pool.shutdown(wait=False)
        executor.async_output_thread = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"WorkerAsyncOutput-cuda{device_index}",
            initializer=lambda: torch.cuda.set_device(device_index),
        )

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("in-process engine pool is closed")
            if self._started:
                return
            if os.environ.get("VLLM_FT_IMMORTALIZE", "0") == "1":
                from vllm.v1.engine.ft_immortal import immortalize_shared_objects

                immortalize_shared_objects()
            for eng in self._engines:
                eng.thread = threading.Thread(
                    target=self._run_engine_loop,
                    args=(eng,),
                    name=f"ft-inproc-engine-{eng.index}",
                    daemon=True,
                )
                eng.thread.start()
            # Only now, so that other API threads find running engines.
            self._started = True

    def _run_engine_loop(self, eng: _Engine) -> None:
        try:
            if len(self._engines) > 1:
                torch.cuda.set_device(eng.index)
            core = eng.core
            wait = 0.0
            while not self._closed:
                if not core.has_work():
                    core._notify_idle_state_callbacks()
                    wait = 0.05
                self._drain_input(eng, wait)
                if self._closed:
                    break
                if self._draining:
                    self._handle_drain(eng)
                if not core.has_work():
                    continue
                outputs_by_owner, model_executed = core.step_fn()
                core.post_step(model_executed=model_executed)
                for owner, outputs in (outputs_by_owner or {}).items():
                    self._dispatch_outputs(eng, owner, outputs)
                # Requests that cannot run yet, for example while their grammar
                # compiles. EngineCoreProc sleeps for 1 ms.
                idle = not model_executed and core.scheduler.has_requests()
                wait = 0.001 if idle else 0.0
        except BaseException as exc:  # noqa: BLE001 - surface to every frontend
            logger.exception("In-process engine %d loop failed", eng.index)
            eng.exc = exc
            self._deliver_error(exc)
        finally:
            self._fail_calls(eng)

    def _drain_input(self, eng: _Engine, wait: float) -> None:
        """Handle all queued input, waiting up to ``wait`` seconds for the first."""
        while True:
            try:
                with trace_span("FT await input reference", "ipc_wait"):
                    kind, payload = self._next_message(eng, wait)
            except queue.Empty:
                return
            wait = 0.0
            if kind is None:
                return
            self._handle_input(eng, kind, payload)

    @staticmethod
    def _next_message(eng: _Engine, wait: float) -> tuple[str, Any]:
        if eng.backlog:
            return eng.backlog.popleft()
        return eng.input_q.get(wait > 0, wait or None)

    def _build_ahead(self, eng: _Engine) -> None:
        """Build the next queued request while the step thread waits for the GPU.

        Only admitting it is left for the time between two steps, in which a GPU
        with a short step can fall idle. The messages keep their order, and
        nothing overtakes a call.
        """
        if not eng.input_q.queue:  # takes no lock, this is polled
            return
        if eng.backlog and eng.backlog[-1][0] == _CALL:
            return
        try:
            kind, payload = eng.input_q.get_nowait()
        except queue.Empty:
            return
        if kind == _ADD:
            kind, payload = _BUILT, (payload, self._build(eng, payload))
        eng.backlog.append((kind, payload))

    @staticmethod
    def _build(eng: _Engine, request, req: Request | None = None):
        """Return what the scheduler needs, or the exception that building raised."""
        with trace_span("Core preprocess request", "core_schedule") as span:
            try:
                built = eng.core.preprocess_add_request(request, req)
            except Exception as exc:  # noqa: BLE001 - only this request fails
                return exc
            if span:
                span.finish_timing()
                span.add_arg("request_id", request.request_id)
        return built

    def _finish_hashing(self, eng: _Engine) -> None:
        """Admit requests sent before a call that are still being hashed.

        Stock's input thread hashes in order, so a call never overtakes a request.
        """
        later = []
        while eng.hashing and not self._closed:
            try:
                kind, payload = self._next_message(eng, 0.05)
            except queue.Empty:
                continue
            if kind == _HASHED and payload[0].request_id in eng.hashing:
                self._handle_input(eng, kind, payload)
            else:
                later.append((kind, payload))
        eng.backlog.extendleft(reversed(later))

    def _handle_input(self, eng: _Engine, kind: str, payload: Any) -> None:
        if kind == _HASHING:
            eng.hashing[payload] = []
        elif kind == _HASHED:
            request, req = payload
            waiting = eng.hashing.pop(request.request_id)
            if isinstance(req, BaseException):
                self._reject(eng, request, req)
            else:
                self._admit(eng, request, req)
            for message in waiting:
                self._handle_input(eng, *message)
        elif kind in (_ADD, _BUILT):
            request, built = payload if kind == _BUILT else (payload, None)
            waiting = eng.hashing.get(request.request_id)
            if waiting is None:
                self._admit(eng, request, built=built)
            else:
                waiting.append((kind, payload))
        elif kind == _ABORT:
            ready = []
            for request_id in payload:
                waiting = eng.hashing.get(request_id)
                if waiting is None:
                    ready.append(request_id)
                else:
                    waiting.append((_ABORT, [request_id]))
            if ready:
                eng.core.abort_requests(ready)
        elif kind == _CALL:
            self._finish_hashing(eng)
            self._run_call(eng, *payload)

    def _run_call(self, eng: _Engine, future: Future, method: str, args: tuple) -> None:
        """Run an engine method, as EngineCoreProc does for UTILITY requests."""
        if not future.set_running_or_notify_cancel():
            return
        if self._draining:
            future.set_exception(Exception("Server shutting down"))
            return
        eng.calls.add(future)

        def finish(output: UtilityOutput) -> None:
            eng.calls.discard(future)
            if output.failure_message is not None:
                future.set_exception(Exception(output.failure_message))
            else:
                assert output.result is not None
                future.set_result(output.result.result)

        EngineCoreProc._invoke_utility_method(
            method, lambda: getattr(eng.core, method)(*args), UtilityOutput(0), finish
        )

    def _fail_calls(self, eng: _Engine) -> None:
        """The step thread ends. Nobody will finish the calls it still has."""
        calls = []
        with contextlib.suppress(KeyError):  # an API thread can be here as well
            while True:
                calls.append(eng.calls.pop())
        while True:
            try:
                kind, payload = self._next_message(eng, 0)
            except queue.Empty:
                break
            if kind == _CALL and payload[0].set_running_or_notify_cancel():
                calls.append(payload[0])
        for future in calls:
            future.set_exception(EngineDeadError())

    def call_all(self, method: str, *args) -> list[Future]:
        """Run a method of every engine on its own step thread."""
        self.start()
        futures = []
        for eng in self._engines:
            future: Future = Future()
            eng.input_q.put((_CALL, (future, method, args)))
            if eng.exc is not None or not eng.thread.is_alive():
                self._fail_calls(eng)
            futures.append(future)
        return futures

    def _finish_early(
        self, eng: _Engine, owner: int, request_ids: list[str], reason: FinishReason
    ) -> None:
        outputs = [EngineCoreOutput(r, [], finish_reason=reason) for r in request_ids]
        self._dispatch_outputs(
            eng,
            owner,
            EngineCoreOutputs(finished_requests=set(request_ids), outputs=outputs),
        )

    def _reject(self, eng: _Engine, request, exc: BaseException) -> None:
        """Fail one request, as EngineCoreProc._handle_request_preproc_error does."""
        logger.error(
            "Unexpected error pre-processing request %s",
            request.request_id,
            exc_info=exc,
        )
        self._finish_early(
            eng, request.client_index, [request.request_id], FinishReason.ERROR
        )

    def _handle_drain(self, eng: _Engine) -> None:
        """Runs on the step thread, as EngineCoreProc._handle_shutdown does."""
        scheduler = eng.core.scheduler
        if self._aborting and not eng.aborted_all:
            eng.aborted_all = True
            eng.core._send_abort_outputs(
                scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
            )
        if not eng.core.has_work() and not eng.hashing and eng.input_q.empty():
            eng.drained.set()

    def _ensure_route(self, eng: _Engine, request) -> None:
        """A failed chunk ends its session's route, but a later one can be queued."""
        request_id = request.request_id
        with self._route_lock:
            if request_id not in self._req_owner:
                self._req_owner[request_id] = request.client_index
                self._req_engine[request_id] = eng.index
                eng.inflight += 1

    def _admit(
        self, eng: _Engine, request, req: Request | None = None, built=None
    ) -> None:
        self._ensure_route(eng, request)
        if self._draining:
            self._finish_early(
                eng, request.client_index, [request.request_id], FinishReason.ABORT
            )
            return
        if built is None:
            built = self._build(eng, request, req)
        if isinstance(built, Exception):
            self._reject(eng, request, built)
            return
        req, wave = built
        with trace_span("Core admit request to scheduler", "core_schedule") as span:
            eng.core.add_request(req, wave)
            if span:
                span.finish_timing()
                span.add_arg("request_id", req.request_id)
                span.add_arg("engine_index", eng.index)

    def _enqueue_add(self, eng: _Engine, request) -> None:
        """Queue a request, hashing a long prompt off the step thread first."""
        tokens = request.prompt_token_ids
        if (
            self._prehash_pool is None
            or eng.core.request_block_hasher is None
            or request.mm_features
            or tokens is None
            or len(tokens) < self._prehash_min_tokens
        ):
            eng.input_q.put((_ADD, request))
            return
        eng.input_q.put((_HASHING, request.request_id))
        self._prehash_pool.submit(self._prehash, eng, request)

    @staticmethod
    def _prehash(eng: _Engine, request) -> None:
        try:
            with trace_span("Prehash prompt blocks", "core_schedule"):
                req = Request.from_engine_core_request(
                    request, eng.core.request_block_hasher
                )
        except BaseException as exc:  # noqa: BLE001 - raised on the step thread
            req = exc
        eng.input_q.put((_HASHED, (request, req)))

    def _select_engine_locked(self, request) -> _Engine:
        # The request's own choice wins, as in DPLBAsyncMPClient.
        if (index := request.data_parallel_rank) is None:
            index = get_late_interaction_engine_index(
                request.pooling_params, len(self._engines)
            )
        if index is not None:
            return self._engines[index]
        last = _last_engine.get()
        if last:
            eng = self._engines[(last[0] + 1) % len(self._engines)]
        else:
            eng = min(self._engines, key=lambda item: item.inflight)
        if last is not None:
            last[:] = [eng.index]
        return eng

    def _dispatch_outputs(
        self,
        eng: _Engine,
        owner: int,
        outputs: EngineCoreOutputs,
    ) -> None:
        with trace_span("FT route output references", "ft_handoff") as span:
            with self._client_lock:
                client = self._clients.get(owner)
            if client is None:
                raise RuntimeError(
                    f"engine {eng.index} produced output for unknown frontend {owner}"
                )

            output_ids = {output.request_id for output in outputs.outputs}
            # A streaming input session also ends each chunk with a finish reason,
            # so only the scheduler's own set tells which requests are gone.
            finished_ids = outputs.finished_requests or ()

            with self._route_lock:
                # Aborted requests show up again in the scheduler's finished set.
                finished_ids = {
                    r for r in finished_ids if r in output_ids or r in self._req_owner
                }
                for request_id in output_ids | finished_ids:
                    route_owner = self._req_owner.get(request_id)
                    route_engine = self._req_engine.get(request_id)
                    if route_owner != owner or route_engine != eng.index:
                        raise RuntimeError(
                            f"request {request_id!r} output route mismatch: "
                            f"expected frontend={route_owner}, "
                            f"engine={route_engine}; got frontend={owner}, "
                            f"engine={eng.index}"
                        )
                for request_id in finished_ids:
                    self._req_owner.pop(request_id)
                    self._req_engine.pop(request_id)
                    eng.inflight -= 1

            outputs.engine_index = eng.index
            client._deliver(eng.index, outputs)
            if span:
                span.finish_timing()
                span.add_arg("engine_index", eng.index)
                span.add_arg("frontend_index", owner)
                span.add_arg("output_count", len(outputs.outputs))
                span.add_arg("finished_count", len(finished_ids))

    def _deliver_error(self, exc: BaseException) -> None:
        with self._client_lock:
            clients = list(self._clients.values())
        for client in clients:
            client._deliver(0, exc)

    def submit(
        self,
        request,
        owner: int,
        engine_index: int | None = None,
    ) -> None:
        self.start()
        for eng in self._engines:
            if eng.exc is not None:
                raise eng.exc
        if request.resumable:
            # The frontend and the engine both extend the prompt of a session.
            request.prompt_token_ids = copy.copy(request.prompt_token_ids)
        with trace_span("FT route request reference", "ft_handoff") as route_span:
            with self._route_lock:
                request_id = request.request_id
                existing_engine = self._req_engine.get(request_id)
                if existing_engine is not None:
                    existing_owner = self._req_owner[request_id]
                    if existing_owner != owner:
                        raise ValueError(
                            f"request {request_id!r} belongs to frontend "
                            f"{existing_owner}, not {owner}"
                        )
                    if engine_index is not None and engine_index != existing_engine:
                        raise ValueError(
                            f"request {request_id!r} continuation changed engine "
                            f"from {existing_engine} to {engine_index}"
                        )
                    eng = self._engines[existing_engine]
                    request.client_index = owner
                    with trace_span(
                        "FT enqueue request reference", "ft_handoff"
                    ) as enqueue_span:
                        eng.input_q.put((_ADD, request))
                        if enqueue_span:
                            enqueue_span.finish_timing()
                            enqueue_span.add_arg("request_id", request_id)
                            enqueue_span.add_arg("engine_index", eng.index)
                    if route_span:
                        route_span.finish_timing()
                        route_span.add_arg("engine_index", eng.index)
                        route_span.add_arg("continuation", True)
                    return
                eng = (
                    self._engines[engine_index]
                    if engine_index is not None
                    else self._select_engine_locked(request)
                )
                eng.inflight += 1
                eng.submitted += 1
                self._req_engine[request_id] = eng.index
                self._req_owner[request_id] = owner
                self._owner_submitted[owner] += 1
                request.client_index = owner
            if route_span:
                route_span.finish_timing()
                route_span.add_arg("engine_index", eng.index)
                route_span.add_arg("continuation", False)
        with trace_span("FT enqueue request reference", "ft_handoff") as enqueue_span:
            self._enqueue_add(eng, request)
            if enqueue_span:
                enqueue_span.finish_timing()
                enqueue_span.add_arg("request_id", request_id)
                enqueue_span.add_arg("engine_index", eng.index)

    def pick_engine(self, request) -> int:
        with self._route_lock:
            return self._select_engine_locked(request).index

    def request_engine(self, owner: int, request_id: str) -> int | None:
        with self._route_lock:
            if self._req_owner.get(request_id) != owner:
                return None
            return self._req_engine.get(request_id)

    def abort(self, owner: int, request_ids) -> None:
        by_engine: dict[int, list[str]] = {}
        with self._route_lock:
            for request_id in request_ids:
                if self._req_owner.get(request_id) != owner:
                    continue
                index = self._req_engine.get(request_id)
                if index is not None:
                    by_engine.setdefault(index, []).append(request_id)
        for index, ids in by_engine.items():
            self._engines[index].core.aborts_queue.put_nowait(ids)
            self._engines[index].input_q.put((_ABORT, ids))

    def engine_dead(self) -> bool:
        for eng in self._engines:
            if eng.exc is not None:
                return True
            if (
                self._started
                and not self._closed
                and eng.thread is not None
                and not eng.thread.is_alive()
            ):
                return True
        return False

    def get_supported_tasks(self) -> tuple:
        with self._lifecycle_lock:
            if self._supported_tasks is None:
                self._supported_tasks = self._engines[0].core.get_supported_tasks()
            return self._supported_tasks

    def sync_config(self, vllm_config) -> None:
        """Copy back what the engines changed, as MPClient._apply_ready_response."""
        configs = [eng.core.vllm_config for eng in self._engines]
        vllm_config.model_config.max_model_len = min(
            config.model_config.max_model_len for config in configs
        )
        vllm_config.cache_config.num_gpu_blocks = sum(
            config.cache_config.num_gpu_blocks or 0 for config in configs
        )

    def drain(self, timeout: float | None = None) -> None:
        """Finish running requests within ``timeout`` seconds, abort the rest."""
        with self._lifecycle_lock:
            if self._closed or not self._started:
                return
            self._draining = True
        if timeout and not self._wait_drained(timeout):
            logger.warning("Requests still running after %s s are aborted", timeout)
        self._aborting = True
        self._wait_drained(5.0)

    def _wait_drained(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        for eng in self._engines:
            while not eng.drained.wait(0.05):
                if time.monotonic() > deadline or not eng.thread.is_alive():
                    return False
        return True

    def shutdown(self, timeout: float | None = None) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
        if self._prehash_pool is not None:
            self._prehash_pool.shutdown(wait=False, cancel_futures=True)
        for eng in self._engines:
            eng.input_q.put((None, None))
        deadline = timeout if timeout is not None else 5.0
        for eng in self._engines:
            if eng.thread is not None:
                eng.thread.join(timeout=deadline)
        for eng in self._engines:
            try:
                eng.core.shutdown()
            except Exception:
                logger.exception("EngineCore %d shutdown raised", eng.index)
        logger.info(
            "FT frontend request distribution: %s",
            dict(sorted(self._owner_submitted.items())),
        )
        logger.info(
            "FT engine routing: %s",
            {
                eng.index: {
                    "submitted": eng.submitted,
                    "final_inflight": eng.inflight,
                }
                for eng in self._engines
            },
        )


class _SharedStatLoggers(StatLoggerManager):
    """One set of loggers for all API threads and engines of the process.

    A thread of its own does the logging. Prometheus locks every value, so threads
    that record the same metrics at the same time would mostly wait for each other.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._calls: queue.SimpleQueue = queue.SimpleQueue()
        threading.Thread(target=self._run, name="ft-stats", daemon=True).start()

    def _run(self) -> None:
        while (call := self._calls.get()) is not None:
            try:
                call()
            except Exception:
                logger.exception("Logging the statistics failed")

    def record(self, *args, **kwargs):
        self._calls.put(partial(super().record, *args, **kwargs))

    def log(self):
        self._calls.put(super().log)

    def close(self) -> None:
        self._calls.put(None)


class InprocEnginePoolFactory:
    """Lazily creates one engine pool and attaches loop-local clients to it."""

    def __init__(self, expected_clients: int, *, manager_owned: bool = False):
        if expected_clients < 1:
            raise ValueError("expected_clients must be positive")
        self.expected_clients = expected_clients
        self.manager_owned = manager_owned
        self._lock = threading.Lock()
        self._pool: _InprocEnginePool | None = None
        self._stat_loggers: _SharedStatLoggers | None = None

    def stat_loggers(self, **kwargs) -> StatLoggerManager:
        with self._lock:
            if self._stat_loggers is None:
                self._stat_loggers = _SharedStatLoggers(**kwargs)
                self._stat_loggers.log_engine_initialized()
            return self._stat_loggers

    def acquire(
        self,
        client: AsyncInprocClient,
        vllm_config,
        executor_class,
        log_stats: bool,
    ) -> _InprocEnginePool:
        with self._lock:
            if self._pool is None:
                self._pool = _InprocEnginePool(
                    vllm_config,
                    executor_class,
                    log_stats,
                    self.expected_clients,
                )
            return self._pool

    def release(self, client: AsyncInprocClient, timeout: float | None) -> None:
        pool: _InprocEnginePool | None = None
        with self._lock:
            current = self._pool
            if current is None:
                return
            if current.unregister_client(client) == 0 and not self.manager_owned:
                pool = current
                self._pool = None
        if pool is not None:
            pool.shutdown(timeout)

    def shutdown(self, timeout: float | None = None) -> None:
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(timeout)
        if self._stat_loggers is not None:
            self._stat_loggers.close()


class _InprocResources:
    def __init__(self, client: AsyncInprocClient):
        self._client = client

    @property
    def engine_dead(self) -> bool:
        return self._client._pool.engine_dead()


class AsyncInprocClient:
    """Loop-local async view over a shared in-process EngineCore pool.

    Implements the part of the async EngineCoreClient interface that AsyncLLM
    uses. Administration calls are AsyncMPClient's and reach every engine.
    """

    def __init__(
        self,
        vllm_config,
        executor_class,
        log_stats: bool,
        client_addresses: dict[str, Any] | None = None,
        client_count: int = 1,
        client_index: int = 0,
    ):
        addresses = dict(client_addresses or {})
        factory = addresses.pop("_ft_pool_factory", None)
        if addresses:
            raise ValueError(
                "AsyncInprocClient does not accept process-client addresses."
            )
        if factory is None:
            if client_count != 1 or client_index != 0:
                raise ValueError(
                    "AsyncInprocClient supports exactly one API process unless "
                    "loop-local clients share an InprocEnginePoolFactory."
                )
            factory = InprocEnginePoolFactory(expected_clients=1)
        elif (
            not isinstance(factory, InprocEnginePoolFactory)
            or factory.expected_clients != client_count
        ):
            raise ValueError(
                "threaded frontend client_count must match its shared "
                "InprocEnginePoolFactory"
            )

        self.client_index = client_index
        self._sharded_frontend = (
            int(os.environ.get("VLLM_FT_FRONTEND_SHARDS", "0") or "0") > 1
        )
        self._output_q: asyncio.Queue | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self._closed = False
        self._factory = factory
        self._pool = factory.acquire(self, vllm_config, executor_class, log_stats)
        self._pool.sync_config(vllm_config)
        self._engine_output_qs: list[queue.Queue] = [
            queue.Queue() for _ in range(self._pool.num_engines)
        ]
        self.engine_ranks_managed = list(range(self._pool.num_engines))
        self.resources = _InprocResources(self)
        self._pool.register_client(self)

    @property
    def num_engines(self) -> int:
        return self._pool.num_engines

    @property
    def sharded_frontend(self) -> bool:
        return self._sharded_frontend

    def _ensure_started(self) -> None:
        if self._started:
            return
        self._loop = asyncio.get_running_loop()
        self._output_q = asyncio.Queue()
        self._started = True
        self._pool.start()

    def ensure_started(self) -> None:
        self._ensure_started()

    def _deliver(self, engine_index: int, item) -> None:
        if self._closed:
            return
        with trace_span("FT enqueue output references", "ft_handoff") as span:
            if self._sharded_frontend:
                self._engine_output_qs[engine_index].put(item)
                delivery = "shard_queue"
            else:
                loop = self._loop
                q = self._output_q
                if loop is None or q is None:
                    return
                try:
                    loop.call_soon_threadsafe(q.put_nowait, item)
                except RuntimeError:
                    if not self._closed:
                        raise
                delivery = "event_loop"
            if span:
                span.finish_timing()
                span.add_arg("engine_index", engine_index)
                span.add_arg("delivery", delivery)

    async def get_supported_tasks_async(self) -> tuple:
        return self._pool.get_supported_tasks()

    async def add_request_async(self, request, engine_index: int | None = None) -> None:
        self._ensure_started()
        with trace_span("FT API submit request (reference)", "ft_handoff") as span:
            self._pool.submit(request, self.client_index, engine_index)
            if span:
                span.finish_timing()
                span.add_arg("request_id", request.request_id)
                span.add_arg("frontend_index", self.client_index)

    def pick_engine(self, request) -> int:
        return self._pool.pick_engine(request)

    def get_request_engine(self, request_id: str) -> int | None:
        return self._pool.request_engine(self.client_index, request_id)

    async def get_output_async(self) -> EngineCoreOutputs:
        self._ensure_started()
        assert self._output_q is not None
        with trace_span("Frontend await output reference", "ipc_wait"):
            item = await self._output_q.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def get_output_blocking(self, engine_index: int, timeout: float | None = None):
        try:
            item = self._engine_output_qs[engine_index].get(timeout=timeout)
        except queue.Empty:
            return None
        if isinstance(item, BaseException):
            raise item
        return item

    async def abort_requests_async(self, request_ids) -> None:
        if not request_ids:
            return
        self._pool.abort(self.client_index, request_ids)

    def abort_requests_threadsafe(self, request_ids) -> None:
        if request_ids:
            self._pool.abort(self.client_index, request_ids)

    def dp_engines_running(self) -> bool:
        return False

    def stat_loggers(self, **kwargs) -> StatLoggerManager:
        return self._factory.stat_loggers(**kwargs)

    async def profile_async(
        self, is_start: bool = True, profile_prefix: str | None = None
    ) -> None:
        config = self._pool._engines[0].core.vllm_config.profiler_config
        if self.num_engines > 1 and config.profiler == "torch":
            raise NotImplementedError(
                "The torch profiler has one session per process. Profile the "
                "front end as well to record all engines in it."
            )
        await self.call_utility_async("profile", is_start, profile_prefix)

    async def call_utility_async(self, method: str, *args) -> Any:
        # Only the result from the first engine is returned, as in DPLBAsyncMPClient.
        # A cancelled call still runs on every engine, like one that has been sent.
        futures = map(asyncio.wrap_future, self._pool.call_all(method, *args))
        return (await asyncio.shield(asyncio.gather(*futures)))[0]

    pause_scheduler_async = AsyncMPClient.pause_scheduler_async
    resume_scheduler_async = AsyncMPClient.resume_scheduler_async
    is_scheduler_paused_async = AsyncMPClient.is_scheduler_paused_async
    reset_mm_cache_async = AsyncMPClient.reset_mm_cache_async
    reset_prefix_cache_async = AsyncMPClient.reset_prefix_cache_async
    reset_encoder_cache_async = AsyncMPClient.reset_encoder_cache_async
    sleep_async = AsyncMPClient.sleep_async
    wake_up_async = AsyncMPClient.wake_up_async
    is_sleeping_async = AsyncMPClient.is_sleeping_async
    execute_dummy_batch_async = AsyncMPClient.execute_dummy_batch_async
    add_lora_async = AsyncMPClient.add_lora_async
    remove_lora_async = AsyncMPClient.remove_lora_async
    list_loras_async = AsyncMPClient.list_loras_async
    pin_lora_async = AsyncMPClient.pin_lora_async
    save_sharded_state_async = AsyncMPClient.save_sharded_state_async
    collective_rpc_async = AsyncMPClient.collective_rpc_async

    def drain(self, timeout: float | None = None) -> None:
        if not self._closed:
            self._pool.drain(timeout)

    def shutdown(self, timeout: float | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        self._factory.release(self, timeout)
