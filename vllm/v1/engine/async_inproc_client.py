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
output_handler / OutputProcessor serving M engines. Requests are routed to the
least-loaded engine. This is the regime that puts the single-threaded frontend
under aggregate load; combined with ``VLLM_FT_THREADED_OUTPUT=1`` the frontend
output processing is itself threaded.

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
import copy
import os
import queue
import threading
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.profiler.ipc_trace import trace_span
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.engine.core import EngineCore
from vllm.v1.pool.late_interaction import get_late_interaction_engine_index
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)

# Input-queue message kinds.
_ADD = "add"
_ABORT = "abort"
_HASHING = "hashing"
_HASHED = "hashed"

_FWD_CTX_PATCHED = False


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
            self._engines.append(_Engine(index, core))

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
        self._admin_lock = threading.Lock()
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
    ) -> EngineCore:
        if num_engines == 1:
            return EngineCore(
                vllm_config,
                executor_class,
                log_stats,
                include_finished_set=True,
            )

        from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT

        cfg = copy.deepcopy(vllm_config)
        cfg.device_config.device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(index)
        _ROPE_DICT.clear()
        core = EngineCore(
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
            self._started = True
            threads = [eng.thread for eng in self._engines]
        for thread in threads:
            assert thread is not None
            thread.start()

    def _run_engine_loop(self, eng: _Engine) -> None:
        try:
            if len(self._engines) > 1:
                torch.cuda.set_device(eng.index)
            core = eng.core
            scheduler = core.scheduler
            while not self._closed:
                self._drain_input(eng, block=not scheduler.has_requests())
                if self._closed:
                    break
                if self._draining:
                    self._handle_drain(eng)
                if not scheduler.has_requests():
                    continue
                outputs_by_owner, model_executed = core.step_fn()
                core.post_step(model_executed=model_executed)
                if not outputs_by_owner:
                    continue
                for owner, outputs in outputs_by_owner.items():
                    self._dispatch_outputs(eng, owner, outputs)
        except BaseException as exc:  # noqa: BLE001 - surface to every frontend
            logger.exception("In-process engine %d loop failed", eng.index)
            eng.exc = exc
            self._deliver_error(exc)

    def _drain_input(self, eng: _Engine, block: bool) -> None:
        first = True
        while True:
            try:
                with trace_span("FT await input reference", "ipc_wait"):
                    if first and block:
                        kind, payload = eng.input_q.get(timeout=0.05)
                    else:
                        kind, payload = eng.input_q.get_nowait()
            except queue.Empty:
                return
            first = False
            if kind is None:
                return
            self._handle_input(eng, kind, payload)

    def _handle_input(self, eng: _Engine, kind: str, payload: Any) -> None:
        if kind == _HASHING:
            eng.hashing[payload] = []
        elif kind == _HASHED:
            request, req = payload
            waiting = eng.hashing.pop(request.request_id)
            if isinstance(req, BaseException):
                self._reject(eng, request, req)
                return
            if self._admit(eng, request, req):
                for message in waiting:
                    self._handle_input(eng, *message)
        elif kind == _ADD:
            waiting = eng.hashing.get(payload.request_id)
            if waiting is None:
                self._admit(eng, payload)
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
            by_owner = defaultdict(list)
            for request_id, owner in scheduler.finish_requests(
                None, RequestStatus.FINISHED_ABORTED
            ):
                by_owner[owner].append(request_id)
            for owner, request_ids in by_owner.items():
                self._finish_early(eng, owner, request_ids, FinishReason.ABORT)
        if not scheduler.has_requests() and not eng.hashing and eng.input_q.empty():
            eng.drained.set()

    def _admit(self, eng: _Engine, request, req: Request | None = None) -> bool:
        if self._draining:
            self._finish_early(
                eng, request.client_index, [request.request_id], FinishReason.ABORT
            )
            return False
        with trace_span("Core preprocess request", "core_schedule") as span:
            try:
                req, wave = eng.core.preprocess_add_request(request, req)
            except Exception as exc:  # noqa: BLE001 - only this request fails
                self._reject(eng, request, exc)
                return False
            if span:
                span.finish_timing()
                span.add_arg("request_id", req.request_id)
        with trace_span("Core admit request to scheduler", "core_schedule") as span:
            eng.core.add_request(req, wave)
            if span:
                span.finish_timing()
                span.add_arg("request_id", req.request_id)
                span.add_arg("engine_index", eng.index)
        return True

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
        return min(self._engines, key=lambda item: item.inflight)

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
            finished_ids = {
                output.request_id for output in outputs.outputs if output.finished
            }
            if outputs.finished_requests:
                finished_ids.update(outputs.finished_requests)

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
        with self._admin_lock:
            if self._supported_tasks is None:
                self._supported_tasks = self._engines[0].core.get_supported_tasks()
            return self._supported_tasks

    def run_all(self, method: str, *args):
        with self._admin_lock:
            return [getattr(eng.core, method)(*args) for eng in self._engines]

    def run_first(self, method: str, *args):
        with self._admin_lock:
            return getattr(self._engines[0].core, method)(*args)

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


class InprocEnginePoolFactory:
    """Lazily creates one engine pool and attaches loop-local clients to it."""

    def __init__(self, expected_clients: int, *, manager_owned: bool = False):
        if expected_clients < 1:
            raise ValueError("expected_clients must be positive")
        self.expected_clients = expected_clients
        self.manager_owned = manager_owned
        self._lock = threading.Lock()
        self._pool: _InprocEnginePool | None = None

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


class _InprocResources:
    def __init__(self, client: AsyncInprocClient):
        self._client = client

    @property
    def engine_dead(self) -> bool:
        return self._client._pool.engine_dead()


class AsyncInprocClient:
    """Loop-local async view over a shared in-process EngineCore pool.

    Implements the subset of the async EngineCoreClient interface that AsyncLLM
    relies on for serving. Admin/rare operations delegate to engine 0 or fan out
    to all engines as appropriate.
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

    def _require_exclusive_admin(self, method: str) -> None:
        if self._factory.expected_clients > 1:
            raise NotImplementedError(
                f"{method} is not supported by threaded FT frontends"
            )

    async def reset_mm_cache_async(self) -> None:
        self._require_exclusive_admin("reset_mm_cache")
        self._pool.run_all("reset_mm_cache")

    async def reset_mm_cache_for_startup_async(self) -> None:
        if self.client_index != 0:
            raise RuntimeError("only frontend 0 may reset the shared startup cache")
        with self._pool._route_lock:
            if self._pool._req_engine:
                raise RuntimeError(
                    "cannot reset the startup cache with active requests"
                )
        self._pool.run_all("reset_mm_cache")

    async def reset_prefix_cache_async(self) -> None:
        self._require_exclusive_admin("reset_prefix_cache")
        self._pool.run_all("reset_prefix_cache")

    async def reset_encoder_cache_async(self) -> None:
        self._require_exclusive_admin("reset_encoder_cache")
        self._pool.run_all("reset_encoder_cache")

    async def is_sleeping_async(self) -> bool:
        self._require_exclusive_admin("is_sleeping")
        return self._pool.run_first("is_sleeping")

    async def sleep_async(self, level: int = 1) -> None:
        self._require_exclusive_admin("sleep")
        self._pool.run_all("sleep", level)

    async def wake_up_async(self, tags: list[str] | None = None) -> None:
        self._require_exclusive_admin("wake_up")
        self._pool.run_all("wake_up", tags)

    async def add_lora_async(self, lora_request) -> bool:
        self._require_exclusive_admin("add_lora")
        return all(self._pool.run_all("add_lora", lora_request))

    async def remove_lora_async(self, lora_id: int) -> bool:
        self._require_exclusive_admin("remove_lora")
        return all(self._pool.run_all("remove_lora", lora_id))

    async def list_loras_async(self) -> set[int]:
        self._require_exclusive_admin("list_loras")
        loras: set[int] = set()
        for result in self._pool.run_all("list_loras"):
            loras |= result
        return loras

    async def pin_lora_async(self, lora_id: int) -> bool:
        self._require_exclusive_admin("pin_lora")
        return all(self._pool.run_all("pin_lora", lora_id))

    async def collective_rpc_async(
        self,
        method,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ):
        self._require_exclusive_admin("collective_rpc")
        return self._pool.run_first("collective_rpc", method, timeout, args, kwargs)

    async def profile_async(
        self, is_start: bool = True, profile_prefix: str | None = None
    ) -> None:
        self._require_exclusive_admin("profile")
        self._pool.run_all("profile", is_start, profile_prefix)

    def drain(self, timeout: float | None = None) -> None:
        if not self._closed:
            self._pool.drain(timeout)

    def shutdown(self, timeout: float | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        self._factory.release(self, timeout)

    # ------------------------------------------------------------------
    # Unknown *_async admin methods -> clear error instead of AttributeError.
    # ------------------------------------------------------------------

    def _unsupported(self, name: str) -> Callable[..., Awaitable]:
        async def _raise(*_a, **_k):
            raise NotImplementedError(
                f"{name} is not implemented for AsyncInprocClient (FT research "
                f"in-process serving)."
            )

        return _raise

    def __getattr__(self, name: str):
        if name.endswith("_async"):
            return self._unsupported(name)
        raise AttributeError(name)
