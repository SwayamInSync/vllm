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
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.core import EngineCore

logger = init_logger(__name__)

# Input-queue message kinds.
_ADD = "add"
_ABORT = "abort"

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


class _InprocResources:
    """Minimal stand-in for the MP client's BackgroundResources.

    AsyncLLM.errored reads ``engine_core.resources.engine_dead``; expose it as
    True once any in-process engine loop has crashed.
    """

    def __init__(self, client: "AsyncInprocClient"):
        self._client = client

    @property
    def engine_dead(self) -> bool:
        return self._client._engine_dead()


class _Engine:
    """One in-process EngineCore plus its step thread and bookkeeping."""

    def __init__(self, index: int, engine_core: EngineCore):
        self.index = index
        self.core = engine_core
        self.input_q: queue.Queue = queue.Queue()
        self.thread: threading.Thread | None = None
        self.inflight = 0  # requests routed here and not yet finished
        self.exc: BaseException | None = None


class AsyncInprocClient:
    """Async client driving M in-process EngineCores on step threads.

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
        if client_addresses or client_count != 1 or client_index != 0:
            raise ValueError(
                "AsyncInprocClient supports exactly one API process; "
                "multi-API launch would duplicate its in-process engines."
            )

        num_engines = int(os.environ.get("VLLM_FT_INPROC_ENGINES", "1") or "1")
        num_engines = max(1, num_engines)

        # Sharded frontend: when enabled, each engine has its own plain
        # (thread-safe) output queue consumed by a dedicated frontend
        # output-handler thread in AsyncLLM, instead of one merged asyncio
        # queue drained by the single event-loop task. Requires an explicit
        # per-engine routing decision from AsyncLLM.
        self._sharded_frontend = (
            int(os.environ.get("VLLM_FT_FRONTEND_SHARDS", "0") or "0") > 1
        )

        if num_engines > 1:
            # Concurrent stepping needs a per-thread forward context.
            apply_forward_context_tls_patch()

        self._engines: list[_Engine] = []
        for i in range(num_engines):
            core = self._build_engine_core(
                vllm_config, executor_class, log_stats, i, num_engines
            )
            self._engines.append(_Engine(i, core))

        # StatLoggerManager reads this to know which engine indices we manage.
        self.engine_ranks_managed = list(range(num_engines))

        self._output_q: asyncio.Queue | None = None
        # Per-engine plain queues for the sharded-frontend path.
        self._engine_output_qs: list[queue.Queue] = [
            queue.Queue() for _ in self._engines
        ]
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self._closed = False
        self._supported_tasks: tuple | None = None
        # request_id -> engine index, for abort routing + inflight accounting.
        self._req_engine: dict[str, int] = {}
        self._route_lock = threading.Lock()
        self.resources = _InprocResources(self)

    @property
    def num_engines(self) -> int:
        return len(self._engines)

    @property
    def sharded_frontend(self) -> bool:
        return self._sharded_frontend

    # ------------------------------------------------------------------
    # Engine construction
    # ------------------------------------------------------------------

    def _build_engine_core(
        self, vllm_config, executor_class, log_stats, index, num_engines
    ) -> EngineCore:
        """Create an EngineCore pinned to cuda:index.

        For the single-engine case we use the config as-is (device already
        chosen by the normal startup path). For multi-engine we deep-copy the
        config and set device_config.device = cuda:index so UniProcExecutor
        binds the right GPU; _ROPE_DICT is cleared to avoid cross-device cache
        contamination.
        """
        if num_engines == 1:
            return EngineCore(vllm_config, executor_class, log_stats)

        from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT

        cfg = copy.deepcopy(vllm_config)
        cfg.device_config.device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(index)
        _ROPE_DICT.clear()
        core = EngineCore(cfg, executor_class, log_stats)
        self._fix_async_output_thread(core, index)
        return core

    @staticmethod
    def _fix_async_output_thread(core: EngineCore, device_index: int) -> None:
        """Ensure the executor's async-output ThreadPool sets the CUDA device.

        Without this, the async output copy-stream sync runs without the right
        device context on a multi-GPU in-process setup ("invalid argument").
        """
        from concurrent.futures import ThreadPoolExecutor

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

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _ensure_started(self) -> None:
        if self._started:
            return
        self._loop = asyncio.get_running_loop()
        self._output_q = asyncio.Queue()
        for eng in self._engines:
            eng.thread = threading.Thread(
                target=self._run_engine_loop,
                args=(eng,),
                name=f"ft-inproc-engine-{eng.index}",
                daemon=True,
            )
        self._started = True
        for eng in self._engines:
            eng.thread.start()

    def ensure_started(self) -> None:
        """Public start hook; must be called from the event-loop thread.

        Used by the sharded frontend to start the engine step threads before
        the (non-loop) shard handler threads begin polling get_output_blocking.
        """
        self._ensure_started()

    def _run_engine_loop(self, eng: _Engine) -> None:
        """Engine-step loop for one engine, on its own thread."""
        try:
            if len(self._engines) > 1:
                torch.cuda.set_device(eng.index)
            core = eng.core
            scheduler = core.scheduler
            while not self._closed:
                self._drain_input(eng, block=not scheduler.has_unfinished_requests())
                if self._closed:
                    break
                if not scheduler.has_unfinished_requests():
                    continue
                outputs, model_executed = core.step_fn()
                core.post_step(model_executed=model_executed)
                if not outputs:
                    continue
                eco = outputs.get(0)
                if eco is not None and (eco.outputs or eco.scheduler_stats):
                    self._account_finished(eng, eco)
                    if self._sharded_frontend:
                        # Deliver to this engine's dedicated frontend handler
                        # thread via a plain thread-safe queue (no asyncio hop).
                        self._engine_output_qs[eng.index].put(eco)
                    else:
                        self._emit(eco)
        except BaseException as exc:  # noqa: BLE001 - surface to awaiters
            logger.exception("AsyncInprocClient engine %d loop failed", eng.index)
            eng.exc = exc
            if self._sharded_frontend:
                self._engine_output_qs[eng.index].put(exc)
            else:
                self._emit(exc)

    def _drain_input(self, eng: _Engine, block: bool) -> None:
        first = True
        while True:
            try:
                if first and block:
                    kind, payload = eng.input_q.get(timeout=0.05)
                else:
                    kind, payload = eng.input_q.get_nowait()
            except queue.Empty:
                return
            first = False
            if kind == _ADD:
                req, wave = eng.core.preprocess_add_request(payload)
                eng.core.add_request(req, wave)
            elif kind == _ABORT:
                if payload:
                    eng.core.abort_requests(payload)
            elif kind is None:
                return

    def _account_finished(self, eng: _Engine, eco: EngineCoreOutputs) -> None:
        """Decrement inflight for finished requests routed to this engine."""
        finished = [o.request_id for o in eco.outputs if o.finished]
        if not finished:
            return
        with self._route_lock:
            for rid in finished:
                if self._req_engine.pop(rid, None) is not None:
                    eng.inflight -= 1

    def _emit(self, item) -> None:
        loop = self._loop
        q = self._output_q
        if loop is None or q is None:
            return
        loop.call_soon_threadsafe(q.put_nowait, item)

    def _engine_dead(self) -> bool:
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

    # ------------------------------------------------------------------
    # Async interface used by AsyncLLM
    # ------------------------------------------------------------------

    async def get_supported_tasks_async(self) -> tuple:
        if self._supported_tasks is None:
            self._supported_tasks = self._engines[0].core.get_supported_tasks()
        return self._supported_tasks

    async def add_request_async(self, request, engine_index: int | None = None) -> None:
        self._ensure_started()
        for eng in self._engines:
            if eng.exc is not None:
                raise eng.exc
        with self._route_lock:
            if engine_index is not None:
                # Caller (sharded frontend) chose the engine; keep shard and
                # engine aligned so a request's outputs return to its shard.
                eng = self._engines[engine_index]
            else:
                # Route to the least-loaded engine (ties -> lowest index).
                eng = min(self._engines, key=lambda e: e.inflight)
            eng.inflight += 1
            self._req_engine[request.request_id] = eng.index
        eng.input_q.put((_ADD, request))

    def pick_engine(self) -> int:
        """Choose the least-loaded engine index (for sharded-frontend routing).

        The reservation is finalised in add_request_async(engine_index=...); a
        small transient skew between pick and add is acceptable for balancing.
        """
        with self._route_lock:
            return min(self._engines, key=lambda e: e.inflight).index

    async def get_output_async(self) -> EngineCoreOutputs:
        self._ensure_started()
        item = await self._output_q.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def get_output_blocking(self, engine_index: int, timeout: float | None = None):
        """Blocking get of one engine's EngineCoreOutputs (sharded frontend).

        Called from that engine's dedicated frontend handler thread. Assumes the
        client was already started on the loop (ensure_started). Returns None on
        timeout so the caller can re-check shutdown.
        """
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
        # Group abort ids by the engine that owns each request.
        by_engine: dict[int, list[str]] = {}
        with self._route_lock:
            for rid in request_ids:
                idx = self._req_engine.get(rid)
                if idx is not None:
                    by_engine.setdefault(idx, []).append(rid)
        for idx, ids in by_engine.items():
            self._engines[idx].input_q.put((_ABORT, ids))

    def dp_engines_running(self) -> bool:
        return False

    # ------------------------------------------------------------------
    # Admin async ops. Called at startup/shutdown or when quiescent; delegate
    # to engine 0 (single-engine) or fan out to all engines.
    # ------------------------------------------------------------------

    def _first(self) -> EngineCore:
        return self._engines[0].core

    async def reset_mm_cache_async(self) -> None:
        for eng in self._engines:
            eng.core.reset_mm_cache()

    async def reset_prefix_cache_async(self) -> None:
        for eng in self._engines:
            eng.core.reset_prefix_cache()

    async def reset_encoder_cache_async(self) -> None:
        for eng in self._engines:
            eng.core.reset_encoder_cache()

    async def is_sleeping_async(self) -> bool:
        return self._first().is_sleeping()

    async def sleep_async(self, level: int = 1) -> None:
        for eng in self._engines:
            eng.core.sleep(level)

    async def wake_up_async(self, tags: list[str] | None = None) -> None:
        for eng in self._engines:
            eng.core.wake_up(tags)

    async def add_lora_async(self, lora_request) -> bool:
        return all(eng.core.add_lora(lora_request) for eng in self._engines)

    async def remove_lora_async(self, lora_id: int) -> bool:
        return all(eng.core.remove_lora(lora_id) for eng in self._engines)

    async def list_loras_async(self) -> set[int]:
        loras: set[int] = set()
        for eng in self._engines:
            loras |= eng.core.list_loras()
        return loras

    async def pin_lora_async(self, lora_id: int) -> bool:
        return all(eng.core.pin_lora(lora_id) for eng in self._engines)

    async def collective_rpc_async(
        self,
        method,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ):
        return self._first().collective_rpc(method, timeout, args, kwargs)

    async def profile_async(
        self, is_start: bool = True, profile_prefix: str | None = None
    ) -> None:
        for eng in self._engines:
            eng.core.profile(is_start, profile_prefix)

    async def shutdown(self, timeout: float | None = None) -> None:
        self._closed = True
        for eng in self._engines:
            try:
                eng.input_q.put_nowait((None, None))
            except Exception:
                pass
        deadline = timeout if timeout is not None else 5.0
        for eng in self._engines:
            if eng.thread is not None:
                eng.thread.join(timeout=deadline)
        for eng in self._engines:
            try:
                eng.core.shutdown()
            except Exception:
                logger.exception("EngineCore %d shutdown raised", eng.index)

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
