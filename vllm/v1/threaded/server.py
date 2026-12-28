# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import asyncio
import contextlib
import copy
import os
import queue
import random
import select
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import numpy as np
import uvloop

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.threaded import ThreadedLayout
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.openai.api_server import (
    build_and_serve,
    create_server_socket,
    setup_server,
)
from vllm.logger import init_logger
from vllm.multimodal.media.connector import set_media_thread_count
from vllm.renderers import BaseRenderer, renderer_from_config
from vllm.usage.usage_lib import UsageContext
from vllm.utils.system_utils import decorate_logs
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.metrics.loggers import (
    StatLoggerManager,
    load_stat_logger_plugin_factories,
)

from .async_llm import ThreadedAsyncLLM
from .client import SpreadPrompts
from .engine import EnginePool
from .executor import executor_class_for

logger = init_logger(__name__)

# How long to wait for threads that should have ended by themselves.
_GRACE_S = 30.0


class Events:
    """Wakes the main thread, from a signal handler or from another thread.

    A signal handler can interrupt the main thread anywhere, also while it holds a
    lock. Writing to a pipe needs none."""

    TERMINATE = b"t"
    INTERRUPT = b"i"
    API_SERVER_ENDED = b"e"

    def __init__(self) -> None:
        self._read, self._write = os.pipe()

    def send(self, event: bytes) -> None:
        os.write(self._write, event)

    def wait(self, timeout: float | None = None) -> bytes | None:
        """The next event, or None after `timeout` seconds."""
        if timeout is not None:
            timeout = max(0.0, timeout)
        if not select.select([self._read], [], [], timeout)[0]:
            return None
        return os.read(self._read, 1)


class SharedStatLoggers(StatLoggerManager):
    """One set of loggers for all engines and API servers of the process.

    It logs on a thread of its own. Prometheus locks every value, so threads that
    record the same metrics at the same time would mostly wait for each other."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._calls: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        threading.Thread(target=self._run, name="stats", daemon=True).start()

    def _run(self) -> None:
        while True:
            try:
                self._calls.get()()
            except Exception:
                logger.exception("Logging the statistics failed.")

    def record(self, *args: Any, **kwargs: Any) -> None:
        self._calls.put(partial(super().record, *args, **kwargs))

    def log(self) -> None:
        self._calls.put(super().log)


def create_stat_loggers(
    vllm_config: VllmConfig, engine_args: AsyncEngineArgs
) -> StatLoggerManager | None:
    """As AsyncLLM does for a process of its own."""
    custom_loggers = load_stat_logger_plugin_factories()
    if engine_args.disable_log_stats and not custom_loggers:
        return None
    assert vllm_config.threaded_layout is not None
    stat_loggers = SharedStatLoggers(
        vllm_config=vllm_config,
        engine_idxs=list(range(vllm_config.threaded_layout.engines)),
        custom_stat_loggers=custom_loggers,
        enable_default_loggers=not engine_args.disable_log_stats,
        aggregate_engine_logging=engine_args.aggregate_engine_logging,
    )
    stat_loggers.log_engine_initialized()
    return stat_loggers


class ApiServer:
    """An API server with an event loop and a listening socket of its own.

    `run` serves on the thread that calls it, `start` on a new one."""

    def __init__(
        self,
        index: int,
        args: argparse.Namespace,
        listen_address: str,
        sock: socket.socket,
        create_engine_client: Callable[[], ThreadedAsyncLLM],
        all_ready: threading.Barrier,
        events: Events,
    ) -> None:
        self.error: BaseException | None = None
        self.ended = threading.Event()
        self._index = index
        self._args = args
        self._listen_address = listen_address
        self._sock = sock
        self._create_engine_client = create_engine_client
        self._all_ready = all_ready
        self._events = events
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: Callable[[], None] | None = None

    def start(self) -> None:
        threading.Thread(target=self.run, daemon=True).start()

    def request_stop(self) -> None:
        """Can be called from any thread, and more than once."""
        self._all_ready.abort()  # if it still waits for the others
        if self._loop is not None and self._stop is not None:
            with contextlib.suppress(RuntimeError):  # the loop has ended
                self._loop.call_soon_threadsafe(self._stop)

    # ServerLifecycle

    async def ready(self) -> None:
        # The port opens when every API server can answer.
        await asyncio.get_running_loop().run_in_executor(None, self._all_ready.wait)

    def on_stop(self, stop: Callable[[], None]) -> None:
        self._loop, self._stop = asyncio.get_running_loop(), stop

    # On the thread of its event loop

    def run(self) -> None:
        threading.current_thread().name = f"api-server-{self._index}"
        try:
            uvloop.run(self._serve())
        except BaseException as exc:  # noqa: BLE001 - reported by the main thread
            self.error = exc
            self._all_ready.abort()
        finally:
            self._sock.close()
            self.ended.set()
            self._events.send(Events.API_SERVER_ENDED)

    async def _serve(self) -> None:
        engine_client = self._create_engine_client()
        timeout = engine_client.vllm_config.shutdown_timeout
        try:
            # Don't keep the dummy data in memory
            await engine_client.reset_mm_cache()
            shutdown_task = await build_and_serve(
                engine_client,
                self._listen_address,
                self._sock,
                self._args,
                lifecycle=self,
            )
        finally:
            # Usually this has happened already, when the server was stopped.
            await asyncio.get_running_loop().run_in_executor(
                None, partial(engine_client.shutdown, timeout=timeout)
            )
        await shutdown_task


def create_worker_sockets(listener: socket.socket, count: int) -> list[socket.socket]:
    """A socket for each API server, on the same port.

    Linux divides new connections between them. `listener` has reserved the port and
    never listens itself."""
    if listener.family == socket.AF_UNIX:
        return [listener.dup() for _ in range(count)]
    return [create_server_socket(listener.getsockname()) for _ in range(count)]


def _raise_interrupt(*_: Any) -> None:
    raise KeyboardInterrupt("terminated")


def run_threaded_server(args: argparse.Namespace, layout: ThreadedLayout) -> None:
    """Serve until a signal arrives or a part of the server fails."""
    decorate_logs("APIServer", skip_if_decorated=True)
    if layout.api_servers > 1 and envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
        # As in run_multi_api_server: only one API server would know the adapter.
        raise ValueError(
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING cannot be used with api_server_count > 1"
        )

    # Until the API servers run, a signal ends the start like an error.
    signal.signal(signal.SIGTERM, _raise_interrupt)
    try:
        listen_address, listener = setup_server(args)
        pool, renderer, api_servers, events = _start(
            args, layout, listen_address, listener
        )
    except KeyboardInterrupt:
        logger.info("Stopped while starting.")
        # An engine may be loading its model on a thread that can not be interrupted.
        sys.stdout.flush()
        os._exit(128 + signal.SIGTERM)

    for server in api_servers[1:]:
        server.start()
    with ThreadPoolExecutor(1, "supervisor") as supervisor:
        stopped = supervisor.submit(
            _wait_and_stop, api_servers, events, args.shutdown_timeout + _GRACE_S
        )
        # This thread has made every module, class and function. Only the thread that
        # made an object can count its references without atomic operations, so one API
        # server is faster here than on a thread of its own.
        api_servers[0].run()
        error = stopped.result()
    if error is None and pool.engine_dead:
        error = EngineDeadError()
    listener.close()
    if not pool.shutdown(timeout=_GRACE_S):
        _exit_now("an engine does not stop")
    renderer.shutdown()
    if error is not None:
        raise RuntimeError("The server has failed.") from error


def _start(
    args: argparse.Namespace,
    layout: ThreadedLayout,
    listen_address: str,
    listener: socket.socket,
) -> tuple[EnginePool, BaseRenderer, list[ApiServer], Events]:
    args = copy.copy(args)
    # The layout has the number of threads, this is that of an API server process.
    args.renderer_num_workers = 1
    if layout.engines > 1:
        middleware = f"{SpreadPrompts.__module__}.{SpreadPrompts.__name__}"
        args.middleware = [*args.middleware, middleware]

    if layout.engines > 1 and envs.VLLM_USE_DEEP_GEMM:
        logger.info("DeepGEMM is not used: it keeps its kernels for one GPU only.")
        os.environ["VLLM_USE_DEEP_GEMM"] = "0"

    engine_args = AsyncEngineArgs.from_cli_args(args)
    vllm_config = engine_args.create_engine_config(UsageContext.OPENAI_API_SERVER)
    vllm_config.threaded_layout = layout

    pool = EnginePool(
        vllm_config,
        executor_class_for(vllm_config),
        log_stats=not engine_args.disable_log_stats
        or bool(load_stat_logger_plugin_factories()),
    )
    pool.start()
    # The engines have seeded the generators of the process for their models. The API
    # servers make IDs with them, which would be the same after every start.
    random.seed()
    np.random.seed()
    # They prepare the prompts of all API servers with the same tokenizer, processor
    # and cache.
    renderer = renderer_from_config(vllm_config)
    set_media_thread_count(envs.VLLM_MEDIA_LOADING_THREAD_COUNT * layout.api_servers)
    stat_loggers = create_stat_loggers(vllm_config, engine_args)
    if sys._is_gil_enabled():
        logger.error(
            "A library has turned the GIL on, so the threads of this server take "
            "turns. Python has named it in a RuntimeWarning above. Start Python "
            "with PYTHON_GIL=0 to keep the GIL off."
        )

    events = Events()
    all_ready = threading.Barrier(layout.api_servers)
    api_servers = [
        ApiServer(
            index,
            copy.deepcopy(args),
            listen_address,
            sock,
            partial(
                ThreadedAsyncLLM,
                engine_args,
                pool,
                renderer,
                stat_loggers,
                index,
                layout.api_servers,
            ),
            all_ready,
            events,
        )
        for index, sock in enumerate(
            create_worker_sockets(listener, layout.api_servers)
        )
    ]
    signal.signal(signal.SIGTERM, lambda *_: events.send(Events.TERMINATE))
    signal.signal(signal.SIGINT, lambda *_: events.send(Events.INTERRUPT))
    return pool, renderer, api_servers, events


def _wait_and_stop(
    api_servers: list[ApiServer], events: Events, timeout: float
) -> BaseException | None:
    """Wait for a reason to stop, then for the API servers to end. Returns an error."""
    by_signal = events.wait() != Events.API_SERVER_ENDED
    for server in api_servers:
        server.request_stop()
    deadline = time.monotonic() + timeout
    while not all(server.ended.is_set() for server in api_servers):
        event = events.wait(min(1.0, deadline - time.monotonic()))
        if event == Events.INTERRUPT:  # as uvicorn does for a second Ctrl-C
            _exit_now("it was interrupted again")
        if time.monotonic() > deadline:
            _exit_now("an API server does not stop")
    for server in api_servers:
        # A broken barrier says that the start was given up, not why.
        if server.error and not isinstance(server.error, threading.BrokenBarrierError):
            logger.error("An API server has failed.", exc_info=server.error)
            return server.error
    return None if by_signal else RuntimeError("An API server has ended.")


def _exit_now(reason: str) -> None:
    logger.error("Ending the process at once, because %s.", reason)
    sys.stderr.flush()
    os._exit(1)
