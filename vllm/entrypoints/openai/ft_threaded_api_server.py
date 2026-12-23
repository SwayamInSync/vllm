# SPDX-License-Identifier: Apache-2.0
"""Thread-owned OpenAI frontends sharing one free-threaded engine pool."""

from __future__ import annotations

import copy
import os
import queue
import signal
import socket
import threading

import uvloop

import vllm.envs as envs
from vllm.entrypoints.openai.api_server import (
    create_server_socket,
    run_server_worker,
    setup_server,
)
from vllm.logger import init_logger
from vllm.multimodal.media.connector import set_media_thread_count
from vllm.utils.system_utils import decorate_logs
from vllm.v1.engine.async_inproc_client import InprocEnginePoolFactory
from vllm.v1.engine.async_llm import (
    FTProcessWideProfilerBroker,
    install_ft_process_wide_profiler_broker,
    remove_ft_process_wide_profiler_broker,
)

logger = init_logger(__name__)


def get_ft_api_thread_count() -> int:
    raw = os.getenv("VLLM_FT_API_THREADS", "1") or "1"
    try:
        count = int(raw)
    except ValueError as exc:
        raise ValueError("VLLM_FT_API_THREADS must be an integer") from exc
    if count < 1:
        raise ValueError("VLLM_FT_API_THREADS must be positive")
    return count


def _run_worker(
    *,
    index: int,
    count: int,
    listen_address: str,
    sock: socket.socket,
    args,
    pool_factory: InprocEnginePoolFactory,
    startup_barrier: threading.Barrier,
    shutdown_event: threading.Event,
    errors: queue.Queue,
    uvicorn_kwargs: dict,
) -> None:
    client_config = {
        "client_count": count,
        "client_index": index,
        "_ft_pool_factory": pool_factory,
    }
    try:
        uvloop.run(
            run_server_worker(
                listen_address,
                sock,
                copy.deepcopy(args),
                client_config=client_config,
                startup_barrier=startup_barrier,
                install_signal_handlers=False,
                external_shutdown_event=shutdown_event,
                **uvicorn_kwargs,
            )
        )
        if not shutdown_event.is_set():
            raise RuntimeError("frontend worker exited before coordinated shutdown")
    except BaseException as exc:  # noqa: BLE001 - propagate worker failures
        # The first one reported is not always the one that caused the others.
        logger.error("FT API frontend thread %d failed", index, exc_info=exc)
        errors.put((index, exc))
        shutdown_event.set()
        try:
            startup_barrier.abort()
        except threading.BrokenBarrierError:
            pass
    finally:
        sock.close()


def _make_worker_sockets(listener: socket.socket, count: int) -> list[socket.socket]:
    # The API servers start listening, so the port stays closed until they are ready.
    if listener.family == socket.AF_UNIX:
        return [listener.dup() for _ in range(count)]
    sockets: list[socket.socket] = []
    try:
        for _ in range(count):
            sockets.append(create_server_socket(listener.getsockname()))
    except BaseException:
        for sock in sockets:
            sock.close()
        raise
    return sockets


def run_ft_threaded_api_server(args, **uvicorn_kwargs) -> None:
    """Run N independent uvloops and HTTP stacks in one FT Python process."""
    count = get_ft_api_thread_count()
    if count == 1:
        raise ValueError("threaded frontend launcher requires at least two threads")
    if os.getenv("VLLM_FT_INPROC", "0") != "1":
        raise ValueError("VLLM_FT_API_THREADS requires VLLM_FT_INPROC=1")
    if envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
        # As in run_multi_api_server: only one API server would know the adapter.
        raise ValueError(
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING cannot be used with api_server_count > 1"
        )
    set_media_thread_count(envs.VLLM_MEDIA_LOADING_THREAD_COUNT * count)

    decorate_logs("APIServer", skip_if_decorated=True)
    listen_address, listener = setup_server(args)
    worker_sockets = _make_worker_sockets(listener, count)

    profile_broker = None
    if os.getenv("VLLM_FT_PROFILE_PROCESS_WIDE", "0") == "1":
        profiler_config = args.profiler_config
        if (
            profiler_config.profiler != "torch"
            or profiler_config.ignore_frontend
        ):
            raise ValueError(
                "FT process-wide profiling requires a Torch profiler with "
                "ignore_frontend=false"
            )
        profile_broker = FTProcessWideProfilerBroker(profiler_config)
        install_ft_process_wide_profiler_broker(profile_broker)
        logger.info(
            "FT main-thread process-wide CPU+CUDA profiler broker enabled."
        )

    pool_factory = InprocEnginePoolFactory(
        expected_clients=count,
        manager_owned=True,
    )
    shutdown_event = threading.Event()
    errors: queue.Queue = queue.Queue()
    def frontends_ready() -> None:
        listener.close()
        logger.info(
            "Started %d FT API frontend threads sharing one engine pool", count
        )

    startup_barrier = threading.Barrier(count, action=frontends_ready)
    threads = [
        threading.Thread(
            target=_run_worker,
            kwargs={
                "index": index,
                "count": count,
                "listen_address": listen_address,
                "sock": worker_sockets[index],
                "args": args,
                "pool_factory": pool_factory,
                "startup_barrier": startup_barrier,
                "shutdown_event": shutdown_event,
                "errors": errors,
                "uvicorn_kwargs": uvicorn_kwargs,
            },
            name=f"ft-api-frontend-{index}",
        )
        for index in range(count)
    ]

    def stop_frontends(*_) -> None:
        shutdown_event.set()
        try:
            startup_barrier.abort()
        except threading.BrokenBarrierError:
            pass

    previous_handlers = {
        sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    for sig in previous_handlers:
        signal.signal(sig, stop_frontends)

    for thread in threads:
        thread.start()

    try:
        while any(thread.is_alive() for thread in threads):
            if profile_broker is not None:
                profile_broker.process_pending()
            try:
                index, exc = errors.get(timeout=0.05)
            except queue.Empty:
                continue
            raise RuntimeError(f"FT API frontend thread {index} failed") from exc
    finally:
        shutdown_event.set()
        listener.close()
        try:
            startup_barrier.abort()
        except threading.BrokenBarrierError:
            pass
        for thread in threads:
            thread.join(timeout=30)
        if profile_broker is not None:
            profile_broker.close()
            remove_ft_process_wide_profiler_broker(profile_broker)
        pool_factory.shutdown(timeout=30)
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)

    if not errors.empty():
        index, exc = errors.get_nowait()
        raise RuntimeError(f"FT API frontend thread {index} failed") from exc
