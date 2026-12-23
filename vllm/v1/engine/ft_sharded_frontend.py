# SPDX-License-Identifier: Apache-2.0
"""Sharded (multi-threaded) frontend output processing for free-threaded serving.

Default vLLM runs ONE ``output_handler`` asyncio task calling ONE
``OutputProcessor.process_outputs`` — the whole frontend output pipeline
(incremental detokenize + RequestOutput build + collector hand-off) is
single-threaded on the event loop. On a *frontend-bound* deployment (fast GPUs /
many engines / heavy per-token work) that single thread caps throughput and
multi-process vLLM only scales it by spawning replica frontend processes.

Under free-threaded CPython we instead shard the frontend across threads inside
ONE process. This facade holds ``num_shards`` independent ``OutputProcessor``
instances (no shared mutable state) and runs one dedicated handler thread per
shard. It is aligned 1:1 with the in-process engines (``AsyncInprocClient``):
shard ``i`` owns exactly the requests routed to engine ``i``, and consumes that
engine's outputs from a plain thread-safe queue — so each shard's detok/build
runs on its own core in parallel, with the event loop left free for HTTP/SSE.

Gated by ``VLLM_FT_FRONTEND_SHARDS`` (>1). Requires the in-process engine client
(``VLLM_FT_INPROC=1`` with ``VLLM_FT_INPROC_ENGINES`` == shards). Off by default,
so the stock single-thread path is unchanged.

This is a research path intended to *translate* to frontend-bound hardware; on a
GPU-bound box (where the engine step, not the frontend, is the bottleneck) it is
correct but not faster.
"""

from __future__ import annotations

import threading

from vllm.logger import init_logger
from vllm.v1.engine.output_processor import (
    OutputProcessor,
    enable_threadsafe_collector,
)
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.metrics.stats import IterationStats

logger = init_logger(__name__)


class ShardedOutputProcessor:
    """Facade presenting the OutputProcessor surface AsyncLLM uses, backed by
    N per-engine OutputProcessor shards each driven by its own handler thread.
    """

    def __init__(
        self,
        client,
        tokenizer,
        *,
        log_stats: bool,
        stream_interval: int,
        tracing_enabled: bool,
        num_shards: int,
    ):
        enable_threadsafe_collector()
        self._client = client
        self._num_shards = num_shards
        self._log_stats = log_stats
        self.shards: list[OutputProcessor] = [
            OutputProcessor(
                tokenizer,
                log_stats=log_stats,
                stream_interval=stream_interval,
                tracing_enabled=tracing_enabled,
            )
            for _ in range(num_shards)
        ]
        # Children of one request can be on several shards.
        self.parent_requests: dict[str, ParentRequest] = {}
        for shard in self.shards:
            shard.parent_requests = self.parent_requests
        self._shard_locks = [threading.Lock() for _ in range(num_shards)]
        # request_id -> shard/engine index (for abort routing + cleanup).
        self._req_shard: dict[str, int] = {}
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._closed = False
        self._error_cb = None
        self._record = None

    # -- request lifecycle --------------------------------------------------

    def add_request(self, request, prompt, parent_req=None, index=0, queue=None) -> int:
        """Register a request in its shard; return the chosen engine index.

        The engine index is picked from the client's least-loaded engine so the
        shard (which owns detok state) and the engine (which produces tokens)
        stay aligned. The caller must route the EngineCoreRequest to the SAME
        engine (``add_request_async(engine_index=...)``).
        """
        idx = self._client.get_request_engine(request.request_id)
        if idx is None:
            idx = self._client.pick_engine(request)
        with self._shard_locks[idx]:
            self.shards[idx].add_request(request, prompt, parent_req, index, queue)
        with self._lock:
            self._req_shard[request.request_id] = idx
        return idx

    def abort_requests(self, request_ids, internal: bool = False) -> list[str]:
        # Group by owning shard, abort in each, merge the engine-abort ids.
        by_shard: dict[int, list[str]] = {}
        if internal:
            ids = []
            for rid in request_ids:
                parent = self.parent_requests.pop(rid, None)
                ids.extend([rid] if parent is None else list(parent.child_requests))
            with self._lock:
                for rid in ids:
                    idx = self._req_shard.get(rid)
                    if idx is not None:
                        by_shard.setdefault(idx, []).append(rid)
        else:
            # Every shard maps the external ids of its own requests.
            by_shard = {idx: list(request_ids) for idx in range(self._num_shards)}
        merged: list[str] = []
        for idx, ids in by_shard.items():
            with self._shard_locks[idx]:
                merged.extend(self.shards[idx].abort_requests(ids, internal))
        with self._lock:
            for request_id in merged:
                self._req_shard.pop(request_id, None)
        return merged

    def propagate_error(self, e: Exception) -> None:
        for lock, shard in zip(self._shard_locks, self.shards):
            with lock:
                shard.propagate_error(e)

    def get_num_unfinished_requests(self) -> int:
        total = 0
        for lock, shard in zip(self._shard_locks, self.shards):
            with lock:
                total += shard.get_num_unfinished_requests()
        return total

    def has_unfinished_requests(self) -> bool:
        for lock, shard in zip(self._shard_locks, self.shards):
            with lock:
                if shard.has_unfinished_requests():
                    return True
        return False

    # -- handler threads ----------------------------------------------------

    def start(self, error_cb=None, record=None) -> None:
        """Start one output-handler thread per shard (idempotent).

        ``record(outputs, iteration_stats)`` receives each step's statistics.
        """
        if self._threads:
            return
        self._error_cb = error_cb
        self._record = record
        for i in range(self._num_shards):
            t = threading.Thread(
                target=self._handler_loop,
                args=(i,),
                name=f"ft-frontend-shard-{i}",
                daemon=True,
            )
            self._threads.append(t)
        for shard in self.shards:
            shard.prepare_threads()
        for t in self._threads:
            t.start()

    def _handler_loop(self, i: int) -> None:
        """Consume engine i's outputs and run shard i's process_outputs.

        Runs on a dedicated thread; process_outputs' detok/build executes here
        in parallel with the other shards and the event loop. RequestOutput
        hand-off to the per-request collectors is thread-safe (the collector
        marshals its ready-event set onto the loop).
        """
        shard = self.shards[i]
        client = self._client
        try:
            if shard.tokenizer is not None:
                shard.tokenizer.convert_ids_to_tokens([0])  # copied per thread
            while True:
                eco = client.get_output_blocking(i, timeout=0.5)
                if eco is None:
                    if self._closed:
                        return
                    continue
                num = len(eco.outputs)
                iteration_stats = (
                    IterationStats() if (self._log_stats and num) else None
                )
                with self._shard_locks[i]:
                    processed = shard.process_outputs(
                        eco.outputs, eco.timestamp, iteration_stats
                    )
                    shard.update_scheduler_stats(eco.scheduler_stats)
                if processed.reqs_to_abort:
                    client.abort_requests_threadsafe(processed.reqs_to_abort)
                if self._record is not None:
                    self._record(eco, iteration_stats)
                # Reclaim shard-routing entries for finished requests.
                finished = set(eco.finished_requests or ())
                finished.update(processed.reqs_to_abort)
                if finished:
                    with self._lock:
                        for rid in finished:
                            self._req_shard.pop(rid, None)
        except BaseException as exc:  # noqa: BLE001 - surface to the server
            logger.exception("ft-frontend-shard-%d handler failed", i)
            self.propagate_error(exc)
            if self._error_cb is not None:
                self._error_cb(exc)

    def shutdown(self) -> None:
        self._closed = True
        for t in self._threads:
            t.join(timeout=2.0)
