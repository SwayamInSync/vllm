# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional free-threaded offload of per-chunk SSE JSON serialization.

The OpenAI streaming endpoints serialize every emitted chunk with
``chunk.model_dump_json(...)`` on the single asyncio event-loop thread. With
logprobs the per-chunk payload is large (a ``list[dict[str, float]]`` of
top-logprobs per token) and this serialization becomes a frontend bottleneck
under concurrency: pydantic-core's Rust writer releases the GIL for the JSON
byte-writing but holds it while traversing the Python object graph, so on a GIL
build adding threads makes concurrent serialization *slower*, while under
free-threaded CPython it scales.

When ``VLLM_FT_SERIALIZE_SHARDS`` > 0 the serialization is offloaded to a shared
thread pool so concurrent streams serialize in parallel. Default (unset / 0)
preserves the exact in-loop serial behavior with zero added overhead; call sites
branch on :data:`OFFLOAD` so the default path never awaits.
"""
from __future__ import annotations

import asyncio
import functools
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

_SHARDS = int(os.environ.get("VLLM_FT_SERIALIZE_SHARDS", "0") or "0")

#: True when serialization offload is enabled. Call sites branch on this so the
#: default path calls ``model_dump_json`` directly (no coroutine, no executor).
OFFLOAD: bool = _SHARDS > 0

_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()


def _get_pool() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ThreadPoolExecutor(
                    max_workers=max(1, _SHARDS),
                    thread_name_prefix="ft-serialize",
                )
    return _pool


async def dump_json(obj: Any, **kwargs: Any) -> str:
    """Return ``obj.model_dump_json(**kwargs)``, offloaded to the FT pool.

    Only called when :data:`OFFLOAD` is True.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _get_pool(), functools.partial(obj.model_dump_json, **kwargs)
    )
