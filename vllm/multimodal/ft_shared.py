# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One multi-modal processor for all API servers of a free-threaded process.

API server processes each prepare their own inputs on one thread and keep them
in a cache of their own. API servers that are threads share the cache, so an
image is prepared once, and the threads, so it does not wait for one of them.
"""

import contextlib
import copy
import os
import threading
from collections.abc import Callable, Hashable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING
from weakref import WeakSet

from typing_extensions import override

from vllm.tokenizers import TokenizerLike, maybe_make_thread_pool
from vllm.tokenizers.hf import ThreadSafeHFTokenizerMixin
from vllm.utils.cache import CacheInfo
from vllm.utils.ft_threads import run_on_each_thread

from .cache import (
    MultiModalCache,
    MultiModalProcessorCacheInItem,
    MultiModalProcessorCacheItem,
    MultiModalProcessorCacheOutItem,
    MultiModalProcessorOnlyCache,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig

    from .processing import BaseMultiModalProcessor


class ThreadSafeProcessorCache(MultiModalProcessorOnlyCache):
    """A processor cache for several threads."""

    def __init__(self, model_config: "ModelConfig", servers: int = 1) -> None:
        self.lock = threading.RLock()
        # As much as the caches of that many API server processes.
        self._cache = MultiModalCache.get_lru_cache(
            model_config.get_multimodal_config().mm_processor_cache_gb * servers,
            MultiModalProcessorCacheItem,
        )

    @override
    def is_cached_item(self, mm_hash: str) -> bool:
        with self.lock:
            return super().is_cached_item(mm_hash)

    @override
    def peek_item(self, mm_hash: str) -> MultiModalProcessorCacheInItem:
        with self.lock:
            if mm_hash not in self._cache:
                return None
            cached = self._cache.__getitem__(mm_hash, update_info=False)
        return cached.item, cached.prompt_updates

    @override
    def get_and_update_item(
        self,
        mm_item: MultiModalProcessorCacheInItem,
        mm_hash: str,
    ) -> MultiModalProcessorCacheOutItem:
        with self.lock:
            return super().get_and_update_item(mm_item, mm_hash)

    @override
    def touch_sender_cache_item(self, mm_hash: str) -> None:
        with self.lock:
            # Touching a missing item leaves its key in the eviction order. If it
            # is then too large to store, evicting that key never ends.
            if mm_hash in self._cache:
                super().touch_sender_cache_item(mm_hash)

    @override
    def clear_cache(self) -> None:
        with self.lock:
            super().clear_cache()

    @override
    def make_stats(self, *, delta: bool = False) -> CacheInfo:
        with self.lock:
            return super().make_stats(delta=delta)


_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None
_processors: dict[Hashable, "BaseMultiModalProcessor"] = {}
_tokenizers: dict[Hashable, TokenizerLike | None] = {}
_warmed_up: "WeakSet[BaseMultiModalProcessor]" = WeakSet()


def get_mm_executor() -> ThreadPoolExecutor | None:
    """The threads that prepare inputs, or None to use each server's own."""
    global _executor
    threads = int(os.environ.get("VLLM_FT_MM_THREADS") or 0)
    # An engine in another process mirrors the cache of its one API server.
    if threads < 1 or os.environ.get("VLLM_FT_INPROC") != "1":
        return None
    with _lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(threads, thread_name_prefix="ft-mm")
        return _executor


def share_processor(
    model_config: "ModelConfig",
    tokenizer: TokenizerLike | None,
    create: Callable[
        [TokenizerLike | None, ThreadSafeProcessorCache | None],
        "BaseMultiModalProcessor",
    ],
    *,
    readonly: bool = False,
) -> "BaseMultiModalProcessor":
    """Return the processor of all API servers that serve this model.

    The read-only one has a cache of its own. Both have the same tokenizer, and
    so the same Hugging Face processor, which takes seconds to load.
    """
    mm_config = model_config.get_multimodal_config()
    key = (
        model_config.model,
        model_config.revision,
        model_config.tokenizer,
        model_config.tokenizer_revision,
        model_config.tokenizer_mode,
        model_config.trust_remote_code,
        model_config.max_model_len,
        str(model_config.dtype),
        repr(model_config.hf_overrides),
        repr(mm_config),
    )
    with _lock:
        if (processor := _processors.get((key, readonly))) is None:
            if key in _tokenizers:
                tokenizer = _tokenizers[key]
            else:
                # The Hugging Face processor copies all copies it holds itself.
                tokenizer = _tokenizers[key] = copy.copy(tokenizer)
                maybe_make_thread_pool(tokenizer, copies=0)
            cache = None
            if mm_config.mm_processor_cache_gb > 0:
                servers = int(os.environ.get("VLLM_FT_API_THREADS") or 1)
                cache = ThreadSafeProcessorCache(model_config, servers)
            processor = _processors[key, readonly] = create(tokenizer, cache)
        return processor


def needs_warmup(processor: "BaseMultiModalProcessor | None") -> bool:
    """True for the first API server that asks about this processor."""
    with _lock:
        if processor is None or processor in _warmed_up:
            return False
        _warmed_up.add(processor)
        return True


def prepare_threads(processor: "BaseMultiModalProcessor") -> None:
    """Copy the tokenizer for each thread now, not while the first image waits."""
    if (executor := get_mm_executor()) is None:
        return
    # Some models have no Hugging Face processor.
    with contextlib.suppress(Exception):
        tokenizer = getattr(processor.info.get_hf_processor(), "tokenizer", None)
        if isinstance(tokenizer, ThreadSafeHFTokenizerMixin):
            run_on_each_thread(executor, lambda: tokenizer(""))
