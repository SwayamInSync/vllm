# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tokenizing threads shared by the API servers of a free-threaded process.

``AsyncMicrobatchTokenizer`` tokenizes all prompts that wait at one API server
in a row and returns them together. Here every prompt is its own job, so it is
ready as soon as it is tokenized, and an idle thread helps any API server.
"""

import asyncio
import os
import threading
from collections.abc import Hashable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from vllm.tokenizers import TokenizerLike


class EncodePool:
    def __init__(self, threads: int) -> None:
        self.threads = threads
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="ft-encode")
        self._tokenizers: dict[Hashable, TokenizerLike] = {}
        self._lock = threading.Lock()

    def share(self, key: Hashable, tokenizer: TokenizerLike) -> TokenizerLike:
        """Return the tokenizer that all API servers with this key use.

        Each thread keeps a copy of it, so one per API server would multiply them.
        """
        # The lock keeps two sets of waiting jobs from holding threads in turn.
        with self._lock:
            if (shared := self._tokenizers.get(key)) is not None:
                return shared
            self._tokenizers[key] = tokenizer
            barrier = threading.Barrier(self.threads)

            def copy_tokenizer() -> None:
                barrier.wait()
                tokenizer("")

            for _ in range(self.threads):
                self._pool.submit(copy_tokenizer)
        return tokenizer

    async def encode(
        self, tokenizer: TokenizerLike, prompt: str, kwargs: dict[str, Any]
    ) -> list[int]:
        return await asyncio.get_running_loop().run_in_executor(
            self._pool, lambda: tokenizer(prompt, **kwargs).input_ids
        )


_encode_pool: EncodePool | None = None
_encode_pool_lock = threading.Lock()


def get_encode_pool() -> EncodePool | None:
    global _encode_pool
    threads = int(os.environ.get("VLLM_FT_ENCODE_THREADS") or 0)
    if threads < 1:
        return None
    with _encode_pool_lock:
        if _encode_pool is None:
            _encode_pool = EncodePool(threads)
        return _encode_pool
