# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass


@dataclass(frozen=True)
class ThreadedLayout:
    """How `vllm serve` divides its work when it runs in one process.

    On free-threaded Python the engines and the API servers can be threads of one
    process instead of processes of their own, see `vllm.v1.threaded`. This says
    how many threads there are. It has no influence on the model's graph."""

    engines: int
    """Engines, each on a GPU of its own."""
    api_servers: int
    """API servers, each with its own event loop and listening socket."""
    tokenizer_threads: int = 1
    """Threads that tokenize text for all API servers."""
    mm_threads: int = 1
    """Threads that prepare multi-modal inputs for all API servers."""
    hash_threads: int = 1
    """Threads that turn requests into what the engines schedule, which includes
    hashing their prompts for the prefix cache."""
