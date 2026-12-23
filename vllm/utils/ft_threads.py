# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor


def run_on_each_thread(pool: ThreadPoolExecutor, fn: Callable[[], object]) -> None:
    """Start ``fn`` once on every thread of the pool.

    Only one caller at a time: two sets of jobs would hold threads in turn.
    """
    barrier = threading.Barrier(pool._max_workers)

    def run() -> None:
        barrier.wait()
        fn()

    for _ in range(pool._max_workers):
        pool.submit(run)
