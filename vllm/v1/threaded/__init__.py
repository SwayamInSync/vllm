# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`vllm serve` in one process, for free-threaded Python.

vLLM runs every engine and every API server as a process of its own, because the
GIL lets only one thread of a process run Python at a time. The processes serialize
every request and every step's results to exchange them. Without the GIL, threads can
do the same work and pass references instead.

    API server threads            engine thread (one per GPU)    model thread
    ------------------            ---------------------------    ------------
    HTTP, chat template
    tokenizing (shared pool)
    route the request     ----->  RequestQueue
                                  schedule the next step  ---->  run the model
    event loop: stream  <-----  output thread  <-------------  sampled tokens
                                (tokens to text)

- `layout` decides whether one process can serve a command line, and with how many
  threads.
- `server` starts the API servers, the first of them on the main thread, and stops them
  again.
- `engine` runs `EngineCoreProc`'s own loop on a thread.
- `executor` runs the model on another one, so that the next step can be scheduled
  meanwhile.
- `client` and `output` connect an API server to all engines.

Everything that differs from the processes' layout is in this package. The rest of
vLLM only knows `VllmConfig.threaded_layout`.
"""
