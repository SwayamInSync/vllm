# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serving defaults for free-threaded Python.

With the GIL off, ``vllm serve --data-parallel-size N --api-server-count M``
runs N engines and M API frontends as threads of one process. Every option set
here can be overridden through its environment variable, and
``VLLM_FT_INPROC=0`` restores the process layout.
"""

import argparse
import os
import sys

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


def _unsupported(args: argparse.Namespace) -> str | None:
    def is_set(name: str) -> bool:
        return bool(getattr(args, name, None))

    if is_set("headless") or is_set("grpc"):
        return "--headless and --grpc need the process layout"
    if (
        is_set("data_parallel_external_lb")
        or is_set("data_parallel_hybrid_lb")
        or is_set("data_parallel_multi_port_external_lb")
        or getattr(args, "data_parallel_rank", None) is not None
        or getattr(args, "data_parallel_start_rank", None) is not None
    ):
        return "external, hybrid and multi-port load balancing need processes"
    if (getattr(args, "tensor_parallel_size", None) or 1) > 1:
        return "tensor parallelism is not supported in one process"
    if (getattr(args, "pipeline_parallel_size", None) or 1) > 1:
        return "pipeline parallelism is not supported in one process"
    if (getattr(args, "nnodes", None) or 1) > 1:
        return "multi-node serving needs processes"
    if getattr(args, "distributed_executor_backend", None) not in (None, "uni"):
        return "an explicit distributed executor backend was requested"
    if is_set("enable_elastic_ep") or is_set("enable_expert_parallel"):
        return "expert parallelism needs processes"
    if getattr(args, "data_parallel_backend", None) == "ray":
        return "the Ray backend starts its own processes"
    if is_set("enable_dbo") or (getattr(args, "ubatch_size", None) or 0) > 1:
        return "micro-batching keeps its state per process"
    if (
        is_set("kv_transfer_config")
        or is_set("ec_transfer_config")
        or is_set("kv_offloading_size")
    ):
        return "cache transfer and offloading keep one connector per process"
    if (getattr(args, "data_parallel_size", None) or 1) > 1 and _torch_profiler(
        args, frontend=False
    ):
        return "the torch profiler has one session per process"
    if is_set("numa_bind"):
        return "NUMA binding is set per process"
    if envs.VLLM_RUST_FRONTEND_PATH:
        return "the Rust frontend runs outside this process"
    return None


def configure_serving(args: argparse.Namespace) -> None:
    """Select the in-process layout and its options. No-op when the GIL is on."""
    if getattr(sys, "_is_gil_enabled", lambda: True)():
        return
    requested = os.environ.get("VLLM_FT_INPROC")
    if requested not in (None, "", "1"):
        return
    if requested != "1" and (reason := _unsupported(args)):
        logger.warning("Using the process layout on free-threaded Python: %s.", reason)
        return

    engines = int(
        os.environ.get("VLLM_FT_INPROC_ENGINES")
        or getattr(args, "data_parallel_size", None)
        or 1
    )
    api_threads = int(
        os.environ.get("VLLM_FT_API_THREADS")
        or getattr(args, "api_server_count", None)
        or engines
    )
    # With several API threads the pool only adds CPU use.
    threaded_output = api_threads == 1
    output_threads = min(8, max(1, (os.cpu_count() or 1) // engines))
    encode_threads = max(api_threads, min(16, len(os.sched_getaffinity(0)) // 4))
    defaults = {
        "VLLM_FT_INPROC": "1",
        "VLLM_FT_INPROC_ENGINES": str(engines),
        "VLLM_FT_API_THREADS": str(api_threads),
        "VLLM_FT_FRONTEND_SHARDS": str(engines if engines > 1 else 0),
        "VLLM_FT_THREADED_OUTPUT": "1" if threaded_output else "0",
        "VLLM_FT_OUTPUT_THREADS": str(output_threads),
        "VLLM_FT_ENCODE_THREADS": str(encode_threads),
        # As many as without sharing. More only sent larger groups to a busy GPU.
        "VLLM_FT_MM_THREADS": str(api_threads),
        "VLLM_FT_TOKENIZER_THREADLOCAL": "1",
        "VLLM_FT_IMMORTALIZE": "1",
        "VLLM_FT_MODEL_THREAD": "0" if _uses_speculation(args) else "1",
    }
    if _torch_profiler(args, frontend=True):
        defaults["VLLM_FT_PROFILE_PROCESS_WIDE"] = "1"
    for name, value in defaults.items():
        if not os.environ.get(name):
            os.environ[name] = value

    args.data_parallel_size = 1
    args.api_server_count = 1
    logger.info(
        "Free-threaded serving: %s",
        " ".join(f"{name[8:]}={os.environ[name]}" for name in defaults),
    )


def _torch_profiler(args: argparse.Namespace, *, frontend: bool) -> bool:
    config = getattr(args, "profiler_config", None)
    return (
        getattr(config, "profiler", None) == "torch"
        and config.ignore_frontend is not frontend
    )


def _uses_speculation(args: argparse.Namespace) -> bool:
    return any(
        getattr(args, name, None)
        for name in ("speculative_config", "spec_method", "spec_model")
    )
