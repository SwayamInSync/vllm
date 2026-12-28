# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import os
import sys
import sysconfig

import vllm.envs as envs
from vllm.config.threaded import ThreadedLayout
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


def unsupported_feature(args: argparse.Namespace) -> str | None:
    """Why this command line needs processes, or None if it does not.

    Most features on this list keep state once per process that two engines would
    overwrite for each other, or start processes themselves."""

    def is_set(*names: str) -> bool:
        return any(getattr(args, name, None) for name in names)

    def above_one(*names: str) -> bool:
        return any((getattr(args, name, None) or 1) > 1 for name in names)

    engines = args.data_parallel_size
    if not current_platform.is_cuda():
        return "only CUDA devices are supported"
    if above_one("tensor_parallel_size", "pipeline_parallel_size"):
        return "an engine on several GPUs has a worker process for each"
    if getattr(args, "distributed_executor_backend", None) not in (None, "uni"):
        return "an executor was chosen with --distributed-executor-backend"
    if (
        above_one("nnodes")
        or is_set(
            "data_parallel_address",
            "data_parallel_external_lb",
            "data_parallel_hybrid_lb",
            "data_parallel_multi_port_external_lb",
        )
        or getattr(args, "data_parallel_rank", None) is not None
        or getattr(args, "data_parallel_start_rank", None) is not None
        or getattr(args, "data_parallel_size_local", None) not in (None, engines)
        or getattr(args, "data_parallel_backend", "mp") != "mp"
    ):
        return "the engines are not all in one place"
    if envs.VLLM_RUST_FRONTEND_PATH:
        return "the Rust frontend is a process of its own"
    if is_set("enable_expert_parallel", "enable_elastic_ep"):
        return "the engines work together (expert parallelism)"
    if is_set("enable_dbo") or above_one("ubatch_size"):
        return "micro-batching has state per process"
    if is_set("kv_transfer_config", "ec_transfer_config", "kv_offloading_size"):
        return "cache connectors have state per process"
    if is_set("numa_bind"):
        return "NUMA binding is done per process"
    if engines > 1 and is_set("offload_group_size"):
        return "weight offloading has state per process"
    return None


def _shares_experts(args: argparse.Namespace) -> bool:
    """Whether the engines would divide the experts of the model among them."""
    if args.data_parallel_size == 1:
        return False
    config = AsyncEngineArgs.from_cli_args(args).create_engine_config()
    return bool(config.model_config.is_moe)


def choose_threaded_layout(args: argparse.Namespace) -> ThreadedLayout | None:
    """Return how to serve in one process, or None to use processes.

    Expects the final `data_parallel_size` and `api_server_count`."""
    wanted = envs.VLLM_USE_THREADED_SERVER
    if wanted is False:
        return None
    if not sysconfig.get_config_var("Py_GIL_DISABLED"):
        reason: str | None = "this Python has no support for free threading"
    elif sys._is_gil_enabled():
        reason = "the GIL is on, start Python with PYTHON_GIL=0"
    else:
        reason = unsupported_feature(args)
    if reason is None and not wanted and _shares_experts(args):
        reason = (
            "the engines divide the experts of this model. In one process each engine "
            "has all of them, set VLLM_USE_THREADED_SERVER=1 for that"
        )
    if reason is not None:
        if wanted:
            raise ValueError(f"VLLM_USE_THREADED_SERVER=1 can not be used: {reason}.")
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            logger.warning("Serving from several processes, because %s.", reason)
        return None
    if sys.flags.gil != 0:
        logger.warning(
            "Start Python with PYTHON_GIL=0. Without it, any library that does not "
            "support free threading turns the GIL on when it is loaded, even while "
            "requests are answered."
        )

    engines, api_servers = args.data_parallel_size, args.api_server_count
    # The rest is for the API servers, the engines and the libraries they use.
    quarter = max(1, (os.process_cpu_count() or 1) // 4)
    layout = ThreadedLayout(
        engines=engines,
        api_servers=api_servers,
        tokenizer_threads=(
            args.renderer_num_workers
            if args.renderer_num_workers > 1
            else max(api_servers, min(16, quarter))
        ),
        mm_threads=max(api_servers, min(8, quarter)),
        hash_threads=min(4 * engines, quarter),
    )
    logger.info("Serving from one process: %s", layout)
    return layout
