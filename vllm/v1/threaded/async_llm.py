# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import sys

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.logger import init_logger
from vllm.renderers import BaseRenderer
from vllm.tokenizers.hf import copy_with_own_vocabulary
from vllm.usage.usage_lib import UsageContext
from vllm.utils.async_utils import cancel_task_threadsafe
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.metrics.loggers import StatLoggerManager
from vllm.v1.metrics.stats import IterationStats

from .client import ThreadedEngineClient
from .engine import EnginePool
from .output import ThreadedOutputProcessor

logger = init_logger(__name__)


class ThreadedAsyncLLM(AsyncLLM):
    """AsyncLLM of one API server in a process that it shares with others.

    Everything they share is given to it and outlives it. Create it on the event loop
    of its API server."""

    engine_core: ThreadedEngineClient

    def __init__(
        self,
        engine_args: AsyncEngineArgs,
        pool: EnginePool,
        renderer: BaseRenderer,
        logger_manager: StatLoggerManager | None,
        client_index: int,
        client_count: int,
    ) -> None:
        self._closed = False
        super().__init__(
            vllm_config=pool.vllm_config,
            executor_class=pool.executor_class,
            log_stats=pool.log_stats,
            usage_context=UsageContext.OPENAI_API_SERVER,
            log_requests=engine_args.enable_log_requests,
            client_index=client_index,
            client_count=client_count,
            renderer=renderer,
            engine_core=ThreadedEngineClient(pool, client_index, client_count),
            logger_manager=logger_manager,
        )
        # The engine's profiler records all threads, and torch allows only one.
        self.profiler = None

    def _run_output_handler(self) -> None:
        if self.output_handler is not None:
            return
        # Ends when the output threads can not go on.
        self.output_handler = asyncio.get_running_loop().create_future()  # type: ignore[assignment]
        self.output_processor = ThreadedOutputProcessor(  # type: ignore[assignment]
            self.engine_core,
            self._create_output_processor,
            lambda _: cancel_task_threadsafe(self.output_handler),
            self._record if self.logger_manager is not None else None,
        )

    def _create_output_processor(self) -> OutputProcessor:
        return OutputProcessor(
            copy_with_own_vocabulary(self.renderer.tokenizer),
            log_stats=self.log_stats,
            stream_interval=self.vllm_config.scheduler_config.stream_interval,
            tracing_enabled=self.observability_config.otlp_traces_endpoint is not None,
        )

    def _record(
        self, outputs: EngineCoreOutputs, iteration_stats: IterationStats | None
    ) -> None:
        assert self.logger_manager is not None
        self.logger_manager.record(
            engine_idx=outputs.engine_index,
            scheduler_stats=outputs.scheduler_stats,
            iteration_stats=iteration_stats,
            mm_cache_stats=self.renderer.stat_mm_cache(),
        )

    async def do_log_stats(self) -> None:
        # The statistics are those of the process, so one API server prints them.
        if self.engine_core.client_index == 0:
            await super().do_log_stats()
            if sys._is_gil_enabled():
                logger.warning_once("A library has turned the GIL on.")

    @property
    def is_running(self) -> bool:
        return not self._closed and super().is_running

    def shutdown(self, timeout: float | None = None) -> None:
        """Answer or abort what is left. The engines go on for the other API servers."""
        if self._closed or not hasattr(self, "output_handler"):
            return
        self._closed = True  # no new requests
        self.output_processor.shutdown(timeout or 0)
        self.engine_core.shutdown()
        cancel_task_threadsafe(self.output_handler)
