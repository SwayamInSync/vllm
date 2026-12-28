# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A server's engines and API servers as threads, without a model or a GPU."""

import asyncio
import contextlib
import threading
import time
from types import SimpleNamespace

from vllm.config.threaded import ThreadedLayout
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.core import EngineShutdownState
from vllm.v1.engine.output_processor import RequestOutputCollector
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.request import RequestStatus
from vllm.v1.threaded import engine as engine_module
from vllm.v1.threaded.async_llm import ThreadedAsyncLLM
from vllm.v1.threaded.client import ThreadedEngineClient
from vllm.v1.threaded.engine import (
    EnginePool,
    OutputQueue,
    RequestQueue,
    ThreadedEngineCore,
)


class FakeScheduler:
    """Requests that each need a number of steps."""

    def __init__(self):
        self.requests = {}  # request id: [client, steps left, started]
        self.pause_state = PauseState.UNPAUSED

    def set_pause_state(self, state):
        self.pause_state = state

    def has_requests(self):
        if self.pause_state == PauseState.PAUSED_ALL:
            return False
        if self.pause_state == PauseState.PAUSED_NEW:
            return any(started for _, _, started in self.requests.values())
        return bool(self.requests)

    def get_num_unfinished_requests(self):
        return len(self.requests)

    def finish_requests(self, request_ids, status):
        assert status == RequestStatus.FINISHED_ABORTED
        ids = list(self.requests) if request_ids is None else request_ids
        return [(i, self.requests.pop(i)[0]) for i in ids if i in self.requests]


class FakeEngineCore(ThreadedEngineCore):
    """EngineCoreProc's loop around a scheduler and a model that are fake."""

    step_s = 0.002

    def __init__(self, vllm_config, executor_class, log_stats, engine_index, deliver):
        self.input_queue, self.output_queue = RequestQueue(), OutputQueue(deliver)
        self.aborts_queue = engine_module.queue.Queue()
        self.vllm_config, self.engine_index = vllm_config, engine_index
        self.engines_running, self.process_input_queue_block = False, True
        self.shutdown_state = EngineShutdownState.RUNNING
        self.scheduler, self.batch_queue = FakeScheduler(), None
        self._idle_state_callbacks = []
        self.added, self.steps, self.cache_resets, self.ended = [], 0, 0, False
        self.slow = {}  # request id: event that its preparation waits for

    def preprocess_add_request(self, request):
        if event := self.slow.get(request.request_id):
            event.wait(10)
        if request.prompt_token_ids[0] == 666:
            raise ValueError("cannot be prepared")
        return request, 0

    def add_request(self, request, request_wave=0):
        self.added.append(request.request_id)
        steps = request.sampling_params.max_tokens
        self.scheduler.requests[request.request_id] = [
            request.client_index,
            steps,
            False,
        ]

    def abort_requests(self, request_ids):
        self.scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)

    def step_fn(self):
        time.sleep(self.step_s)
        self.steps += 1
        outputs = {}
        for request_id, state in list(self.scheduler.requests.items()):
            client, steps, started = state
            if self.scheduler.pause_state != PauseState.UNPAUSED and not started:
                continue
            state[1:] = [steps - 1, True]
            reason = FinishReason.LENGTH if steps == 1 else None
            out = outputs.setdefault(
                client,
                EngineCoreOutputs(
                    outputs=[],
                    finished_requests=set(),
                    scheduler_stats=SchedulerStats(),
                ),
            )
            out.outputs.append(EngineCoreOutput(request_id, [1], finish_reason=reason))
            if reason and "session" in request_id:
                state[1] = 10**9  # goes on with the next chunk
            elif reason:
                del self.scheduler.requests[request_id]
                out.finished_requests.add(request_id)
        return outputs, True

    def post_step(self, model_executed):
        pass

    def _reset_caches(self, reset_running_requests=True):
        self.cache_resets += 1

    def where(self, value):
        if value == "fail":
            raise ValueError("no")
        return threading.current_thread().name, value

    def die(self, error=ValueError):
        raise error("the engine is broken")

    def shutdown(self):
        self.ended = True


def make_config(engines=2, api_servers=1, shutdown_timeout=0):
    return SimpleNamespace(
        threaded_layout=ThreadedLayout(engines, api_servers, hash_threads=4),
        device_config=SimpleNamespace(device_type="cpu", device="cpu"),
        model_config=SimpleNamespace(max_model_len=100),
        cache_config=SimpleNamespace(num_gpu_blocks=7),
        parallel_config=SimpleNamespace(),
        scheduler_config=SimpleNamespace(stream_interval=1),
        shutdown_timeout=shutdown_timeout,
    )


def make_request(request_id, steps=1, tokens=(1, 2, 3), *, n=1, resumable=False):
    request = EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=list(tokens),
        mm_features=None,
        sampling_params=SamplingParams(
            max_tokens=steps, n=n, output_kind=RequestOutputKind.DELTA, detokenize=False
        ),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=resumable,
    )
    request.external_req_id = f"external-{request_id}"
    return request


@contextlib.contextmanager
def running_pool(monkeypatch, **kwargs):
    monkeypatch.setattr(engine_module, "ThreadedEngineCore", FakeEngineCore)
    monkeypatch.setattr(engine_module.torch_backports, "install", lambda engines: None)
    pool = EnginePool(make_config(**kwargs), None, log_stats=True)
    pool.start()
    try:
        yield pool
    finally:
        pool.shutdown(5)


class ApiServer:
    """What one API server has: its AsyncLLM. Create it on an event loop."""

    def __init__(self, pool, index=0, count=1):
        self.records = []
        llm = self.llm = object.__new__(ThreadedAsyncLLM)
        llm._closed, llm.output_handler, llm.log_requests = False, None, False
        llm.vllm_config, llm.log_stats = pool.vllm_config, True
        llm.renderer = SimpleNamespace(tokenizer=None, stat_mm_cache=lambda: None)
        llm.observability_config = SimpleNamespace(otlp_traces_endpoint=None)
        llm.logger_manager = SimpleNamespace(record=lambda **x: self.records.append(x))
        llm.engine_core = ThreadedEngineClient(pool, index, count)
        llm._run_output_handler()

    async def add(self, request, parent=None, index=0, collector=None):
        if collector is None:
            kind = request.sampling_params.output_kind
            collector = RequestOutputCollector(kind, request.request_id)
        await self.llm._add_request(request, None, parent, index, collector)
        return collector

    async def answer(self, collector):
        """The number of tokens and the reason why each answer ended."""
        tokens, reasons = 0, {}
        while True:
            output = await asyncio.wait_for(collector.get(), 10)
            for answer in output.outputs:
                tokens += len(answer.token_ids)
                if answer.finish_reason:
                    reasons[answer.index] = answer.finish_reason
            if output.finished:
                return tokens, reasons

    async def ask(self, *args, **kwargs):
        return await self.answer(await self.add(make_request(*args, **kwargs)))


async def until(condition, timeout=10):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        await asyncio.sleep(0.002)
