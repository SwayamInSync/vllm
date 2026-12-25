# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import asyncio
import gc
import os
import queue
import socket
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi import FastAPI
from prometheus_client import CollectorRegistry
from starlette.testclient import TestClient
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from vllm import ft_config
from vllm.compilation import decorators, kernel_launch
from vllm.compilation.decorators import support_torch_compile
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.connections import HTTPConnection
from vllm.device_allocator import cumem
from vllm.entrypoints.openai.api_server import build_app, create_server_socket
from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.entrypoints.openai.ft_threaded_api_server import _make_worker_sockets
from vllm.entrypoints.serve.instrumentator import metrics as http_metrics
from vllm.model_executor.parameter import BasevLLMParameter
from vllm.multimodal import MULTIMODAL_REGISTRY, ft_shared
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.processing import BaseMultiModalProcessor, TimingContext
from vllm.renderers import ft_encode_pool
from vllm.renderers.base import BaseRenderer
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import TokenizeParams
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.tokenizers import hf as hf_tokenizers
from vllm.tokenizers import maybe_make_thread_pool
from vllm.utils.async_utils import merge_async_iterators
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine import async_inproc_client as aic
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.engine.ft_sharded_frontend import ShardedOutputProcessor
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.executor.uniproc_executor import (
    AsyncOutputFuture,
    ModelThread,
    ModelThreadFuture,
)
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.stats import IterationStats, PrefillStats, SchedulerStats
from vllm.v1.outputs import AsyncModelRunnerOutput, LogprobsLists
from vllm.v1.pool.late_interaction import get_late_interaction_engine_index
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker import workspace
from vllm.v1.worker.gpu import cudagraph_utils as gu

BLOCK = 16


class FakeCore:
    def __init__(self, hasher):
        self.request_block_hasher = hasher
        self.log = []

    def preprocess_add_request(self, request, req=None):
        prebuilt = req is not None
        if req is None:
            req = Request.from_engine_core_request(request, self.request_block_hasher)
        self.log.append(("prebuilt" if prebuilt else "inline", request.request_id))
        return req, request.current_wave

    def add_request(self, req, wave):
        self.log.append(("add", req.request_id, len(req.block_hashes)))

    def abort_requests(self, ids):
        self.log.append(("abort", *ids))


def make_request(request_id, num_tokens, mm_features=None):
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=list(range(num_tokens)),
        mm_features=mm_features,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


@pytest.fixture
def pool():
    init_none_hash(sha256)
    pool = object.__new__(aic._InprocEnginePool)
    pool._prehash_min_tokens = 64
    pool._prehash_pool = ThreadPoolExecutor(4)
    pool._draining = pool._closed = False
    pool._route_lock = threading.Lock()
    pool._req_engine, pool._req_owner = {}, {}
    yield pool
    pool._prehash_pool.shutdown()


def make_engine(hasher=None):
    return aic._Engine(0, FakeCore(hasher or get_request_block_hasher(BLOCK, sha256)))


def drain_until(pool, eng, done, timeout=10):
    deadline = threading.Event()
    timer = threading.Timer(timeout, deadline.set)
    timer.start()
    while not done():
        assert not deadline.is_set(), eng.core.log
        pool._drain_input(eng, 0.05)
    timer.cancel()


def test_long_prompt_is_hashed_off_the_step_thread(pool):
    hash_threads = set()
    inner = get_request_block_hasher(BLOCK, sha256)

    def hasher(request):
        hash_threads.add(threading.get_ident())
        return inner(request)

    eng = make_engine(hasher)
    pool._enqueue_add(eng, make_request("long", 160))
    drain_until(pool, eng, lambda: len(eng.core.log) == 2)
    assert eng.core.log == [("prebuilt", "long"), ("add", "long", 10)]
    assert threading.get_ident() not in hash_threads
    assert not eng.hashing


def test_offloaded_hashes_match_inline_hashes(pool):
    eng = make_engine()
    request = make_request("r", 1000)
    pool._prehash(eng, request)
    _, (_, req) = eng.input_q.get_nowait()
    inline = Request.from_engine_core_request(request, eng.core.request_block_hasher)
    assert req.block_hashes == inline.block_hashes
    assert len(req.block_hashes) == 1000 // BLOCK


@pytest.mark.parametrize(
    "request_args", [("short", 63), ("mm", 160, [SimpleNamespace(identifier="x")])]
)
def test_short_and_multimodal_prompts_stay_inline(pool, request_args):
    eng = make_engine()
    pool._enqueue_add(eng, make_request(*request_args))
    assert eng.input_q.get_nowait()[0] == aic._ADD
    assert eng.input_q.empty()


def test_prefix_caching_off_stays_inline(pool):
    eng = make_engine()
    eng.core.request_block_hasher = None
    pool._enqueue_add(eng, make_request("r", 160))
    assert eng.input_q.get_nowait()[0] == aic._ADD


def test_messages_for_a_request_being_hashed_keep_their_order(pool):
    release = threading.Event()
    inner = get_request_block_hasher(BLOCK, sha256)

    def hasher(request):
        if request.request_id == "slow" and request.num_tokens == 160:
            assert release.wait(10)
        return inner(request)

    eng = make_engine(hasher)
    pool._enqueue_add(eng, make_request("slow", 160))
    eng.input_q.put((aic._ADD, make_request("slow", 32)))
    eng.input_q.put((aic._ABORT, ["slow", "other"]))
    pool._enqueue_add(eng, make_request("short", 16))
    pool._drain_input(eng, 0)
    assert eng.core.log == [
        ("abort", "other"),
        ("inline", "short"),
        ("add", "short", 1),
    ]
    eng.core.log.clear()
    release.set()
    drain_until(pool, eng, lambda: len(eng.core.log) == 5)
    assert eng.core.log == [
        ("prebuilt", "slow"),
        ("add", "slow", 10),
        ("inline", "slow"),
        ("add", "slow", 2),
        ("abort", "slow"),
    ]


class FakeScheduler:
    """Requests that each need a number of steps."""

    def __init__(self):
        self.left = {}  # request id: [owner, steps, started]
        self.paused = PauseState.UNPAUSED

    @property
    def pause_state(self):
        return self.paused

    def set_pause_state(self, state):
        self.paused = state

    def has_requests(self):
        if self.paused == PauseState.PAUSED_ALL:
            return False
        if self.paused == PauseState.PAUSED_NEW:
            return any(started for _, _, started in self.left.values())
        return bool(self.left)

    def finish_requests(self, request_ids, status):
        assert request_ids is None and status == RequestStatus.FINISHED_ABORTED
        aborted = [(request_id, state[0]) for request_id, state in self.left.items()]
        self.left.clear()
        return aborted


class SteppingCore(aic.InprocEngineCore):
    def __init__(self, hasher):
        self.request_block_hasher = hasher
        self.scheduler = FakeScheduler()
        self.batch_queue = None
        self._idle_state_callbacks = []
        self.step_threads, self.cache_resets, self.empty_steps = set(), 0, 0
        self.waiting_for_grammar = False

    def _reset_caches(self, reset_running_requests=True):
        self.cache_resets += 1

    def where(self, value):
        if value == "fail":
            raise ValueError("no")
        return threading.current_thread().name, value

    def preprocess_add_request(self, request, req=None):
        if request.request_id.startswith("bad"):
            raise ValueError("cannot preprocess")
        return request, 0

    def add_request(self, request, wave):
        self.scheduler.left[request.request_id] = [
            request.client_index,
            request.sampling_params.max_tokens,
            False,
        ]

    def step_fn(self):
        if self.waiting_for_grammar:
            self.empty_steps += 1
            return {}, False
        time.sleep(0.005)
        outputs = {}
        for request_id, state in list(self.scheduler.left.items()):
            if self.scheduler.paused != PauseState.UNPAUSED and not state[2]:
                continue
            state[2] = True
            state[1] -= 1
            reason = None if state[1] else FinishReason.LENGTH
            out = outputs.setdefault(
                state[0], EngineCoreOutputs(outputs=[], finished_requests=set())
            )
            out.outputs.append(EngineCoreOutput(request_id, [1], finish_reason=reason))
            if reason and request_id.startswith("session"):
                state[1] = 10**9  # waits for its next chunk
            elif reason:
                del self.scheduler.left[request_id]
                out.finished_requests.add(request_id)
        return outputs, True

    def post_step(self, model_executed):
        pass


class RecordingClient:
    def __init__(self):
        self.seen = queue.Queue()

    def _deliver(self, engine_index, item):
        assert not isinstance(item, BaseException), item
        for output in item.outputs:
            self.seen.put((output.request_id, output.finish_reason))

    def finished(self, count, timeout=10):
        done = {}
        deadline = time.monotonic() + timeout
        while len(done) < count:
            assert time.monotonic() < deadline, done
            request_id, reason = self.seen.get(timeout=timeout)
            if reason is not None:
                done[request_id] = reason
        return done


@pytest.fixture
def stepping_pool(pool, monkeypatch):
    def bad_hash(request):
        raise RuntimeError("bad hash")

    pool._engines = [aic._Engine(i, SteppingCore(bad_hash)) for i in range(2)]
    for eng in pool._engines:
        eng.core.finish_early = partial(pool._finish_early, eng)
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: None)
    pool._clients = {0: RecordingClient()}
    for name in ("_client_lock", "_route_lock", "_lifecycle_lock"):
        setattr(pool, name, threading.Lock())
    pool._req_engine, pool._req_owner, pool._owner_submitted = {}, {}, {0: 0}
    pool._started = pool._closed = pool._aborting = False
    pool.start()
    yield pool
    pool._closed = True
    for eng in pool._engines:
        eng.thread.join(5)


def submit(pool, request_id, steps, num_tokens=4):
    request = make_request(request_id, num_tokens)
    request.sampling_params = SamplingParams(max_tokens=steps)
    pool.submit(request, 0)
    return request


@pytest.mark.parametrize("num_tokens", [4, 160], ids=["inline", "hashed_elsewhere"])
def test_a_request_that_cannot_be_prepared_fails_alone(stepping_pool, num_tokens):
    submit(stepping_pool, "running", 40)
    submit(stepping_pool, "bad", 1, num_tokens)
    submit(stepping_pool, "later", 2)
    client = stepping_pool._clients[0]
    assert client.finished(3) == {
        "bad": FinishReason.ERROR,
        "later": FinishReason.LENGTH,
        "running": FinishReason.LENGTH,
    }
    assert not stepping_pool.engine_dead()
    assert not stepping_pool._req_owner and stepping_pool._engines[0].inflight == 0


def build_all_ahead(pool, eng):
    for _ in range(eng.input_q.qsize()):
        pool._build_ahead(eng)


def test_requests_are_built_ahead_and_admitted_in_order(pool):
    eng = make_engine()
    eng.core.reset = lambda: eng.core.log.append(("call",))
    for request_id in ("a", "b"):
        pool._enqueue_add(eng, make_request(request_id, 32))
    eng.input_q.put((aic._ABORT, ["a"]))
    eng.input_q.put((aic._CALL, (Future(), "reset", ())))
    pool._enqueue_add(eng, make_request("c", 32))
    build_all_ahead(pool, eng)
    # Nothing reached the scheduler, and what follows the call was not touched.
    assert eng.core.log == [("inline", "a"), ("inline", "b")]
    assert eng.input_q.qsize() == 1
    pool._drain_input(eng, 0)
    assert eng.core.log[2:] == [
        ("add", "a", 2),
        ("add", "b", 2),
        ("abort", "a"),
        ("call",),
        ("inline", "c"),
        ("add", "c", 2),
    ]
    assert not eng.backlog and eng.input_q.empty()


def test_a_chunk_built_ahead_waits_for_the_hashes_of_the_first_one(pool):
    release = threading.Event()
    inner = get_request_block_hasher(BLOCK, sha256)

    def hasher(request):
        if request.num_tokens == 160:
            assert release.wait(10)
        return inner(request)

    eng = make_engine(hasher)
    pool._enqueue_add(eng, make_request("slow", 160))
    eng.input_q.put((aic._ADD, make_request("slow", 32)))
    build_all_ahead(pool, eng)
    pool._drain_input(eng, 0)
    assert eng.core.log == [("inline", "slow")]
    release.set()
    drain_until(pool, eng, lambda: len(eng.core.log) == 4)
    assert eng.core.log[1:] == [
        ("prebuilt", "slow"),
        ("add", "slow", 10),
        ("add", "slow", 2),
    ]


def test_a_request_that_cannot_be_built_ahead_fails_alone(stepping_pool):
    stepping_pool._closed = True  # the test takes the place of the step thread
    for eng in stepping_pool._engines:
        eng.thread.join(5)
    stepping_pool._closed, eng = False, stepping_pool._engines[0]
    for request_id in ("bad", "good"):
        request = make_request(request_id, 4)
        request.client_index = 0
        eng.input_q.put((aic._ADD, request))
    build_all_ahead(stepping_pool, eng)
    assert stepping_pool._clients[0].seen.empty()
    stepping_pool._drain_input(eng, 0)
    assert stepping_pool._clients[0].seen.get_nowait() == ("bad", FinishReason.ERROR)
    assert list(eng.core.scheduler.left) == ["good"]


class FakeStepOutput(AsyncModelRunnerOutput):
    """The output of a step that the GPU finishes when it is asked again."""

    def __init__(self, event_name):
        self.queries, self.finished = 0, False
        setattr(self, event_name, SimpleNamespace(query=self.query))

    def query(self):
        self.queries += 1
        self.finished = self.queries == 3
        return self.finished

    def get_output(self):
        assert self.finished
        return "output"


@pytest.mark.parametrize("event_name", ["copy_event", "async_copy_ready_event"])
@pytest.mark.parametrize("model_thread", [False, True])
def test_the_step_thread_works_while_the_gpu_does(event_name, model_thread):
    output, worked = FakeStepOutput(event_name), []

    def work():
        assert not output.finished
        worked.append(output.queries)

    if model_thread:
        inner = Future()
        future = ModelThreadFuture(inner, True, work)
        threading.Timer(0.05, inner.set_result, [output]).start()
    else:
        future = AsyncOutputFuture(output, True, work)
    assert future.result() == "output"
    assert set(worked) == {1, 2} and output.queries == 3
    assert future.result() == "output" and output.queries == 3


def test_errors_of_a_step_and_of_the_work_beside_it_are_raised():
    inner = Future()
    inner.set_exception(ValueError("step"))
    with pytest.raises(ValueError, match="step"):
        ModelThreadFuture(inner, True, lambda: None).result()

    def broken():
        raise RuntimeError("work")

    with pytest.raises(RuntimeError, match="work"):
        AsyncOutputFuture(FakeStepOutput("copy_event"), True, broken).result()


def test_shutdown_without_timeout_aborts_running_requests(stepping_pool):
    submit(stepping_pool, "a", 100_000)
    submit(stepping_pool, "b", 100_000)
    client = stepping_pool._clients[0]
    assert client.seen.get(timeout=10)[1] is None
    start = time.monotonic()
    stepping_pool.drain(0)
    assert time.monotonic() - start < 2
    assert client.finished(2) == {"a": FinishReason.ABORT, "b": FinishReason.ABORT}


def test_shutdown_with_timeout_finishes_requests_and_refuses_new_ones(stepping_pool):
    submit(stepping_pool, "short", 60)
    submit(stepping_pool, "endless", 100_000)
    client = stepping_pool._clients[0]
    assert client.seen.get(timeout=10)[1] is None
    drain = threading.Thread(target=stepping_pool.drain, args=(1.5,))
    drain.start()
    while not stepping_pool._draining:
        assert drain.is_alive()
        time.sleep(0.001)
    submit(stepping_pool, "new", 1)
    drain.join(10)
    assert not drain.is_alive()
    assert client.finished(3) == {
        "new": FinishReason.ABORT,
        "short": FinishReason.LENGTH,
        "endless": FinishReason.ABORT,
    }


def client_of(pool):
    client = object.__new__(aic.AsyncInprocClient)
    client._pool, client.client_index = pool, 0
    return client


def test_admin_calls_run_on_the_step_thread_of_every_engine(stepping_pool):
    client = client_of(stepping_pool)
    futures = stepping_pool.call_all("where", 7)
    assert [f.result(5) for f in futures] == [
        ("ft-inproc-engine-0", 7),
        ("ft-inproc-engine-1", 7),
    ]
    result = asyncio.run(client.call_utility_async("where", 7))
    assert result == ("ft-inproc-engine-0", 7)
    for method, args in (("where", ("fail",)), ("missing", ())):
        with pytest.raises(Exception, match=f"Call to {method} method failed"):
            asyncio.run(client.call_utility_async(method, *args))
    assert not stepping_pool.engine_dead()


def test_api_threads_can_call_while_the_engines_start(stepping_pool, monkeypatch):
    stepping_pool._closed = True
    for eng in stepping_pool._engines:
        eng.thread.join(5)
    stepping_pool._closed = stepping_pool._started = False
    start = threading.Thread.start

    def slow_start(thread):
        if thread.name.startswith("ft-inproc-engine"):
            time.sleep(0.1)
        start(thread)

    with ThreadPoolExecutor(4) as api_threads:
        list(api_threads.map(time.sleep, [0.01] * 4))  # started before the patch
        monkeypatch.setattr(threading.Thread, "start", slow_start)
        calls = [api_threads.submit(stepping_pool.call_all, "where", 1) for _ in "1234"]
        assert all(f.result(5)[1] == 1 for call in calls for f in call.result(5))


def test_a_cancelled_admin_call_does_not_stop_the_engine(stepping_pool):
    future = Future()
    future.cancel()
    stepping_pool._engines[0].input_q.put((aic._CALL, (future, "where", (7,))))
    assert stepping_pool.call_all("where", 8)[0].result(5)[1] == 8


@pytest.mark.parametrize("mode", ["abort", "wait", "keep"])
def test_pause_and_resume(stepping_pool, mode):
    client, seen = client_of(stepping_pool), stepping_pool._clients[0]

    async def run():
        submit(stepping_pool, "running", 40)
        assert (await asyncio.to_thread(seen.seen.get, timeout=5))[1] is None
        await client.pause_scheduler_async(mode, True)
        assert await client.is_scheduler_paused_async()
        assert [e.core.cache_resets for e in stepping_pool._engines] == [1, 1]
        submit(stepping_pool, "new", 1)
        await asyncio.sleep(0.1)
        done = {}
        while not seen.seen.empty():
            request_id, reason = seen.seen.get()
            done[request_id] = reason
        assert "new" not in done
        await client.resume_scheduler_async()
        return done.get("running")

    reason = asyncio.run(run())
    if mode == "keep":
        assert reason is None
        assert seen.finished(2)["running"] == FinishReason.LENGTH
    else:
        expected = FinishReason.ABORT if mode == "abort" else FinishReason.LENGTH
        assert reason == expected
        assert seen.finished(1) == {"new": FinishReason.LENGTH}


def test_a_call_waits_for_prompts_that_are_still_being_hashed(pool):
    release, inner = threading.Event(), get_request_block_hasher(BLOCK, sha256)

    def hasher(request):
        assert request.num_tokens < 160 or release.wait(10)
        return inner(request)

    eng = make_engine(hasher)
    eng.core.pause = lambda: eng.core.log.append("pause")
    pool._enqueue_add(eng, make_request("long", 160))
    eng.input_q.put((aic._CALL, (Future(), "pause", ())))
    pool._enqueue_add(eng, make_request("long 2", 176))
    eng.input_q.put((aic._CALL, (Future(), "pause", ())))
    pool._enqueue_add(eng, make_request("short", 16))
    threading.Timer(0.1, release.set).start()
    drain_until(pool, eng, lambda: ("add", "short", 1) in eng.core.log)
    done = [x if x == "pause" else x[1] for x in eng.core.log if x[0] in ("add", "p")]
    assert done == ["long", "pause", "long 2", "pause", "short"]


def test_a_cancelled_call_still_reaches_every_engine(stepping_pool):
    busy = stepping_pool._engines[1].core
    in_step, step = threading.Event(), busy.step_fn

    def long_step():
        in_step.set()
        time.sleep(0.3)
        return step()

    busy.step_fn = long_step
    request = make_request("a", 4)
    request.data_parallel_rank = 1
    request.sampling_params = SamplingParams(max_tokens=100)
    stepping_pool.submit(request, 0)
    assert in_step.wait(5)

    async def run():
        call = client_of(stepping_pool).pause_scheduler_async("abort", True)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(call, 0.05)
        await asyncio.sleep(0.5)

    asyncio.run(run())
    paused = [eng.core.is_scheduler_paused() for eng in stepping_pool._engines]
    assert paused == [True, True]


def test_a_chunk_sent_after_one_that_failed_is_answered(stepping_pool):
    first = make_request("session", 160)  # its hash raises
    first.resumable = True
    stepping_pool.submit(first, 0)
    submit(stepping_pool, "session", 1)
    client = stepping_pool._clients[0]
    reasons = [client.seen.get(timeout=5)[1] for _ in range(2)]
    assert reasons == [FinishReason.ERROR, FinishReason.LENGTH]
    assert not stepping_pool.engine_dead()


def test_admin_calls_fail_when_their_engine_stops(stepping_pool):
    stepping_pool._deliver_error = lambda exc: None
    submit(stepping_pool, "endless", 100_000)
    assert stepping_pool._clients[0].seen.get(timeout=10)[1] is None
    waiting = stepping_pool.call_all("pause_scheduler", "wait")

    def broken_step():
        raise RuntimeError("engine failure")

    stepping_pool._engines[0].core.step_fn = broken_step
    with pytest.raises(EngineDeadError):
        waiting[0].result(5)
    with pytest.raises(EngineDeadError):
        stepping_pool.call_all("where", 1)[0].result(5)


def test_calls_that_were_not_started_fail_as_well(pool):
    eng, futures = make_engine(), [Future(), Future()]
    eng.backlog.append((aic._CALL, (futures[0], "is_sleeping", ())))
    eng.input_q.put((aic._CALL, (futures[1], "is_sleeping", ())))
    pool._fail_calls(eng)
    assert all(isinstance(f.exception(0), EngineDeadError) for f in futures)


def test_requests_that_cannot_run_yet_do_not_spin_the_step_thread(stepping_pool):
    core = stepping_pool._engines[0].core
    core.waiting_for_grammar = True
    submit(stepping_pool, "a", 1)
    time.sleep(0.3)
    assert 0 < core.empty_steps <= 320
    core.waiting_for_grammar = False
    assert stepping_pool._clients[0].finished(1) == {"a": FinishReason.LENGTH}


def test_a_streaming_input_session_keeps_its_engine(stepping_pool):
    request = make_request("session", 4)
    request.resumable, prompt = True, request.prompt_token_ids
    stepping_pool._engines[0].inflight = 5
    stepping_pool.submit(request, 0)
    assert request.prompt_token_ids == prompt
    assert request.prompt_token_ids is not prompt  # both sides extend it
    assert stepping_pool._clients[0].finished(1) == {"session": FinishReason.LENGTH}
    stepping_pool._engines[1].inflight = 100
    assert stepping_pool.request_engine(0, "session") == 1
    assert stepping_pool._engines[1].inflight == 100


def test_engine_config_reaches_every_frontend():
    def config(max_model_len, num_gpu_blocks):
        return SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=max_model_len),
            cache_config=SimpleNamespace(num_gpu_blocks=num_gpu_blocks),
        )

    pool = object.__new__(aic._InprocEnginePool)
    pool._engines = [
        SimpleNamespace(core=SimpleNamespace(vllm_config=config(length, blocks)))
        for length, blocks in ((300, 20), (256, 17))
    ]
    frontend = config(8192, None)
    pool.sync_config(frontend)
    assert frontend == config(256, 37)


@pytest.fixture
def two_gpus(monkeypatch):
    def select(index):
        for module, name in (
            (torch.cuda, "current_device"),
            (torch.accelerator, "current_device_index"),
        ):
            monkeypatch.setattr(module, name, lambda: index)

    return select


def test_engines_have_their_own_workspace(two_gpus, monkeypatch):
    monkeypatch.setattr(workspace, "_managers", {})
    managers = []
    for index in range(2):
        two_gpus(index)
        workspace.init_workspace_manager(torch.device(f"cuda:{index}"))
        managers.append(workspace.current_workspace_manager())
        workspace.lock_workspace()
    assert [m._device.index for m in managers] == [0, 1]
    for index in range(2):
        two_gpus(index)
        assert workspace.current_workspace_manager() is managers[index]
    workspace.reset_workspace_manager()
    assert workspace._managers == {0: managers[0]}


def test_sleep_leaves_the_other_gpu_alone(two_gpus, monkeypatch):
    unmapped = []
    monkeypatch.setattr(cumem, "unmap_and_release", unmapped.append)
    monkeypatch.setattr(cumem, "create_and_map", unmapped.remove)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    allocator = cumem.CuMemAllocator()
    handles = [(index, 1024, 100 + index, 0) for index in range(2)]
    for handle in handles:
        allocator._python_malloc_callback(handle)
    two_gpus(1)
    assert allocator.get_current_usage() == 1024
    allocator.sleep(offload_tags=())
    assert unmapped == [handles[1]]
    allocator.wake_up()
    assert unmapped == []
    del allocator.pointer_to_data[101]
    allocator.sleep(offload_tags=())  # one GPU: the calling thread does not matter
    assert unmapped == [handles[0]]


@pytest.fixture
def routing_pool(monkeypatch):
    monkeypatch.setattr(aic._InprocEnginePool, "start", lambda self: None)
    pool = object.__new__(aic._InprocEnginePool)
    pool._engines = [aic._Engine(i, FakeCore(None)) for i in range(2)]
    pool._engines[1].inflight = 100
    pool._route_lock = threading.Lock()
    pool._owner_submitted = {0: 0}
    pool._prehash_pool = None
    pool._req_engine, pool._req_owner = {}, {}
    return pool


@pytest.mark.parametrize("rank,engine", [(None, 0), (0, 0), (1, 1)])
def test_request_can_choose_its_engine(routing_pool, rank, engine):
    request = make_request("a", 4)
    request.data_parallel_rank = rank
    assert routing_pool.pick_engine(request) == engine
    routing_pool.submit(request, 0)
    assert routing_pool.request_engine(0, "a") == engine


def http_requests(pool, *prompts, scope_type="http"):
    """Send requests with so many prompts at once, each prompt in its own task."""

    async def send(name, index):
        await asyncio.sleep(0)
        request = make_request(f"{name}-{index}", 4)
        engine = pool.pick_engine(request)
        pool.submit(request, 0, engine)
        return engine

    async def app(scope, receive, reply):
        name, count = scope["name"], scope["prompts"]
        scope["engines"] = await asyncio.gather(*(send(name, i) for i in range(count)))

    async def run():
        scopes = [
            {"type": scope_type, "name": f"{scope_type}{i}", "prompts": count}
            for i, count in enumerate(prompts)
        ]
        served = aic.SpreadPrompts(app)
        await asyncio.gather(*(served(scope, None, None) for scope in scopes))
        return [scope["engines"] for scope in scopes]

    return asyncio.run(run())


def test_the_prompts_of_a_request_are_divided_over_the_engines(routing_pool):
    # Engine 1 is far busier, so the load alone would send everything to engine 0.
    engines = http_requests(routing_pool, 64, 7, 1, 1)
    assert engines == [[0, 1] * 32, [0, 1] * 3 + [0], [0], [0]]


def test_requests_start_on_the_less_loaded_engine(routing_pool):
    routing_pool._engines[0].inflight = 150
    assert http_requests(routing_pool, 3, 1) == [[1, 0, 1], [1]]
    # Outside of an HTTP request every prompt goes by the load.
    routing_pool._engines[0].inflight = 200
    assert http_requests(routing_pool, 3, scope_type="websocket") == [[1, 1, 1]]


def test_a_chosen_engine_does_not_change_the_division(routing_pool):
    async def run():
        aic._last_engine.set([])
        chosen = make_request("chosen", 4)
        chosen.data_parallel_rank = 1
        plain = make_request("plain", 4)
        return [routing_pool.pick_engine(q) for q in (plain, chosen, chosen, plain)]

    assert asyncio.run(run()) == [0, 1, 1, 1]


@pytest.mark.parametrize("engines", ["1", "2"])
def test_the_api_divides_prompts_only_between_several_engines(monkeypatch, engines):
    monkeypatch.setenv("VLLM_FT_INPROC_ENGINES", engines)
    args = make_arg_parser(argparse.ArgumentParser()).parse_args([])
    app = build_app(args, ("generate",))
    classes = [middleware.cls for middleware in app.user_middleware]
    assert (aic.SpreadPrompts in classes) == (engines == "2")


def test_late_interaction_requests_share_an_engine(routing_pool):
    params = SimpleNamespace(mode="score_doc", query_key="query")
    request = make_request("a", 4)
    request.pooling_params = SimpleNamespace(late_interaction_params=params)
    want = get_late_interaction_engine_index(request.pooling_params, 2)
    assert want == 1  # the busier engine, so load alone would not pick it
    assert routing_pool.pick_engine(request) == want


@pytest.mark.parametrize(
    "inproc,rank,ok",
    [(2, 1, True), (2, 2, False), (None, 0, True), (None, 1, False)],
)
def test_rank_is_checked_against_the_engines_in_this_process(inproc, rank, ok):
    processor = object.__new__(InputProcessor)
    processor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1, data_parallel_size_local=1, local_engines_only=False
        )
    )
    processor.num_inproc_engines = inproc
    processor._validate_params = processor._validate_lora = lambda *args: None

    class Reached(Exception):
        pass

    class Prompt(dict):
        def __contains__(self, key):
            raise Reached

    error = Reached if ok else ValueError
    with pytest.raises(error):
        processor.process_inputs(
            "a", Prompt(), SamplingParams(), ("generate",), data_parallel_rank=rank
        )


def test_graphs_are_captured_on_the_engines_own_stream(monkeypatch):
    # torch's default capture stream belongs to the first GPU that captured,
    # which breaks the second engine of the process.
    seen = []

    def graph(graph, pool, stream=None):
        seen.append(stream)
        return nullcontext()

    offloader = SimpleNamespace(
        sync_prev_onload=lambda: None, join_after_forward=lambda: None
    )
    monkeypatch.setattr(gu.torch.cuda, "graph", graph)
    monkeypatch.setattr(gu.torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(gu, "graph_capture", lambda device: nullcontext())
    monkeypatch.setattr(gu, "is_global_first_rank", lambda: False)
    monkeypatch.setattr(gu, "get_offloader", lambda: offloader)
    monkeypatch.setattr(gu, "current_stream", lambda: "own stream")
    manager = object.__new__(gu.CudaGraphManager)
    manager.device, manager.pool, manager.graphs = "cuda:1", None, {}
    desc = gu.BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1
    )
    manager._capture_descs = {CUDAGraphMode.FULL: [desc]}
    manager.capture(lambda desc: (lambda mode: None, None))
    assert seen == ["own stream"]


def test_model_thread_runs_calls_in_order_and_reports_errors(monkeypatch):
    monkeypatch.setenv("VLLM_FT_MODEL_THREAD_POLL_MS", "5")
    thread = ModelThread("model")
    order = []

    def call(i):
        order.append(i)
        if i == 3:
            raise ValueError(i)
        return threading.current_thread().name

    futures = []
    for i in range(6):
        futures.append(thread.submit(call, i))
        if i % 2:
            time.sleep(0.02)  # longer than the polling window
    assert [f.result(10) for f in futures if f is not futures[3]] == ["model"] * 5
    with pytest.raises(ValueError):
        futures[3].result(10)
    assert order == list(range(6))
    thread.shutdown()
    assert not thread._thread.is_alive()


FT_NAMES = [
    "INPROC",
    "INPROC_ENGINES",
    "API_THREADS",
    "FRONTEND_SHARDS",
    "THREADED_OUTPUT",
    "OUTPUT_THREADS",
    "TOKENIZER_THREADLOCAL",
    "IMMORTALIZE",
    "MODEL_THREAD",
]


@pytest.fixture
def ft_env(monkeypatch):
    for name in FT_NAMES:
        monkeypatch.setenv(f"VLLM_FT_{name}", "")
    monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: False, raising=False)
    return lambda: {name: os.environ[f"VLLM_FT_{name}"] for name in FT_NAMES}


def serve_args(**kwargs):
    base = dict(data_parallel_size=1, api_server_count=None, disable_log_stats=True)
    return argparse.Namespace(**{**base, **kwargs})


@pytest.mark.parametrize(
    "args, engines, threads, shards, pool",
    [
        (dict(), "1", "1", "0", "1"),
        (dict(api_server_count=4), "1", "4", "0", "0"),
        (dict(data_parallel_size=2), "2", "2", "2", "0"),
        (dict(data_parallel_size=2, api_server_count=1), "2", "1", "2", "1"),
        (dict(data_parallel_size=2, api_server_count=8), "2", "8", "2", "0"),
    ],
)
def test_defaults_turn_everything_on(ft_env, args, engines, threads, shards, pool):
    args = serve_args(**args)
    ft_config.configure_serving(args)
    env = ft_env()
    assert (env["INPROC_ENGINES"], env["API_THREADS"]) == (engines, threads)
    assert env["FRONTEND_SHARDS"] == shards
    assert env["THREADED_OUTPUT"] == pool
    assert 1 <= int(env["OUTPUT_THREADS"]) <= 8
    for name in FT_NAMES[6:] + ["INPROC"]:
        assert env[name] == "1", name
    assert (args.data_parallel_size, args.api_server_count) == (1, 1)


def test_one_torch_profiler_for_the_whole_process(ft_env, monkeypatch):
    monkeypatch.setenv("VLLM_FT_PROFILE_PROCESS_WIDE", "")
    for profiler, expected in ((None, ""), ("cuda", ""), ("torch", "1")):
        monkeypatch.setenv("VLLM_FT_INPROC", "")
        config = SimpleNamespace(profiler=profiler, ignore_frontend=False)
        ft_config.configure_serving(serve_args(profiler_config=config))
        assert os.environ["VLLM_FT_PROFILE_PROCESS_WIDE"] == expected


def test_statistics_stay_on_with_several_api_threads(ft_env):
    args = serve_args(data_parallel_size=2, disable_log_stats=False)
    ft_config.configure_serving(args)
    assert not args.disable_log_stats


def test_explicit_values_win(ft_env, monkeypatch):
    monkeypatch.setenv("VLLM_FT_INPROC_ENGINES", "2")
    monkeypatch.setenv("VLLM_FT_MODEL_THREAD", "0")
    ft_config.configure_serving(serve_args())
    env = ft_env()
    assert (env["INPROC_ENGINES"], env["API_THREADS"]) == ("2", "2")
    assert env["MODEL_THREAD"] == "0"


@pytest.mark.parametrize(
    "args",
    [
        dict(tensor_parallel_size=2),
        dict(headless=True),
        dict(data_parallel_rank=0),
        dict(distributed_executor_backend="mp"),
        dict(enable_elastic_ep=True),
        dict(enable_expert_parallel=True),
        dict(data_parallel_backend="ray"),
        dict(enable_dbo=True),
        dict(kv_transfer_config={"kv_connector": "NixlConnector"}),
        dict(ec_transfer_config={"ec_connector": "x"}),
        dict(kv_offloading_size=4.0),
        dict(numa_bind=True),
        dict(profiler_config=SimpleNamespace(profiler="torch", ignore_frontend=True)),
    ],
)
def test_unsupported_layouts_keep_processes(ft_env, args):
    args = serve_args(data_parallel_size=2, **args)
    ft_config.configure_serving(args)
    assert set(ft_env().values()) == {""}
    assert args.data_parallel_size == 2


def test_no_change_when_disabled_or_gil_on(ft_env, monkeypatch):
    monkeypatch.setenv("VLLM_FT_INPROC", "0")
    args = serve_args(data_parallel_size=2)
    ft_config.configure_serving(args)
    assert args.data_parallel_size == 2
    monkeypatch.setenv("VLLM_FT_INPROC", "1")
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: True, raising=False)
    ft_config.configure_serving(args)
    assert args.data_parallel_size == 2


def test_speculation_keeps_the_model_on_the_step_thread(ft_env):
    ft_config.configure_serving(serve_args(speculative_config={"method": "ngram"}))
    assert ft_env()["MODEL_THREAD"] == "0"


@pytest.mark.parametrize("inproc,cache", [("0", "lru"), ("1", "processor_only")])
def test_image_cache_is_not_mirrored_in_one_process(monkeypatch, inproc, cache):
    monkeypatch.setenv("VLLM_FT_INPROC", inproc)
    monkeypatch.setattr(
        MULTIMODAL_REGISTRY, "supports_multimodal_inputs", lambda config: True
    )
    mm = SimpleNamespace(mm_processor_cache_gb=4, mm_processor_cache_type="lru")
    parallel = SimpleNamespace(
        _api_process_count=1, data_parallel_size=1, data_parallel_external_lb=False
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(get_multimodal_config=lambda: mm),
        parallel_config=parallel,
    )
    assert MULTIMODAL_REGISTRY._get_cache_type(config) == cache


def word_tokenizer():
    vocab = {f"w{i}": i for i in range(50)}
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="w0"))
    )


def run_output_batches(monkeypatch, threaded):
    """Forty mixed requests over five steps; everything the processor reports."""
    monkeypatch.setenv("VLLM_FT_THREADED_OUTPUT", "1" if threaded else "0")
    monkeypatch.setenv("VLLM_FT_OUTPUT_THREADS", "4")
    monkeypatch.setenv("VLLM_FT_OUTPUT_MIN_BATCH", "2")
    processor = OutputProcessor(word_tokenizer(), log_stats=True)
    delta, final = RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY
    steps, with_logprobs, with_stop = {}, set(), set()
    for i in range(40):
        params = [
            SamplingParams(max_tokens=5, output_kind=delta),
            SamplingParams(max_tokens=5, output_kind=delta, logprobs=2),
            SamplingParams(max_tokens=1, output_kind=final),
            SamplingParams(max_tokens=5, output_kind=delta, stop=["w7"]),
            SamplingParams(max_tokens=5, output_kind=delta, n=2, seed=0),
        ][i % 5]
        request = make_request(f"r{i}", 8)
        request.external_req_id = f"ext-{i}"
        request.sampling_params = params
        parent = ParentRequest(request) if params.n > 1 else None
        for index in range(params.n):
            child = request
            if parent is not None:
                child = copy(request)
                child.request_id, child.sampling_params = parent.get_child_info(index)
            processor.add_request(child, None, parent, index)
            steps[child.request_id] = params.max_tokens
            if params.logprobs:
                with_logprobs.add(child.request_id)
            if params.stop:
                with_stop.add(child.request_id)

    seen = []
    for step in range(5):
        batch = []
        for k, (request_id, length) in enumerate(steps.items()):
            if request_id not in processor.request_states:
                continue
            stop_here = request_id in with_stop and step == 2
            token = 7 if stop_here else (3 * k + 2 * step) % 50
            logprobs = LogprobsLists(
                np.array([[token, token, 1, 2]]),
                np.array([[-0.5, -0.5, -1.0, -2.0]]),
                np.array([1]),
            )
            batch.append(
                EngineCoreOutput(
                    request_id=request_id,
                    new_token_ids=[token],
                    new_logprobs=logprobs if request_id in with_logprobs else None,
                    finish_reason=FinishReason.LENGTH if step + 1 == length else None,
                    prefill_stats=PrefillStats(num_cached_tokens=k + 1)
                    if step == 0
                    else None,
                    routed_experts=np.full((1, 2, 1), k * 10 + step),
                )
            )
        stats = IterationStats()
        result = processor.process_outputs(batch, 1.0, stats)
        for output in result.request_outputs:
            experts = [o.routed_experts for o in output.outputs]
            seen.append(
                (
                    output.request_id,
                    output.finished,
                    output.num_cached_tokens,
                    [
                        (o.index, o.text, o.token_ids, o.logprobs)
                        for o in output.outputs
                    ],
                    [(o.finish_reason, o.stop_reason) for o in output.outputs],
                    [None if e is None else e.tolist() for e in experts],
                )
            )
        seen.append((result.reqs_to_abort, sorted(processor.request_states)))
        seen.append((stats.num_generation_tokens, len(stats.finished_requests)))
        seen.append((len(stats.time_to_first_tokens_iter), stats.prompt_token_stats))
    return seen


def test_threaded_output_reports_the_same_as_serial(monkeypatch):
    serial = run_output_batches(monkeypatch, threaded=False)
    threaded = run_output_batches(monkeypatch, threaded=True)
    outputs = [x for x in serial if len(x) == 6]
    assert any(cached for _, _, cached, *_ in outputs)
    assert any(completions[0][3] for *_, completions, _, _ in outputs)
    assert any(reasons[0][1] == "w7" for *_, reasons, _ in outputs)
    assert any(experts[0] for *_, experts in outputs)
    for expected, got in zip(serial, threaded, strict=True):
        assert repr(expected) == repr(got)


@pytest.mark.parametrize("model_thread", ["0", "1"])
def test_grammar_mask_survives_the_next_step(monkeypatch, model_thread):
    monkeypatch.setenv("VLLM_FT_MODEL_THREAD", model_thread)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(distributed_executor_backend=None),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        model_config=SimpleNamespace(skip_tokenizer_init=True),
        structured_outputs_config=SimpleNamespace(enable_in_reasoning=False),
        speculative_config=None,
    )
    manager = StructuredOutputManager(config)
    manager.backend = SimpleNamespace(
        allocate_token_bitmask=lambda n: torch.zeros((n, 2), dtype=torch.int32)
    )

    def step(value):
        grammar = SimpleNamespace(
            fill_bitmask=lambda mask, index: mask[index].fill_(value),
            is_terminated=lambda: False,
        )
        request = SimpleNamespace(
            structured_output_request=SimpleNamespace(grammar=grammar)
        )
        return manager.grammar_bitmask({"r": request}, ["r"], {})

    first = step(1)
    second = step(2)
    assert second.tolist() == [[2, 2]]
    # Stock reads the mask before the next step, so it can share the buffer.
    assert first.tolist() == ([[1, 1]] if model_thread == "1" else [[2, 2]])


def test_every_event_loop_has_its_own_http_session():
    connection = HTTPConnection()

    async def sessions():
        first, second = [await connection.get_async_client() for _ in range(2)]
        await first.close()
        return first, second

    loops = [asyncio.new_event_loop() for _ in range(2)]
    pairs = [loop.run_until_complete(sessions()) for loop in loops]
    assert all(first is second for first, second in pairs)
    assert pairs[0][0] is not pairs[1][0]
    for loop in loops:
        loop.close()
    asyncio.run(sessions())
    assert len(connection._async_clients) == 1


class ShardClient:
    """Two engines that answer only what a test puts in their queues."""

    def __init__(self):
        self.queues = [queue.Queue(), queue.Queue()]
        self.engine_of = {}
        self.aborted = []

    def get_request_engine(self, request_id):
        return self.engine_of.get(request_id)

    def pick_engine(self, request):
        return len(self.engine_of) % 2

    async def add_request_async(self, request, engine_index=None):
        self.engine_of[request.request_id] = engine_index

    async def abort_requests_async(self, request_ids):
        self.aborted += request_ids

    def abort_requests_threadsafe(self, request_ids):
        self.aborted += request_ids

    def get_output_blocking(self, index, timeout=None):
        try:
            return self.queues[index].get(timeout=0.01)
        except queue.Empty:
            return None

    def shutdown(self, timeout=None):
        pass


@pytest.fixture
def sharded_llm(request):
    stats = getattr(request, "param", False)
    llm = object.__new__(AsyncLLM)
    llm.engine_core = ShardClient()
    llm.output_processor = ShardedOutputProcessor(
        llm.engine_core,
        word_tokenizer(),
        log_stats=stats,
        stream_interval=1,
        tracing_enabled=stats,
        num_shards=2,
    )
    llm._ft_sharded, llm.log_requests, llm.output_handler = True, False, None
    llm.test_loop = asyncio.new_event_loop()
    yield llm
    llm.output_processor.shutdown()
    llm.test_loop.close()


async def add_two_answers(llm, request_id, output_kind=RequestOutputKind.DELTA):
    request = make_request(request_id, 4)
    request.external_req_id = f"ext-{request_id}"
    request.sampling_params = SamplingParams(n=2, output_kind=output_kind)
    collector = RequestOutputCollector(output_kind, request_id)
    parent = ParentRequest(request)
    for index in range(2):
        child = copy(request)
        child.request_id, child.sampling_params = parent.get_child_info(index)
        await llm._add_request(child, None, parent, index, collector)
    return collector


@pytest.mark.parametrize("request_id,internal", [("p", True), ("ext-p", False)])
def test_abort_reaches_all_answers_on_all_engines(sharded_llm, request_id, internal):
    async def run():
        await add_two_answers(sharded_llm, "p")
        await add_two_answers(sharded_llm, "other")
        assert sharded_llm.engine_core.engine_of["0_p"] == 0
        assert sharded_llm.engine_core.engine_of["1_p"] == 1
        await sharded_llm.abort(request_id, internal=internal)

    sharded_llm.test_loop.run_until_complete(run())
    processor = sharded_llm.output_processor
    assert sorted(sharded_llm.engine_core.aborted) == ["0_p", "1_p"]
    left = {r for shard in processor.shards for r in shard.request_states}
    assert left == {"0_other", "1_other"} == set(processor._req_shard)


@pytest.mark.parametrize(
    "kind", [RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY]
)
def test_answers_that_end_together_all_arrive(sharded_llm, monkeypatch, kind):
    collector = sharded_llm.test_loop.run_until_complete(
        add_two_answers(sharded_llm, "p", kind)
    )
    queued = []
    put = RequestOutputCollector.put

    def slow_first_put(self, output):
        if output.outputs[0].index == 0 and not output.finished:
            time.sleep(0.2)  # the other thread finishes the request meanwhile
        queued.append((output.finished, [o.finish_reason for o in output.outputs]))
        put(self, output)

    monkeypatch.setattr(RequestOutputCollector, "put", slow_first_put)
    sharded_llm.output_processor.start()
    for index in range(2):
        last = EngineCoreOutput(f"{index}_p", [5], finish_reason=FinishReason.LENGTH)
        sharded_llm.engine_core.queues[index].put(EngineCoreOutputs(outputs=[last]))
        time.sleep(0.05)
    deadline = time.monotonic() + 5
    while sharded_llm.output_processor.has_unfinished_requests():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    if kind == RequestOutputKind.DELTA:
        assert queued == [(False, ["length"]), (True, ["length"])]
    else:
        assert queued == [(True, ["length", "length"])]
    assert collector.get_nowait().finished
    assert not sharded_llm.output_processor.parent_requests


def test_output_threads_deliver_what_is_queued_before_they_stop(sharded_llm):
    sharded_llm.test_loop.run_until_complete(add_two_answers(sharded_llm, "p"))
    processor = sharded_llm.output_processor
    for index in range(2):
        for token in range(200):
            reason = FinishReason.LENGTH if token == 199 else None
            output = EngineCoreOutput(f"{index}_p", [5], finish_reason=reason)
            batch = EngineCoreOutputs(outputs=[output])
            sharded_llm.engine_core.queues[index].put(batch)
    errors = []
    processor.start(error_cb=errors.append)
    processor.shutdown()
    assert not errors and not processor.has_unfinished_requests()


@pytest.mark.parametrize("sharded_llm", [True], indirect=True)
def test_output_threads_record_statistics_and_traces(sharded_llm, monkeypatch):
    spans, records = [], []
    monkeypatch.setattr(
        "vllm.v1.engine.output_processor.instrument_manual",
        lambda **kwargs: spans.append(kwargs["span_name"]),
    )
    sharded_llm.test_loop.run_until_complete(add_two_answers(sharded_llm, "p"))
    processor = sharded_llm.output_processor
    processor.start(record=lambda outputs, stats: records.append((outputs, stats)))
    for index in range(2):
        last = EngineCoreOutput(f"{index}_p", [5], finish_reason=FinishReason.LENGTH)
        batch = EngineCoreOutputs(outputs=[last], scheduler_stats=SchedulerStats())
        sharded_llm.engine_core.queues[index].put(batch)
    processor.shutdown()
    assert spans == ["llm_request"] * 2
    assert sum(stats.num_generation_tokens for _, stats in records) == 2
    assert all(outputs.scheduler_stats is not None for outputs, _ in records)


def test_api_threads_share_one_set_of_loggers(monkeypatch):
    built, recorded = [], []

    class Prometheus(PrometheusStatLogger):
        def __init__(self, vllm_config, engine_indexes):
            built.append(engine_indexes)

        def record(self, *args, engine_idx, **kwargs):
            recorded.append((threading.current_thread().name, engine_idx))
            if engine_idx == 0:
                raise ValueError("a logger that fails")

        def log_engine_initialized(self):
            pass

    monkeypatch.setattr("vllm.v1.metrics.loggers.PrometheusStatLogger", Prometheus)
    factory = aic.InprocEnginePoolFactory(expected_clients=4)
    make = partial(
        factory.stat_loggers,
        vllm_config=None,
        engine_idxs=[0, 1],
        enable_default_loggers=False,
    )
    with ThreadPoolExecutor(4) as threads:
        loggers = {id(f.result()) for f in [threads.submit(make) for _ in range(4)]}
    assert len(loggers) == 1 and built == [[0, 1]]
    for engine_idx in (0, 1):
        make().record(None, None, engine_idx=engine_idx)
    make().log()
    factory.shutdown()
    deadline = time.monotonic() + 5
    while any(t.name == "ft-stats" for t in threading.enumerate()):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert recorded == [("ft-stats", 0), ("ft-stats", 1)]


def test_http_requests_of_every_api_thread_are_counted(monkeypatch):
    registry = CollectorRegistry()
    monkeypatch.setattr(http_metrics, "get_prometheus_registry", lambda: registry)
    clients = []
    for _ in range(2):
        app = FastAPI()
        app.get("/x")(lambda: {})
        http_metrics.attach_router(app)
        clients.append(TestClient(app))
    for client, count in zip(clients, (3, 5)):
        for _ in range(count):
            client.get("/x")
    labels = {"handler": "/x", "method": "GET", "status": "2xx"}
    assert registry.get_sample_value("http_requests_total", labels) == 8
    assert clients[0].get("/metrics").text == clients[1].get("/metrics").text
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", "x")
    first, second = [http_metrics._get_http_metrics(CollectorRegistry()) for _ in "12"]
    assert first is second


def test_the_port_stays_closed_until_the_api_servers_listen():
    listener = create_server_socket(("127.0.0.1", 0))
    sockets = _make_worker_sockets(listener, 2)
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(listener.getsockname(), 1)
    sockets[1].listen()
    socket.create_connection(listener.getsockname(), 1).close()
    for sock in (listener, *sockets):
        sock.close()


def test_output_threads_copy_the_tokenizer_before_the_first_batch(monkeypatch):
    monkeypatch.setenv("VLLM_FT_TOKENIZER_THREADLOCAL", "1")
    monkeypatch.setenv("VLLM_FT_THREADED_OUTPUT", "1")
    monkeypatch.setenv("VLLM_FT_OUTPUT_THREADS", "3")
    tokenizer = word_tokenizer()
    maybe_make_thread_pool(tokenizer, 1)
    copied_by = []
    deepcopy = hf_tokenizers.copy.deepcopy

    def record(x):
        copied_by.append(threading.get_ident())
        return deepcopy(x)

    monkeypatch.setattr(hf_tokenizers.copy, "deepcopy", record)
    processor = OutputProcessor(tokenizer, log_stats=False)
    processor.prepare_threads()
    processor._ft_pool.shutdown()
    # Each by the thread that uses it: another thread's copy is about 5% slower.
    assert len(set(copied_by)) == 3


@pytest.fixture
def text_renderers(monkeypatch):
    """The renderers of two API servers, whose prompts two threads tokenize."""
    monkeypatch.setenv("VLLM_FT_ENCODE_THREADS", "2")
    monkeypatch.setenv("VLLM_FT_TOKENIZER_THREADLOCAL", "1")
    monkeypatch.setattr(ft_encode_pool, "_encode_pool", None)
    monkeypatch.setattr(BaseRenderer, "__init__", bare_renderer)
    model = SimpleNamespace(
        tokenizer="words",
        tokenizer_revision=None,
        tokenizer_mode="auto",
        runner_type="generate",
        trust_remote_code=False,
        enable_prompt_embeds=False,
        renderer_num_workers=1,
        hf_config=SimpleNamespace(),
    )
    # API servers that start together each load a tokenizer of their own.
    tokenizers = [word_tokenizer(), word_tokenizer()]
    for tokenizer in tokenizers:
        tokenizer.backend_tokenizer.pre_tokenizer = WhitespaceSplit()
    return [HfRenderer(SimpleNamespace(model_config=model), x) for x in tokenizers]


def bare_renderer(self, config, tokenizer):
    self.model_config = config.model_config
    self.tokenizer = tokenizer
    self._executor = ThreadPoolExecutor(1)
    self._async_tokenizer = self._encode_pool = None


def encode(renderer, prompt, limit=None):
    params = TokenizeParams(max_total_tokens=100, truncate_prompt_tokens=limit)
    return renderer._tokenize_prompt_async({"prompt": prompt}, params)


def test_a_prompt_is_ready_before_the_ones_it_came_with(text_renderers, monkeypatch):
    renderer = text_renderers[0]
    release = threading.Event()
    call = type(renderer.tokenizer).__call__

    def slow_prompt(self, prompt, **kwargs):
        if prompt == "w9 w9":
            release.wait(10)
        return call(self, prompt, **kwargs)

    monkeypatch.setattr(type(renderer.tokenizer), "__call__", slow_prompt)

    async def run():
        slow = asyncio.ensure_future(encode(renderer, "w9 w9"))
        others = asyncio.gather(*(encode(renderer, f"w{i}") for i in range(1, 5)))
        try:
            done = await asyncio.wait_for(others, 5)
            assert not slow.done()
        finally:
            release.set()
        return [x["prompt_token_ids"] for x in [*done, await slow]]

    assert asyncio.run(run()) == [[1], [2], [3], [4], [9, 9]]


def test_api_servers_share_the_tokenizer_copies_of_the_pool(
    text_renderers, monkeypatch
):
    pool = ft_encode_pool.get_encode_pool()
    copies = []
    deepcopy = hf_tokenizers.copy.deepcopy
    monkeypatch.setattr(
        hf_tokenizers.copy, "deepcopy", lambda x: copies.append(x) or deepcopy(x)
    )
    prompt = " ".join(f"w{i}" for i in range(50))
    wrong = []

    async def run(renderer, limits):
        for _ in range(100):
            results = await asyncio.gather(
                *(encode(renderer, prompt, limit) for limit in limits)
            )
            sizes = [len(x["prompt_token_ids"]) for x in results]
            wrong.extend(x for x in zip(sizes, limits) if x[0] != x[1])

    threads = [
        threading.Thread(
            target=lambda r=r, k=k: asyncio.run(run(r, (k, k + 7, k + 20)))
        )
        for r, k in zip(text_renderers, (3, 5))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not wrong
    # One set, made at start-up, for both API servers.
    assert text_renderers[0]._encode_tokenizer is text_renderers[1]._encode_tokenizer
    assert len(pool._tokenizers) == 1
    assert not copies


@pytest.mark.parametrize(
    "cpus, api_threads, encode, mm",
    [(4, 1, 1, 1), (4, 2, 2, 2), (20, 2, 5, 5), (88, 1, 16, 8), (88, 12, 16, 12)],
)
def test_defaults_of_the_shared_threads(
    ft_env, monkeypatch, cpus, api_threads, encode, mm
):
    monkeypatch.setenv("VLLM_FT_ENCODE_THREADS", "")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(cpus)))
    monkeypatch.setenv("VLLM_FT_MM_THREADS", "")
    ft_config.configure_serving(serve_args(api_server_count=api_threads))
    assert os.environ["VLLM_FT_ENCODE_THREADS"] == str(encode)
    assert os.environ["VLLM_FT_MM_THREADS"] == str(mm)


GIB = 1 << 30


class ValueProcessor(BaseMultiModalProcessor):
    """Images are numbers; preparing number n gives a tensor of four n's."""

    def __init__(self, cache, while_preparing=lambda items: None):
        self.cache = cache
        self.while_preparing = while_preparing
        self.info = SimpleNamespace(
            model_id="m", parse_mm_data=lambda data, validate: data
        )

    def _get_hf_mm_data(self, mm_items):
        return {}, {}

    def _apply_hf_processor_main(self, prompt, mm_items, **kwargs):
        self.while_preparing(mm_items["image"])
        rows = [torch.full((4,), float(n)) for n in mm_items["image"]]
        return [], {"pixels": torch.stack(rows)} if rows else {}, True

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return {"pixels": MultiModalFieldConfig.batched("image")}

    def _get_prompt_updates(self, *args):
        raise NotImplementedError

    def _get_mm_prompt_updates(self, mm_items, hf_processor_mm_kwargs, mm_kwargs):
        return {"image": [[] for _ in mm_items["image"]]}

    def prepare(self, *numbers):
        inputs = SimpleNamespace(
            prompt="",
            mm_data_items={"image": list(numbers)},
            hf_processor_mm_kwargs={},
            tokenization_kwargs={},
            get_mm_hashes=lambda model_id: {"image": [f"h{n}" for n in numbers]},
        )
        timing = TimingContext(enabled=False)
        _, info, _ = self._cached_apply_hf_processor(inputs, timing)
        return [int(x["pixels"].data[0]) for x in info.kwargs["image"]]


def image_config(items, model="m"):
    """A model whose cache has room for so many prepared images, of 16 bytes."""
    mm_config = SimpleNamespace(mm_processor_cache_gb=(16 * items + 8) / GIB)
    names = "revision tokenizer tokenizer_revision tokenizer_mode trust_remote_code"
    return SimpleNamespace(
        model=model,
        **dict.fromkeys(names.split()),
        max_model_len=100,
        dtype=torch.float16,
        hf_overrides={},
        get_multimodal_config=lambda: mm_config,
    )


def test_an_image_evicted_while_another_is_prepared_is_still_used():
    cache = ft_shared.ThreadSafeProcessorCache(image_config(items=2))
    ValueProcessor(cache).prepare(1)

    def other_request(items):
        ValueProcessor(cache).prepare(7, 8)
        assert not cache.is_cached_item("h1")

    assert ValueProcessor(cache, other_request).prepare(1, 2) == [1, 2]


def test_an_image_is_not_evicted_between_finding_and_taking_it(monkeypatch):
    cache = ft_shared.ThreadSafeProcessorCache(image_config(items=2))
    ValueProcessor(cache).prepare(1)
    is_cached = cache.is_cached
    other = threading.Thread(target=ValueProcessor(cache).prepare, args=(7, 8))

    def other_request_comes(hashes):
        found = is_cached(hashes)
        monkeypatch.setattr(cache, "is_cached", is_cached)
        other.start()
        other.join(0.3)
        return found

    monkeypatch.setattr(cache, "is_cached", other_request_comes)
    assert ValueProcessor(cache).prepare(1, 2) == [1, 2]
    other.join()


def test_many_threads_use_one_small_image_cache():
    cache = ft_shared.ThreadSafeProcessorCache(image_config(items=3))
    processor = ValueProcessor(cache, lambda items: time.sleep(0))

    def run(seed):
        rng = np.random.default_rng(seed)
        requests = [rng.choice(9, 2, replace=False).tolist() for _ in range(400)]
        return [(x, y) for x in requests if (y := processor.prepare(*x)) != x]

    with ThreadPoolExecutor(8) as threads:
        wrong = [x for result in threads.map(run, range(8)) for x in result]
    assert not wrong
    assert len(cache._cache) <= 3
    assert set(cache._cache.order) == set(cache._cache.cache)
    assert cache.make_stats().total == 8 * 400 * 2


def test_an_image_larger_than_the_cache_does_not_block_the_next_ones(monkeypatch):
    cache = ft_shared.ThreadSafeProcessorCache(image_config(items=2))
    processor = ValueProcessor(cache)
    with monkeypatch.context() as patch, pytest.raises(ValueError, match="too large"):
        patch.setattr(cache._cache, "getsizeof", lambda value: 1000)
        processor.prepare(1)
    with ThreadPoolExecutor(1) as thread:
        later = thread.submit(lambda: [processor.prepare(n) for n in range(2, 7)])
        try:
            assert later.result(timeout=10) == [[2], [3], [4], [5], [6]]
        finally:
            cache._cache._LRUCache__order.pop("h1", None)  # ends an endless eviction


@pytest.mark.parametrize("shared", [True, False])
def test_a_shared_processor_is_warmed_up_once(monkeypatch, shared):
    monkeypatch.setenv("VLLM_FT_INPROC", "1")
    monkeypatch.setenv("VLLM_FT_MM_THREADS", "0")
    warmed = []
    monkeypatch.setattr(
        BaseRenderer, "_warmup_mm_processor", lambda _, x, log_prefix: warmed.append(x)
    )
    monkeypatch.setattr(BaseRenderer, "__abstractmethods__", frozenset())
    processors = [ValueProcessor(None) for _ in range(1 if shared else 3)]
    for i in range(3):
        renderer = object.__new__(BaseRenderer)
        renderer.mm_processor = processors[i % len(processors)]
        renderer._readonly_mm_processor = renderer._mm_cache_stats = None
        renderer.render_chat = lambda *args: None
        renderer.warmup(None)
    assert warmed == processors


def test_api_servers_share_one_image_processor(monkeypatch):
    monkeypatch.setattr(ft_shared, "_executor", None)
    monkeypatch.setattr(ft_shared, "_processors", {})
    monkeypatch.setenv("VLLM_FT_API_THREADS", "4")
    monkeypatch.setenv("VLLM_FT_MM_THREADS", "2")
    monkeypatch.setenv("VLLM_FT_INPROC", "0")
    assert ft_shared.get_mm_executor() is None
    monkeypatch.setenv("VLLM_FT_INPROC", "1")
    threads = ft_shared.get_mm_executor()
    assert threads is ft_shared.get_mm_executor()

    def share(config):
        return ft_shared.share_processor(
            config, word_tokenizer(), lambda _, cache: ValueProcessor(cache)
        )

    first, second = share(image_config(3)), share(image_config(3))
    # Equal settings of another API server; the config objects differ.
    assert first is second
    assert share(image_config(3, model="other")) is not first
    one = image_config(3).get_multimodal_config().mm_processor_cache_gb * GIB
    assert first.cache._cache.capacity == 4 * one


async def numbers(n, error=None):
    for i in range(n):
        await asyncio.sleep(0)
        yield i
    if error:
        raise error


async def merged(*iterators):
    return [x async for x in merge_async_iterators(*iterators)]


def test_a_request_with_several_prompts_leaves_no_garbage():
    async def requests():
        assert await merged(numbers(2), numbers(1))  # what is only created once
        gc.collect()
        gc.disable()
        try:
            for _ in range(20):
                items = await merged(numbers(3), numbers(0), numbers(2))
                assert sorted(items) == [(0, 0), (0, 1), (0, 2), (2, 0), (2, 1)]
            return gc.collect()
        finally:
            gc.enable()

    assert asyncio.run(requests()) < 20  # less than one object per request


def test_an_error_of_one_prompt_ends_the_request():
    async def request():
        other = numbers(1000)
        with pytest.raises(ValueError, match="bad prompt"):
            await merged(other, numbers(1, ValueError("bad prompt")))
        with pytest.raises(StopAsyncIteration):  # it was closed early
            await other.__anext__()

    asyncio.run(request())


class _Launcher:
    def __init__(self):
        self.launched = []

    def _launch_kernel(self, function, x, y, z, warps, shared, types, args, stream):
        self.launched.append(args)


class _OnGpu(torch.Tensor):
    is_cuda = True


def test_kernels_are_launched_with_addresses():
    launcher = pytest.importorskip("torch._inductor.runtime.static_triton_launcher")
    kernel_launch.pass_addresses_to_static_launcher()
    kernel_launch.pass_addresses_to_static_launcher()  # once is enough
    kernel = object.__new__(launcher.StaticallyLaunchedCudaKernel)
    kernel.__dict__.update(
        C_impl=_Launcher(),
        function=1,
        num_warps=4,
        shared=0,
        arg_tys="OOOlf",
        has_global_scratch=True,
        has_profile_scratch=False,
    )
    on_host = torch.ones(8)
    on_gpu = torch.ones(8).as_subclass(_OnGpu)
    kernel.run(1, 1, 1, 0, on_gpu, on_gpu[2:], on_host, 7, 0.5)
    (args,) = kernel.C_impl.launched
    assert args[:2] == (on_gpu.data_ptr(), on_gpu.data_ptr() + 8)
    assert args[2] is on_host
    assert args[3:] == (7, 0.5, None)


class _Scaled(torch.Tensor):
    """Overrides a torch function, as quantized tensors do."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        out = super().__torch_function__(func, types, args, kwargs or {})
        return out * 10 if func is torch.nn.functional.linear else out


class _Linear(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight
        self.checked = []

    def forward(self, x):
        self.checked.append(torch._C._is_torch_function_enabled())
        return torch.nn.functional.linear(x, self.weight)


def _vllm_parameter(data):
    return torch.nn.Parameter.__new__(BasevLLMParameter, data, requires_grad=False)


@pytest.mark.parametrize(
    "weight, checks",
    [
        (lambda d: torch.nn.Parameter(d, requires_grad=False), False),
        (_vllm_parameter, False),
        (lambda d: torch.nn.Parameter(d.as_subclass(_Scaled), False), True),
        (lambda d: torch.nn.Parameter(d.as_subclass(_OnGpu), False), True),
    ],
)
def test_only_plain_parameters_skip_the_torch_function_checks(weight, checks):
    model = _Linear(weight(torch.eye(4)))
    x = torch.arange(4.0)
    expected = model(x)
    for _ in range(2):
        with kernel_launch.skip_torch_function_checks(model):
            assert torch.equal(model(x), expected)
    assert model.checked == [True, checks, checks]
    assert torch._C._is_torch_function_enabled()


def _compilable_linear():
    class Model(_Linear):
        def __init__(self):
            super().__init__(_vllm_parameter(torch.eye(4)))

        def forward(self, x: torch.Tensor):
            return super().forward(x)

    return support_torch_compile(dynamic_arg_dims={"x": 0})(Model)


def _config(mode):
    return SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=mode,
            cudagraph_mode=CUDAGraphMode.NONE,
            use_inductor_graph_partition=False,
        )
    )


def test_models_skip_the_checks_compiled_and_in_eager_mode():
    eager = _compilable_linear()(vllm_config=_config(CompilationMode.NONE))
    eager(torch.ones(4))
    assert eager.checked == [False]

    compiled = _compilable_linear()(vllm_config=_config(CompilationMode.NONE))
    compiled.do_not_compile = False
    compiled.aot_compiled_fn = type(compiled).forward
    compiled(torch.ones(4))
    assert compiled.checked == [False]


def test_compiled_models_pass_addresses_to_the_launcher(monkeypatch):
    class Installed(Exception):
        pass

    def install():
        raise Installed

    monkeypatch.setattr(decorators, "pass_addresses_to_static_launcher", install)
    with pytest.raises(Installed):
        _compilable_linear()(vllm_config=_config(CompilationMode.VLLM_COMPILE))


def test_engines_that_share_a_model_class_run_their_own_compiled_code():
    class Model(TorchCompileWithNoGuardsWrapper):
        def __init__(self, compiled):
            self._compiled_bytecode = compiled.__code__
            self.layerwise_nvtx_tracing_enabled = False
            self.vllm_config = SimpleNamespace(
                compilation_config=SimpleNamespace(mode=None)
            )

        def forward(self, wait, *, scale=1):
            return "not compiled"

    def first(self, wait, *, scale=1):
        wait()
        return "first", scale

    def second(self, wait, *, scale=1):
        wait()
        return "second", scale

    original = Model.forward.__code__
    models = [Model(first), Model(second)]
    entered, leave = threading.Barrier(3), [threading.Event(), threading.Event()]

    def wait(i):
        entered.wait(10)
        leave[i].wait(10)

    with ThreadPoolExecutor(2) as pool:
        running = [pool.submit(m, partial(wait, i)) for i, m in enumerate(models)]
        entered.wait(10)  # both engines are inside their compiled code
        assert Model.forward.__code__ is original
        for event, result in zip(leave, running):
            event.set()
            result.result(10)
        assert [r.result() for r in running] == [("first", 1), ("second", 1)]
    assert Model.forward.__code__ is original
