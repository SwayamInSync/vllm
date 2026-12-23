# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import asyncio
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from vllm import ft_config
from vllm.config.compilation import CUDAGraphMode
from vllm.connections import HTTPConnection
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine import async_inproc_client as aic
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.ft_sharded_frontend import ShardedOutputProcessor
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.executor.uniproc_executor import ModelThread
from vllm.v1.metrics.stats import IterationStats, PrefillStats
from vllm.v1.outputs import LogprobsLists
from vllm.v1.pool.late_interaction import get_late_interaction_engine_index
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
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
    pool._draining = False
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
        pool._drain_input(eng, block=True)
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
    pool._drain_input(eng, block=False)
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
        self.left = {}

    def has_requests(self):
        return bool(self.left)

    def finish_requests(self, request_ids, status):
        assert request_ids is None and status == RequestStatus.FINISHED_ABORTED
        aborted = [(request_id, owner) for request_id, (owner, _) in self.left.items()]
        self.left.clear()
        return aborted


class SteppingCore(FakeCore):
    def __init__(self, hasher):
        super().__init__(hasher)
        self.scheduler = FakeScheduler()

    def preprocess_add_request(self, request, req=None):
        if request.request_id.startswith("bad"):
            raise ValueError("cannot preprocess")
        return request, 0

    def add_request(self, request, wave):
        self.scheduler.left[request.request_id] = [
            request.client_index,
            request.sampling_params.max_tokens,
        ]

    def step_fn(self):
        time.sleep(0.005)
        outputs = {}
        for request_id, state in list(self.scheduler.left.items()):
            state[1] -= 1
            reason = None if state[1] else FinishReason.LENGTH
            if reason:
                del self.scheduler.left[request_id]
            out = outputs.setdefault(state[0], EngineCoreOutputs(outputs=[]))
            out.outputs.append(EngineCoreOutput(request_id, [1], finish_reason=reason))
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
def stepping_pool(pool):
    def bad_hash(request):
        raise RuntimeError("bad hash")

    pool._engines = [aic._Engine(0, SteppingCore(bad_hash))]
    pool._clients = {0: RecordingClient()}
    for name in ("_client_lock", "_route_lock", "_lifecycle_lock"):
        setattr(pool, name, threading.Lock())
    pool._req_engine, pool._req_owner, pool._owner_submitted = {}, {}, {0: 0}
    pool._started = pool._closed = pool._aborting = False
    pool.start()
    yield pool
    pool._closed = True
    pool._engines[0].thread.join(5)


def submit(pool, request_id, steps, num_tokens=4):
    request = make_request(request_id, num_tokens)
    request.sampling_params = SamplingParams(max_tokens=steps)
    pool.submit(request, 0)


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
def sharded_llm():
    llm = object.__new__(AsyncLLM)
    llm.engine_core = ShardClient()
    llm.output_processor = ShardedOutputProcessor(
        llm.engine_core,
        word_tokenizer(),
        log_stats=False,
        stream_interval=1,
        tracing_enabled=False,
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
