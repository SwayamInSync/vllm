# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from vllm import ft_config
from vllm.config.compilation import CUDAGraphMode
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine import async_inproc_client as aic
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.executor.uniproc_executor import ModelThread
from vllm.v1.pool.late_interaction import get_late_interaction_engine_index
from vllm.v1.request import Request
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
    pool._input_drain_max = 0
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


def test_hashing_error_reaches_the_step_thread(pool):
    def hasher(request):
        raise RuntimeError("bad hash")

    eng = make_engine(hasher)
    pool._enqueue_add(eng, make_request("r", 160))
    with pytest.raises(RuntimeError, match="bad hash"):
        drain_until(pool, eng, lambda: False, timeout=5)


@pytest.fixture(params=[False, True], ids=["least_loaded", "coordinated"])
def routing_pool(request, monkeypatch):
    monkeypatch.setattr(aic._InprocEnginePool, "start", lambda self: None)
    pool = object.__new__(aic._InprocEnginePool)
    pool._engines = [aic._Engine(i, FakeCore(None)) for i in range(2)]
    pool._engines[1].inflight = pool._engines[1].route_work = 100
    pool._route_lock = threading.Lock()
    pool.coordinated_routing = request.param
    pool._frontend_backlog_weight = pool._next_engine = 0
    pool._owner_submitted = {0: 0}
    pool._prehash_pool = None
    pool._req_engine, pool._req_owner = {}, {}
    pool._req_remaining_work, pool._req_prompt_work = {}, {}
    pool._req_enqueued, pool._req_prompt_accounted = set(), set()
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
    "args, engines, threads, shards",
    [
        (dict(), "1", "1", "0"),
        (dict(api_server_count=4), "1", "4", "0"),
        (dict(data_parallel_size=2), "2", "2", "2"),
        (dict(data_parallel_size=2, api_server_count=8), "2", "8", "2"),
    ],
)
def test_defaults_turn_everything_on(ft_env, args, engines, threads, shards):
    args = serve_args(**args)
    ft_config.configure_serving(args)
    env = ft_env()
    assert (env["INPROC_ENGINES"], env["API_THREADS"]) == (engines, threads)
    assert env["FRONTEND_SHARDS"] == shards
    for name in FT_NAMES[4:] + ["INPROC"]:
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


@pytest.mark.parametrize("engines,cache", [(1, "lru"), (2, "processor_only")])
def test_image_cache_mode_counts_inproc_engines(monkeypatch, engines, cache):
    monkeypatch.setenv("VLLM_FT_INPROC_ENGINES", str(engines))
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
