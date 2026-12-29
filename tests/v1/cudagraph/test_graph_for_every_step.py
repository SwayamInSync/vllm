# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which steps get a recorded graph if no option about graphs is set."""

import contextlib
import json
from types import SimpleNamespace

import pytest

from vllm.compilation import cuda_graph
from vllm.config import CUDAGraphMode
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.worker.gpu import cudagraph_utils
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers


@pytest.fixture
def make_config(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "hidden_size": 64,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "vocab_size": 128,
                "max_position_embeddings": 16384,
            }
        )
    )

    def make(
        max_num_batched_tokens=8192,
        max_num_seqs=1024,
        max_model_len=None,
        **compilation,
    ):
        return EngineArgs(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            max_num_seqs=min(max_num_seqs, max_num_batched_tokens),
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            compilation_config=compilation,
        ).create_engine_config()

    return make


@pytest.mark.parametrize("max_tokens", [256, 512, 700, 2048, 8192, 16384])
def test_sizes_reach_the_largest_step_with_little_padding(make_config, max_tokens):
    config = make_config(max_tokens).compilation_config
    sizes = config.cudagraph_capture_sizes
    assert config.max_cudagraph_capture_size == sizes[-1] <= max_tokens
    assert max_tokens - sizes[-1] < max(16, sizes[-1] // 8)
    small = make_config(max_tokens, cudagraph_for_every_step=False).compilation_config
    assert [s for s in sizes if s <= 512] == small.cudagraph_capture_sizes
    for smaller, larger in zip(sizes, sizes[1:]):
        if smaller >= 512:
            assert larger - smaller <= smaller // 8
    assert len(sizes) <= 51 + 8 * 5


@pytest.mark.parametrize(
    "options",
    [
        {"cudagraph_mode": "FULL_AND_PIECEWISE"},
        {"cudagraph_capture_sizes": [1, 2, 512]},
        {"max_cudagraph_capture_size": 512},
    ],
)
def test_options_about_graphs_keep_their_meaning(make_config, options):
    config = make_config(**options).compilation_config
    assert not config.cudagraph_for_every_step
    assert config.max_cudagraph_capture_size == 512
    mode = config.resolve_cudagraph_mode_and_sizes(
        AttentionCGSupport.ALWAYS, None, prefer_full=True
    )
    assert mode == CUDAGraphMode.FULL_AND_PIECEWISE


@pytest.mark.parametrize(
    "support, prefer_full, mode",
    [
        (AttentionCGSupport.ALWAYS, True, CUDAGraphMode.FULL),
        (AttentionCGSupport.ALWAYS, False, CUDAGraphMode.FULL_AND_PIECEWISE),
        (AttentionCGSupport.UNIFORM_BATCH, True, CUDAGraphMode.FULL_AND_PIECEWISE),
        (AttentionCGSupport.NEVER, True, CUDAGraphMode.PIECEWISE),
    ],
)
def test_whole_steps_are_recorded_where_attention_allows_it(
    make_config, support, prefer_full, mode
):
    config = make_config().compilation_config
    config.set_splitting_ops_for_v1(all2all_backend="naive")
    found = config.resolve_cudagraph_mode_and_sizes(
        support, "backend", prefer_full=prefer_full
    )
    assert found == mode


def test_the_launch_and_the_gpu_are_timed_apart(monkeypatch):
    clock = SimpleNamespace(now=0.0, gpu_done=0.0)

    def run_step(launch_ms, gpu_ms):
        clock.gpu_done = max(clock.gpu_done, clock.now) + gpu_ms
        clock.now += launch_ms

    def synchronize():
        clock.now = max(clock.now, clock.gpu_done)

    monkeypatch.setattr(cuda_graph.torch.accelerator, "synchronize", synchronize)
    monkeypatch.setattr(cuda_graph.time, "perf_counter", lambda: clock.now)
    assert cuda_graph.launch_time(lambda: run_step(10, 25)) == 10
    assert cuda_graph.replay_time(lambda: run_step(1, 14)) == 14


def test_no_graph_is_larger_than_all_requests_together(make_config):
    """A dummy step of such a size would need contexts beyond the model's limit."""
    config = make_config(8192, max_num_seqs=3, max_model_len=1000).compilation_config
    assert 2700 < config.max_cudagraph_capture_size <= 3000


@pytest.mark.parametrize("num_reqs, num_tokens", [(3, 3), (5, 64), (7, 700)])
def test_dummy_requests_have_about_the_same_length(num_reqs, num_tokens):
    buffers = InputBuffers(max_num_reqs=8, max_num_tokens=1024, device="cpu")
    batch = InputBatch.make_dummy(num_reqs, num_tokens, buffers)
    lengths = batch.num_scheduled_tokens
    assert lengths.sum() == num_tokens and lengths.max() - lengths.min() <= 1
    assert batch.seq_lens.tolist() == lengths.tolist()
    ends = buffers.query_start_loc[1:].tolist()
    assert ends[:num_reqs] == lengths.cumsum().tolist()
    assert ends[num_reqs:] == [num_tokens] * (8 - num_reqs)


def groups_of_one(monkeypatch):
    monkeypatch.setattr(
        cuda_graph, "get_world_group", lambda: SimpleNamespace(world_size=1)
    )


@pytest.mark.parametrize("limit", [0, 576, 640, 1000, 1024, 5000, 8191, 8192, 10**9])
def test_the_largest_useful_size_is_found_quickly(make_config, monkeypatch, limit):
    groups_of_one(monkeypatch)
    config = make_config()
    sizes = config.compilation_config.cudagraph_capture_sizes
    tried = []

    def measure(num_tokens):
        tried.append(num_tokens)
        return 1.0, 0.9 if num_tokens <= limit else 1.1

    cuda_graph.keep_useful_capture_sizes(config, measure)
    kept = config.compilation_config.cudagraph_capture_sizes
    assert kept == [s for s in sizes if s <= max(limit, 512)]
    assert config.compilation_config.max_cudagraph_capture_size == kept[-1]
    # A large model pays for one try, and no size is tried that is far too large.
    assert tried[0] == 576 and len(tried) <= 9 and len(set(tried)) == len(tried)
    assert len(tried) == 1 or limit > 0
    assert max(tried) <= max(576, 3 * limit)


def test_one_rank_is_enough_to_drop_a_size(make_config, monkeypatch):
    """The ranks of a model must run a step in the same way, whatever each measures."""
    config = make_config()
    votes = []

    def all_reduce(vote, op, group):
        votes.append((group, int(vote)))
        vote.fill_(int(vote) and len(votes) < 3)

    group = SimpleNamespace(world_size=2, cpu_group="cpu")
    monkeypatch.setattr(cuda_graph, "get_world_group", lambda: group)
    monkeypatch.setattr("torch.distributed.all_reduce", all_reduce)
    cuda_graph.keep_useful_capture_sizes(config, lambda num_tokens: (1.0, 0.9))
    # 576, then two sizes more; the other rank refuses from there on.
    assert votes and all(vote == ("cpu", 1) for vote in votes)
    assert config.compilation_config.max_cudagraph_capture_size == 704


@pytest.mark.parametrize("launch_ms", [0.1, 1, 10, 100])
def test_no_graph_where_the_gpu_is_the_limit(make_config, monkeypatch, launch_ms):
    """The GPU needs 0.01 ms for each token, a launch always takes the same time."""
    groups_of_one(monkeypatch)
    group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(cudagraph_utils, "get_pp_group", lambda: group)
    monkeypatch.setattr(
        cudagraph_utils, "graph_capture", lambda device: contextlib.nullcontext()
    )
    monkeypatch.setattr(cudagraph_utils, "is_global_first_rank", lambda: False)
    platform = SimpleNamespace(get_global_graph_pool=lambda: None)
    monkeypatch.setattr(cudagraph_utils, "current_platform", platform)
    tokens, recorded = [0], []
    monkeypatch.setattr(cudagraph_utils, "launch_time", lambda run: launch_ms)
    monkeypatch.setattr(cudagraph_utils, "replay_time", lambda run: 0.01 * tokens[0])
    config = make_config(2048)
    sizes = config.compilation_config.cudagraph_capture_sizes
    manager = cudagraph_utils.CudaGraphManager(
        config, "cuda", CUDAGraphMode.PIECEWISE, decode_query_len=1
    )

    def create_forward_fn(desc):
        def run(mode):
            tokens[0] = desc.num_tokens
            if mode == CUDAGraphMode.PIECEWISE:
                recorded.append(desc.num_tokens)

        return run, None

    manager.capture(create_forward_fn)
    # Steps of up to 512 tokens always have a graph.
    expected = max(s for s in sizes if s <= 512 or 0.01 * s < launch_ms)
    for num_tokens in (1, 500, 512, 513, 900, 1000, 1500, 2048):
        desc = manager.dispatch(1, num_tokens, None)
        assert (desc.cg_mode == CUDAGraphMode.NONE) == (num_tokens > expected)
        assert desc.num_tokens >= num_tokens
    # Only what is useful is recorded for good, the largest first.
    assert recorded[-len(sizes) :][-1] == sizes[0]
    kept = [s for s in sizes if s <= expected]
    assert recorded[-len(kept) :] == kept[::-1]


@pytest.mark.parametrize("option", [None, True])
@pytest.mark.parametrize("what", ["experts", "drafts"])
def test_not_for_experts_and_draft_models(make_config, monkeypatch, option, what):
    config = make_config()
    config.compilation_config.cudagraph_mode = None
    config.compilation_config.cudagraph_capture_sizes = None
    config.compilation_config.max_cudagraph_capture_size = None
    config.compilation_config.cudagraph_for_every_step = option
    if what == "experts":
        monkeypatch.setattr(type(config.model_config), "is_moe", True)
    else:
        config.speculative_config = SimpleNamespace()
    if option:
        with pytest.raises(ValueError, match="cudagraph_for_every_step"):
            config._set_cudagraph_for_every_step()
    else:
        config._set_cudagraph_for_every_step()
        assert config.compilation_config.cudagraph_for_every_step is False
