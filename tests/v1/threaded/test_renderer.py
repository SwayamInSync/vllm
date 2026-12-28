# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One renderer prepares the prompts of all API servers."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE, Unigram, WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from vllm.config.threaded import ThreadedLayout
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.cache import SharedProcessorCache
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.processing import BaseMultiModalProcessor, TimingContext
from vllm.renderers import base as renderer_module
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import TokenizeParams
from vllm.tokenizers.detokenizer_utils import convert_ids_list_to_tokens
from vllm.tokenizers.hf import (
    _copy_for_one_thread,
    copy_with_own_vocabulary,
    get_cached_tokenizer,
    maybe_make_thread_pool,
)

GIB = 1 << 30


def word_tokenizer(model=None):
    vocab = {f"w{i}": i for i in range(50)}
    backend = Tokenizer(model or WordLevel(vocab, unk_token="w0"))
    backend.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


@pytest.fixture
def renderer(monkeypatch):
    """With four threads for all prompts."""
    monkeypatch.setattr(
        renderer_module.mm_registry, "supports_multimodal_inputs", lambda config: False
    )
    model = SimpleNamespace(
        renderer_num_workers=1,
        enable_prompt_embeds=False,
        hf_config=SimpleNamespace(),
    )
    config = SimpleNamespace(
        model_config=model,
        parallel_config=SimpleNamespace(_api_process_rank=0),
        threaded_layout=ThreadedLayout(1, 2, tokenizer_threads=4),
    )
    return HfRenderer(config, get_cached_tokenizer(word_tokenizer()))


def tokenize(renderer, *prompts, limit=None, max_tokens=100):
    params = TokenizeParams(max_total_tokens=max_tokens, truncate_prompt_tokens=limit)
    return renderer.tokenize_prompts_async([{"prompt": p} for p in prompts], params)


def slow_down(monkeypatch, renderer, words, wait):
    encode = type(renderer.tokenizer).encode

    def slow_encode(self, prompt, **kwargs):
        if prompt.startswith(words):
            wait()
        return encode(self, prompt, **kwargs)

    monkeypatch.setattr(type(renderer.tokenizer), "encode", slow_encode)


def test_a_prompt_does_not_wait_for_a_slow_one(renderer, monkeypatch):
    release = threading.Event()
    slow_down(monkeypatch, renderer, "w9", lambda: release.wait(10))

    async def run():
        slow = asyncio.ensure_future(tokenize(renderer, "w9 w9"))
        await asyncio.sleep(0.01)
        done = await asyncio.wait_for(tokenize(renderer, "w1", "w2", "w3"), 5)
        assert not slow.done()
        release.set()
        return [x["prompt_token_ids"] for x in [*done, *await slow]]

    assert asyncio.run(run()) == [[1], [2], [3], [9, 9]]


def test_a_request_with_many_prompts_lets_others_through(renderer, monkeypatch):
    slow_down(monkeypatch, renderer, "w9", lambda: time.sleep(0.01))

    async def run():
        many = asyncio.ensure_future(tokenize(renderer, *["w9"] * 400))  # takes 1 s
        await asyncio.sleep(0.05)
        start = time.monotonic()
        await tokenize(renderer, "w1")
        assert time.monotonic() - start < 0.2 and not many.done()
        assert len(await many) == 400

    asyncio.run(run())


def test_a_refused_prompt_ends_the_work_on_its_request(renderer, monkeypatch):
    calls = []
    slow_down(monkeypatch, renderer, "w9", lambda: calls.append(time.sleep(0.01)))

    async def run():
        prompts = ["w9", "w1 " * 30, *["w9"] * 200]
        with pytest.raises(VLLMValidationError):
            await tokenize(renderer, *prompts, max_tokens=10)
        await asyncio.sleep(0.2)
        assert len(calls) < 20

    asyncio.run(run())


def test_requests_keep_their_own_limits(renderer):
    """Two API servers, each with an event loop, send prompts to be cut."""
    prompt = " ".join(f"w{i}" for i in range(50))

    async def run(limits):
        for _ in range(100):
            results = await asyncio.gather(
                *(tokenize(renderer, prompt, limit=limit) for limit in limits)
            )
            assert [len(x["prompt_token_ids"]) for (x,) in results] == limits

    with ThreadPoolExecutor(2) as servers:
        for job in [
            servers.submit(asyncio.run, run([*range(start, 49, 7)])) for start in (3, 5)
        ]:
            job.result()


def bpe():
    tokens = ["w", "0", "1", "2", " ", "w0", "w1", "<e>"]
    return BPE({t: i for i, t in enumerate(tokens)}, [("w", "0"), ("w", "1")])


@pytest.mark.parametrize(
    "model", [None, bpe(), Unigram([("w", -1.0), ("w1", -2.0), ("1", -3.0)], unk_id=0)]
)
def test_a_copy_for_a_thread_has_its_own_settings(model):
    original = word_tokenizer(model)
    original.add_special_tokens({"eos_token": "<eos>"})
    original.add_tokens(["w1w1"])
    original = get_cached_tokenizer(original)
    copy = _copy_for_one_thread(original)
    text = "w1 w0 w1w1 w1 <eos>"
    ids = original(text).input_ids
    assert copy(text).input_ids == ids and copy.decode(ids) == original.decode(ids)
    assert len(copy(text, truncation=True, max_length=2).input_ids) == 2
    assert original._tokenizer.truncation is None
    assert copy.get_vocab() == original.get_vocab()


def test_an_output_thread_shares_no_vocabulary():
    pool = get_cached_tokenizer(word_tokenizer())
    maybe_make_thread_pool(pool, 2)
    light, own = _copy_for_one_thread(pool.original), copy_with_own_vocabulary(pool)
    assert own.encode("w1 w0") == pool.encode("w1 w0") and own.decode([3]) == "w3"
    pool._tokenizer.model.unk_token = "w5"
    assert light._tokenizer.model.unk_token == "w5"
    assert own._tokenizer.model.unk_token == "w0"
    assert copy_with_own_vocabulary(own) is not own
    assert copy_with_own_vocabulary(None) is None


def test_the_text_of_a_token_is_decoded_once():
    calls = []

    class Counting(PreTrainedTokenizerFast):
        def decode(self, ids, **kwargs):
            calls.append(ids)
            return super().decode(ids, **kwargs) if ids != [7] else None

    tokenizer = Counting(tokenizer_object=word_tokenizer()._tokenizer)
    for _ in range(3):
        texts = convert_ids_list_to_tokens(tokenizer, [3, 7, 3, 5])
        assert texts == ["w3", "", "w3", "w5"]
    assert calls == [[3], [7], [5]]
    # Another tokenizer has its own texts.
    assert convert_ids_list_to_tokens(word_tokenizer(), [7]) == ["w7"]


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


def image_config(items):
    """A model whose cache has room for so many prepared images, of 16 bytes."""
    mm_config = SimpleNamespace(mm_processor_cache_gb=(16 * items + 8) / GIB)
    return SimpleNamespace(get_multimodal_config=lambda: mm_config)


def test_an_image_evicted_while_another_is_prepared_is_still_used():
    cache = SharedProcessorCache(image_config(items=2))
    ValueProcessor(cache).prepare(1)

    def other_request(items):
        ValueProcessor(cache).prepare(7, 8)
        assert not cache.is_cached_item("h1")

    assert ValueProcessor(cache, other_request).prepare(1, 2) == [1, 2]


def test_many_threads_use_one_small_image_cache():
    cache = SharedProcessorCache(image_config(items=3))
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
    cache = SharedProcessorCache(image_config(items=2))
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


def test_an_image_that_several_requests_bring_is_prepared_once():
    prepared, cache = [], SharedProcessorCache(image_config(items=9))
    entered = threading.Event()

    def prepare(items):
        prepared.extend(items)
        entered.set()
        time.sleep(0.05)

    processor = ValueProcessor(cache, prepare)
    with ThreadPoolExecutor(8) as threads:
        first = threads.submit(processor.prepare, 1)
        entered.wait(5)
        others = [threads.submit(processor.prepare, 1) for _ in range(7)]
        assert [x.result(5) for x in (first, *others)] == [[1]] * 8
    assert prepared.count(1) == 1


def test_an_image_whose_preparation_fails_is_tried_again():
    cache = SharedProcessorCache(image_config(items=9))
    entered, leave = threading.Event(), threading.Event()

    def fail(items):
        entered.set()
        leave.wait(5)
        raise ValueError("broken image")

    with ThreadPoolExecutor(2) as threads:
        first = threads.submit(ValueProcessor(cache, fail).prepare, 1)
        entered.wait(5)
        second = threads.submit(ValueProcessor(cache).prepare, 1)
        leave.set()
        with pytest.raises(ValueError, match="broken image"):
            first.result(5)
        assert second.result(5) == [1]
    assert not cache.in_preparation


def test_requests_that_need_each_other_s_images_do_not_wait_in_a_circle():
    cache = SharedProcessorCache(image_config(items=9))
    processor = ValueProcessor(cache, lambda items: time.sleep(0.002))
    with ThreadPoolExecutor(8) as threads:
        for i in range(0, 60, 2):
            jobs = [
                threads.submit(
                    processor.prepare, *((i, i + 1) if j % 2 else (i + 1, i))
                )
                for j in range(8)
            ]
            for j, job in enumerate(jobs):
                assert job.result(5) == ([i, i + 1] if j % 2 else [i + 1, i])
