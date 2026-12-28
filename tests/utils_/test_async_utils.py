# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import gc
from collections.abc import AsyncIterator

import pytest

from vllm.utils.async_utils import merge_async_iterators


async def _mock_async_iterator(idx: int):
    try:
        while True:
            yield f"item from iterator {idx}"
            await asyncio.sleep(0.1)
    except asyncio.CancelledError:
        print(f"iterator {idx} cancelled")


@pytest.mark.asyncio
async def test_merge_async_iterators():
    iterators = [_mock_async_iterator(i) for i in range(3)]
    merged_iterator = merge_async_iterators(*iterators)

    async def stream_output(generator: AsyncIterator[tuple[int, str]]):
        async for idx, output in generator:
            print(f"idx: {idx}, output: {output}")

    task = asyncio.create_task(stream_output(merged_iterator))
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    for iterator in iterators:
        try:
            await asyncio.wait_for(anext(iterator), 1)
        except StopAsyncIteration:
            # All iterators should be cancelled and print this message.
            print("Iterator was cancelled normally")
        except (Exception, asyncio.CancelledError) as e:
            raise AssertionError() from e


async def numbers(n, error: str | None = None):
    for i in range(n):
        await asyncio.sleep(0)
        yield i
    if error:
        raise ValueError(error)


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


def test_a_request_that_fails_leaves_no_garbage():
    async def request():
        prompts = [numbers(1, "bad prompt"), *(numbers(9) for _ in "abc")]
        with pytest.raises(ValueError, match="bad prompt"):
            await merged(*prompts)

    async def requests():
        await request()  # what is only created once
        gc.collect()
        gc.disable()
        try:
            for _ in range(20):
                await request()
            await asyncio.sleep(0.01)
            return gc.collect()
        finally:
            gc.enable()

    assert asyncio.run(requests()) < 20


def test_an_error_of_one_prompt_ends_the_request():
    async def request():
        other = numbers(1000)
        with pytest.raises(ValueError, match="bad prompt"):
            await merged(other, numbers(1, "bad prompt"))
        with pytest.raises(StopAsyncIteration):  # it was closed early
            await other.__anext__()

    asyncio.run(request())
