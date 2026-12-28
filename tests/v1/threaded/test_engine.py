# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The engines, seen from the API servers that use them."""

import asyncio
import queue
import threading
import time
from types import SimpleNamespace

import pytest

from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.pool.late_interaction import get_late_interaction_engine_index
from vllm.v1.threaded.client import SpreadPrompts
from vllm.v1.threaded.engine import RequestQueue, ThreadedEngineCore

from .utils import ApiServer, make_request, running_pool, until


@pytest.fixture
def pool(monkeypatch):
    with running_pool(monkeypatch) as pool:
        yield pool


def test_the_queue_keeps_the_order_of_arrival():
    requests = RequestQueue()
    first, second = requests.reserve(), requests.reserve()
    requests.put_nowait((EngineCoreRequestType.ABORT, ["b"]))
    requests.fill(second, (EngineCoreRequestType.ADD, "b"))
    assert requests.empty()
    with pytest.raises(queue.Empty):
        requests.get_nowait()

    waiting = threading.Thread(target=lambda: taken.append(requests.get()))
    taken = []
    waiting.start()
    waiting.join(0.05)
    assert waiting.is_alive()
    requests.fill(first, (EngineCoreRequestType.ADD, "a"))
    waiting.join(5)
    while not requests.empty():
        taken.append(requests.get_nowait())
    assert [payload for _, payload in taken] == ["a", "b", ["b"]]


def test_waiting_for_a_message_ends_when_it_is_ready():
    messages, start = RequestQueue(), time.monotonic()
    messages.wait(0.05)
    assert time.monotonic() - start >= 0.05 and messages.empty()
    place = messages.reserve()
    threading.Timer(
        0.05, messages.fill, (place, (EngineCoreRequestType.ADD, 1))
    ).start()
    messages.wait(10)
    assert time.monotonic() - start < 5 and not messages.empty()


@pytest.mark.parametrize(
    "outputs, executed, waits",
    [({0: "a result"}, False, False), (None, True, False), (None, False, True)],
)
def test_the_engine_only_waits_after_a_step_that_did_nothing(outputs, executed, waits):
    calls, sent = [], []
    core = SimpleNamespace(
        step_fn=lambda: (outputs, executed),
        post_step=lambda model_executed: None,
        output_queue=SimpleNamespace(put_nowait=sent.append),
        input_queue=SimpleNamespace(wait=calls.append),
        scheduler=SimpleNamespace(has_requests=lambda: True),
    )
    assert ThreadedEngineCore._process_engine_step(core) is executed
    assert bool(calls) == waits and len(sent) == len(outputs or ())


def test_the_engine_goes_on_while_a_prompt_is_prepared(monkeypatch):
    async def run(pool):
        server, core = ApiServer(pool), pool.engines[0].core
        event = core.slow["slow"] = threading.Event()
        running = await server.add(make_request("running", steps=10**6))
        slow = await server.add(make_request("slow"))
        behind = await server.add(make_request("behind"))
        steps = core.steps
        await until(lambda: core.steps > steps + 5)
        assert core.added == ["running"]
        event.set()
        assert await server.answer(slow) == await server.answer(behind) == (1, ANY_END)
        assert core.added == ["running", "slow", "behind"]
        await server.llm.abort("running", internal=True)
        tokens, reasons = await server.answer(running)
        assert tokens and reasons == {0: "abort"}

    with running_pool(monkeypatch, engines=1) as pool:
        asyncio.run(run(pool))


ANY_END = {0: "length"}


def test_a_request_that_can_not_be_prepared_fails_alone(pool):
    async def run():
        server = ApiServer(pool)
        good, bad = await asyncio.gather(
            server.ask("good", 3), server.ask("bad", 3, tokens=[666])
        )
        assert good == (3, {0: "length"})
        assert bad == (0, {0: "error"})
        assert pool._load == [0, 0]

    asyncio.run(run())


def test_requests_go_to_the_less_busy_engine_or_the_one_they_ask_for(pool):
    async def run():
        client = ApiServer(pool).llm.engine_core
        assert [client.assign_engine(make_request(f"{i}")) for i in range(4)] == [
            0,
            1,
            0,
            1,
        ]
        for i in range(3):
            request = make_request(f"rank-{i}")
            request.data_parallel_rank = 1
            assert client.assign_engine(request) == 1
        assert pool._load == [2, 5]
        assert client.assign_engine(make_request("next")) == 0
        assert client.assign_engine(make_request("rank-0")) == 1  # it stays

    asyncio.run(run())


def test_the_prompts_of_one_request_are_divided_over_the_engines(pool):
    async def run():
        client = ApiServer(pool).llm.engine_core
        pool._load = [0, 100]  # as after a large step of the first engine

        async def app(scope, receive, send):
            async def one(i):
                return client.assign_engine(make_request(f"{i}"))

            chosen.extend(await asyncio.gather(*(one(i) for i in range(6))))

        chosen = []
        await SpreadPrompts(app)({"type": "http"}, None, None)
        assert chosen == [0, 1, 0, 1, 0, 1]

    asyncio.run(run())


def test_late_interaction_requests_share_an_engine(pool, monkeypatch):
    async def run():
        client = ApiServer(pool).llm.engine_core
        monkeypatch.setattr(
            "vllm.v1.threaded.client.get_late_interaction_engine_index",
            lambda params, engines: 1,
        )
        assert [client.assign_engine(make_request(f"{i}")) for i in range(3)] == [1] * 3

    assert callable(get_late_interaction_engine_index)
    asyncio.run(run())


def test_calls_run_on_every_engine_between_two_steps(pool):
    async def run():
        client = ApiServer(pool).llm.engine_core
        assert await client.call_utility_async("where", 1) == ("engine-0", 1)
        with pytest.raises(Exception, match="where method failed: no"):
            await client.call_utility_async("where", "fail")
        # A caller that goes away does no harm.
        call = asyncio.ensure_future(client.call_utility_async("where", 2))
        await asyncio.sleep(0)
        call.cancel()
        assert await client.call_utility_async("where", 3) == ("engine-0", 3)
        assert not client.utility_results

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["abort", "wait", "keep"])
def test_pause_and_resume(pool, mode):
    async def run():
        server = ApiServer(pool)
        client = server.llm.engine_core
        running = [await server.add(make_request(f"{i}", 30)) for i in range(2)]
        await until(lambda: all(engine.core.steps for engine in pool.engines))
        await client.pause_scheduler_async(mode=mode, clear_cache=True)
        assert await client.is_scheduler_paused_async()
        assert [engine.core.cache_resets for engine in pool.engines] == [1, 1]
        steps = [engine.core.steps for engine in pool.engines]
        await asyncio.sleep(0.02)
        assert steps == [engine.core.steps for engine in pool.engines]
        await client.resume_scheduler_async()
        ends = [(await server.answer(c))[1][0] for c in running]
        assert ends == ["abort" if mode == "abort" else "length"] * 2
        assert await server.ask("after") == (1, {0: "length"})

    asyncio.run(run())


def test_a_session_survives_a_chunk_that_is_refused(pool):
    async def run():
        server = ApiServer(pool)
        other = await server.add(make_request("other", 80))
        session = await server.add(make_request("session", 1, resumable=True))
        await until(lambda: "session" in pool.engines[1].core.added)
        bad = make_request("session", 1, tokens=[666], resumable=True)
        await server.add(bad, collector=session)
        good = make_request("session", 1, resumable=True)
        await server.add(good, collector=session)
        await until(lambda: pool.engines[1].core.added.count("session") == 2)
        assert server.llm.engine_core.assign_engine(good) == 1
        assert await server.answer(other) == (80, {0: "length"})
        assert not pool.engine_dead

    asyncio.run(run())


def test_a_session_has_a_prompt_for_each_side(pool, monkeypatch):
    """The output thread and the engine both add the next chunk to the prompt."""
    engine_side, prepare = [], pool.engines[0].core.prepare

    def record(request):
        engine_side.append(request.prompt_token_ids)
        return prepare(request)

    async def run():
        server = ApiServer(pool)
        monkeypatch.setattr(pool.engines[0].core, "prepare", record)
        output_thread = server.llm.engine_core.output_threads[0]
        busy = threading.Event()
        output_thread._calls.put(busy.wait)  # it sees the request after the engine
        await server.add(make_request("session", 10**6, resumable=True))
        await until(lambda: engine_side)
        busy.set()
        states = output_thread._processor.request_states
        await until(lambda: "session" in states)
        assert states["session"].prompt_token_ids == engine_side[0]
        assert states["session"].prompt_token_ids is not engine_side[0]

    asyncio.run(run())


@pytest.mark.parametrize("error", [ValueError, SystemError])
def test_everyone_is_told_when_an_engine_dies(pool, error):
    async def run():
        servers = [ApiServer(pool, i, 2) for i in range(2)]
        collectors = [
            (server, await server.add(make_request(f"{i}-{j}", 10**6)))
            for i, server in enumerate(servers)
            for j in range(4)
        ]
        client = servers[0].llm.engine_core
        call = asyncio.ensure_future(client._call_utility_async("where", 1, engine=0))
        core = pool.engines[0].core
        core.post_step = lambda model_executed: core.die(error)
        for server, collector in collectors:
            with pytest.raises(EngineDeadError):
                await server.answer(collector)
        await asyncio.wait([call])
        for server in servers:
            await until(lambda server=server: server.llm.errored)
            with pytest.raises(EngineDeadError):
                await server.ask("late")
        with pytest.raises(EngineDeadError):
            await client.call_utility_async("where", 1)

    asyncio.run(run())


def test_several_answers_of_one_request(pool):
    async def run():
        server = ApiServer(pool)
        for attempt in range(20):
            parent = ParentRequest(make_request(f"p{attempt}", 3, n=6))
            children = [parent.get_child_info(i) for i in range(6)]
            collector = None
            for i, (child_id, params) in enumerate(children):
                child = make_request(child_id, 3)
                child.sampling_params, child.external_req_id = params, "external"
                collector = await server.add(child, parent, i, collector)
            assert await server.answer(collector) == (
                18,
                dict.fromkeys(range(6), "length"),
            )
        assert not server.llm.output_processor._groups
        observed = [
            n
            for record in server.records
            if record["iteration_stats"]
            for n in record["iteration_stats"].n_params_iter
        ]
        assert observed == [6] * 20  # each request once

    asyncio.run(run())


@pytest.mark.parametrize("internal", [True, False])
def test_an_abort_reaches_all_answers_on_all_engines(pool, internal):
    async def run():
        server = ApiServer(pool)
        parent = ParentRequest(make_request("p", 10**6, n=4))
        collector = None
        for i, (child_id, params) in enumerate(
            [parent.get_child_info(i) for i in range(4)]
        ):
            child = make_request(child_id, 10**6)
            child.sampling_params, child.external_req_id = params, "external"
            collector = await server.add(child, parent, i, collector)
        await server.llm.abort("p" if internal else "external", internal)
        _, reasons = await server.answer(collector)
        assert reasons == dict.fromkeys(range(4), "abort")
        await until(lambda: not any(e.core.scheduler.requests for e in pool.engines))
        assert pool._load == [0, 0]
        threads = server.llm.engine_core.output_threads
        assert not any(t._processor.request_states for t in threads)
        assert not any(t._processor.parent_requests for t in threads)

    asyncio.run(run())


def test_statistics_of_every_step_are_recorded(pool):
    async def run():
        server = ApiServer(pool)
        await asyncio.gather(*(server.ask(f"{i}", 5) for i in range(2)))
        await until(lambda: len(server.records) == 10)
        assert {record["engine_idx"] for record in server.records} == {0, 1}
        assert (
            sum(
                record["iteration_stats"].num_generation_tokens
                for record in server.records
            )
            == 10
        )

    asyncio.run(run())


@pytest.mark.parametrize(
    "timeout, tokens, end", [(10, 40, "length"), (0, None, "abort")]
)
def test_a_server_that_stops_answers_its_requests_and_leaves_the_others(
    pool, timeout, tokens, end
):
    async def run():
        first, second = (ApiServer(pool, i, 2) for i in range(2))
        mine = [await first.add(make_request(f"mine-{i}", 40)) for i in range(4)]
        other = await second.add(make_request("other", 200))
        await until(lambda: len(pool.engines[0].core.added) >= 2)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, first.llm.shutdown, timeout)
        for collector in mine:
            got, reasons = await first.answer(collector)
            assert reasons == {0: end} and got == (tokens or got)
        with pytest.raises(EngineDeadError):
            await first.ask("late")
        assert await second.answer(other) == (200, {0: "length"})
        assert not pool.engine_dead
        first.llm.shutdown()  # again, as AsyncLLM.__del__ does

    asyncio.run(run())


def test_the_pool_stops_all_engines_before_it_ends_what_they_share(monkeypatch):
    with running_pool(monkeypatch) as pool:
        cores = [engine.core for engine in pool.engines]
        assert pool.vllm_config.cache_config.num_gpu_blocks == 14
        alive = []
        for core in cores:
            core.shutdown = lambda: alive.append(
                [engine._thread.is_alive() for engine in pool.engines]
            )
        assert pool.shutdown(5)
        assert alive == [[False, False]] * 2


def test_an_engine_that_can_not_start_ends_the_start(monkeypatch):
    def fail(self, *args):
        raise RuntimeError("no memory")

    from . import utils

    monkeypatch.setattr(utils.FakeEngineCore, "__init__", fail)
    with (
        pytest.raises(RuntimeError, match="Engine 0 failed to start") as error,
        running_pool(monkeypatch),
    ):
        pass
    assert str(error.value.__cause__) == "no memory"
