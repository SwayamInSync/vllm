# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What vLLM keeps once per process, although every engine needs its own."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from fastapi import FastAPI
from prometheus_client import CollectorRegistry
from starlette.testclient import TestClient

from vllm import forward_context
from vllm.compilation.cuda_graph import CUDAGraphWrapper
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config.compilation import CUDAGraphMode
from vllm.connections import HTTPConnection
from vllm.device_allocator import cumem
from vllm.entrypoints.serve.instrumentator import metrics as http_metrics
from vllm.utils.torch_utils import PerDevice
from vllm.v1.worker import workspace
from vllm.v1.worker.gpu import cudagraph_utils as gu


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
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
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
    manager.compilation_config = SimpleNamespace(cudagraph_for_every_step=False)
    desc = gu.BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1
    )
    manager._capture_descs = {CUDAGraphMode.FULL: [desc]}
    manager.capture(lambda desc: (lambda mode: None, None))
    assert seen == ["own stream"]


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


def test_per_device(two_gpus):
    created = []
    buffers = PerDevice(lambda: created.append(len(created)) or [len(created)])
    two_gpus(0)
    first = buffers.get()
    two_gpus(1)
    second = buffers.get()
    assert second is buffers.get() and first is not second
    two_gpus(0)
    assert buffers.get() is first and len(created) == 2


def test_forward_passes_at_the_same_time_have_their_own_context():
    both_inside = threading.Barrier(2)

    def run(i):
        assert not forward_context.is_forward_context_available()
        with forward_context.override_forward_context(f"context {i}"):
            both_inside.wait(5)
            seen = forward_context.get_forward_context()
            both_inside.wait(5)
        assert not forward_context.is_forward_context_available()
        return seen

    with ThreadPoolExecutor(2) as threads:
        assert list(threads.map(run, range(2))) == ["context 0", "context 1"]


def test_an_engine_only_clears_its_own_graphs(monkeypatch):
    def wrapper(config):
        result = object.__new__(CUDAGraphWrapper)
        result.vllm_config = config
        result.clear_graphs = lambda: cleared.append(result)
        return result

    # The parts of a model can have configs of their own, with the same device config.
    device_configs, cleared = [SimpleNamespace(), SimpleNamespace()], []
    wrappers = [
        wrapper(SimpleNamespace(device_config=device_configs[i])) for i in (0, 1, 1)
    ]
    monkeypatch.setattr(CUDAGraphWrapper, "_all_instances", wrappers)
    CUDAGraphWrapper.clear_all_graphs(SimpleNamespace(device_config=device_configs[1]))
    assert cleared == wrappers[1:]
