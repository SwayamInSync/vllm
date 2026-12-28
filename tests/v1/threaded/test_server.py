# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which command lines run in one process, and how that process starts and stops."""

import http.client
import json
import signal
import socket
import subprocess
import sys
import sysconfig
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import vllm.envs as envs
from vllm.config.threaded import ThreadedLayout
from vllm.entrypoints.openai.api_server import create_server_socket
from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.threaded import layout as layout_module
from vllm.v1.threaded.layout import choose_threaded_layout
from vllm.v1.threaded.server import create_worker_sockets


@pytest.fixture
def free_threaded(monkeypatch):
    """A free-threaded Python with the GIL off and 32 CPUs, on a machine with GPUs."""
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: 1)
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: False, raising=False)
    monkeypatch.setattr(
        layout_module.os, "process_cpu_count", lambda: 32, raising=False
    )
    monkeypatch.setattr(layout_module.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(layout_module, "_shares_experts", lambda args: False)
    monkeypatch.delenv("VLLM_USE_THREADED_SERVER", raising=False)


def serve_args(*argv):
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(list(argv))
    # As the serve command has completed them at that point.
    args.api_server_count = args.api_server_count or args.data_parallel_size
    return args


@pytest.mark.parametrize(
    "argv, layout",
    [
        ([], ThreadedLayout(1, 1, 8, 8, 4)),
        (["--data-parallel-size", "2"], ThreadedLayout(2, 2, 8, 8, 8)),
        (["--api-server-count", "12"], ThreadedLayout(1, 12, 12, 12, 4)),
        (["--renderer-num-workers", "3"], ThreadedLayout(1, 1, 3, 8, 4)),
        (
            ["--data-parallel-size", "2", "--data-parallel-size-local", "2"],
            ThreadedLayout(2, 2, 8, 8, 8),
        ),
        (["--offload-group-size", "2"], ThreadedLayout(1, 1, 8, 8, 4)),
    ],
)
def test_layout(free_threaded, argv, layout):
    args = serve_args(*argv)
    engines, api_servers = args.data_parallel_size, args.api_server_count
    assert choose_threaded_layout(args) == layout
    # The rest of vLLM knows the real numbers.
    assert (args.data_parallel_size, args.api_server_count) == (engines, api_servers)


@pytest.mark.parametrize(
    "argv",
    [
        "--tensor-parallel-size 2",
        "--pipeline-parallel-size 2",
        "--distributed-executor-backend mp",
        "--nnodes 2",
        "--data-parallel-size 4 --data-parallel-size-local 2",
        "--data-parallel-size 4 --data-parallel-size-local 0",
        "--data-parallel-size 2 --data-parallel-address 10.0.0.1",
        "--data-parallel-size 2 --data-parallel-rank 0",
        "--data-parallel-size 2 --data-parallel-start-rank 0",
        "--data-parallel-size 2 --data-parallel-hybrid-lb",
        "--data-parallel-size 2 --data-parallel-backend ray",
        "--data-parallel-size 2 --offload-group-size 2",
        "--enable-expert-parallel",
        "--enable-dbo",
        "--kv-offloading-size 1",
        "--numa-bind",
    ],
)
def test_what_needs_processes(free_threaded, monkeypatch, argv):
    args = serve_args(*argv.split())
    assert choose_threaded_layout(args) is None
    monkeypatch.setenv("VLLM_USE_THREADED_SERVER", "1")
    with pytest.raises(ValueError, match="can not be used"):
        choose_threaded_layout(args)


def test_engines_that_share_experts_need_processes(free_threaded, monkeypatch):
    monkeypatch.setattr(layout_module, "_shares_experts", lambda args: True)
    args = serve_args("--data-parallel-size", "2")
    assert choose_threaded_layout(args) is None
    # Unless the user wants all experts in each engine.
    monkeypatch.setenv("VLLM_USE_THREADED_SERVER", "1")
    assert choose_threaded_layout(args) is not None


def test_the_switch(free_threaded, monkeypatch):
    monkeypatch.setenv("VLLM_USE_THREADED_SERVER", "0")
    assert choose_threaded_layout(serve_args()) is None
    monkeypatch.setenv("VLLM_USE_THREADED_SERVER", "1")
    assert choose_threaded_layout(serve_args()) is not None
    envs.validate_environ(hard_fail=True)
    assert "VLLM_USE_THREADED_SERVER" not in envs.compile_factors()


@pytest.mark.parametrize("build", [0, 1])
def test_with_the_gil_vllm_uses_processes(free_threaded, monkeypatch, build):
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: build)
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: True)
    assert choose_threaded_layout(serve_args()) is None
    monkeypatch.setenv("VLLM_USE_THREADED_SERVER", "1")
    with pytest.raises(ValueError, match="PYTHON_GIL=0" if build else "no support"):
        choose_threaded_layout(serve_args())


def test_the_port_stays_closed_until_the_api_servers_listen():
    listener = create_server_socket(("127.0.0.1", 0))
    sockets = create_worker_sockets(listener, 2)
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(listener.getsockname(), 1)
    sockets[1].listen()
    socket.create_connection(listener.getsockname(), 1).close()
    for sock in (listener, *sockets):
        sock.close()


class Server:
    def __init__(self, *options, api_servers=2, timeout=0):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.process = subprocess.Popen(
            [
                *(sys.executable, "-m", "tests.v1.threaded.serve_fake"),
                *(str(self.port), str(api_servers), str(timeout), *options),
            ],
            cwd=Path(__file__).parents[3],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.kill()
        self.process.wait()

    def get(self, path):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        connection.request("GET", path)
        return json.loads(connection.getresponse().read())

    def wait_until_ready(self):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                return self.get("/run/1")
            except ConnectionRefusedError:
                assert self.process.poll() is None, self.process.stdout.read()
                time.sleep(0.05)
        raise TimeoutError

    def wait_for_line(self, text):
        for line in self.process.stdout:
            if text in line:
                return
        raise AssertionError(f"ended without {text!r}")

    def end(self, timeout):
        """The exit code and the log."""
        log, _ = self.process.communicate(timeout=timeout)
        return self.process.returncode, log


def test_start_and_stop():
    with Server(api_servers=3) as server:
        server.wait_until_ready()
        with ThreadPoolExecutor(32) as clients:
            answers = list(clients.map(server.get, ["/run/3"] * 200))
        assert all(a["end"] == "length" and a["n"] == 3 for a in answers)
        assert {a["server"] for a in answers} == {0, 1, 2}
        server.process.send_signal(signal.SIGTERM)
        code, log = server.end(10)
        assert code == 0 and "clean end" in log and log.count("engine starts") == 2


def test_the_port_opens_when_the_slowest_api_server_is_ready():
    with Server("slow-api=2") as server:
        server.wait_for_line("engine starts")
        time.sleep(1)
        with pytest.raises(ConnectionRefusedError):
            server.get("/run/1")
        server.wait_until_ready()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_ends_the_start_at_once(sig):
    with Server("load=30") as server:
        server.wait_for_line("engine starts")
        server.process.send_signal(sig)
        code, log = server.end(5)
        assert code != 0 and "Stopped while starting" in log


def test_an_engine_that_can_not_start_is_not_tried_again():
    with Server("fail", api_servers=4) as server:
        code, log = server.end(60)
        assert code != 0
        assert log.count("engine starts") == 1 and "no memory" in log


def test_running_requests_can_end_while_new_ones_are_refused():
    with Server(timeout=20) as server, ThreadPoolExecutor(8) as clients:
        server.wait_until_ready()
        running = [clients.submit(server.get, "/run/1000") for _ in range(8)]
        time.sleep(0.5)
        server.process.send_signal(signal.SIGTERM)
        time.sleep(0.5)
        with pytest.raises(ConnectionRefusedError):
            server.get("/run/1")
        assert [r.result()["end"] for r in running] == ["length"] * 8
        code, log = server.end(10)
        assert code == 0 and "clean end" in log


@pytest.mark.parametrize("timeout", [0, 1])
def test_every_request_is_answered_when_a_busy_server_stops(timeout):
    with Server(timeout=timeout) as server, ThreadPoolExecutor(40) as clients:
        server.wait_until_ready()
        running = [clients.submit(server.get, "/run/100000") for _ in range(40)]
        time.sleep(1)
        server.process.send_signal(signal.SIGTERM)
        assert [r.result()["end"] for r in running] == ["abort"] * 40
        code, log = server.end(10)
        assert code == 0 and "failed" not in log


def test_signals_at_the_same_time_do_not_block_each_other():
    with Server() as server:
        server.wait_until_ready()
        for _ in range(3):
            server.process.send_signal(signal.SIGTERM)
            server.process.send_signal(signal.SIGTERM)
        assert server.end(10)[0] == 0


def test_the_server_ends_when_an_engine_dies():
    with Server() as server:
        server.wait_until_ready()
        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
        connection.request("GET", "/break")
        assert connection.getresponse().status == 500
        code, log = server.end(20)
        assert code == 1 and "the engine is broken" in log
