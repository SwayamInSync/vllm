# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`run_threaded_server` with fake engines, as a process for test_server.py.

serve_fake.py PORT API_SERVERS SHUTDOWN_TIMEOUT [load=S] [fail] [slow-api=S]"""

import argparse
import asyncio
import sys
import time
from types import SimpleNamespace

from fastapi import FastAPI

from vllm.config.threaded import ThreadedLayout
from vllm.entrypoints.launcher import serve_http
from vllm.entrypoints.openai.api_server import create_server_socket
from vllm.v1.threaded import engine as engine_module
from vllm.v1.threaded import server as server_module

from . import utils

PORT, API_SERVERS, TIMEOUT = (int(x) for x in sys.argv[1:4])
OPTIONS = dict([*x.split("="), "1"][:2] for x in sys.argv[4:])


class Core(utils.FakeEngineCore):
    def __init__(self, *args):
        print("engine starts", flush=True)
        time.sleep(float(OPTIONS.get("load", 0)))
        if "fail" in OPTIONS:
            raise RuntimeError("no memory")
        super().__init__(*args)


def create_llm(engine_args, pool, renderer, stat_loggers, index, count):
    api_server = utils.ApiServer(pool, index, count)

    async def reset_mm_cache():
        await asyncio.sleep(float(OPTIONS.get("slow-api", 0)) * index)

    api_server.llm.api_server = api_server
    api_server.llm.reset_mm_cache = reset_mm_cache
    return api_server.llm


async def build_and_serve(llm, listen_address, sock, args, lifecycle):
    app = FastAPI()
    app.state.engine_client = llm
    ids = iter(range(10**9))

    @app.get("/run/{steps}")
    async def run(steps: int):
        name = f"{llm.engine_core.client_index}-{next(ids)}"
        tokens, reasons = await llm.api_server.ask(name, steps)
        return {"server": llm.engine_core.client_index, "end": reasons[0], "n": tokens}

    @app.get("/break")
    async def break_engine():
        core = llm.engine_core._pool.engines[0].core
        core.post_step = lambda model_executed: core.die()
        await llm.api_server.ask("last", 5)

    return await serve_http(app, sock=sock, port=PORT, lifecycle=lifecycle)


config = utils.make_config(2, API_SERVERS, TIMEOUT)
engine_module.ThreadedEngineCore = Core
engine_module.torch_backports.install = lambda engines: None
server_module.setup_server = lambda args: (
    "address",
    create_server_socket(("127.0.0.1", PORT)),
)
server_module.AsyncEngineArgs = SimpleNamespace(
    from_cli_args=lambda args: SimpleNamespace(
        create_engine_config=lambda usage: config, disable_log_stats=True
    )
)
server_module.executor_class_for = lambda config: None
server_module.renderer_from_config = lambda config: SimpleNamespace(
    shutdown=lambda: None
)
server_module.create_stat_loggers = lambda *args: None
server_module.ThreadedAsyncLLM = create_llm
server_module.build_and_serve = build_and_serve
server_module._GRACE_S = 3.0

if __name__ == "__main__":
    server_module.run_threaded_server(
        argparse.Namespace(middleware=[], shutdown_timeout=TIMEOUT),
        ThreadedLayout(2, API_SERVERS),
    )
    print("clean end", flush=True)
