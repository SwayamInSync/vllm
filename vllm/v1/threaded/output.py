# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import queue
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.outputs import PoolingRequestOutput, RequestOutput
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.metrics.stats import IterationStats

if TYPE_CHECKING:
    from .client import ThreadedEngineClient

logger = init_logger(__name__)

Output = RequestOutput | PoolingRequestOutput | Exception
Record = Callable[[EngineCoreOutputs, IterationStats | None], None]


class Mailbox:
    """Carries outputs from an output thread to the event loop of the API server.

    The loop is woken once for all outputs of a step, not once for each. There they
    enter their RequestOutputCollector, which is made for one thread."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._outputs: list[tuple[Callable[[Any], None], Output]] = []

    def put(self, receive: Callable[[Any], None], output: Output) -> None:
        self._outputs.append((receive, output))

    def flush(self) -> None:
        outputs, self._outputs = self._outputs, []
        if outputs and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._open, outputs)

    @staticmethod
    def _open(outputs: list[tuple[Callable[[Any], None], Output]]) -> None:
        for receive, output in outputs:
            receive(output)


class Address:
    """Stands for a RequestOutputCollector on the output thread."""

    def __init__(self, mailbox: Mailbox, receive: Callable[[Any], None]) -> None:
        self._mailbox = mailbox
        self._receive = receive

    def put(self, output: Output) -> None:
        self._mailbox.put(self._receive, output)


class AnswerGroup:
    """The answers of one request with n > 1. Used on the event loop only.

    They can come from different engines, so the output that was built last is not
    always the one that arrives last. The request ends with the last arrival."""

    def __init__(
        self, collector: RequestOutputCollector, n: int, on_end: Callable[[], None]
    ) -> None:
        self.child_ids: list[str] = []
        self._collector = collector
        self._running = n
        self._on_end = on_end

    def put(self, output: Output) -> None:
        if isinstance(output, RequestOutput):
            self._running -= sum(answer.finished() for answer in output.outputs)
            output.finished = self._running <= 0
            if output.finished:
                self._on_end()
        self._collector.put(output)


class OutputThread:
    """Turns the tokens of one engine into text, for one API server.

    Everything that touches its OutputProcessor runs on this thread, in the order in
    which it was sent. So it needs no locks, and the event loop never waits for it."""

    def __init__(
        self,
        name: str,
        processor: OutputProcessor,
        loop: asyncio.AbstractEventLoop,
        abort: Callable[[list[str]], None],
        on_error: Callable[[BaseException], None],
        record: Record | None,
    ) -> None:
        self._processor = processor
        self._mailbox = Mailbox(loop)
        self._abort = abort
        self._on_error = on_error
        self._record = record
        self._error: Exception | None = None
        self._calls: queue.SimpleQueue[Callable[[], None] | None] = queue.SimpleQueue()
        self._idle: threading.Event | None = None
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def add_request(
        self,
        request: EngineCoreRequest,
        prompt: str | None,
        parent_req: ParentRequest | None,
        index: int,
        receive: Callable[[Any], None],
    ) -> None:
        self._calls.put(
            partial(self._add_request, request, prompt, parent_req, index, receive)
        )
        if self._stopped:  # perhaps before it saw this request
            receive(EngineDeadError())

    def abort_requests(self, request_ids: list[str], internal: bool) -> None:
        self._calls.put(partial(self._abort_requests, request_ids, internal))

    def put_outputs(self, outputs: EngineCoreOutputs) -> None:
        self._calls.put(partial(self._process, outputs))

    def fail(self, error: Exception) -> None:
        """Answer all requests with this error, and those that still come."""
        self._calls.put(partial(self._fail, error))

    def notify_when_idle(self) -> threading.Event:
        """The event is set when no request is left."""
        idle = threading.Event()
        self._calls.put(partial(setattr, self, "_idle", idle))
        return idle

    def abort_all(self) -> None:
        self._calls.put(
            lambda: self._abort_requests(list(self._processor.request_states), True)
        )

    def stop(self) -> None:
        self._calls.put(None)
        self._thread.join()

    # Run on this thread

    def _run(self) -> None:
        while (call := self._calls.get()) is not None:
            try:
                call()
            except Exception as exc:
                logger.exception("%s has failed.", self._thread.name)
                self._fail(exc)
            self._mailbox.flush()
            if self._idle is not None and not self._processor.has_unfinished_requests():
                self._idle.set()
            del call  # nothing is kept alive while waiting
        self._stopped = True

    def _add_request(
        self,
        request: EngineCoreRequest,
        prompt: str | None,
        parent_req: ParentRequest | None,
        index: int,
        receive: Callable[[Any], None],
    ) -> None:
        if self._error is not None:
            self._mailbox.put(receive, self._error)
            return
        self._processor.add_request(
            request,
            prompt,
            parent_req,
            index,
            Address(self._mailbox, receive),  # type: ignore[arg-type]
        )

    def _abort_requests(self, request_ids: Iterable[str], internal: bool) -> None:
        self._abort(self._processor.abort_requests(request_ids, internal))

    def _process(self, outputs: EngineCoreOutputs) -> None:
        if self._error is not None:
            return
        stats = (
            IterationStats() if self._processor.log_stats and outputs.outputs else None
        )
        processed = self._processor.process_outputs(
            outputs.outputs, outputs.timestamp, stats
        )
        self._mailbox.flush()
        if processed.reqs_to_abort:
            self._abort(processed.reqs_to_abort)
        self._processor.update_scheduler_stats(outputs.scheduler_stats)
        if self._record is not None:
            self._record(outputs, stats)

    def _fail(self, error: Exception) -> None:
        if self._error is None:
            self._error = error
            self._processor.propagate_error(error)
            self._on_error(error)


class ThreadedOutputProcessor:
    """The part of OutputProcessor that AsyncLLM uses, over one thread per engine."""

    def __init__(
        self,
        client: "ThreadedEngineClient",
        create_processor: Callable[[], OutputProcessor],
        on_error: Callable[[BaseException], None],
        record: Record | None,
    ) -> None:
        self._client = client
        self._groups: dict[str, AnswerGroup] = {}
        # Shared, because the children of a request can be on several threads.
        self._parent_requests: dict[str, ParentRequest] = {}
        engines = client.engine_ranks_managed
        # At once, because each of them copies the tokenizer.
        with ThreadPoolExecutor(len(engines)) as pool:
            processors = list(pool.map(lambda _: create_processor(), engines))
        for engine, processor in zip(engines, processors):
            processor.parent_requests = self._parent_requests
            client.output_threads.append(
                OutputThread(
                    f"output-{client.client_index}-{engine}",
                    processor,
                    asyncio.get_running_loop(),
                    client.abort_requests,
                    on_error,
                    record,
                )
            )

    def add_request(
        self,
        request: EngineCoreRequest,
        prompt: str | None,
        parent_req: ParentRequest | None,
        index: int,
        queue: RequestOutputCollector,
    ) -> None:
        receive = queue.put
        if parent_req is not None:
            parent_id = parent_req.request_id
            if (group := self._groups.get(parent_id)) is None:
                group = self._groups[parent_id] = AnswerGroup(
                    queue, parent_req.n, partial(self._forget, parent_id)
                )
            group.child_ids.append(request.request_id)
            receive = group.put
        engine = self._client.assign_engine(request)
        self._client.output_threads[engine].add_request(
            request, prompt, parent_req, index, receive
        )

    def _forget(self, parent_id: str) -> None:
        self._groups.pop(parent_id, None)
        self._parent_requests.pop(parent_id, None)

    def abort_requests(self, request_ids: Iterable[str], internal: bool) -> list[str]:
        """The output threads tell the engines, so the caller has nothing to do."""
        ids: list[str] = []
        for request_id in request_ids:
            group = self._groups.get(request_id) if internal else None
            ids.extend(group.child_ids if group else [request_id])
        for thread in self._client.output_threads:
            thread.abort_requests(ids, internal)
        return []

    def shutdown(self, timeout: float) -> None:
        """Let the requests end within `timeout` seconds, abort the others."""
        threads = self._client.output_threads
        idle = [thread.notify_when_idle() for thread in threads]
        deadline = time.monotonic() + timeout
        for thread, event in zip(threads, idle):
            if not event.wait(max(0.0, deadline - time.monotonic())):
                thread.abort_all()
        for thread in threads:
            thread.stop()
