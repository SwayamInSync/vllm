# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Low-overhead cross-process spans for IPC-focused Perfetto captures.

The tracer is disabled unless both ``VLLM_IPC_TRACE_DIR`` and
``VLLM_IPC_TRACE_CONTROL`` are set before process startup. The control file is
one shared byte: zero disables recording and one enables it. Each process
buffers complete events in memory and writes one gzip-compressed Chrome trace
after the byte returns to zero.
"""

from __future__ import annotations

import atexit
import gzip
import json
import mmap
import multiprocessing
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

_TRACE_DIR = os.environ.get("VLLM_IPC_TRACE_DIR")
_CONTROL_PATH = os.environ.get("VLLM_IPC_TRACE_CONTROL")
_CONFIGURED = bool(_TRACE_DIR and _CONTROL_PATH)
_POLL_INTERVAL_S = 0.005
_START_TIMEOUT_S = 5.0


class _NullSpan:
    __slots__ = ()

    def __enter__(self) -> "_NullSpan":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        return False

    def __bool__(self) -> bool:
        return False

    def add_arg(self, name: str, value: Any) -> None:
        pass

    def finish_timing(self) -> None:
        pass


_NULL_SPAN = _NullSpan()


@dataclass
class _ThreadBuffer:
    tid: int
    name: str
    events: list[dict[str, Any]] = field(default_factory=list)


def _process_name() -> str:
    name = multiprocessing.current_process().name
    if name == "MainProcess":
        try:
            comm = Path("/proc/self/comm").read_text().strip()
        except OSError:
            comm = ""
        if comm and comm not in ("python", "python3"):
            name = comm
    return name


def _process_sort_index(name: str) -> int:
    lowered = name.lower()
    if "api" in lowered:
        return 100
    if "enginecore" in lowered or "engine_core" in lowered:
        return 200
    if "worker" in lowered:
        return 300
    return 400


def _capture_clock_sync() -> dict[str, int]:
    monotonic_before_ns = time.monotonic_ns()
    realtime_ns = time.time_ns()
    monotonic_after_ns = time.monotonic_ns()
    return {
        "monotonic_ns": (monotonic_before_ns + monotonic_after_ns) // 2,
        "realtime_ns": realtime_ns,
        "uncertainty_ns": monotonic_after_ns - monotonic_before_ns,
    }


class _Span:
    __slots__ = (
        "_args",
        "_buffer",
        "_category",
        "_end_ns",
        "_name",
        "_start_ns",
        "_tracer",
    )

    def __init__(self, tracer: "_Tracer", name: str, category: str):
        self._tracer = tracer
        self._name = name
        self._category = category
        self._args: dict[str, Any] | None = None
        self._buffer: _ThreadBuffer | None = None
        self._end_ns = 0
        self._start_ns = 0

    def __enter__(self) -> "_Span":
        self._buffer = self._tracer.begin_span(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        end_ns = self._end_ns or self._tracer.span_end_ns()
        assert self._buffer is not None
        self._tracer.end_span(self, end_ns)
        return False

    def build_event(
        self, end_ns: int, truncated_at_trace_stop: bool = False
    ) -> dict[str, Any]:
        assert self._buffer is not None
        if self._end_ns:
            end_ns = min(end_ns, self._end_ns)
        event: dict[str, Any] = {
            "name": self._name,
            "cat": self._category,
            "ph": "X",
            "pid": self._tracer.pid,
            "tid": self._buffer.tid,
            "ts": self._start_ns / 1000.0,
            "dur": max(0, end_ns - self._start_ns) / 1000.0,
        }
        if self._args:
            event["args"] = dict(self._args)
        if truncated_at_trace_stop:
            event.setdefault("args", {})["truncated_at_trace_stop"] = True
        return event

    def __bool__(self) -> bool:
        return self._tracer.is_span_active(self)

    def add_arg(self, name: str, value: Any) -> None:
        self._tracer.add_span_arg(self, name, value)

    def finish_timing(self) -> None:
        if not self._end_ns:
            self._end_ns = self._tracer.span_end_ns()


class _Tracer:
    def __init__(self, trace_dir: str, control_path: str):
        self.pid = os.getpid()
        self.process_name = _process_name()
        self.safe_process_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.process_name)
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

        self._control_fd = os.open(control_path, os.O_RDWR)
        if os.fstat(self._control_fd).st_size != 1:
            os.close(self._control_fd)
            raise ValueError(
                f"VLLM_IPC_TRACE_CONTROL must name a one-byte file: {control_path}"
            )
        self._control = mmap.mmap(self._control_fd, 1, access=mmap.ACCESS_WRITE)
        if self._control[0] not in (0, 1):
            self._control.close()
            os.close(self._control_fd)
            raise ValueError("IPC trace control byte must be 0 or 1")

        self._condition = threading.Condition()
        self._flush_lock = threading.Lock()
        self._buffers: dict[int, _ThreadBuffer] = {}
        self._active_spans: dict[int, _Span] = {}
        self._waiting_spans: dict[int, _Span] = {}
        self._events_pending = False
        self._flush_index = 0
        self._closed = False
        self._last_enabled = self.enabled()
        self._clock_sync = _capture_clock_sync() if self._last_enabled else None
        self._disabled_at_ns: int | None = None
        self._watcher_stop = threading.Event()
        self._watcher = threading.Thread(
            target=self._watch_control,
            daemon=True,
            name="IPCTraceFlusher",
        )
        self._write_state_file("ready")
        self._watcher.start()
        if self.enabled():
            self._write_state_file("active")
        atexit.register(self.shutdown)

    def _write_state_file(self, state: str) -> None:
        path = self.trace_dir / (
            f"ipc_trace.{state}.{self.safe_process_name}.{self.pid}"
        )
        path.write_text(self.process_name)

    def enabled(self) -> bool:
        return not self._closed and self._control[0] == 1

    def set_enabled(self, enabled: bool) -> None:
        if self._closed:
            raise RuntimeError("IPC tracer is closed")
        with self._condition:
            if enabled:
                self._clock_sync = _capture_clock_sync()
                self._disabled_at_ns = None
                self._activate_waiting_spans_locked(time.monotonic_ns())
            elif self._control[0] == 1:
                self._disabled_at_ns = time.monotonic_ns()
                self._close_active_spans_locked(self._disabled_at_ns)
            self._last_enabled = enabled
            self._control[0] = int(enabled)
        self._control.flush()
        if enabled:
            self._write_state_file("active")

    def span_end_ns(self) -> int:
        now_ns = time.monotonic_ns()
        disabled_at_ns = self._disabled_at_ns
        return min(now_ns, disabled_at_ns) if disabled_at_ns is not None else now_ns

    def begin_span(self, span: _Span) -> _ThreadBuffer:
        tid = threading.get_native_id()
        with self._condition:
            buffer = self._buffers.get(tid)
            if buffer is None:
                buffer = _ThreadBuffer(tid=tid, name=threading.current_thread().name)
                self._buffers[tid] = buffer
            span._start_ns = time.monotonic_ns()
            if self._control[0] == 1:
                self._active_spans[id(span)] = span
            elif span._category == "ipc_wait":
                self._waiting_spans[id(span)] = span
            return buffer

    def add_span_arg(self, span: _Span, name: str, value: Any) -> None:
        with self._condition:
            if id(span) not in self._active_spans:
                return
            if span._args is None:
                span._args = {}
            span._args[name] = value

    def is_span_active(self, span: _Span) -> bool:
        with self._condition:
            return id(span) in self._active_spans

    def end_span(self, span: _Span, end_ns: int) -> None:
        with self._condition:
            if self._active_spans.pop(id(span), None) is None:
                self._waiting_spans.pop(id(span), None)
                return
            assert span._buffer is not None
            span._buffer.events.append(span.build_event(end_ns))
            self._events_pending = True
            if not self._active_spans:
                self._condition.notify_all()

    def _activate_waiting_spans_locked(self, start_ns: int) -> None:
        for span_id, span in self._waiting_spans.items():
            span._start_ns = start_ns
            self._active_spans[span_id] = span
        self._waiting_spans.clear()

    def _close_active_spans_locked(self, end_ns: int) -> None:
        for span in self._active_spans.values():
            assert span._buffer is not None
            span._buffer.events.append(
                span.build_event(end_ns, truncated_at_trace_stop=True)
            )
        if self._active_spans:
            self._events_pending = True
            self._active_spans.clear()
            self._condition.notify_all()

    def _watch_control(self) -> None:
        while not self._watcher_stop.wait(_POLL_INTERVAL_S):
            with self._condition:
                enabled = self.enabled()
                if enabled and not self._last_enabled:
                    self._clock_sync = _capture_clock_sync()
                    self._disabled_at_ns = None
                    self._activate_waiting_spans_locked(time.monotonic_ns())
                    self._write_state_file("active")
                elif not enabled and self._last_enabled:
                    self._disabled_at_ns = time.monotonic_ns()
                    self._close_active_spans_locked(self._disabled_at_ns)
                self._last_enabled = enabled
                events_pending = self._events_pending
            if not enabled and events_pending:
                self.flush(timeout_s=0)

    def flush(self, timeout_s: float = 5.0) -> Path | None:
        with self._flush_lock:
            deadline = time.monotonic() + timeout_s
            with self._condition:
                while self._active_spans:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._condition.wait(remaining)
                if not self._events_pending:
                    return None
                buffers = list(self._buffers.values())
                events = [event for buffer in buffers for event in buffer.events]
                for buffer in buffers:
                    buffer.events.clear()
                self._events_pending = False
                self._flush_index += 1
                flush_index = self._flush_index
                clock_sync = self._clock_sync

            events.sort(key=lambda event: (event["ts"], event["tid"]))
            metadata_ts = events[0]["ts"]
            metadata: list[dict[str, Any]] = [
                {
                    "name": "process_name",
                    "ph": "M",
                    "pid": self.pid,
                    "tid": 0,
                    "ts": metadata_ts,
                    "args": {"name": self.process_name},
                },
                {
                    "name": "process_sort_index",
                    "ph": "M",
                    "pid": self.pid,
                    "tid": 0,
                    "ts": metadata_ts,
                    "args": {"sort_index": _process_sort_index(self.process_name)},
                },
                {
                    "name": "vllm_process_info",
                    "ph": "M",
                    "pid": self.pid,
                    "tid": 0,
                    "ts": metadata_ts,
                    "args": {
                        "process_name": self.process_name,
                        "parent_pid": os.getppid(),
                    },
                },
            ]
            metadata.extend(
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": self.pid,
                    "tid": buffer.tid,
                    "ts": metadata_ts,
                    "args": {"name": buffer.name},
                }
                for buffer in buffers
                if buffer.events or any(event["tid"] == buffer.tid for event in events)
            )

            output = self.trace_dir / (
                f"ipc_trace.{self.safe_process_name}.{self.pid}."
                f"{flush_index}.json.gz"
            )
            temporary = output.with_suffix(output.suffix + ".tmp")
            payload = {
                "traceEvents": metadata + events,
                "displayTimeUnit": "ns",
                "otherData": {
                    "clock": "CLOCK_MONOTONIC",
                    "clock_sync": clock_sync,
                    "process_name": self.process_name,
                    "pid": self.pid,
                },
            }
            with gzip.open(temporary, "wt", encoding="utf-8") as file:
                json.dump(payload, file, separators=(",", ":"))
            os.replace(temporary, output)
            return output

    def shutdown(self) -> None:
        if self._closed:
            return
        self._watcher_stop.set()
        if threading.current_thread() is not self._watcher:
            self._watcher.join(timeout=0.1)
        with self._condition:
            self._close_active_spans_locked(time.monotonic_ns())
            self._waiting_spans.clear()
        self.flush(timeout_s=1.0)
        self._closed = True
        self._control.close()
        os.close(self._control_fd)


_TRACER_LOCK = threading.Lock()
_TRACER: _Tracer | None = None
_TRACER_PID: int | None = None


def _get_tracer() -> _Tracer | None:
    global _TRACER, _TRACER_PID
    if not _CONFIGURED:
        return None
    pid = os.getpid()
    if _TRACER is not None and _TRACER_PID == pid:
        return _TRACER
    with _TRACER_LOCK:
        if _TRACER is None or _TRACER_PID != pid:
            assert _TRACE_DIR is not None
            assert _CONTROL_PATH is not None
            _TRACER = _Tracer(_TRACE_DIR, _CONTROL_PATH)
            _TRACER_PID = pid
    return _TRACER


def trace_span(name: str, category: str) -> _Span | _NullSpan:
    tracer = _get_tracer()
    if tracer is None or (not tracer.enabled() and category != "ipc_wait"):
        return _NULL_SPAN
    return _Span(tracer, name, category)


def start_trace() -> None:
    tracer = _get_tracer()
    if tracer is not None:
        expected = int(os.environ.get("VLLM_IPC_TRACE_EXPECTED_PROCESSES", "0"))
        if expected < 0:
            raise ValueError("VLLM_IPC_TRACE_EXPECTED_PROCESSES must be non-negative")
        for path in tracer.trace_dir.glob("ipc_trace.active.*"):
            path.unlink()
        tracer.set_enabled(True)
        if expected:
            deadline = time.monotonic() + _START_TIMEOUT_S
            while True:
                ready = list(tracer.trace_dir.glob("ipc_trace.ready.*"))
                active = list(tracer.trace_dir.glob("ipc_trace.active.*"))
                if len(ready) == expected and len(active) == expected:
                    break
                if len(ready) > expected or len(active) > expected:
                    tracer.set_enabled(False)
                    raise RuntimeError(
                        "IPC trace process count exceeded expectation: "
                        f"ready={len(ready)}, active={len(active)}, "
                        f"expected={expected}"
                    )
                if time.monotonic() >= deadline:
                    tracer.set_enabled(False)
                    raise TimeoutError(
                        "Timed out activating IPC tracing in all processes: "
                        f"ready={len(ready)}, active={len(active)}, "
                        f"expected={expected}"
                    )
                time.sleep(_POLL_INTERVAL_S)


def stop_trace() -> None:
    tracer = _get_tracer()
    if tracer is not None:
        tracer.set_enabled(False)


def flush_trace() -> Path | None:
    tracer = _get_tracer()
    return None if tracer is None else tracer.flush()
