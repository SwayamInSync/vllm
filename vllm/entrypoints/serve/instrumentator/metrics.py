# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import threading
from collections.abc import Callable

import prometheus_client
import regex as re
from fastapi import FastAPI, Response
from prometheus_client import CollectorRegistry, make_asgi_app
from prometheus_fastapi_instrumentator import Instrumentator, metrics
from starlette.routing import Mount

from vllm.v1.metrics.prometheus import get_prometheus_registry


class PrometheusResponse(Response):
    media_type = prometheus_client.CONTENT_TYPE_LATEST


_http_metrics_lock = threading.Lock()
_http_metrics: dict[CollectorRegistry | None, Callable[[metrics.Info], None]] = {}


def _get_http_metrics(registry: CollectorRegistry):
    """The instrumentator's default metrics, which a registry accepts only once.

    Free-threaded serving has one app per API thread, all with one registry.
    """
    # In multiprocess mode every call gets a new registry that reads the same files.
    key = None if os.getenv("PROMETHEUS_MULTIPROC_DIR") else registry
    with _http_metrics_lock:
        if key not in _http_metrics:
            _http_metrics[key] = metrics.default(registry=registry)
        return _http_metrics[key]


def attach_router(app: FastAPI):
    """Mount prometheus metrics to a FastAPI app."""

    registry = get_prometheus_registry()

    # `response_class=PrometheusResponse` is needed to return an HTTP response
    # with header "Content-Type: text/plain; version=0.0.4; charset=utf-8"
    # instead of the default "application/json" which is incorrect.
    # See https://github.com/trallnag/prometheus-fastapi-instrumentator/issues/163#issue-1296092364
    Instrumentator(
        excluded_handlers=[
            "/metrics",
            "/health",
            "/load",
            "/ping",
            "/version",
            "/server_info",
        ],
        registry=registry,
    ).add(_get_http_metrics(registry)).instrument(app).expose(
        app, response_class=PrometheusResponse
    )

    # Add prometheus asgi middleware to route /metrics requests
    metrics_route = Mount("/metrics", make_asgi_app(registry=registry))

    # Workaround for 307 Redirect for /metrics
    metrics_route.path_regex = re.compile("^/metrics(?P<path>.*)$")
    app.routes.append(metrics_route)
