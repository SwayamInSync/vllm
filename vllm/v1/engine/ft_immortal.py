# SPDX-License-Identifier: Apache-2.0
"""Make process-wide shared objects immortal on free-threaded CPython.

Under free-threading, threads that are not an object's owner update its
reference count atomically. Objects every thread touches (functions and
descriptors on classes, ``object.__getattribute__``, torch.ops namespaces,
module hook dicts) then bounce one cache line between cores on every call.
Immortal objects skip reference counting, so the bouncing stops.
"""

from __future__ import annotations

import ctypes
import gc
import sys
import time
import types

from vllm.logger import init_logger

logger = init_logger(__name__)

_FN_KINDS = (
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    types.GetSetDescriptorType,
    types.MemberDescriptorType,
    types.ClassMethodDescriptorType,
)


def _collect() -> list:
    import torch
    import torch.nn.modules.module as nn_module
    from torch._ops import OpOverload, OpOverloadPacket, _OpNamespace

    op_kinds = (OpOverload, OpOverloadPacket, _OpNamespace)
    out: list = []
    seen: set[int] = set()

    def add(v) -> None:
        if id(v) not in seen:
            seen.add(id(v))
            out.append(v)

    def take(v) -> None:
        if isinstance(v, (staticmethod, classmethod)):
            take(v.__func__)
            add(v)
        elif isinstance(v, property):
            for f in (v.fget, v.fset, v.fdel):
                if f is not None:
                    take(f)
            add(v)
        elif isinstance(v, _FN_KINDS) or isinstance(v, op_kinds):
            add(v)

    classes: set[type] = {object, type, dict, list, tuple, str, int, float}
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None) if mod is not None else None
        if not isinstance(d, dict):
            continue
        for v in list(d.values()):
            if isinstance(v, type):
                classes.add(v)
            else:
                take(v)
    for cls in list(classes):
        classes.update(getattr(cls, "__mro__", ()))
    for cls in classes:
        try:
            items = list(vars(cls).values())
        except TypeError:
            continue
        for v in items:
            take(v)
    for ns in list(vars(torch.ops).values()):
        if not isinstance(ns, _OpNamespace):
            continue
        add(ns)
        for packet in list(vars(ns).values()):
            if not isinstance(packet, OpOverloadPacket):
                continue
            add(packet)
            for overload in list(vars(packet).values()):
                if isinstance(overload, OpOverload):
                    add(overload)
                    if getattr(overload, "_op", None) is not None:
                        take(overload._op)
            if getattr(packet, "_op", None) is not None:
                take(packet._op)
    for name in dir(nn_module):
        if name.startswith("_global_") and isinstance(getattr(nn_module, name), dict):
            add(getattr(nn_module, name))
    return out


def immortalize_shared_objects() -> None:
    """Stop the world and make shared objects immortal. Call before stepping starts."""
    if getattr(sys, "_is_gil_enabled", lambda: True)():
        return
    api = ctypes.pythonapi
    api.PyInterpreterState_Get.restype = ctypes.c_void_p
    for name in ("_PyEval_StopTheWorld", "_PyEval_StartTheWorld"):
        getattr(api, name).argtypes = [ctypes.c_void_p]
        getattr(api, name).restype = None
    set_immortal = api._Py_SetImmortal
    set_immortal.argtypes = [ctypes.py_object]
    set_immortal.restype = None
    is_immortal = api.PyUnstable_IsImmortal
    is_immortal.argtypes = [ctypes.py_object]
    is_immortal.restype = ctypes.c_int

    t0 = time.perf_counter()
    objs = [o for o in _collect() if not is_immortal(o)]
    t1 = time.perf_counter()
    interp = api.PyInterpreterState_Get()
    was_enabled = gc.isenabled()
    gc.disable()
    api._PyEval_StopTheWorld(interp)
    try:
        for o in objs:
            set_immortal(o)
    finally:
        api._PyEval_StartTheWorld(interp)
        if was_enabled:
            gc.enable()
    logger.info(
        "FT immortalized %d shared objects (collect %.2fs, stopped %.0f ms)",
        len(objs), t1 - t0, (time.perf_counter() - t1) * 1e3,
    )
