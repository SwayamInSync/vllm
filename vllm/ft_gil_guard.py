# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import sys

GIL_REQUIRING_OPTIONAL_MODULES = ("cutlass", "cudnn", "cv2")


def install() -> None:
    if getattr(sys, "_is_gil_enabled", lambda: True)():
        return
    if os.environ.get("VLLM_FT_ALLOW_GIL_MODULES") == "1":
        return
    for name in GIL_REQUIRING_OPTIONAL_MODULES:
        sys.modules.setdefault(name, None)


install()
