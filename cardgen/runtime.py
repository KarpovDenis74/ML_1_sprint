"""Выбор запуска: vLLM на GPU или локальная модель на Mac.

CARDGEN_BACKEND=vllm|local переопределяет автовыбор.
На Darwin без явного значения модель считается на этом компьютере (MPS, иначе CPU).
На остальных системах остаётся HTTP-сервер vLLM.
"""

from __future__ import annotations

import os
import platform
from typing import Any


def resolve_backend() -> str:
    chosen = os.environ.get("CARDGEN_BACKEND", "").strip().lower()
    if chosen in {"local", "vllm"}:
        return chosen
    if platform.system() == "Darwin":
        return "local"
    return "vllm"


def detect_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_local_client(model_name: str) -> Any:
    from cardgen.local_model import LocalChatClient

    return LocalChatClient(model_name, detect_device())
