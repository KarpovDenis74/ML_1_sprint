"""Локальная генерация с тем же интерфейсом, что у клиента OpenAI.

Грамматики guided_json здесь нет: ответ ограничен только промптом и max_tokens.
Так на Mac видно, сколько карточек пришло чистым JSON, а сколько пришлось восстановить.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any


class LocalChatClient:
    def __init__(self, model_name: str, device: str) -> None:
        self.model_name = model_name
        self.device = device
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self.chat = SimpleNamespace(completions=self)

    def _ensure(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"загружаю {self.model_name} на {self.device}", flush=True)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self._model.to(self.device)
        self._model.eval()
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    async def create(self, **kwargs: Any) -> Any:
        return await asyncio.to_thread(self._create, kwargs)

    def _create(self, kwargs: dict[str, Any]) -> Any:
        import torch

        with self._lock:
            self._ensure()
            assert self._model is not None and self._tokenizer is not None
            messages = kwargs["messages"]
            extra = kwargs.get("extra_body") or {}
            temperature = float(kwargs.get("temperature") or 0.0)
            top_p = float(kwargs.get("top_p") or 1.0)
            max_tokens = int(kwargs.get("max_tokens") or 350)
            top_k = extra.get("top_k")
            repetition_penalty = float(extra.get("repetition_penalty") or 1.0)
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = self._tokenizer(prompt, return_tensors="pt")
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            prompt_tokens = int(encoded["input_ids"].shape[1])
            generate_kwargs: dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "do_sample": temperature > 0,
                "repetition_penalty": repetition_penalty,
                "pad_token_id": self._tokenizer.pad_token_id,
                "eos_token_id": self._tokenizer.eos_token_id,
            }
            if temperature > 0:
                generate_kwargs["temperature"] = temperature
                generate_kwargs["top_p"] = top_p
                if top_k:
                    generate_kwargs["top_k"] = int(top_k)
            if kwargs.get("seed") is not None:
                torch.manual_seed(int(kwargs["seed"]))
            with torch.inference_mode():
                output = self._model.generate(**encoded, **generate_kwargs)
            new_tokens = output[0, prompt_tokens:]
            text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
            finish = "length" if len(new_tokens) >= max_tokens else "stop"
            message = SimpleNamespace(content=text, model_extra={})
            choice = SimpleNamespace(message=message, finish_reason=finish)
            usage = SimpleNamespace(
                prompt_tokens=prompt_tokens,
                completion_tokens=int(new_tokens.shape[0]),
            )
            return SimpleNamespace(choices=[choice], usage=usage)
