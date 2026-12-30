"""The answering model."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from ollama import Client

KEEP_LOADED = "30m"


@dataclass(frozen=True)
class Reply:
    text: str
    first_token_s: float
    total_s: float
    prompt_tokens: int
    output_tokens: int
    truncated: bool  # stopped at the output limit


class LLM(Protocol):
    name: str

    def chat(self, system: str, user: str, on_token: Callable[[str], None] | None = None) -> Reply: ...


class OllamaLLM:
    def __init__(self, model: str, host: str, *, context_tokens: int, max_output_tokens: int, thinking: bool):
        self.name, self.client, self.thinking = model, Client(host=host), thinking
        self.options = {"num_ctx": context_tokens, "num_predict": max_output_tokens, "temperature": 0}

    def load(self) -> None:
        """Load the model. Call this before any other model takes the GPU.

        With driver 621.24 on the RTX 3060, loading fails with a CUDA error when the reranker is
        already there.
        """
        self.client.generate(self.name, options=self.options, keep_alive=KEEP_LOADED)

    def chat(self, system: str, user: str, on_token: Callable[[str], None] | None = None) -> Reply:
        start = time.perf_counter()
        first, parts, last = None, [], None
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for last in self.client.chat(
            self.name,
            messages,
            stream=True,
            think=self.thinking,
            options=self.options,
            keep_alive=KEEP_LOADED,
        ):
            if last.message.content:
                first = first or time.perf_counter()
                parts.append(last.message.content)
                if on_token:
                    on_token(last.message.content)
        end = time.perf_counter()
        return Reply(
            text="".join(parts).strip(),
            first_token_s=(first or end) - start,
            total_s=end - start,
            prompt_tokens=last.prompt_eval_count or 0,
            output_tokens=last.eval_count or 0,
            truncated=last.done_reason == "length",
        )
