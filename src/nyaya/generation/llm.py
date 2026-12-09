"""Prompt assembly and LLM clients (proposal §9.6)."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from importlib import resources
from typing import Protocol

from nyaya.common.schemas import ContextBundle, IRACAnswer

Message = dict[str, str]


def system_prompt() -> str:
    return resources.files("nyaya.generation").joinpath("system_prompt.md").read_text("utf-8")


def render_context(ctx: ContextBundle) -> str:
    rows = [f"[{p.ref_id}] {p.title}\n{p.text}" for p in ctx.passages]
    return "<context>\n" + ("\n\n".join(rows) or "(no passages retrieved)") + "\n</context>"


def build_messages(
    brief: str, regime_block: str, ctx: ContextBundle, extra_blocks: list[str] | None = None
) -> list[Message]:
    user = "\n\n".join(
        [regime_block, *(extra_blocks or []), render_context(ctx), f"<brief>\n{brief}\n</brief>"]
    )
    return [{"role": "system", "content": system_prompt()}, {"role": "user", "content": user}]


def repair_message(errors: list[str]) -> Message:
    bullet = "\n".join(f"- {e}" for e in errors)
    return {
        "role": "user",
        "content": "Your previous answer failed automated checks:\n"
        f"{bullet}\nReturn a corrected JSON answer. Cite only context IDs.",
    }


class LLMClient(Protocol):
    def generate(self, messages: list[Message], adapter: str) -> str:
        """Return a JSON string conforming to IRACAnswer."""
        ...


class MockLLM:
    """Deterministic stand-in for tests and CI. `responder` maps messages → JSON string."""

    def __init__(self, responder: Callable[[list[Message], str], str]) -> None:
        self.responder = responder
        self.calls: list[tuple[list[Message], str]] = []

    def generate(self, messages: list[Message], adapter: str) -> str:
        self.calls.append((messages, adapter))
        return self.responder(messages, adapter)


class VLLMClient:
    """OpenAI-compatible client for a vLLM server started with --enable-lora.

    Guided decoding uses vLLM's `guided_json` extra parameter; check the field name against
    the pinned vLLM version when P4 starts (newer releases also accept `structured_outputs`).
    """

    def __init__(self, base_url: str, temperature: float = 0.2, seed: int = 1234) -> None:
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.seed = seed

    def generate(self, messages: list[Message], adapter: str) -> str:
        payload = {
            "model": adapter,  # vLLM serves each LoRA under its adapter name
            "messages": messages,
            "temperature": self.temperature,
            "seed": self.seed,
            "guided_json": IRACAnswer.model_json_schema(),
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            body = json.loads(r.read())
        return str(body["choices"][0]["message"]["content"])


class OllamaClient:
    """Client for a local Ollama server (native /api/chat), for laptop development.

    Ollama has no LoRA adapters, so every adapter name maps to the one base `model`. JSON output
    is enforced with Ollama's structured outputs (`format` = the IRACAnswer JSON schema).
    `think` is sent only when set: thinking models (e.g. qwen3) accept it, others may reject it.
    `num_ctx` is always sent: Ollama's default window (a few thousand tokens) silently cuts
    long prompts, and a bundle with judgment passages is long.
    """

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.2,
        seed: int = 1234,
        think: bool | None = None,
        timeout: float = 300,
        num_ctx: int = 16384,
    ) -> None:
        self.model = model
        self.num_ctx = num_ctx
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.seed = seed
        self.think = think
        self.timeout = timeout

    def generate(self, messages: list[Message], adapter: str) -> str:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": IRACAnswer.model_json_schema(),
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            body = json.loads(r.read())
        return str(body["message"]["content"])

    def chat(self, messages: list[Message], max_tokens: int = 500) -> str:
        """Plain conversational reply (no JSON schema), for questions and small talk."""
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": 8192,
                "num_predict": max_tokens,
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            body = json.loads(r.read())
        return str(body["message"]["content"])

    def available_models(self) -> list[str]:
        """Names of models pulled into the local Ollama server."""
        with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=5) as r:
            body = json.loads(r.read())
        return [str(m["name"]) for m in body.get("models", [])]
