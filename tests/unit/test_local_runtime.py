import json
from typing import Any

import pytest

from nyaya.generation.llm import OllamaClient


class _Resp:
    def __init__(self, body: dict[str, Any]) -> None:
        self._raw = json.dumps(body).encode()

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *a: object) -> None:
        return None

    def read(self) -> bytes:
        return self._raw


def test_generate_sends_schema_and_returns_content(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_urlopen(req: Any, timeout: float) -> _Resp:
        seen["url"] = req.full_url
        seen["payload"] = json.loads(req.data)
        return _Resp({"message": {"role": "assistant", "content": '{"ok": 1}'}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OllamaClient(model="qwen2.5:7b", base_url="http://localhost:11434/")
    out = client.generate([{"role": "user", "content": "hi"}], adapter="lora-criminal")

    assert out == '{"ok": 1}'
    assert seen["url"] == "http://localhost:11434/api/chat"
    p = seen["payload"]
    assert p["model"] == "qwen2.5:7b"  # adapter name is ignored: one base model
    assert p["stream"] is False
    assert p["format"]["title"] == "IRACAnswer"
    assert p["options"]["num_ctx"] == 16384  # never rely on the short default window
    assert "think" not in p


def test_think_flag_sent_only_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_urlopen(req: Any, timeout: float) -> _Resp:
        seen["payload"] = json.loads(req.data)
        return _Resp({"message": {"content": "{}"}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    OllamaClient(model="qwen3:8b", think=False).generate([], adapter="x")
    assert seen["payload"]["think"] is False


def test_available_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda url, timeout: _Resp({"models": [{"name": "qwen2.5:7b"}, {"name": "qwen3:8b"}]}),
    )
    assert OllamaClient().available_models() == ["qwen2.5:7b", "qwen3:8b"]


def test_dev_corpus_matches_fixture() -> None:
    from pathlib import Path

    from conftest import FIXTURE_DOCS
    from nyaya.retrieval.memory import load_documents

    root = Path(__file__).resolve().parents[2]
    assert load_documents(root / "data/corpus/dev_seed.jsonl") == FIXTURE_DOCS
