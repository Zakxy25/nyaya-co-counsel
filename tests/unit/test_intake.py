"""Small talk and too-short messages are answered at once; legal messages are analysed."""

from __future__ import annotations

import pytest

from conftest import POST_2024_BRIEF, PRE_2024_BRIEF
from nyaya.intake import classify, conversational_reply


@pytest.mark.parametrize(
    "message",
    ["hello", "Hi!", "hey there", "good evening", "namaste", "how are you?", "what can you do",
     "   ", "ok"],
)  # fmt: skip
def test_greetings_get_an_instant_reply(message: str) -> None:
    reply = conversational_reply(message)
    assert reply and "IRAC" in reply
    assert classify(message) == "greeting"


def test_thanks_and_bye_get_short_replies() -> None:
    assert conversational_reply("thank you") == (
        "You're welcome. Send another matter whenever you're ready."
    )
    assert conversational_reply("bye") == "Goodbye."


@pytest.mark.parametrize(
    "message",
    ["what is BNS 318?", "what is anticipatory bail?", "difference between IPC and BNS",
     "tell me something", "write me a poem", "hello, my client was arrested yesterday",
     "help with a cheque fraud"],
)  # fmt: skip
def test_questions_get_a_chat_answer(message: str) -> None:
    assert conversational_reply(message) is None
    assert classify(message) == "chat"


@pytest.mark.parametrize(
    "message",
    [POST_2024_BRIEF, PRE_2024_BRIEF, "{{PERSON_1}} cheated me",
     "On 3 March 2025 my phone was hacked",
     "Someone keeps threatening my sister on Instagram and demanding money from her."],
)  # fmt: skip
def test_case_facts_go_to_the_irac_pipeline(message: str) -> None:
    assert classify(message) == "matter"


def test_sections_in_issue_always_mean_a_matter() -> None:
    assert classify("what now?", ["IPC 420"]) == "matter"
