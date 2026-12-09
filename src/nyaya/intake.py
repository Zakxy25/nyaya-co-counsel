"""Front door: sort each message into a greeting, a question, or the facts of a matter.

The IRAC pipeline is built for case facts. Sent "hello" or "what is bail?", it searches
111k passages, forces an ISSUE/RULE/APPLICATION/CONCLUSION answer, fails the checks and asks
again: two minutes for a nonsense answer. So messages are sorted first:

- "greeting": hello / thanks / bye → instant canned reply, no model call;
- "chat": a question or general message → a short conversational answer (nyaya.chat);
- "matter": facts of a case → the full IRAC pipeline.
"""

from __future__ import annotations

import re

_GREETING = re.compile(
    r"^\W*(?:hi+|hello+|hey+|hiya|yo|namaste|namaskar|good\s+(?:morning|afternoon|evening|night)"
    r"|thanks?(?:\s+you)?|thank\s+you|ty|ok(?:ay)?|cool|bye|goodbye|see\s+you"
    r"|how\s+are\s+you|what'?s\s+up|sup|who\s+are\s+you|what\s+can\s+you\s+do|help)\b",
    re.I,
)
_LEGAL = re.compile(
    r"\d|\{\{|\b(?:sections?|sec|act|code|sanhita|adhiniyam|bnss?|bsa|ipc|crpc|iea|ibc|fir|"
    r"bail|court|police|offen[cs]e|crime|criminal|accused|victim|complain\w*|arrest\w*|"
    r"cheat\w*|fraud\w*|theft|stole\w*|murder\w*|assault\w*|threat\w*|extort\w*|rape|"
    r"dowry|cruelty|defam\w*|quash\w*|insolven\w*|bankrupt\w*|creditor|debtor|compan\w*|"
    r"director\w*|liquidat\w*|evidence|witness\w*|charge\w*|trial|appeal|petition|"
    r"cyber\w*|otp|scam\w*|hack\w*|maintenance|rera|builder|promoter|allottee\w*|flat|"
    r"apartment|possession|refund\w*|consumer\w*|deficiency|warranty|defective)\b",
    re.I,
)

HELP = (
    "I'm a legal research assistant for Indian criminal, insolvency, company, consumer and real-estate (RERA) law. Ask me a "
    "question (*“what is anticipatory bail?”*), or describe **what happened, when, and what "
    "your client wants**, and I'll return an IRAC analysis (issues, rule, application, "
    "conclusion) with the sections and Supreme Court judgments it relies on.\n\n"
    "For example: *“On 3 March 2025 my client received a call from someone posing as a "
    "bank officer, shared an OTP and lost ₹2 lakh. An FIR was filed on 5 March 2025. What "
    "offences apply and what should he do?”*"
)


_DATE = re.compile(
    r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{1,2}\b",
    re.I,
)
_FACTS = re.compile(
    r"\b(?:my|our|his|her)\s+(?:client|sister|brother|friend|wife|husband|son|daughter|"
    r"father|mother|company|neighbou?r|employer|employee|landlord|tenant|partner)\b"
    r"|\bsomeone\b|\bsomebody\b|\b(?:was|were|has\s+been|have\s+been|got)\s+(?:arrested|"
    r"cheated|threatened|assaulted|beaten|harassed|robbed|scammed|defrauded|sued|charged|"
    r"booked|detained|attacked|blackmailed|stalked)\b"
    r"|\b(?:he|she|they|i)\s+(?:took|stole|cheated|threatened|hit|beat|sent|posted|"
    r"transferred|refused|filed|lost|paid|received|borrowed|signed)\b|\bFIR\b",
    re.I,
)
MATTER_WORDS = 25


def classify(message: str, sections_in_issue: list[str] | None = None) -> str:
    """'greeting', 'chat' or 'matter' (see module docstring)."""
    text = message.strip()
    words = re.findall(r"\w+", text)
    if sections_in_issue:
        return "matter"
    if conversational_reply(text) is not None:
        return "greeting"
    if "{{" in text or _DATE.search(text) or len(words) >= MATTER_WORDS:
        return "matter"
    if len(words) >= 10 and _FACTS.search(text):
        return "matter"
    return "chat"


def conversational_reply(message: str) -> str | None:
    """Instant reply for greetings, thanks and goodbyes; None for anything else."""
    text = message.strip()
    words = re.findall(r"\w+", text)
    if not words:
        return HELP
    if _GREETING.match(text) and len(words) <= 6 and not _LEGAL.search(text):
        if re.match(r"^\W*(?:thanks?|thank\s+you|ty)\b", text, re.I):
            return "You're welcome. Send another matter whenever you're ready."
        if re.match(r"^\W*(?:bye|goodbye|see\s+you)\b", text, re.I):
            return "Goodbye."
        return "Hello! " + HELP
    return None
