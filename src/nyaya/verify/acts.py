"""How answers name Acts and sections, shared by the citation, RULE and old-law checks.

The model writes the same provision many ways: "Section 318(4) BNS", "BNS Section 318(4)",
"BNS 318(4)", "Section 318(4) of the Bharatiya Nyaya Sanhita, 2023", "Sections 66C and 66D of
the IT Act". Every form must resolve to the same ID ("BNS:318(4)") or it escapes the checks.
A section of an Act that is not in the app's sources ("Section 138 of the Negotiable
Instruments Act") is reported as such rather than skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# code → how answers name it. Longer names first within each pattern; BNSS before BNS.
ACT_NAMES: dict[str, str] = {
    "BNSS": r"BNSS|Bharatiya\s+Nagarik\s+Suraksha\s+Sanhita(?:,?\s*2023)?",
    "BNS": r"BNS|Bharatiya\s+Nyaya\s+Sanhita(?:,?\s*2023)?",
    "BSA": r"BSA|Bharatiya\s+Sakshya\s+Adhiniyam(?:,?\s*2023)?",
    "IPC": r"IPC|I\.\s?P\.\s?C\.?|(?:Indian\s+)?Penal\s+Code(?:,?\s*1860)?",
    "CrPC": r"CrPC|Cr\.\s?P\.\s?C\.?|Code\s+of\s+Criminal\s+Procedure(?:,?\s*1973)?",
    "IEA": r"IEA|(?:Indian\s+)?Evidence\s+Act(?:,?\s*1872)?",
    "ITA": r"Information\s+Technology\s+Act(?:,?\s*2000)?|I\.?T\.?\s+Act(?:,?\s*2000)?|ITA",
    "IBC": r"IBC|I\s?&\s?B\s+Code|Insolvency\s+and\s+Bankruptcy\s+Code(?:,?\s*2016)?",
    "CA2013": r"Companies\s+Act,?\s*2013|CA\s?2013",
    "RERA": r"Real\s+Estate\s+\(Regulation\s+and\s+Development\)\s+Act(?:,?\s*2016)?"
    r"|RERA(?:\s+Act)?(?:,?\s*2016)?",
    # the repealed 1986 Act is NOT this one: leave it to the unknown-Act rule
    "CPA": r"Consumer\s+Protection\s+Act(?!,?\s*1986)(?:,?\s*2019)?|CPA(?:,?\s*2019)?",
}
# Abbreviations that may be followed directly by a number: "IPC 420", "BNS 318(4)".
_BARE = r"BNSS|BNS|BSA|IPC|CrPC|IEA|IBC|ITA|RERA|CPA"

_ANY_ACT = "|".join(f"(?:{p})" for p in ACT_NAMES.values())
_NUM = r"\d+[A-Z]{0,2}(?:\(\d+[a-z]?\))*(?:\([a-z]{1,4}\))?"
_SEC = r"(?:[Ss]ections?|[Ss]ecs?\.|Ss?\.|§§?)"
_LIST = rf"{_NUM}(?:\s*(?:,|and|&|or|to|/)\s*{_NUM})*"
# A name ending in Act/Code/Rules, e.g. "Negotiable Instruments Act, 1881".
_OTHER = r"(?:[A-Z][\w&().'-]*\s+){1,7}(?:Act|Code|Rules|Sanhita|Adhiniyam)(?:,?\s*\d{4})?"
_NOT_YEAR = r"(?!(?:18|19|20)\d\d\b)"

MENTION = re.compile(
    rf"{_SEC}\s*(?P<l1>{_LIST})\s*(?:of\s+|under\s+)?(?:the\s+)?(?P<a1>{_ANY_ACT})(?![\w])"
    rf"|{_SEC}\s*(?P<l2>{_LIST})\s*(?:of|under)\s+(?:the\s+)?(?P<other>{_OTHER})"
    rf"|(?<![\w])(?P<a3>{_ANY_ACT})\s*(?:,\s*)?{_SEC}\s*(?P<l3>{_LIST})"
    rf"|(?<![\w])(?P<a4>{_BARE})\s+{_NOT_YEAR}(?P<l4>{_NUM})(?![\w])"
)


def act_code(name: str) -> str | None:
    """'Bharatiya Nyaya Sanhita, 2023' → 'BNS'; an Act outside the sources → None."""
    for code, pattern in ACT_NAMES.items():
        if re.fullmatch(pattern, name.strip(), re.I):
            return code
    return None


def names(code: str) -> re.Pattern[str]:
    """Pattern for any way of naming one Act, as a whole word."""
    return re.compile(rf"(?<![\w])(?:{ACT_NAMES[code]})(?![\w])")


def section_id(code: str, number: str) -> str:
    head, paren, tail = number.strip().partition("(")
    return f"{code}:{head.upper()}{paren}{tail.lower()}"


@dataclass(frozen=True)
class Mention:
    span: str
    act: str | None  # code, or None for an Act outside the sources
    act_name: str
    sections: tuple[str, ...]  # IDs such as "BNS:318(4)"; numbers as written if act is None


def mentions(text: str) -> list[Mention]:
    out: list[Mention] = []
    for m in MENTION.finditer(text):
        name = m.group("a1") or m.group("a3") or m.group("a4") or m.group("other") or ""
        listed = m.group("l1") or m.group("l2") or m.group("l3") or m.group("l4") or ""
        numbers = re.findall(_NUM, listed)
        code = act_code(name) if not m.group("other") else act_code(name.removeprefix("the "))
        sections = tuple(section_id(code, n) if code else n for n in numbers)
        out.append(Mention(m.group(0), code, name.strip(), sections))
    return out
