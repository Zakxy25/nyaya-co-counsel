"""India Code statute ingestion (proposal §9.0).

India Code (indiacode.gov.in, a DSpace repository) stores every section of a central Act as its
own record, with the section text as HTML in `dc.identifier.section_page_note`. This module:

1. fetches all section records of an Act through the public DSpace search API (politely: one
   request at a time, with a pause between pages);
2. saves them unchanged to `data/raw/indiacode/<ACT>.json` with provenance (source URL, fetch
   time, SHA-256), so parsing can be re-run without re-fetching;
3. parses them into `Document`s at sub-section level ("BNS:318(4)"), with the section heading
   prepended, which is what the citation verifier resolves against.

Run:  python -m nyaya.ingestion.indiacode            # fetch + build data/corpus/acts.jsonl
      python -m nyaya.ingestion.indiacode --offline  # rebuild from data/raw only
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from nyaya.retrieval.memory import Document

API = "https://indiacode.gov.in/server/api/discover/search/objects"
USER_AGENT = "Mozilla/5.0 (compatible; nyaya-co-counsel-ingest/0.1)"


class ActSpec(BaseModel):
    code: str  # canonical prefix used in section IDs, e.g. "BNS"
    title: str
    act_id: str  # India Code act_id of the CENTRAL Act


# Act IDs looked up on India Code (central versions only). The repealed IPC, CrPC and IEA are
# not listed: India Code no longer publishes their central section texts.
ACTS: list[ActSpec] = [
    ActSpec(
        code="BNS",
        title="The Bharatiya Nyaya Sanhita, 2023",
        act_id="AC_CEN_5_23_00048_2023-45_1719292564123",
    ),
    ActSpec(
        code="BNSS",
        title="The Bharatiya Nagarik Suraksha Sanhita, 2023",
        act_id="AC_CEN_5_23_00049_202346_1719552320687",
    ),
    ActSpec(
        code="BSA",
        title="The Bharatiya Sakshya Adhiniyam, 2023",
        act_id="AC_CEN_5_23_00049_2023-47_1719292804654",
    ),
    ActSpec(
        code="IBC",
        title="The Insolvency and Bankruptcy Code, 2016",
        act_id="AC_CEN_2_11_00055_201631_1517807328273",
    ),
    ActSpec(
        code="CA2013",
        title="The Companies Act, 2013",
        act_id="AC_CEN_22_29_00008_201318_1517807327856",
    ),
    ActSpec(
        code="ITA",
        title="The Information Technology Act, 2000",
        act_id="AC_CEN_45_76_00001_200021_1517807324077",
    ),
    ActSpec(
        code="RERA",
        title="The Real Estate (Regulation and Development) Act, 2016",
        act_id="AC_CEN_17_19_00033_201616_1517807328405",
    ),
    ActSpec(
        code="CPA",
        title="The Consumer Protection Act, 2019",
        act_id="AC_CEN_21_44_00007_201935_1596441164903",
    ),
]


OMITTED_NOTE = (
    "[NOT IN FORCE: India Code lists this section as omitted. The text below is the former "
    "wording, kept for reference only.]\n"
)


# ---------------------------------------------------------------- fetch
def _get(url: str, timeout: float = 60) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data: dict[str, Any] = json.loads(r.read())
    return data


def _meta(md: dict[str, list[dict[str, str]]], key: str) -> str:
    return (md.get(key) or [{"value": ""}])[0]["value"]


def fetch_act(spec: ActSpec, page_size: int = 100, pause: float = 1.0) -> list[dict[str, str]]:
    """All SECTION records of one Act, as flat dicts of the metadata we use."""
    out: list[dict[str, str]] = []
    page = 0
    while True:
        q = urllib.parse.urlencode(
            {
                "query": f'dc.identifier.act_id:"{spec.act_id}"',
                "dsoType": "ITEM",
                "size": page_size,
                "page": page,
            }
        )
        res = _get(f"{API}?{q}")["_embedded"]["searchResult"]
        for o in res["_embedded"].get("objects", []):
            item = o["_embedded"]["indexableObject"]
            md = item["metadata"]
            if _meta(md, "dc.identifier.collection") != "SECTION":
                continue
            if _meta(md, "dc.identifier.act_id") != spec.act_id:
                continue
            out.append(
                {
                    "uuid": item["uuid"],
                    "title": _meta(md, "dc.title"),
                    "section_number": _meta(md, "dc.identifier.section_number"),
                    "order_number": _meta(md, "dc.identifier.order_number"),
                    "html": _meta(md, "dc.identifier.section_page_note"),
                    "handle_uri": _meta(md, "dc.identifier.uri"),
                }
            )
        page += 1
        if page >= res["page"]["totalPages"]:
            return out
        time.sleep(pause)


def save_raw(spec: ActSpec, records: list[dict[str, str]], raw_dir: Path) -> Path:
    body = json.dumps(records, ensure_ascii=False, sort_keys=True)
    payload = {
        "act": spec.model_dump(),
        "source": API,
        "query": f'dc.identifier.act_id:"{spec.act_id}"',
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(body.encode()).hexdigest(),
        "records": records,
    }
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{spec.code}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), "utf-8")
    return path


# ---------------------------------------------------------------- parse
_BLOCK = re.compile(r"<\s*(br|/p|p|/div|div|hr|/li|li)\b[^>]*>", re.I)
_TAG = re.compile(r"<[^>]+>")
# "(2) …", "(2)The …", or "1[(2) …" / "1 [(2) …" / "2(2) …" where India Code marks amended
# text with a footnote number. The text must start like a provision (capital, quote, marker),
# so a cross-reference that wrapped onto a new line ("(8) by a person …") is not taken.
_SUB = re.compile(
    r"^(?:\d+\s*\[|\d+(?=\())?\((\d+[A-Z]?)\)\s*(?=[A-Z“\"'‘\d\[]|\((?:[a-z]|[ivx]+)\)\s*[A-Z])"
)
# A sub-section that starts mid-line in the source ("…the plan. (3) After…",
# "11A. Heading.--(1) Where…"): break the line before it. Requiring a capital letter after the
# number keeps cross-references like "sub-section (1), it may…" on their line.
_INLINE_BREAK = re.compile(r"(?<=[.\-—–:])[ \t]*(?=(?:\d+\s*\[)?\(\d+[A-Z]?\)\s*[A-Z“\"])")
# Text before "(1)" that only introduces the list ("In this Act, … requires,--"), or is the
# section's own heading line ("1[11A. Disposal of applications …").
_INTRO_END = re.compile(r"(--|—|–|:|,)\s*$")
_HEADING_LINE = re.compile(r"^(?:\d+\s*\[)?\d+[A-Z]*\.\s")
_SECTION_NO = re.compile(r"^\d+[A-Z]*$")


def html_to_text(raw: str) -> str:
    text = _BLOCK.sub("\n", raw)
    text = html.unescape(_TAG.sub("", text)).replace("\xa0", " ")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def split_subsections(text: str) -> list[tuple[str | None, str]]:
    """Split section text into (sub-section number, text) parts.

    Lines starting "(1)", "(2)" … begin a new sub-section; following lines (clauses, provisos,
    explanations, illustrations) stay with it. Text before the first "(1)" — or the whole
    section when it has no sub-sections — is returned with number None.

    If substantive text comes before "(1)" (e.g. an offence followed by an Explanation whose
    clauses are numbered), the numbers are not sub-sections and the section is kept whole.
    """
    text = _INLINE_BREAK.sub("\n", text)
    parts: list[tuple[str | None, list[str]]] = [(None, [])]
    last = 0
    for line in text.splitlines():
        m = _SUB.match(line)
        num = int(m.group(1).rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")) if m else 0
        # Accept only an increasing number with a small jump (sub-sections omitted by amendment
        # leave gaps), or an inserted one like (2A) after (2). This keeps a "(2)" inside a
        # clause list or a quoted cross-reference from starting a false sub-section.
        if m and ((last == 0 and num == 1) or last < num <= last + 5):
            parts.append((m.group(1), [line]))
            last = num
        elif m and m.group(1)[-1].isalpha() and num == last and last > 0:
            parts.append((m.group(1), [line]))
        else:
            parts[-1][1].append(line)
    out = [(n, "\n".join(ls).strip()) for n, ls in parts]
    out = [(n, t) for n, t in out if t]
    lead = out[0][1] if out and out[0][0] is None else ""
    is_intro = _INTRO_END.search(lead) or _HEADING_LINE.match(lead)
    if lead and len(out) > 1 and (len(lead.splitlines()) > 1 or not is_intro):
        return [(None, text.strip())]
    return out


def parse_act(spec: ActSpec, records: list[dict[str, str]]) -> list[Document]:
    docs: list[Document] = []
    seen: set[str] = set()
    for rec in sorted(records, key=lambda r: int(r["order_number"] or 0)):
        sec = rec["section_number"].strip().upper()
        if not _SECTION_NO.match(sec):
            continue  # schedules, forms and unnumbered records
        heading = rec["title"].strip().rstrip(".")
        body = html_to_text(rec["html"])
        if not body:
            continue
        url = f"https://indiacode.gov.in/items/{rec['uuid']}"
        parts = split_subsections(body)
        numbered = [p for p in parts if p[0] is not None]
        if not numbered:
            chunks = [(f"{spec.code}:{sec}", f"{spec.code} Section {sec}: {heading}", body)]
        else:
            lead = "\n".join(t for n, t in parts if n is None)
            chunks = [
                (
                    f"{spec.code}:{sec}({n})",
                    f"{spec.code} Section {sec}({n}): {heading}",
                    f"{lead}\n{t}".strip(),
                )
                for n, t in numbered
            ]
        for cid, title, text in chunks:
            if cid in seen:
                continue
            if heading.strip().lower() == "omitted":
                # India Code keeps the old wording of an omitted section (e.g. IT Act 66A,
                # struck down in 2015). Say so up front, so it is never read as law in force.
                text = OMITTED_NOTE + text
            seen.add(cid)
            docs.append(
                Document(
                    canonical_id=cid,
                    kind="S",
                    acts=[spec.code],
                    title=title,
                    text=text,
                    source_url=url,
                )
            )
    return docs


def build_corpus(raw_dir: Path, out: Path, codes: list[str] | None = None) -> dict[str, int]:
    counts: dict[str, int] = {}
    with out.open("w", encoding="utf-8") as f:
        for spec in ACTS:
            if codes and spec.code not in codes:
                continue
            path = raw_dir / f"{spec.code}.json"
            if not path.exists():
                continue
            records = json.loads(path.read_text("utf-8"))["records"]
            docs = parse_act(spec, records)
            counts[spec.code] = len(docs)
            for d in docs:
                f.write(d.model_dump_json(exclude_none=True) + "\n")
    return counts


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=root / "data/raw/indiacode")
    ap.add_argument("--out", type=Path, default=root / "data/corpus/acts.jsonl")
    ap.add_argument("--acts", nargs="*", help="subset of act codes, e.g. BNS BNSS")
    ap.add_argument("--offline", action="store_true", help="parse saved raw files only")
    args = ap.parse_args()

    if not args.offline:
        for spec in ACTS:
            if args.acts and spec.code not in args.acts:
                continue
            records = fetch_act(spec)
            path = save_raw(spec, records, args.raw_dir)
            print(f"fetched {spec.code:7} {len(records):4} records -> {path}")
            time.sleep(1.0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts = build_corpus(args.raw_dir, args.out, args.acts)
    for code, n in counts.items():
        print(f"parsed  {code:7} {n:4} documents")
    print(f"wrote {sum(counts.values())} documents -> {args.out}")


if __name__ == "__main__":
    main()
