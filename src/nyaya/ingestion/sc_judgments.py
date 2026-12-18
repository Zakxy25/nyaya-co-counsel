"""Supreme Court judgment ingestion (proposal §9.0) from the AWS Open Data copy.

Source: "Indian Supreme Court Judgments" (Dattam Labs, CC-BY-4.0), a bulk mirror of the
Supreme Court's own digital SCR judgments: s3://indian-supreme-court-judgments. The Court's
portals put search behind a CAPTCHA, so this mirror is used instead (decided with the user).

Two stages, so parsing can be re-run without re-reading PDFs:

1. `extract`: for each yearly English tar in data/raw/sc/tar/, read every PDF (PyMuPDF), clean
   page furniture, find the Acts the judgment deals with, and keep it if any is one of ours
   (IPC/CrPC/IEA, BNS/BNSS/BSA, IBC, Companies Act 2013). Kept judgments go to
   data/raw/sc/judgments/<year>.jsonl with metadata, provenance (source URL, SHA-256 of the
   PDF, licence), headnote and numbered paragraphs.
2. `build`: turn the kept judgments into `Document`s, one per paragraph (long paragraphs split
   into parts) plus one clearly labelled SCR headnote per judgment, at
   data/corpus/sc_judgments.jsonl.

Two PDF formats exist: digital SCR (recent years) with "List of Acts" and "Headnotes"
sections, and OCR scans of the printed reports (older years) with margin letters and OCR
errors. Acts are taken from "List of Acts" when present, else from mention counts.

Run:  python -m nyaya.ingestion.sc_judgments extract   # needs data/raw/sc/tar/english_*.tar
      python -m nyaya.ingestion.sc_judgments build
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from nyaya.retrieval.memory import Document

BUCKET = "https://indian-supreme-court-judgments.s3.amazonaws.com"
LICENCE = "CC-BY-4.0"
ATTRIBUTION = (
    "Indian Supreme Court Judgments, Dattam Labs, Registry of Open Data on AWS "
    "(https://registry.opendata.aws/indian-supreme-court-judgments/), CC-BY-4.0"
)

# Act → regex. A judgment on an old Act is also tagged with its new counterpart, so a
# precedent on IPC §420 is retrieved for a BNS §318 matter (proposal §2.3 A).
ACT_PATTERNS: dict[str, re.Pattern[str]] = {
    "IPC": re.compile(r"Penal Code|\bI\.\s?P\.\s?C\b|\bIPC\b"),
    "CrPC": re.compile(r"Code of Criminal Procedure|\bCr\.?\s?P\.?\s?C\b"),
    "IEA": re.compile(r"Evidence Act"),
    "BNS": re.compile(r"Bharatiya Nyaya Sanhita|\bBNS\b"),
    "BNSS": re.compile(r"Nagarik Suraksha Sanhita|\bBNSS\b"),
    "BSA": re.compile(r"Sakshya Adhiniyam|\bBSA\b"),
    "IBC": re.compile(r"Insolvency and Bankruptcy Code|\bIBC\b|\bI&B Code\b"),
    "CA2013": re.compile(r"Companies Act,?\s*2013"),
}
NEW_COUNTERPART = {"IPC": "BNS", "CrPC": "BNSS", "IEA": "BSA"}
MIN_MENTIONS = 3  # for OCR-era judgments without a "List of Acts"


class Paragraph(BaseModel):
    num: int | None
    text: str


class Judgment(BaseModel):
    case_id: str  # neutral citation, e.g. "2026 INSC 39"
    citation: str  # e.g. "[2026] 1 S.C.R. 424"
    title: str
    decision_date: str
    year: int
    path: str  # e.g. "2026_1_424_438"
    acts: list[str]
    acts_source: str  # "list_of_acts" | "mentions"
    format: str  # "digital" | "ocr"
    headnote: str
    paragraphs: list[Paragraph]
    source_url: str
    archive_url: str
    pdf_sha256: str
    licence: str = LICENCE
    attribution: str = ATTRIBUTION
    extracted_at: str


# ---------------------------------------------------------------- cleaning
_PAGE_HEAD = re.compile(r"^\[\d{4}\]\s*\d*\s*S\.?\s?C\.?\s?R\.?(\s*\d+)?\s*(:.*)?$")
_FURNITURE = re.compile(
    r"^(?:[A-H]|\d{1,4}|Digital Supreme Court Reports|Supreme Court Reports|S\.C\.R\.)\s*$"
)


def clean_lines(text: str) -> list[str]:
    """Drop page headers, page numbers, margin letters and running titles."""
    lines = [ln.strip() for ln in text.splitlines()]
    counts = Counter(ln for ln in lines if 0 < len(ln) < 90)
    out = []
    for ln in lines:
        if not ln or _PAGE_HEAD.match(ln) or _FURNITURE.match(ln):
            continue
        if counts[ln] >= 3 and not re.match(r"^\d{1,3}\.", ln):  # running title
            continue
        out.append(ln)
    return out


def _section(text: str, start: str, ends: list[str]) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    i += len(start)
    j = min((k for k in (text.find(e, i) for e in ends) if k >= 0), default=len(text))
    return text[i:j].strip()


def acts_from_list(list_of_acts: str) -> list[str]:
    return [a for a, p in ACT_PATTERNS.items() if p.search(list_of_acts)]


def acts_from_mentions(text: str, minimum: int = MIN_MENTIONS) -> list[str]:
    return [a for a, p in ACT_PATTERNS.items() if len(p.findall(text)) >= minimum]


def with_counterparts(acts: list[str]) -> list[str]:
    return sorted({*acts, *(NEW_COUNTERPART[a] for a in acts if a in NEW_COUNTERPART)})


# ---------------------------------------------------------------- paragraphs
_PARA = re.compile(r"^(\d{1,3})\.(?:\s+|$)(.*)$")
_BODY_START = re.compile(
    r"Judgment / Order of the Supreme Court|judgment of the court was (?:delivered|pronounced)"
    r"|^\s*J\s?U\s?D\s?G\s?M\s?E\s?N\s?T\s*$|^\s*O\s?R\s?D\s?E\s?R\s*$",
    re.I | re.M,
)
_TAIL = re.compile(r"^(Result of the case:|†\s*Headnotes prepared by|Headnotes prepared by)", re.I)


def split_paragraphs(lines: list[str]) -> list[Paragraph]:
    """Numbered paragraphs "1.", "2." … in sequence; text before "1." is dropped."""
    paras: list[Paragraph] = []
    cur: list[str] | None = None
    last = 0
    for ln in lines:
        if _TAIL.match(ln):
            break
        m = _PARA.match(ln)
        num = int(m.group(1)) if m else 0
        if m and ((last == 0 and num == 1) or last < num <= last + 3):
            if cur is not None:
                paras.append(Paragraph(num=last, text=" ".join(cur).strip()))
            cur, last = [m.group(2)] if m.group(2) else [], num
        elif cur is not None:
            cur.append(ln)
    if cur is not None:
        paras.append(Paragraph(num=last, text=" ".join(cur).strip()))
    return [p for p in paras if len(p.text) >= 40]


def parse_pdf_text(raw: str) -> tuple[str, list[str], str, str, list[Paragraph]]:
    """(format, acts, acts_source, headnote, paragraphs) from a judgment's raw PDF text."""
    digital = "List of Acts" in raw or "Headnotes" in raw
    if digital:
        acts = acts_from_list(_section(raw, "List of Acts", ["List of Keywords", "Case Arising"]))
        source = "list_of_acts"
        issue = _section(raw, "Issue for Consideration", ["Headnotes"])
        held = _section(raw, "Headnotes", ["Case Law Cited", "List of Acts", "List of Keywords"])
        headnote = " ".join(" ".join([issue, held]).replace("†", "").split())
    else:
        acts, source = acts_from_mentions(raw), "mentions"
        m = re.search(r"(?:APPELLATE|ORIGINAL) JURISDICTION", raw)
        headnote = " ".join(" ".join(clean_lines(raw[: m.start() if m else 3000])).split())
    m = _BODY_START.search(raw)
    body = raw[m.end() :] if m else raw
    paragraphs = split_paragraphs(clean_lines(body))
    if digital and not acts:  # digital PDF without a usable List of Acts
        acts, source = acts_from_mentions(raw), "mentions"
    return ("digital" if digital else "ocr"), acts, source, headnote, paragraphs


# ---------------------------------------------------------------- extract
def load_metadata(meta_dir: Path) -> dict[str, dict[str, Any]]:
    import pyarrow.parquet as pq

    by_path: dict[str, dict[str, Any]] = {}
    for f in sorted(meta_dir.glob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            by_path[str(r["path"])] = r
    return by_path


def iter_tar_pdfs(tar_path: Path) -> Iterator[tuple[str, bytes]]:
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if m.isfile() and m.name.endswith("_EN.pdf"):
                f = tf.extractfile(m)
                if f is not None:
                    yield Path(m.name).name, f.read()


def pdf_text(data: bytes) -> str:
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as doc:  # type: ignore[no-untyped-call,unused-ignore]
        return "\n".join(str(p.get_text()) for p in doc)


def extract_year(year: int, raw_dir: Path, meta: dict[str, dict[str, Any]]) -> dict[str, int]:
    tar_path = raw_dir / "tar" / f"english_{year}.tar"
    out_dir = raw_dir / "judgments"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: Counter[str] = Counter()
    now = datetime.now(UTC).isoformat(timespec="seconds")
    with (out_dir / f"{year}.jsonl").open("w", encoding="utf-8") as out:
        for name, data in iter_tar_pdfs(tar_path):
            stats["pdfs"] += 1
            path = name.removesuffix("_EN.pdf")
            md = meta.get(path)
            if md is None:
                stats["no_metadata"] += 1
                continue
            try:
                raw = pdf_text(data)
            except Exception:
                stats["unreadable"] += 1
                continue
            fmt, acts, source, headnote, paras = parse_pdf_text(raw)
            stats[fmt] += 1
            if not acts:
                stats["skipped_no_relevant_act"] += 1
                continue
            if not paras:
                stats["skipped_no_paragraphs"] += 1
                continue
            j = Judgment(
                case_id=str(md.get("case_id") or ""),
                citation=str(md.get("citation") or ""),
                title=str(md.get("title") or ""),
                decision_date=str(md.get("decision_date") or ""),
                year=year,
                path=path,
                acts=with_counterparts(acts),
                acts_source=source,
                format=fmt,
                headnote=headnote,
                paragraphs=paras,
                source_url=f"{BUCKET}/data/pdf/year={year}/english/{name}",
                archive_url=f"{BUCKET}/data/tar/year={year}/english/english.tar",
                pdf_sha256=hashlib.sha256(data).hexdigest(),
                extracted_at=now,
            )
            out.write(j.model_dump_json() + "\n")
            stats["kept"] += 1
    return dict(stats)


# ---------------------------------------------------------------- build
MAX_CHARS = 2500
# Short procedural lines that carry no law ("Pending applications, if any, stand disposed of.",
# "We have heard learned counsel for the parties."). Only paragraphs under 200 characters.
_BOILERPLATE = re.compile(
    r"pending (?:interlocutory )?applications?|(?:heard|considered the submissions of|"
    r"submissions made by) (?:the )?learned (?:senior )?counsel|no order as to costs",
    re.I,
)


def is_boilerplate(text: str) -> bool:
    return len(text) < 200 and bool(_BOILERPLATE.search(text))


def case_name(title: str) -> str:
    return " ".join(title.replace(" versus ", " v. ").split())


def canonical_id(j: Judgment) -> str:
    m = re.match(r"(\d{4})\s*INSC\s*(\d+)", j.case_id)
    if m:
        return f"SC:{m.group(1)}:INSC:{m.group(2)}"
    return "SC:" + re.sub(r"[^A-Z0-9]+", "-", (j.citation or j.path).upper()).strip("-")


def _parts(text: str, limit: int = MAX_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    sentences = re.split(r"(?<=[.;:])\s+", text)
    parts, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) > limit:
            parts.append(cur.strip())
            cur = ""
        cur += s + " "
    if cur.strip():
        parts.append(cur.strip())
    return parts


def judgment_documents(j: Judgment) -> list[Document]:
    name, cid = case_name(j.title), canonical_id(j)
    cite = j.citation or j.case_id
    docs: list[Document] = []
    if j.headnote:
        docs.append(
            Document(
                canonical_id=cid,
                kind="J",
                acts=j.acts,
                title=f"{name}, {cite} — SCR headnote (reporter's summary, not the judgment)",
                text=_parts(j.headnote, 3000)[0],
                source_url=j.source_url,
            )
        )
    for p in j.paragraphs:
        if is_boilerplate(p.text):
            continue
        parts = _parts(p.text)
        for n, text in enumerate(parts, 1):
            suffix = f" (part {n} of {len(parts)})" if len(parts) > 1 else ""
            docs.append(
                Document(
                    canonical_id=cid,
                    kind="J",
                    acts=j.acts,
                    title=f"{name}, {cite}, para {p.num}{suffix}",
                    text=text,
                    source_url=j.source_url,
                    para=p.num,
                )
            )
    return docs


def build(raw_dir: Path, out: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    with out.open("w", encoding="utf-8") as f:
        for path in sorted((raw_dir / "judgments").glob("*.jsonl")):
            for line in path.read_text("utf-8").splitlines():
                j = Judgment.model_validate_json(line)
                counts["judgments"] += 1
                for d in judgment_documents(j):
                    f.write(d.model_dump_json(exclude_none=True) + "\n")
                    counts["documents"] += 1
    return dict(counts)


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stage", choices=["extract", "build"])
    ap.add_argument("--raw-dir", type=Path, default=root / "data/raw/sc")
    ap.add_argument("--out", type=Path, default=root / "data/corpus/sc_judgments.jsonl")
    ap.add_argument("--years", type=int, nargs="*")
    args = ap.parse_args()
    if args.stage == "extract":
        meta = load_metadata(args.raw_dir / "metadata")
        tars = sorted((args.raw_dir / "tar").glob("english_*.tar"))
        for t in tars:
            year = int(t.stem.split("_")[1])
            if args.years and year not in args.years:
                continue
            print(year, json.dumps(extract_year(year, args.raw_dir, meta)), flush=True)
    else:
        print(json.dumps(build(args.raw_dir, args.out)))


if __name__ == "__main__":
    main()
