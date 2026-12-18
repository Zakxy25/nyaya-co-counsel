"""Build the full old-law → new-law crosswalk from published government comparison tables.

Primary source: the section-by-section "comparison summary" tables written by the Central
Academy for Police Training (CAPT), Bhopal, an institute of the Bureau of Police Research &
Development (Ministry of Home Affairs). One table per new Act: BNS↔IPC, BNSS↔CrPC, BSA↔IEA.
Each row gives the new section, its subject, the old section(s) and a summary of the change.

Second, independent source: Uttar Pradesh Police's corresponding-section tables (BNS↔IPC and
BNSS↔CrPC, BSA↔IEA). A primary row is marked `corroborated` when the UP table pairs the same
new and old section numbers.

Every new-law section a row points to is checked against the official BNS / BNSS / BSA text in
`data/corpus/acts.jsonl`; a row whose section is not in the Act is dropped and reported.

    python -m nyaya.ingestion.crosswalk_tables            # download, parse, write YAML
    python -m nyaya.ingestion.crosswalk_tables --offline  # re-parse the saved PDFs

Downloaded PDFs (with SHA-256) are kept in `data/raw/crosswalk/`; the YAML records the URLs and
hashes, so the build is reproducible. None of this is a lawyer's review: it is a faithful copy
of official tables, cross-checked mechanically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

RAW_DIR = Path("data/raw/crosswalk")
ACTS_CORPUS = Path("data/corpus/acts.jsonl")
OUT = Path("src/nyaya/knowledge/data/crosswalk.yaml")
NOTE_CHARS = 400


@dataclass(frozen=True)
class TableSource:
    key: str
    new_act: str
    old_act: str
    publisher: str
    url: str
    role: str  # "primary" | "corroboration"


SOURCES: list[TableSource] = [
    TableSource(
        "capt_bns_ipc",
        "BNS",
        "IPC",
        "CAPT Bhopal (BPR&D, MHA): Comparison summary BNS to IPC",
        "https://www.keralaprisons.gov.in/userfiles/act-and-rules/comparison_summary_BNS_to_IPC.pdf",
        "primary",
    ),
    TableSource(
        "capt_bnss_crpc",
        "BNSS",
        "CrPC",
        "CAPT Bhopal (BPR&D, MHA): Comparison summary BNSS to CrPC",
        "https://keralaprisons.gov.in/userfiles/act-and-rules/comparison_summary_BNSS_to_CrPC.pdf",
        "primary",
    ),
    TableSource(
        "capt_bsa_iea",
        "BSA",
        "IEA",
        "CAPT Bhopal (BPR&D, MHA): Comparison summary BSA to IEA",
        "https://keralaprisons.gov.in/userfiles/act-and-rules/comparison_summary_BSA_to_IEA.pdf",
        "primary",
    ),
    TableSource(
        "up_bns_ipc",
        "BNS",
        "IPC",
        "Uttar Pradesh Police: BNS–IPC comparative table",
        "https://uppolice.gov.in/site/writereaddata/siteContent/Three%20New%20Major%20Acts/"
        "202406281710564823BNS_IPC_Comparative.pdf",
        "corroboration",
    ),
    TableSource(
        "up_bnss_crpc",
        "BNSS",
        "CrPC",
        "Uttar Pradesh Police: corresponding section table of BNSS with repealed Act",
        "https://uppolice.gov.in/site/writereaddata/siteContent/Three%20New%20Major%20Acts/"
        "202407031502194192BNSS2023-20-45.pdf",
        "corroboration",
    ),
    TableSource(
        "up_bsa_iea",
        "BSA",
        "IEA",
        "Uttar Pradesh Police: corresponding section table of BSA with repealed Act",
        "https://uppolice.gov.in/site/writereaddata/siteContent/Three%20New%20Major%20Acts/"
        "202407031507276576BSA2023-9-25.pdf",
        "corroboration",
    ),
]

# ------------------------------------------------------------------ section-id parsing

_NEW_ID = re.compile(r"^(\d+[A-Z]?)\s*((?:\(\s*[0-9a-zA-Z]+\s*\)\s*)*)")
_PROVISO = re.compile(r"(?i)(?:proviso|explanati\s*on|illustration)s?\s+to\s+section\s+(\d+[A-Z]?)")
_OLD_PIECE = re.compile(
    r"^(?:IPC|IEA|CrPC)?\s*(\d+[A-Z]*)(?:\s*-\s*([A-Z]+)\b)?\s*((?:\(\s*[0-9a-zA-Z]+\s*\)\s*)*)"
)
_RANGE = re.compile(r"^(\d+)\s+to\s+(\d+)$")
_NO_OLD = re.compile(r"(?i)^(-+|new.*|nil|none|)$")


def _parens(raw: str) -> str:
    return "".join(f"({p.lower()})" for p in re.findall(r"\(\s*([0-9a-zA-Z]+)\s*\)", raw))


def parse_new_id(cell: str, act: str) -> str | None:
    """'121 (1)' → 'BNS:121(1)'; 'First proviso to section 22' → 'BSA:22'."""
    cell = cell.strip()
    if m := _PROVISO.search(cell):
        return f"{act}:{m.group(1)}"
    m = _NEW_ID.match(cell)
    if not m:
        return None
    return f"{act}:{m.group(1)}{_parens(m.group(2))}"


def parse_old_ids(cell: str, act: str) -> list[str] | None:
    """Old-section cell → ids. None means "no old counterpart" (a new provision).

    Handles '29 and 29A', '54 & 55', '230 to 232, 246', '171-I', '228A (1)/(2)',
    '3, para 1', '2 (wa)', 'IEA 3 Interpretation clause'.
    """
    cell = re.sub(r"\s+", " ", cell.replace("]", "")).strip().rstrip(",.")
    if _NO_OLD.match(cell) or len(cell) > 120:
        return None
    ids: list[str] = []
    base = ""
    for piece in re.split(r",|&|/|\band\b", cell):
        piece = piece.strip()
        if not piece:
            continue
        if r := _RANGE.match(piece):
            ids += [f"{act}:{n}" for n in range(int(r.group(1)), int(r.group(2)) + 1)]
            continue
        if piece.startswith("(") and base:
            ids.append(f"{act}:{base}{_parens(piece)}")
            continue
        m = _OLD_PIECE.match(piece)
        if not m:
            continue  # 'para 1', 'Clause-2' etc. refine a section already captured
        base = m.group(1) + (m.group(2) or "")
        ids.append(f"{act}:{base}{_parens(m.group(3))}")
    return list(dict.fromkeys(ids)) or None


def base_of(sid: str) -> str:
    return sid.split("(")[0]


# ------------------------------------------------------------------ table extraction


def extract_rows(pdf: Path) -> list[list[str]]:
    import pymupdf

    rows: list[list[str]] = []
    with pymupdf.open(pdf) as doc:  # type: ignore[no-untyped-call,unused-ignore]
        for page in doc:
            for table in page.find_tables().tables:
                for r in table.extract():
                    rows.append([re.sub(r"\s+", " ", c or "").strip() for c in r])
    return rows


@dataclass
class PrimaryRow:
    new: str
    subject: str
    old: list[str] | None
    note: str


def parse_capt(rows: list[list[str]], src: TableSource) -> list[PrimaryRow]:
    """CAPT tables: BNS/BNSS = [new, subject, old, summary]; BSA = [new, old, subject, summary]."""
    out: list[PrimaryRow] = []
    for r in rows:
        cells = [c for c in r if c]
        if len(cells) < 3:
            continue
        new = parse_new_id(cells[0], src.new_act)
        if new is None:
            continue
        if src.new_act == "BSA":
            old_cell, subject = cells[1], cells[2]
        else:
            subject, old_cell = cells[1], cells[2]
        note = cells[3] if len(cells) > 3 else ""
        out.append(
            PrimaryRow(new, subject.rstrip(". "), parse_old_ids(old_cell, src.old_act), note)
        )
    return out


@dataclass
class Corroboration:
    pairs: set[tuple[str, str]] = field(default_factory=set)  # (new base, old base)
    deleted: set[str] = field(default_factory=set)  # old base ids with no counterpart


_UP_NUM = re.compile(r"^(\d+[A-Z]?)\s*[.(]")
# A section reference inside an old-law cell: '231. Counterfeiting coin. 255.Counterfeiting…',
# '41(2) 41A Notice…', '171-I. Failure…', '151 Arrest…'. Not 'under section 357'.
_UP_OLD_REF = re.compile(
    r"(?:^|(?<=[.\s]))(?<!section )(\d+[A-Z]*)(?:-([A-Z]+))?(?=\s*\.|\s*\(|\s+[A-Z“\"‘]|$)"
)


def up_old_refs(cell: str, act: str) -> list[str]:
    return [f"{act}:{m.group(1)}{m.group(2) or ''}" for m in _UP_OLD_REF.finditer(cell)]


def parse_up(rows: list[list[str]], src: TableSource) -> Corroboration:
    """UP Police tables: two columns [new cell, old cell], each 'N. Heading' or 'N(x)'."""
    c = Corroboration()
    last_new: str | None = None
    for r in rows:
        if len(r) < 2 or not any(r):
            continue
        new_cell, old_cell = r[0], r[1]
        if new_cell.lower().startswith("deleted"):
            c.deleted.update(up_old_refs(old_cell, src.old_act)[:1])
            continue
        if m := _UP_NUM.match(new_cell + " "):
            last_new = f"{src.new_act}:{m.group(1)}"
        if last_new:
            c.pairs.update((last_new, o) for o in up_old_refs(old_cell, src.old_act))
    return c


# ------------------------------------------------------------------ corpus check


def corpus_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            ids.add(json.loads(line)["canonical_id"])
    return ids


def resolve_in_corpus(sid: str, ids: set[str], bases: set[str]) -> str | None:
    """Most specific form of `sid` that the Act's official text has, or None if absent.

    'BSA:2(1)(a)' resolves to 'BSA:2(1)' when the corpus splits only to sub-sections.
    """
    cur = sid
    while True:
        if cur in ids or (cur in bases):
            return cur
        if "(" not in cur:
            return None
        cur = cur[: cur.rfind("(")]


# ------------------------------------------------------------------ build


def download(src: TableSource, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f"{src.key}.pdf"
    req = urllib.request.Request(src.url, headers={"User-Agent": "nyaya-co-counsel/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())
    return dest


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mapping_type(
    old: str | None, new: list[str], merged_into: dict[str, set[str]], note: str
) -> str:
    if old is None:
        return "new"
    if not new:
        return "repealed"
    if len({base_of(n) for n in new}) > 1:
        return "split"
    if any(len({base_of(o) for o in merged_into[n]}) > 1 for n in new):
        return "merged"
    return "one_to_one" if re.match(r"(?i)^\s*no change", note) else "modified"


def build(raw_dir: Path, corpus: Path, offline: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    ids = corpus_ids(corpus)
    bases = {base_of(i) for i in ids}
    sources_meta: list[dict[str, str]] = []
    primary: dict[str, list[PrimaryRow]] = {}
    corro: dict[str, Corroboration] = {}
    for src in SOURCES:
        pdf = raw_dir / f"{src.key}.pdf"
        if not offline or not pdf.exists():
            pdf = download(src, raw_dir)
        table_rows = extract_rows(pdf)
        sources_meta.append(
            {
                "key": src.key,
                "role": src.role,
                "publisher": src.publisher,
                "url": src.url,
                "sha256": sha256(pdf),
            }
        )
        if src.role == "primary":
            primary[src.new_act] = parse_capt(table_rows, src)
        else:
            corro[src.new_act] = parse_up(table_rows, src)

    report: dict[str, Any] = {"dropped": [], "per_act": {}}
    # old id → (new ids, subjects, notes); new-only rows; merged index
    grouped: dict[str, dict[str, Any]] = {}
    new_only: list[dict[str, Any]] = []
    merged_into: dict[str, set[str]] = defaultdict(set)
    for act, prow in primary.items():
        for p in prow:
            resolved = resolve_in_corpus(p.new, ids, bases)
            if resolved is None:
                report["dropped"].append(
                    {"new": p.new, "old": p.old, "why": "not in official Act text"}
                )
                continue
            if p.old is None:
                new_only.append({"new": resolved, "subject": p.subject, "note": p.note, "act": act})
                continue
            for o in p.old:
                g = grouped.setdefault(o, {"new": [], "subjects": [], "notes": [], "act": act})
                if resolved not in g["new"]:
                    g["new"].append(resolved)
                if p.subject not in g["subjects"]:
                    g["subjects"].append(p.subject)
                if p.note and p.note not in g["notes"]:
                    g["notes"].append(p.note)
                merged_into[resolved].add(o)

    rows: list[dict[str, Any]] = []
    for old, g in grouped.items():
        note = " | ".join(g["notes"])
        c = corro.get(g["act"])
        corroborated = c is not None and all(
            (base_of(n), base_of(old)) in c.pairs for n in g["new"]
        )
        rows.append(
            {
                "old": old,
                "new": g["new"],
                "subject": "; ".join(g["subjects"])[:200],
                "mapping_type": _mapping_type(old, g["new"], merged_into, note),
                "source": "official_table",
                "corroborated": corroborated,
                "note": _clip(note),
            }
        )
    # old sections the second table lists as deleted and the primary table never maps
    mapped_old_bases = {base_of(o) for o in grouped}
    for act, c in corro.items():
        for old in sorted(c.deleted - mapped_old_bases, key=_sort_key):
            rows.append(
                {
                    "old": old,
                    "new": [],
                    "subject": "Omitted: no counterpart in the new law",
                    "mapping_type": "repealed",
                    "source": "official_table",
                    "corroborated": False,
                    "note": f"Listed as deleted in the UP Police {act} corresponding-section table; "
                    "the CAPT table gives it no counterpart.",
                }
            )
    covered_new = {n for r in rows for n in r["new"]}
    for n in new_only:
        if n["new"] in covered_new:
            continue  # a new sub-section of a section that also has an old counterpart
        rows.append(
            {
                "old": None,
                "new": [n["new"]],
                "subject": n["subject"][:200],
                "mapping_type": "new",
                "source": "official_table",
                "corroborated": False,
                "note": _clip(n["note"]),
            }
        )
        covered_new.add(n["new"])

    rows.sort(key=lambda r: (_act_order(r), _sort_key(r["old"] or r["new"][0])))
    for act in ("BNS", "BNSS", "BSA"):
        mine = [r for r in rows if _act_order(r) == ("BNS", "BNSS", "BSA").index(act)]
        report["per_act"][act] = {
            "rows": len(mine),
            "old_sections_mapped": sum(1 for r in mine if r["old"] and r["new"]),
            "corroborated": sum(1 for r in mine if r["corroborated"]),
            "new_provisions": sum(1 for r in mine if r["mapping_type"] == "new"),
            "repealed": sum(1 for r in mine if r["mapping_type"] == "repealed"),
            "new_act_sections_covered": len({base_of(n) for r in mine for n in r["new"]}),
            "new_act_sections_total": len({b for b in bases if b.startswith(act + ":")}),
        }
    doc = {
        "version": "1.0.0",
        "transition_date": "2024-07-01",
        "built_at": datetime.now(UTC).strftime("%Y-%m-%d"),
        "sources": sources_meta,
        "rows": rows,
    }
    return doc, report


def _clip(s: str) -> str:
    return s if len(s) <= NOTE_CHARS else s[: NOTE_CHARS - 1].rsplit(" ", 1)[0] + "…"


def _act_order(r: dict[str, Any]) -> int:
    sid = r["old"] or r["new"][0]
    act = sid.split(":")[0]
    return {"IPC": 0, "BNS": 0, "CrPC": 1, "BNSS": 1, "IEA": 2, "BSA": 2}[act]


def _sort_key(sid: str) -> tuple[int, str]:
    m = re.match(r"^[A-Za-z]+:(\d+)(.*)$", sid)
    return (int(m.group(1)), m.group(2)) if m else (0, sid)


HEADER = """\
# Old-law → new-law crosswalk: IPC→BNS, CrPC→BNSS, IEA→BSA (proposal §9.0, §9.4).
#
# GENERATED by `python -m nyaya.ingestion.crosswalk_tables`; do not edit by hand.
# Every row is copied from a published government comparison table (see `sources`), and
# every new-law section was checked against the official text of the Act in acts.jsonl.
#   source: official_table   taken from the CAPT Bhopal (BPR&D, MHA) comparison summaries
#   corroborated: true       the independent UP Police table pairs the same sections
#   verified: false          no lawyer has reviewed the row (kept separate on purpose)
#   note                     the table's own summary of what changed (clipped)
# mapping_type: one_to_one | split | merged | modified | replaced | repealed | new
"""


def write_yaml(doc: dict[str, Any], out: Path) -> None:
    class _Dumper(yaml.SafeDumper):
        pass

    def _flow_list(d: yaml.SafeDumper, data: Iterable[Any]) -> yaml.Node:
        return d.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)

    rows = doc.pop("rows")
    body = yaml.dump(doc, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100)
    _Dumper.add_representer(list, _flow_list)
    lines = ["rows:"]
    for r in rows:
        lines.append(
            "  - "
            + yaml.dump(
                r,
                Dumper=_Dumper,
                sort_keys=False,
                allow_unicode=True,
                default_flow_style=True,
                width=10_000,
            ).strip()
        )
    out.write_text(HEADER + body + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="re-parse saved PDFs, no download")
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--corpus", type=Path, default=ACTS_CORPUS)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    doc, report = build(args.raw_dir, args.corpus, args.offline)
    n = len(doc["rows"])
    write_yaml(doc, args.out)
    (args.raw_dir / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {n} rows to {args.out}")
    for act, s in report["per_act"].items():
        print(f"  {act}: {s}")
    print(f"  dropped (section not in the Act): {len(report['dropped'])}")


if __name__ == "__main__":
    main()
