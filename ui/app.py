"""Nyaya Co-Counsel: local advocate workbench (Streamlit + Ollama).

One brief in, one checked IRAC answer out. Every answer goes through the full pipeline (PII
gateway, regime decision, retrieval, generation, IRAC/citation/PII checks) and fails closed.

Run:  ollama serve   (if not already running)
      .venv/bin/streamlit run ui/app.py
"""

from __future__ import annotations

import urllib.error
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from nyaya.chat import answer as chat_answer
from nyaya.generation.llm import Message, OllamaClient
from nyaya.intake import classify, conversational_reply
from nyaya.pii.gateway import reidentify
from nyaya.pipeline import Pipeline, PipelineConfig, PipelineResult
from nyaya.retrieval.hybrid import HybridRetriever, OllamaEmbedder, StaleIndexError
from nyaya.retrieval.memory import InMemoryRetriever, Retriever, load_documents
from nyaya.retrieval.rewrite import OllamaRewriter

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
ACTS_NOTE = (
    "BNS, BNSS, BSA, IT Act 2000, IBC, Companies Act 2013, RERA 2016 and Consumer Protection Act "
    "2019, from India Code. The repealed IPC, CrPC "
    "and Evidence Act are covered through a 1,329-row crosswalk taken from official government "
    "comparison tables."
)
CORPORA: dict[str, tuple[tuple[Path, ...], str]] = {
    "Acts + Supreme Court judgments": (
        (CORPUS_DIR / "acts.jsonl", CORPUS_DIR / "sc_judgments.jsonl"),
        ACTS_NOTE + " Plus 2,532 Supreme Court judgments (2016–2026) on these Acts and the "
        "IPC/CrPC/Evidence Act, from the AWS Open Data mirror of the SCR (Dattam Labs, "
        "CC-BY-4.0). Older years are OCR scans and may contain recognition errors.",
    ),
    "Official acts only (India Code)": ((CORPUS_DIR / "acts.jsonl",), ACTS_NOTE),
    "Test fixture (5 paraphrases)": (
        (CORPUS_DIR / "dev_seed.jsonl",),
        "Short paraphrases written for tests, not official statutory text.",
    ),
}
DEFAULT_MODEL = "qwen2.5:7b"
EMBED_MODEL = "bge-m3"
SEARCH_MODES = ["Hybrid (keyword + meaning)", "Keyword only"]

EXAMPLES = {
    "Post-2024 cheating FIR": (
        "{{PERSON_1}} states that on 15 August 2025 {{PERSON_2}} induced him to transfer "
        "₹12 lakh for a land deal that never existed. An FIR was registered on 20.08.2025 "
        "alleging cheating. {{PERSON_2}} is the accused and seeks to quash the FIR, claiming "
        "it is a civil dispute.",
        "",
    ),
    "Pre-2024 IPC 420 case": (
        "The offence occurred on 10 March 2023 when {{PERSON_1}} cheated {{ORGANIZATION_1}} of "
        "₹40 lakh. The FIR was registered on 2023-04-02 under IPC 420 and the case was pending "
        "before 1 July 2024. The accused {{PERSON_1}} wants the FIR quashed.",
        "IPC 420, CrPC 482",
    ),
}

st.set_page_config(page_title="Nyaya Co-Counsel", page_icon="⚖️", layout="centered")
st.html(f"<style>{(Path(__file__).parent / 'theme.css').read_text('utf-8')}</style>")
MARK = "⚖"
ASSISTANT_AVATAR = ":material/balance:"


def side_label(text: str) -> None:
    st.markdown(f'<div class="ny-side-label">{text}</div>', unsafe_allow_html=True)


@st.cache_resource(
    show_spinner="Loading the Acts and judgments… the first start takes about 15 seconds."
)
def get_retriever(
    paths: tuple[Path, ...], mode: str, base_url: str
) -> tuple[Retriever, int, str | None]:
    """(retriever, document count, fallback reason). Falls back to keyword-only search."""
    docs = [d for path in paths for d in load_documents(path)]
    if mode == SEARCH_MODES[0]:
        try:
            embedder = OllamaEmbedder(EMBED_MODEL, base_url)
            return HybridRetriever.from_store(docs, paths[0].parent, embedder), len(docs), None
        except StaleIndexError as e:
            files = " ".join(str(p.relative_to(ROOT)) for p in paths)
            reason = f"{e}: `python -m nyaya.retrieval.hybrid {files}`"
            return InMemoryRetriever(docs), len(docs), reason
    return InMemoryRetriever(docs), len(docs), None


def list_models(base_url: str) -> list[str] | None:
    try:
        return OllamaClient(base_url=base_url).available_models()
    except (urllib.error.URLError, OSError):
        return None


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        f'<div class="ny-brand"><span class="ny-mark">{MARK}</span>Nyaya Co-Counsel</div>',
        unsafe_allow_html=True,
    )
    if st.button("New conversation", icon=":material/edit_square:", use_container_width=True):
        st.session_state.history = []
        st.rerun()
    side_label("Model")
    base_url = st.text_input("Ollama URL", "http://localhost:11434")
    models = list_models(base_url)
    if models is None:
        st.error("Ollama isn't reachable. Start it with `ollama serve`.")
        model = st.text_input("Model", DEFAULT_MODEL)
    elif not models:
        st.warning(f"No models pulled yet. Run `ollama pull {DEFAULT_MODEL}`.")
        model = st.text_input("Model", DEFAULT_MODEL)
    else:
        chat_models = [m for m in models if not m.startswith(EMBED_MODEL)] or models
        idx = chat_models.index(DEFAULT_MODEL) if DEFAULT_MODEL in chat_models else 0
        model = st.selectbox("Model", chat_models, index=idx)
    think: bool | None = None
    if model.startswith("qwen3"):
        think = st.toggle("Model thinking (slower)", value=False)
    side_label("Answer")
    sections_raw = st.text_input(
        "Sections in issue (optional)",
        key="sections",
        placeholder="e.g. IPC 420, CrPC 482",
        help="Comma-separated. Helps the regime engine map old sections to new ones.",
    )
    strict = st.toggle(
        "Strict mode",
        value=False,
        help="On: release an answer only if it passes every check, and send briefs without "
        "dates to an advocate. Off (draft mode): always show the model's answer; one that "
        "failed checks is marked as an unverified draft, and undated briefs assume the "
        "current law (BNS/BNSS/BSA).",
    )
    show_real = st.toggle(
        "Show real values",
        value=False,
        help="Re-identify names, addresses, IDs and numbers the privacy gateway replaced with placeholders. "
        "This happens only here in the UI; the model never sees them.",
    )
    side_label("Sources & search")
    available = {k: v for k, v in CORPORA.items() if all(p.exists() for p in v[0])}
    if not available:
        st.error("No corpus found. Build it with `python -m nyaya.ingestion.indiacode`.")
        st.stop()
    corpus_name = st.selectbox("Sources", list(available))
    corpus_paths, corpus_note = available[corpus_name]
    rewrite = st.toggle(
        "Restate brief in legal terms",
        value=True,
        help="Before searching, the chat model lists the legal concepts the facts raise "
        "(e.g. 'posing as a bank officer' → 'cheating by personation'), and those terms are "
        "searched too. Adds a few seconds.",
    )
    search_mode = st.selectbox(
        "Search",
        SEARCH_MODES,
        help="Hybrid combines keyword matching with meaning-based search using the "
        f"`{EMBED_MODEL}` embedding model in Ollama.",
    )
    if (
        search_mode == SEARCH_MODES[0]
        and models is not None
        and not any(m.startswith(EMBED_MODEL) for m in models)
    ):
        st.warning(f"Run `ollama pull {EMBED_MODEL}` for hybrid search. Using keyword only.")
        search_mode = SEARCH_MODES[1]
    corpus_info = st.container()  # filled in once the corpus has loaded, below

# ---------------------------------------------------------------- header
if "history" not in st.session_state:
    st.session_state.history = []


def _use_example(brief: str, secs: str) -> None:
    # Runs as a callback, before widgets are drawn, so it may set the sections box.
    st.session_state.pending = brief
    st.session_state.sections = secs


DISCLAIMER = (
    "AI-assisted first draft for advocates. Every answer must be reviewed before it is relied "
    "on. Section mappings come from official government tables; no lawyer has reviewed them "
    "or the date rules."
)

# Read the input first (the box is pinned to the bottom wherever it is created), so the
# welcome screen is not drawn above a message that has just been sent.
typed = st.chat_input("Describe the facts of the matter…")
pending = st.session_state.pop("pending", None)

if not st.session_state.history and not typed and not pending:
    hour = datetime.now().hour
    greeting = "Good morning" if hour < 12 else "Good afternoon" if hour < 17 else "Good evening"
    st.markdown(
        f"""<div class="ny-hello"><span class="ny-mark">{MARK}</span>
        <h1>{greeting}. What's the matter?</h1>
        <p>Ask a question, or describe the facts of a criminal, insolvency, company,
        consumer or real-estate matter.</p></div>""",
        unsafe_allow_html=True,
    )
    cols = st.columns(len(EXAMPLES))
    for col, (label, (brief, secs)) in zip(cols, EXAMPLES.items(), strict=True):
        col.button(label, use_container_width=True, on_click=_use_example, args=(brief, secs))
    st.markdown(f'<div class="ny-fine">{DISCLAIMER}</div>', unsafe_allow_html=True)
else:
    st.markdown(
        f'<div class="ny-brand"><span class="ny-mark">{MARK}</span>Nyaya Co-Counsel'
        '<span class="ny-tag">draft · advocate review required</span></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- rendering
def render_result(res: PipelineResult) -> None:
    def show(text: str) -> str:
        return reidentify(text, res.vault_mapping) if show_real else text

    if res.ok and res.answer_markdown:
        st.success("Answer passed all checks.", icon="✅")
        st.markdown(show(res.answer_markdown))
    elif res.draft_markdown:
        st.warning(
            f"**Unverified draft.** This answer failed {len(res.errors)} automated "
            "check(s), listed below the answer. Check every section and citation yourself.",
            icon="📝",
        )
        st.markdown(show(res.draft_markdown))
        with st.expander(f"Checks it failed ({len(res.errors)})", expanded=True):
            for e in res.errors:
                st.markdown(f"- {show(e)}")
    else:
        st.error("No answer released: it failed the safety checks.", icon="🛑")
        for e in res.errors:
            st.markdown(f"- {show(e)}")
    if res.search_terms:
        st.caption("Also searched for: " + ", ".join(f"*{t}*" for t in res.search_terms))
    for w in res.warnings:
        st.warning(show(w), icon="⚠️")
    if res.metrics:
        m = res.metrics
        with st.expander("Quality checks"):
            c = st.columns(4)
            c[0].metric("Law applied", m.statutory_alignment.value.replace("_", " ").title())
            c[1].metric("Citation grounding", f"{m.citation_grounding_score:.0%}")
            c[2].metric("IRAC structure", m.irac_compliance.value.title())
            c[3].metric("Privacy", m.pii_integrity.title())
            st.caption(f"Model `{model}` · adapter `{m.adapter}` · request `{m.request_id}`")


for turn in st.session_state.history:
    with st.chat_message(turn["role"], avatar=None if turn["role"] == "user" else ASSISTANT_AVATAR):
        if turn["role"] == "user":
            st.markdown(turn["brief"])
            if turn["sections"]:
                st.caption(f"Sections in issue: {', '.join(turn['sections'])}")
        elif "text" in turn:
            mapping = turn.get("mapping") or {}
            st.markdown(reidentify(turn["text"], mapping) if show_real else turn["text"])
            for c in turn.get("cautions", []):
                st.warning(c, icon="⚠️")
        elif "result" in turn:
            render_result(turn["result"])
        else:
            st.error(turn["error"])

# ---------------------------------------------------------------- corpus
# Loaded after the page is drawn: the first load takes ~15 s, and loading any earlier leaves the
# main area blank until it finishes.
retriever, n_docs, fallback = get_retriever(corpus_paths, search_mode, base_url)
with corpus_info:
    if fallback:
        st.warning(f"Using keyword-only search. {fallback}")
    st.caption(f"{n_docs:,} passages from " + ", ".join(f"`{p.name}`" for p in corpus_paths))
    st.caption(corpus_note)

# ---------------------------------------------------------------- input
if typed or pending:
    brief = str(pending or typed)
    sections = [s.strip() for s in (st.session_state.get("sections") or "").split(",") if s.strip()]
    st.session_state.history.append({"role": "user", "brief": brief, "sections": sections})
    with st.chat_message("user"):
        st.markdown(brief)
        if sections:
            st.caption(f"Sections in issue: {', '.join(sections)}")
    kind = classify(brief, sections)
    if kind == "greeting":  # instant reply, no model call
        st.session_state.history.append(
            {"role": "assistant", "text": conversational_reply(brief) or ""}
        )
        st.rerun()
    if kind == "chat":  # a question or general message: short answer, not IRAC
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            chat_llm = OllamaClient(model=model, base_url=base_url, think=think)
            past: list[Message] = [
                {"role": t["role"], "content": t.get("brief") or t.get("text") or ""}
                for t in st.session_state.history[:-1]
                if t.get("brief") or t.get("text")
            ]
            reply_turn: dict[str, Any] = {"role": "assistant"}
            try:
                with st.spinner("Thinking…"):
                    ans = chat_answer(brief, chat_llm, retriever, past)
                reply_turn["text"] = ans.markdown
                reply_turn["cautions"] = ans.cautions
                reply_turn["mapping"] = ans.vault_mapping
            except (urllib.error.URLError, OSError, KeyError) as e:
                reply_turn["error"] = f"Couldn't get an answer from Ollama at {base_url} ({e})."
            st.session_state.history.append(reply_turn)
            st.rerun()
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        llm = OllamaClient(model=model, base_url=base_url, think=think)  # temperature 0.2
        config = PipelineConfig(
            base_model=model,
            corpus_snapshot="+".join(p.stem for p in corpus_paths),
            strict=strict,
        )
        rewriter = OllamaRewriter(model=model, base_url=base_url) if rewrite else None
        pipe = Pipeline(llm, retriever, config, rewriter=rewriter)
        reply: dict[str, Any] = {"role": "assistant"}
        try:
            with st.spinner("Analysing… a local model can take a minute."):
                reply["result"] = pipe.run(brief, sections_in_issue=sections or None)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            reply["error"] = f"Ollama returned {e.code}: {detail}"
            if e.code == 404:
                reply["error"] += f"\n\nPull the model first: `ollama pull {model}`"
        except (urllib.error.URLError, OSError) as e:
            reply["error"] = (
                f"Couldn't reach Ollama at {base_url} ({e}). Start it with `ollama serve`."
            )
        st.session_state.history.append(reply)
        st.rerun()
