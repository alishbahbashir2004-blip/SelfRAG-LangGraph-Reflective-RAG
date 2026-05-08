from __future__ import annotations

import json
import re
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, List, Iterator, Tuple, Set

import graphviz
import pandas as pd
import streamlit as st

# ── Import compiled LangGraph workflow ────────────────────────────────────────
from backend import app  # keep unchanged


# ─────────────────────────────────────────────────────────────────────────────
# Graph topology  (mirrors backend edge definitions exactly)
# ─────────────────────────────────────────────────────────────────────────────
GRAPH_NODES: List[str] = [
    "__start__",
    "decide_retrieval",
    "retrieve",
    "is_relevant",
    "generate_from_context",
    "no_answer_found",
    "is_sup",
    "revise_answer",
    "is_use",
    "rewrite_question",
    "generate",
    "__end__",
]

GRAPH_EDGES: List[Tuple[str, str]] = [
    ("__start__",          "decide_retrieval"),
    ("decide_retrieval",   "retrieve"),
    ("decide_retrieval",   "generate"),
    ("retrieve",           "is_relevant"),
    ("is_relevant",        "generate_from_context"),
    ("is_relevant",        "no_answer_found"),
    ("generate_from_context", "is_sup"),
    ("is_sup",             "revise_answer"),
    ("is_sup",             "is_use"),        # accept_answer branch
    ("revise_answer",      "is_sup"),
    ("is_use",             "__end__"),
    ("is_use",             "rewrite_question"),
    ("is_use",             "no_answer_found"),
    ("rewrite_question",   "retrieve"),
    ("no_answer_found",    "__end__"),
    ("generate",           "__end__"),
]

# Human-readable labels
NODE_LABELS: Dict[str, str] = {
    "__start__":             "__start__",
    "decide_retrieval":      "decide\nretrieval",
    "retrieve":              "retrieve",
    "is_relevant":           "is_relevant",
    "generate_from_context": "generate from\ncontext",
    "no_answer_found":       "no answer\nfound",
    "is_sup":                "is_sup",
    "revise_answer":         "revise\nanswer",
    "is_use":                "is_use",
    "rewrite_question":      "rewrite\nquestion",
    "generate":              "generate",
    "__end__":               "__end__",
}

# Colour palette
C_UNVISITED_FILL  = "#1C1438"
C_UNVISITED_EDGE  = "#5C4FA6"
C_UNVISITED_FONT  = "#A899CC"
C_VISITED_FILL    = "#5C4FA6"
C_VISITED_EDGE    = "#3B3080"
C_VISITED_FONT    = "#FFFFFF"
C_CURRENT_FILL    = "#F26522"
C_CURRENT_EDGE    = "#C0440A"
C_CURRENT_FONT    = "#FFFFFF"
C_EDGE_DEFAULT    = "#2A1F54"
C_EDGE_TRAVERSED  = "#F26522"
C_END_FILL        = "#27AE60"
C_END_EDGE_COLOUR = "#1A7A40"


# ─────────────────────────────────────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────────────────────────────────────
def build_graph(
    visited: Set[str] | None = None,
    current: str | None = None,
    traversed_edges: Set[Tuple[str, str]] | None = None,
    done: bool = False,
) -> graphviz.Digraph:
    visited = visited or set()
    traversed_edges = traversed_edges or set()

    g = graphviz.Digraph("self_rag")
    g.attr(
        rankdir="TB",
        bgcolor="transparent",
        pad="0.1",
        nodesep="0.2",
        ranksep="0.25",
        fontname="Helvetica Neue",
        size="5,7!",   # reduced size
        ratio="compress",
    )
    g.attr(
        "node",
        shape="box",
        style="filled,rounded",
        fontname="Helvetica Neue",
        fontsize="9",
        margin="0.12,0.06",
        penwidth="1.5",
        width="1.1",
        height="0.3",
    )
    g.attr("edge", fontname="Helvetica Neue", fontsize="8", penwidth="1.4")

    # ── Fixed rank groupings to reproduce the screenshot layout ──────────────
    with g.subgraph() as s:
        s.attr(rank="same")
        s.node("__start__")

    with g.subgraph() as s:
        s.attr(rank="same")
        s.node("decide_retrieval")

    with g.subgraph() as s:
        s.attr(rank="same")
        s.node("retrieve")
        s.node("generate")

    with g.subgraph() as s:
        s.attr(rank="same")
        s.node("is_relevant")

    with g.subgraph() as s:
        s.attr(rank="same")
        s.node("generate_from_context")

    with g.subgraph() as s:
        s.attr(rank="same")
        s.node("is_sup")

    with g.subgraph() as s:
        s.attr(rank="same")
        s.node("is_use")
        s.node("revise_answer")

    with g.subgraph() as s:
        s.attr(rank="same")
        s.node("no_answer_found")
        s.node("rewrite_question")

    with g.subgraph() as s:
        s.attr(rank="same")
        s.node("__end__")

    # ── Nodes ─────────────────────────────────────────────────────────────────
    for node in GRAPH_NODES:
        label = NODE_LABELS.get(node, node)

        if done and node == "__end__":
            fill, ec, fc, pw = C_END_FILL, C_END_EDGE_COLOUR, C_VISITED_FONT, "3"
        elif node == current:
            fill, ec, fc, pw = C_CURRENT_FILL, C_CURRENT_EDGE, C_CURRENT_FONT, "3"
        elif node in visited:
            fill, ec, fc, pw = C_VISITED_FILL, C_VISITED_EDGE, C_VISITED_FONT, "2"
        else:
            fill, ec, fc, pw = C_UNVISITED_FILL, C_UNVISITED_EDGE, C_UNVISITED_FONT, "1.5"

        g.node(
            node,
            label=label,
            fillcolor=fill,
            color=ec,
            fontcolor=fc,
            penwidth=pw,
        )

    # ── Edges ─────────────────────────────────────────────────────────────────
    for src, dst in GRAPH_EDGES:
        is_traversed = (src, dst) in traversed_edges
        g.edge(
            src, dst,
            color=C_EDGE_TRAVERSED if is_traversed else C_EDGE_DEFAULT,
            penwidth="2.5" if is_traversed else "1.4",
            arrowsize="0.7",
        )

    return g


# ─────────────────────────────────────────────────────────────────────────────
# Streaming helpers (unchanged logic from reference)
# ─────────────────────────────────────────────────────────────────────────────
def try_stream(graph_app, inputs: Dict[str, Any]) -> Iterator[Tuple[str, Any]]:
    try:
        for step in graph_app.stream(inputs, stream_mode="updates"):
            yield ("updates", step)
        out = graph_app.invoke(inputs)
        yield ("final", out)
        return
    except Exception:
        pass

    try:
        for step in graph_app.stream(inputs, stream_mode="values"):
            yield ("values", step)
        out = graph_app.invoke(inputs)
        yield ("final", out)
        return
    except Exception:
        pass

    out = graph_app.invoke(inputs)
    yield ("final", out)


def extract_latest_state(
    current_state: Dict[str, Any], step_payload: Any
) -> Dict[str, Any]:
    if isinstance(step_payload, dict):
        if (
            len(step_payload) == 1
            and isinstance(next(iter(step_payload.values())), dict)
        ):
            current_state.update(next(iter(step_payload.values())))
        else:
            current_state.update(step_payload)
    return current_state


# ─────────────────────────────────────────────────────────────────────────────
# Markdown image renderer (kept from reference)
# ─────────────────────────────────────────────────────────────────────────────
_MD_IMG_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)")
_CAPTION_LINE_RE = re.compile(r"^\*(?P<cap>.+)\*$")


def render_markdown_with_local_images(md: str):
    matches = list(_MD_IMG_RE.finditer(md))
    if not matches:
        st.markdown(md)
        return
    parts: List[Tuple[str, str]] = []
    last = 0
    for m in matches:
        before = md[last : m.start()]
        if before:
            parts.append(("md", before))
        parts.append(("img", f"{(m.group('alt') or '').strip()}|||{(m.group('src') or '').strip()}"))
        last = m.end()
    if md[last:]:
        parts.append(("md", md[last:]))

    i = 0
    while i < len(parts):
        kind, payload = parts[i]
        if kind == "md":
            st.markdown(payload)
            i += 1
            continue
        alt, src = payload.split("|||", 1)
        caption = None
        if i + 1 < len(parts) and parts[i + 1][0] == "md":
            nxt = parts[i + 1][1].lstrip()
            first = nxt.splitlines()[0].strip() if nxt.strip() else ""
            m2 = _CAPTION_LINE_RE.match(first)
            if m2:
                caption = m2.group("cap").strip()
                parts[i + 1] = ("md", "\n".join(nxt.splitlines()[1:]))
        if src.startswith("http"):
            st.image(src, caption=caption or alt or None, use_container_width=True)
        else:
            p = Path(src.lstrip("./")).resolve()
            if p.exists():
                st.image(str(p), caption=caption or alt or None, use_container_width=True)
            else:
                st.warning(f"Image not found: `{src}`")
        i += 1


# ─────────────────────────────────────────────────────────────────────────────
# Page setup
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Self-RAG • QA System",
    layout="wide",
    page_icon="🔮",
)

# Custom CSS  ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Global Styles */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background: #130F26 !important;
        color: #EDE9FF !important;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: #EDE9FF;
    }
    h1, h2, h3, h4, h5, h6, p, span, label {
        color: #EDE9FF !important;
        font-family: 'DM Serif Display', serif !important;
    }
    h1, h2, h3 {
        font-family: 'DM Serif Display', serif !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1C1438 0%, #130F26 100%);
        border-right: 1px solid rgba(255,255,255,0.05);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #A899CC !important;
        font-family: 'DM Sans', sans-serif !important;
    }
    
    /* Input Box Visibility Fix */
    [data-testid="stSidebar"] .stTextArea textarea {
        background: #251B45 !important;
        border: 1px solid #5C4FA6 !important;
        border-radius: 8px !important;
        color: #FFFFFF !important;
        font-family: 'DM Sans', sans-serif !important;
    }
    [data-testid="stSidebar"] .stTextArea textarea::placeholder {
        color: rgba(255,255,255,0.3) !important;
    }
    
    /* Sidebar Labels */
    [data-testid="stSidebar"] label {
        color: #EDE9FF !important;
        font-weight: 600 !important;
        margin-bottom: 0.5rem !important;
        font-family: 'DM Sans', sans-serif !important;
    }

    [data-testid="stSidebar"] .stButton > button {
        background: #5C4FA6 !important;
        color: white !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 1.2rem !important;
        width: 100%;
        transition: all .2s ease;
        box-shadow: 0 4px 12px rgba(92, 79, 166, 0.3);
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: #6D5BCE !important;
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(92, 79, 166, 0.4);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid rgba(255,255,255,0.1);
        background: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'DM Sans', sans-serif;
        font-weight: 500;
        padding: 0.6rem 1.2rem;
        border-radius: 8px 8px 0 0;
        color: #A899CC !important;
        background: transparent !important;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(92, 79, 166, 0.2) !important;
        color: #EDE9FF !important;
        border-bottom: 2px solid #5C4FA6 !important;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #1C1438;
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid rgba(255,255,255,0.05);
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #A899CC !important;
        font-family: 'DM Sans', sans-serif !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.5rem !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
    }

    /* Info/success/warning boxes */
    .stAlert {
        background: #1C1438 !important;
        color: #EDE9FF !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 12px !important;
    }
    .stAlert [data-testid="stMarkdownContainer"] p {
        color: #EDE9FF !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background: #1C1438 !important;
        color: #EDE9FF !important;
        border-radius: 8px !important;
        border: 1px solid rgba(255,255,255,0.05) !important;
    }
    .streamlit-expanderContent {
        background: #130F26 !important;
        border: 1px solid rgba(255,255,255,0.05) !important;
        border-top: none !important;
    }

    /* Code */
    code {
        background: #251B45 !important;
        color: #BBA8FF !important;
        padding: 0.2rem 0.4rem !important;
        border-radius: 4px !important;
    }

    /* Main title */
    .main-title {
        font-family: 'DM Serif Display', serif;
        font-size: 2.5rem;
        color: #FFFFFF;
        text-shadow: 0 0 20px rgba(92, 79, 166, 0.4);
        margin-bottom: 0.2rem;
    }
    .main-sub {
        color: #A899CC;
        font-size: 1.1rem;
        font-family: 'DM Sans', sans-serif;
        margin-bottom: 2rem;
    }

    /* Cap graphviz graph height */
    [data-testid="stGraphVizChart"] {
        display: flex;
        justify-content: center;
        align-items: center;
        overflow: hidden;
    }
    [data-testid="stGraphVizChart"] svg,
    .stGraphVizChart svg {
        max-height: 65vh !important;
        max-width: 100% !important;
        width: auto !important;
        height: auto !important;
        margin: 0 auto;
    }

    /* Legend pills */
    .legend-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
        margin-right: 8px;
        font-family: 'DM Sans', sans-serif;
    }
    .pill-current  { background: rgba(242, 101, 34, 0.15); color: #F26522; border: 1px solid #F26522; }
    .pill-visited  { background: rgba(92, 79, 166, 0.15); color: #BBA8FF; border: 1px solid #5C4FA6; }
    .pill-unvisited{ background: rgba(255, 255, 255, 0.05); color: #A899CC; border: 1px solid rgba(255,255,255,0.1); }
    .pill-done     { background: rgba(39, 174, 96, 0.15); color: #27AE60; border: 1px solid #27AE60; }
    
    /* Scrollbar */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #130F26; }
    ::-webkit-scrollbar-thumb { background: #2A1F54; border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: #5C4FA6; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="main-title">🔮 Self-RAG Question Answering</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="main-sub">Adaptive retrieval • Grounding verification • Query rewriting</p>',
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────
DEFAULTS = {
    "last_out": None,
    "visited_nodes": set(),
    "visited_edges": set(),
    "node_sequence": [],
    "current_node": None,
    "run_done": False,
    "logs": [],
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Ask a question")
    st.markdown("Queries will be answered using your loaded PDF documents via self-correcting RAG.")
    st.divider()
    query_input = st.text_area(
        "Your question",
        height=130,
        placeholder="e.g. What mental health challenges do youth face from excessive social media use?",
        label_visibility="visible",
    )
    run_btn = st.button("▶ Run Query", type="primary")

    st.divider()
    st.markdown("**How it works**")
    st.markdown(
        """
- Decides if retrieval is needed  
- Retrieves & filters relevant chunks  
- Generates a grounded answer  
- Verifies support & usefulness  
- Rewrites query if answer is poor  
        """
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab_plan, tab_answer, tab_docs, tab_logs = st.tabs(
    ["🗺️ Plan  (Live Graph)", "💬 Answer", "📄 Documents", "🧾 Logs"]
)

# ── Plan tab: graph + legend ──────────────────────────────────────────────────
with tab_plan:
    legend_html = """
    <div style="margin-bottom:14px;">
      <span class="legend-pill pill-current">● Current node</span>
      <span class="legend-pill pill-visited">● Visited</span>
      <span class="legend-pill pill-unvisited">○ Not yet visited</span>
      <span class="legend-pill pill-done">● Completed</span>
    </div>
    """
    st.markdown(legend_html, unsafe_allow_html=True)

    status_box = st.empty()
    graph_box  = st.empty()
    seq_box    = st.empty()

    # Render whatever is in session state (persists across reruns)
    graph_box.graphviz_chart(
        build_graph(
            visited=st.session_state["visited_nodes"],
            current=st.session_state["current_node"],
            traversed_edges=st.session_state["visited_edges"],
            done=st.session_state["run_done"],
        ),
        use_container_width=True,
    )

    if st.session_state["node_sequence"]:
        path_str = " → ".join(
            n.replace("_", " ").replace("  ", " ") for n in st.session_state["node_sequence"]
        )
        seq_box.markdown(f"**Execution path:** `{path_str}`")

with tab_answer:
    answer_box = st.empty()
    if st.session_state["last_out"]:
        out = st.session_state["last_out"]
        answer = out.get("answer", "")
        revised = out.get("revised_answer", "")
        st.subheader("Answer")
        st.write(answer or "No answer generated.")
        if revised and revised not in ("No revision was needed", "revised_answer"):
            with st.expander("🔄 Revised answer"):
                st.write(revised)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Retrieved?", "Yes" if out.get("should_retrieve") else "No")
        c2.metric("Grounding", out.get("issup", "—"))
        c3.metric("Useful", out.get("isuse", "—"))
        c4.metric("Revisions", out.get("retries", 0))
    else:
        st.info("Run a query to see the answer here.")

with tab_docs:
    if st.session_state["last_out"]:
        out = st.session_state["last_out"]
        rel_docs = out.get("relevant_docs") or []
        all_docs = out.get("docs") or []
        if rel_docs:
            st.success(f"**{len(rel_docs)} relevant chunk(s) used for generation**")
            for i, doc in enumerate(rel_docs):
                with st.expander(f"Chunk {i+1}  ·  page {doc.metadata.get('page', '?')}"):
                    st.write(doc.page_content)
                    if doc.metadata:
                        st.caption(str(doc.metadata))
        elif all_docs:
            st.warning(f"{len(all_docs)} chunks retrieved but none passed the relevance check.")
        else:
            st.info("No documents retrieved (direct generation was used).")
    else:
        st.info("Run a query to see retrieved documents here.")

with tab_logs:
    log_box = st.empty()
    log_data = st.session_state.get("logs", [])
    if log_data:
        log_box.text_area("Event log", value="\n\n".join(log_data[-80:]), height=420)
    else:
        st.info("Logs will appear here during and after a run.")


# ─────────────────────────────────────────────────────────────────────────────
# Run logic
# ─────────────────────────────────────────────────────────────────────────────
def refresh_graph(visited, current, edges, done=False):
    """Re-render the graph in the Plan tab placeholder."""
    graph_box.graphviz_chart(
        build_graph(visited=visited, current=current, traversed_edges=edges, done=done),
        use_container_width=True,
    )


def update_seq_box(seq):
    if seq:
        path_str = " → ".join(n.replace("_", " ").strip() for n in seq)
        seq_box.markdown(f"**Execution path:** `{path_str}`")


if run_btn:
    if not query_input.strip():
        with tab_plan:
            st.warning("Please enter a question before running.")
        st.stop()

    # ── Reset state ────────────────────────────────────────────────────────────
    st.session_state["last_out"]      = None
    st.session_state["visited_nodes"] = set()
    st.session_state["visited_edges"] = set()
    st.session_state["node_sequence"] = []
    st.session_state["current_node"]  = None
    st.session_state["run_done"]      = False
    st.session_state["logs"]          = []

    visited:  Set[str]              = {"__start__"}
    t_edges:  Set[Tuple[str, str]]  = set()
    seq:      List[str]             = ["__start__"]
    prev_node = "__start__"

    inputs = {"query": query_input.strip()}

    # Initial graph render
    refresh_graph(visited, "decide_retrieval", t_edges)
    status_box.info("⚙️ Starting…")

    with tab_answer:
        answer_box.info("Waiting for answer…")

    current_state: Dict[str, Any] = {}

    for kind, payload in try_stream(app, inputs):
        if kind in ("updates", "values"):
            # Extract node name from streaming payload
            node_name = None
            if (
                isinstance(payload, dict)
                and len(payload) == 1
                and isinstance(next(iter(payload.values())), dict)
            ):
                node_name = next(iter(payload.keys()))

            if node_name and node_name in GRAPH_NODES:
                visited.add(node_name)
                seq.append(node_name)

                # Record traversed edge
                if prev_node and (prev_node, node_name) in GRAPH_EDGES:
                    t_edges.add((prev_node, node_name))
                prev_node = node_name

                # Update graph + status
                refresh_graph(visited, node_name, t_edges)
                status_box.info(
                    f"⚙️ Running node: **{node_name.replace('_', ' ')}**"
                )
                update_seq_box(seq)

            current_state = extract_latest_state(current_state, payload)
            log_entry = f"[{kind}] {json.dumps(payload, default=str)[:800]}"
            st.session_state["logs"].append(log_entry)

        elif kind == "final":
            out = payload
            st.session_state["last_out"] = out

            # Finalise graph
            visited.add("__end__")
            if prev_node and (prev_node, "__end__") in GRAPH_EDGES:
                t_edges.add((prev_node, "__end__"))
            elif prev_node:
                # ensure a visual connection even if edge not in topology
                t_edges.add((prev_node, "__end__"))

            seq.append("__end__")
            refresh_graph(visited, "__end__", t_edges, done=True)
            status_box.success("✅ Done!")
            update_seq_box(seq)

            # Persist to session state for tab re-renders
            st.session_state["visited_nodes"] = visited
            st.session_state["visited_edges"] = t_edges
            st.session_state["node_sequence"] = seq
            st.session_state["current_node"]  = "__end__"
            st.session_state["run_done"]       = True

            st.session_state["logs"].append("[final] graph execution complete")

            # ── Answer tab ─────────────────────────────────────────────────────
            with tab_answer:
                answer_box.empty()
                st.subheader("Answer")
                answer = out.get("answer", "")
                revised = out.get("revised_answer", "")
                st.write(answer or "No answer generated.")
                if revised and revised not in ("No revision was needed", "revised_answer"):
                    with st.expander("🔄 Revised answer"):
                        st.write(revised)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Retrieved?", "Yes" if out.get("should_retrieve") else "No")
                c2.metric("Grounding",  out.get("issup", "—"))
                c3.metric("Useful",     out.get("isuse", "—"))
                c4.metric("Revisions",  out.get("retries", 0))

            # ── Documents tab ──────────────────────────────────────────────────
            with tab_docs:
                rel_docs = out.get("relevant_docs") or []
                all_docs = out.get("docs") or []
                if rel_docs:
                    st.success(f"**{len(rel_docs)} relevant chunk(s) used for generation**")
                    for i, doc in enumerate(rel_docs):
                        page = doc.metadata.get("page", "?")
                        with st.expander(f"Chunk {i+1}  ·  page {page}"):
                            st.write(doc.page_content)
                            if doc.metadata:
                                st.caption(str(doc.metadata))
                elif all_docs:
                    st.warning(
                        f"{len(all_docs)} chunk(s) retrieved but none passed the relevance check."
                    )
                else:
                    st.info("No documents retrieved (direct generation was used).")

            # ── Logs tab ────────────────────────────────────────────────────────
            with tab_logs:
                log_box.text_area(
                    "Event log",
                    value="\n\n".join(st.session_state["logs"][-80:]),
                    height=420,
                )