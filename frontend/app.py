"""CampaignCopilot dashboard. Run from the project root: streamlit run frontend/app.py"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from agents.graph import ask, build_graph
from analytics import database, segmentation
from config import settings
from llm.client import GeminiClient, LLMError
from rag.index import VectorIndex, extract_text, load_folder

MAX_QUESTIONS = 15  # protects the free API quota on a public app

st.set_page_config(page_title="CampaignCopilot", layout="wide")

try:  # make hosted secrets visible to the API client
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_EMBED_MODEL"):
        if name in st.secrets:
            os.environ[name] = str(st.secrets[name])
except FileNotFoundError:
    pass


@st.cache_data
def load_tables():
    database.ensure_data()
    return (pd.read_csv(settings.PROCESSED_DIR / "campaign_summary.csv"),
            pd.read_csv(settings.PROCESSED_DIR / "customers.csv"))


@st.cache_data
def load_segments(customers):
    return segmentation.segment(customers)


@st.cache_resource
def load_base_index():
    llm = GeminiClient()
    index = VectorIndex(llm.embed)
    database.ensure_data()
    index.add(load_folder(settings.DOCUMENTS_DIR))
    return llm, index


st.title("CampaignCopilot")
st.caption("Marketing decision support on synthetic data. Independent portfolio project.")
campaigns, customers = load_tables()
overview, segments, chat, docs, evaluation = st.tabs(
    ["Overview", "Segments", "Ask", "Documents", "Evaluation"])

with overview:
    cost, revenue = campaigns.cost_inr.sum(), campaigns.revenue_inr.sum()
    a, b, c, d = st.columns(4)
    a.metric("Spend (INR)", f"{cost:,.0f}")
    b.metric("Conversions", f"{campaigns.conversions.sum():,}")
    c.metric("Click-through rate", f"{campaigns.clicks.sum() / campaigns.impressions.sum():.2%}")
    d.metric("Cost per conversion (INR)", f"{cost / campaigns.conversions.sum():,.0f}")
    by = campaigns.groupby("channel")[["impressions", "clicks", "conversions", "cost_inr", "revenue_inr"]].sum()
    by["CTR %"] = 100 * by.clicks / by.impressions
    by["Cost per conversion"] = by.cost_inr / by.conversions
    left, right = st.columns(2)
    left.subheader("Click-through rate (%)")
    left.bar_chart(by["CTR %"])
    right.subheader("Cost per conversion (INR)")
    right.bar_chart(by["Cost per conversion"])
    st.dataframe(campaigns, hide_index=True)

with segments:
    _, profile, scores = load_segments(customers)
    st.subheader("Average behaviour in each segment")
    st.dataframe(profile, hide_index=True)
    st.bar_chart(profile.set_index("segment")["customers"])
    st.caption("Silhouette score by number of clusters (higher means better separated).")
    st.line_chart(pd.Series(scores, name="silhouette"))

try:
    llm, base_index = load_base_index()
except LLMError as error:
    for tab in (chat, docs):
        tab.error(str(error))
    llm = None

if llm:
    if "index" not in st.session_state:
        st.session_state.index = base_index.copy()  # uploads stay private to this session
        st.session_state.loaded, st.session_state.asked = set(), 0

    with docs:
        st.warning("Uploaded text is sent to Google's API. Do not upload private or confidential files.")
        files = st.file_uploader("PDF, TXT or MD (2 MB each at most)", type=["pdf", "txt", "md"],
                                 accept_multiple_files=True)
        for file in files or []:
            if file.name in st.session_state.loaded:
                continue
            if file.size > 2_000_000:
                st.error(f"{file.name} is larger than 2 MB.")
                continue
            try:
                count = st.session_state.index.add([(file.name, extract_text(file.name, file.getvalue()))])
                st.session_state.loaded.add(file.name)
                st.success(f"{file.name}: {count} chunks indexed.")
            except Exception as error:
                st.error(f"Could not read {file.name}: {error}")
        st.write("Indexed:", sorted({c["source"] for c in st.session_state.index.chunks}))
        if st.session_state.index.blocked:
            st.error(f"Suspicious text was excluded from: {sorted(set(st.session_state.index.blocked))}")

    with chat:
        st.caption("Example: Which channel has the highest cost per conversion, "
                   "and what do our guidelines say about shifting budget?")
        with st.form("ask"):
            question = st.text_input("Your question", max_chars=500)
            submitted = st.form_submit_button("Ask")
        if submitted:
            if st.session_state.asked >= MAX_QUESTIONS:
                st.error("Question limit reached for this session.")
            else:
                try:
                    st.session_state.asked += 1
                    with st.spinner("Working..."):
                        st.session_state.result = ask(build_graph(llm, st.session_state.index), question)
                except (LLMError, ValueError) as error:
                    st.session_state.pop("result", None)
                    st.error(str(error))
        result = st.session_state.get("result")
        if result:
            st.markdown(result["answer"])
            for warning in result.get("warnings", []):
                st.warning(warning)
            st.caption(f"{result['seconds']} s. Review with a person before making decisions.")
            for tag, item in result.get("evidence", {}).items():
                label = f"[{tag}] {item.get('source', 'database' if tag == 'DATA' else 'segmentation')}"
                with st.expander(label):
                    if "sql" in item:
                        st.code(item["sql"], language="sql")
                    st.text(item["text"])

with evaluation:
    report = settings.PROJECT_ROOT / "evaluation" / "results.json"
    if report.exists():
        saved = json.loads(report.read_text(encoding="utf-8"))
        st.json(saved["summary"])
        st.dataframe(pd.DataFrame(saved["rows"]), hide_index=True)
    else:
        st.info("No results yet. Run: python -m evaluation.run_eval")
