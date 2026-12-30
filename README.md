# CampaignCopilot
A marketing analytics assistant that answers questions from campaign data and business documents, with evidence.
All data is **synthetic**. Independent portfolio project, not affiliated with any company.

## Problem
Analysts need numbers from data and rules from documents to support one decision.

## Features
Campaign dashboard, K-means customer segments, document upload, cited answers, LangGraph tool routing,
read-only SQL, evaluation script.

## Architecture
    Streamlit -> LangGraph: planner -> tools (SQLite | K-means | vector search) -> writer -> citation check
    Gemini API: planning, answers, embeddings. FAISS: similarity search.

## Run (Windows PowerShell)
    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
    notepad .streamlit\secrets.toml
    python -m pytest -q
    streamlit run frontend/app.py

## Evaluation
    python -m evaluation.run_eval --retrieval-only
    python -m evaluation.run_eval
Reports recall@3, MRR, data correctness, source use, citation tags, judged relevance and faithfulness,
latency, tokens and consistency. The judge is the same model that answers, so check some answers by hand.
The set is small (20 questions), so treat scores as indicative.

## Deploy (Streamlit Community Cloud)
Push to GitHub, create an app with main file `frontend/app.py`, choose Python 3.12, and add
`GEMINI_API_KEY = "..."` under Secrets.

## Limitations
Uploads and the index live in memory and are lost on restart. Free hosting and API quotas are limited.
Citation checks confirm that tags exist, not that claims are true. The injection filter is a simple
pattern match and can be bypassed.

## Screenshots to add
Overview, Segments, a cited answer, Evaluation.

## Future work
Separate API backend, prediction model, persistent vector store, reranking.
