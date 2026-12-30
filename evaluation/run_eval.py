"""Measure retrieval and answers with real API calls.

python -m evaluation.run_eval --retrieval-only   (cheap: embeddings only, compares chunk sizes)
python -m evaluation.run_eval                    (full run)
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from agents.graph import ask, build_graph
from analytics import database
from config import settings
from llm.client import GeminiClient, LLMError
from rag.index import VectorIndex, load_folder

HERE = Path(__file__).resolve().parent
JUDGE = """Score an answer. Reply with JSON only: {"relevance": 1-5, "faithfulness": 1-5}.
relevance: does it answer the question and agree with the expected answer?
faithfulness: is every claim supported by the evidence?"""


def reciprocal_rank(sources, expected):
    for rank, source in enumerate(sources, 1):
        if source == expected:
            return 1 / rank
    return 0.0


def retrieval_scores(index, questions, k):
    ranks = [reciprocal_rank([h["source"] for h in index.search(q["question"], top_k=k)], q["source"])
             for q in questions if "source" in q]
    return {f"recall@{k}": round(sum(r > 0 for r in ranks) / len(ranks), 3),
            "mrr": round(statistics.mean(ranks), 3)}


def contains_value(table_text, value):
    """Is the correct value among the cells that the agent's query returned?"""
    cells = [c.strip() for line in table_text.splitlines()[1:] for c in line.split(",")]
    if isinstance(value, str):
        return value in cells
    for cell in cells:
        try:
            if abs(float(cell) - float(value)) <= 0.01:
                return True
        except ValueError:
            pass
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--pause", type=float, default=15.0, help="seconds between questions")
    args = parser.parse_args()
    database.ensure_data()
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    llm = GeminiClient()

    if args.retrieval_only:
        for size, overlap in [(300, 50), (700, 120), (1200, 200)]:
            index = VectorIndex(llm.embed)
            index.add(load_folder(settings.DOCUMENTS_DIR), size, overlap)
            for k in (1, 3):
                print(f"size={size} overlap={overlap}: {retrieval_scores(index, questions, k)}")
        return

    index = VectorIndex(llm.embed)
    index.add(load_folder(settings.DOCUMENTS_DIR))
    graph, rows = build_graph(llm, index), []
    for number, q in enumerate(questions, 1):
        row = {"question": q["question"]}
        before = llm.total_tokens
        try:
            result = ask(graph, q["question"])
            evidence = result["evidence"]
            row.update(answer=result["answer"], seconds=result["seconds"],
                       citation_tags_ok=not result["warnings"])
            if "sql" in q:
                expected = database.run_sql(q["sql"]).iloc[0, 0]
                row["data_correct"] = contains_value(evidence.get("DATA", {}).get("text", ""), expected)
                expected = str(expected)
            else:
                expected = q["expected"]
                row["right_source_used"] = any(e.get("source") == q["source"] for e in evidence.values())
            shown = "\n".join(e["text"] for e in evidence.values())
            scores = json.loads(llm.generate(JUDGE, f"Question: {q['question']}\nExpected: {expected}\n"
                                             f"Evidence: {shown}\nAnswer: {result['answer']}", json_mode=True))
            row.update(relevance=scores["relevance"], faithfulness=scores["faithfulness"])
        except (LLMError, ValueError, KeyError) as error:
            row["error"] = str(error)
        row["tokens_including_judge"] = llm.total_tokens - before
        rows.append(row)
        print(f"{number}/{len(questions)} {'ERROR' if 'error' in row else 'done'}")
        time.sleep(args.pause)

    def mean(key):
        values = [float(r[key]) for r in rows if key in r]
        return round(statistics.mean(values), 3) if values else None

    summary = {"model": llm.model, "questions": len(rows), "errors": sum("error" in r for r in rows),
               **retrieval_scores(index, questions, 3),
               **{key: mean(key) for key in ["data_correct", "right_source_used", "citation_tags_ok",
                                             "relevance", "faithfulness", "seconds",
                                             "tokens_including_judge"]}}
    repeats = [q for q in questions if "sql" in q][:3]
    same = []
    for q in repeats:
        try:
            first, second = ask(graph, q["question"]), ask(graph, q["question"])
            same.append(first["evidence"].get("DATA", {}).get("text")
                        == second["evidence"].get("DATA", {}).get("text"))
        except (LLMError, ValueError):
            pass
        time.sleep(args.pause)
    summary["consistency"] = round(sum(same) / len(same), 3) if same else None
    (HERE / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2),
                                       encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
