"""Run a small, repeatable offline evaluation against the resume RAG pipeline.

The script calls the configured embedding and Groq APIs. It writes per-question
results to evaluation/results.csv and a metrics summary to evaluation/metrics.json.
"""

import csv
import json
from pathlib import Path

from embedding import create_embeddings
from langchain_chroma import Chroma
from rag_pipeline import answer_query


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVALUATION_DIR / "questions.json"
RESULTS_PATH = EVALUATION_DIR / "results.csv"
METRICS_PATH = EVALUATION_DIR / "metrics.json"
VECTOR_DB_PATH = ROOT / "resume_vectorDb"
ABSTENTION_PHRASE = "this content is not present in the resume"


def contains_any(text: str, keywords: list[str]) -> bool:
    text = text.casefold()
    return any(keyword.casefold() in text for keyword in keywords)


def evaluate() -> dict:
    cases = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    embeddings = create_embeddings()
    vector_store = Chroma(
        persist_directory=str(VECTOR_DB_PATH),
        embedding_function=embeddings,
    )

    rows = []
    for case in cases:
        answer, documents, context = answer_query(vector_store, case["question"])
        expected_answer = case["expected_answer_keywords"]
        expected_context = case["expected_context_keywords"]
        answer_keywords_found = [
            word for word in expected_answer if word.casefold() in answer.casefold()
        ]
        context_keywords_found = [
            word for word in expected_context if word.casefold() in context.casefold()
        ]
        abstained = ABSTENTION_PHRASE in answer.casefold()

        rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "answerable": case["answerable"],
                "retrieved_chunks": len(documents),
                "context_keyword_recall": (
                    round(len(context_keywords_found) / len(expected_context), 3)
                    if expected_context
                    else ""
                ),
                "answer_keyword_recall": (
                    round(len(answer_keywords_found) / len(expected_answer), 3)
                    if expected_answer
                    else ""
                ),
                "abstained": abstained,
                "answer": answer.replace("\n", " "),
                "retrieved_context": context.replace("\n", " "),
            }
        )

    expected_context_cases = [row for row in rows if row["answerable"]]
    supported_cases = [row for row in rows if not row["answerable"]]
    metrics = {
        "question_count": len(rows),
        "answerable_question_count": len(expected_context_cases),
        "unsupported_question_count": len(supported_cases),
        "mean_context_keyword_recall": round(
            sum(row["context_keyword_recall"] for row in expected_context_cases)
            / max(len(expected_context_cases), 1),
            3,
        ),
        "mean_answer_keyword_recall": round(
            sum(row["answer_keyword_recall"] for row in expected_context_cases)
            / max(len(expected_context_cases), 1),
            3,
        ),
        "unsupported_question_abstention_rate": round(
            sum(row["abstained"] for row in supported_cases) / max(len(supported_cases), 1),
            3,
        ),
        "note": "Keyword-based baseline only; manually review answers and retrieved context.",
    }

    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
