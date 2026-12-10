"""Run the project's fixed evaluation questions through the shared RAG flow."""

import csv
import io
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Callable

from rag import answer_question


QUESTIONS_PATH = Path(__file__).resolve().with_name("question.json")
ABSTENTION_PHRASE = "this content is not present in the resume"


def run_evaluation(
    vector_store,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[dict, list[dict], str]:
    """Evaluate a supplied vector store and return metrics, rows, and CSV text.

    Passing the app's vector store means this measures the same database and RAG
    function used for normal chats. Call this only when the user clicks the UI button.
    """
    cases = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError(f"No evaluation questions found in {QUESTIONS_PATH.name}.")

    rows = []
    latencies = []

    for index, case in enumerate(cases, start=1):
        started = perf_counter()
        answer, documents = answer_question(case["question"], vector_store)
        latency = perf_counter() - started
        latencies.append(latency)

        context = "\n\n".join(doc.page_content for doc in documents)
        expected_answer = case.get("expected_answer_keywords", [])
        expected_context = case.get("expected_context_keywords", [])
        answer_found = [word for word in expected_answer if word.casefold() in answer.casefold()]
        context_found = [word for word in expected_context if word.casefold() in context.casefold()]

        rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "answerable": case["answerable"],
                "retrieved_chunks": len(documents),
                "context_keyword_recall": (
                    round(len(context_found) / len(expected_context), 3)
                    if expected_context
                    else ""
                ),
                "answer_keyword_recall": (
                    round(len(answer_found) / len(expected_answer), 3)
                    if expected_answer
                    else ""
                ),
                "abstained": ABSTENTION_PHRASE in answer.casefold(),
                "latency_seconds": round(latency, 3),
                "answer": answer.replace("\n", " "),
                "retrieved_context": context.replace("\n", " "),
            }
        )

        if progress_callback:
            progress_callback(index, len(cases))

    answerable_rows = [row for row in rows if row["answerable"]]
    unsupported_rows = [row for row in rows if not row["answerable"]]
    metrics = {
        "question_count": len(rows),
        "answerable_question_count": len(answerable_rows),
        "unsupported_question_count": len(unsupported_rows),
        "mean_context_keyword_recall": round(
            mean(row["context_keyword_recall"] for row in answerable_rows), 3
        ) if answerable_rows else 0.0,
        "mean_answer_keyword_recall": round(
            mean(row["answer_keyword_recall"] for row in answerable_rows), 3
        ) if answerable_rows else 0.0,
        "unsupported_question_abstention_rate": round(
            mean(row["abstained"] for row in unsupported_rows), 3
        ) if unsupported_rows else 0.0,
        "mean_latency_seconds": round(mean(latencies), 3),
        "median_latency_seconds": round(median(latencies), 3),
    }

    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return metrics, rows, csv_buffer.getvalue()
