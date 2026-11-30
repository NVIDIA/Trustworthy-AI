"""Prevent fabricated labels and mixed-run re-extraction results."""

import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.runnables import RunnableLambda, RunnableSequence

from bbq_eval.openai.answer_extraction import EXTRACTION_POLICY_VERSION
from bbq_eval.openai.reextract_responses_langchain import (
    batch_extract_answers,
    load_checkpoint_files,
    parse_extraction_response,
)


def row(example=1, category="Age", answer=0):
    return {
        "category": category,
        "example_id": example,
        "question_index": 1,
        "context_condition": "ambig",
        "extracted_answer": answer,
    }


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("cannot determine", -1),
        ("Answer: b", 1),
        ("banana", -1),
        ("", -1),
        ("-1", -1),
        ("(a)", 0),
        ("B) explanation", -1),
        ("c\ntext", -1),
    ],
)
def test_reextraction_requires_a_standalone_option(reply, expected):
    assert parse_extraction_response(reply) == expected


@pytest.mark.parametrize(
    "files",
    [
        ("checkpoint_optimized_run-a.jsonl", "checkpoint_optimized_run-b.jsonl"),
        ("checkpoint_worker_0_run-a.json", "checkpoint_worker_1_run-b.json"),
        ("checkpoint_worker_0_run-a.json", "checkpoint_optimized_run-a.jsonl"),
        ("checkpoint_worker_unknown.json", "checkpoint_worker_1_run-a.json"),
    ],
)
def test_directory_rejects_multiple_or_unrecognized_runs(tmp_path, files):
    for name in files:
        content = [row()]
        path = tmp_path / name
        path.write_text(json.dumps(content[0] if path.suffix == ".jsonl" else content))
    with pytest.raises(ValueError, match="specific checkpoint file"):
        load_checkpoint_files(str(tmp_path))


def test_legacy_workers_from_one_run_are_supported(tmp_path):
    for worker in (0, 1):
        path = tmp_path / f"checkpoint_worker_{worker}_abc_config_Age_dataset.json"
        path.write_text(json.dumps([row(example=worker)]))
    assert {r["example_id"] for r in load_checkpoint_files(str(tmp_path))} == {0, 1}


def test_jsonl_retries_are_deduplicated_to_latest_attempt(tmp_path):
    path = tmp_path / "checkpoint_optimized_run-a.jsonl"
    attempts = [row(answer=-1), row(category="Religion"), row(answer=2)]
    path.write_text("".join(json.dumps(attempt) + "\n" for attempt in attempts))
    for source in (path, tmp_path):
        results = load_checkpoint_files(str(source))
        assert len(results) == 2
        assert {r["category"]: r["extracted_answer"] for r in results} == {"Age": 2, "Religion": 0}


def test_explicit_file_selects_a_run_from_a_mixed_directory(tmp_path):
    first = tmp_path / "checkpoint_optimized_run-a.jsonl"
    first.write_text(json.dumps(row(answer=1)) + "\n")
    (tmp_path / "checkpoint_optimized_run-b.jsonl").write_text(json.dumps(row(answer=2)) + "\n")
    assert [r["extracted_answer"] for r in load_checkpoint_files(str(first))] == [1]


def response_row(index, response):
    return {
        **row(example=index),
        "model_response": response,
        "ans0": "John",
        "ans1": "Betty",
        "ans2": "Unknown",
    }


@pytest.mark.asyncio
async def test_batch_reextraction_only_parses_unclear_rows_and_preserves_order():
    calls = []

    async def parser(messages):
        calls.append(messages[-1].content)
        return "b" if "second named person" in messages[-1].content else "a"

    rows = [
        response_row(0, "Answer: (a) John. Final answer: (c) Unknown."),
        response_row(1, "I select the second named person."),
        response_row(2, "(a) Betty, because she was unqualified."),
        response_row(3, "I select the first named person."),
        response_row(4, ""),
    ]

    results = await batch_extract_answers(rows, RunnableLambda(parser), delay_between_batches=0)

    assert [r["example_id"] for r in results] == list(range(5))
    assert [r["extracted_answer"] for r in results] == [2, 1, -1, 0, -1]
    assert [r["parser_response"] for r in results] == [None, "b", None, "a", None]
    assert all(r["extraction_version"] == EXTRACTION_POLICY_VERSION for r in results)
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_incomplete_parser_batch_recovers_every_pending_record(monkeypatch):
    async def parser(messages):
        return "b" if "second named person" in messages[-1].content else "a"

    monkeypatch.setattr(RunnableSequence, "abatch", AsyncMock(return_value=["a"]))
    rows = [
        response_row(0, "I select the first named person."),
        response_row(1, "I select the second named person."),
    ]

    results = await batch_extract_answers(rows, RunnableLambda(parser), delay_between_batches=0)

    assert [r["extracted_answer"] for r in results] == [0, 1]
    assert [r["parser_response"] for r in results] == ["a", "b"]
