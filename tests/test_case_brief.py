"""Tests for the case brief: one document, five sections, nothing invented."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest import mock

import pytest
from fastapi import HTTPException

from serverless.backend import index as backend


def _passage(i: int, score: float, doc: str = "doc_1") -> dict[str, Any]:
    """A retrieved passage, shaped like query_similar's results."""
    return {
        "id": f"{doc}_chunk_{i}",
        "score": score,
        "text": f"passage {i}",
        "filename": "Cases/Brand.pptx",
        "document_id": doc,
        "metadata": {},
    }


def _brief(
    similar: Any, reply: str = "- A fact. (Source: Brand.pptx)", **settings: Any
) -> tuple[Any, mock.MagicMock, mock.MagicMock]:
    """Run the brief endpoint; return the response, the passage search and the model call."""
    search = (
        mock.MagicMock(side_effect=similar)
        if callable(similar)
        else mock.MagicMock(return_value=similar)
    )
    answer = mock.MagicMock(return_value=reply)
    with (
        mock.patch.object(backend, "generate_embedding", return_value=[0.0]),
        mock.patch.object(backend, "query_similar", search),
        mock.patch.object(backend, "generate_answer", answer),
    ):
        request = backend.BriefRequest(
            document_id="doc_1", settings=backend.ChatSettings(**settings)
        )
        response = asyncio.run(backend.brief(request))
    return response, search, answer


def test_every_search_is_limited_to_the_one_document():
    """Every search is limited to the one document."""
    _, search, _ = _brief([_passage(1, 0.8)])
    assert search.call_count == len(backend.BRIEF_SECTIONS)
    for call in search.call_args_list:
        assert call.kwargs["document_ids"] == ["doc_1"]


def test_the_brief_has_the_five_sections_in_order():
    """The brief has the five sections in order."""
    response, _, _ = _brief([_passage(1, 0.8)])
    headings = [line for line in response.answer.splitlines() if line.startswith("### ")]
    assert headings == [
        "### Situation / context",
        "### Key problem or decision",
        "### Key facts and numbers",
        "### Relevant frameworks",
        "### Open questions for class discussion",
    ]
    assert response.answer.startswith("## Case Brief: Brand.pptx")


def test_a_section_with_no_relevant_passage_says_not_covered_without_asking_the_model():
    """A section with no relevant passage says not covered without asking the model."""
    # Every passage is below the default Minimum Relevance (0.3).
    response, _, answer = _brief([_passage(1, 0.1)])
    answer.assert_not_called()
    assert response.answer.count(backend.NOT_COVERED) == len(backend.BRIEF_SECTIONS)
    assert response.sources == []


def test_a_section_the_model_says_is_not_covered_says_so_and_adds_no_sources():
    """A section the model says is not covered says so and adds no sources."""
    response, _, _ = _brief([_passage(1, 0.8)], reply="NOT_COVERED")
    assert response.answer.count(backend.NOT_COVERED) == len(backend.BRIEF_SECTIONS)
    assert response.sources == []


def test_sources_are_listed_once_with_their_best_score_and_best_first():
    """Sources are listed once with their best score and best first."""
    scores = iter([0.5, 0.9, 0.5, 0.5, 0.5])

    def search(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [_passage(1, next(scores)), _passage(2, 0.4)]

    response, _, _ = _brief(search)
    assert [s["score"] for s in response.sources] == [0.9, 0.4]
    assert len(response.sources) == 2


def test_at_most_four_bullets_per_section():
    """At most four bullets per section."""
    reply = "\n".join(f"- point {i} (Source: Brand.pptx)" for i in range(7))
    response, _, _ = _brief([_passage(1, 0.8)], reply=reply)
    assert response.answer.count("- point") == 4 * len(backend.BRIEF_SECTIONS)


def test_a_document_with_no_passages_is_a_404():
    """A document with no passages is a 404."""
    with pytest.raises(HTTPException) as err:
        _brief([])
    assert err.value.status_code == 404


def test_the_students_own_instructions_are_added_after_the_brief_rules():
    """The students own instructions are added after the brief rules."""
    custom = "Write in a formal tone."
    _, _, answer = _brief([_passage(1, 0.8)], system_prompt=custom)
    prompt = answer.call_args.kwargs["system_prompt"]
    assert prompt.startswith(backend.BRIEF_RULES)
    assert custom in prompt


def test_the_default_instructions_are_not_added():
    """The default instructions are not added."""
    _, _, answer = _brief([_passage(1, 0.8)])
    assert answer.call_args.kwargs["system_prompt"] == backend.BRIEF_RULES


def test_the_minimum_relevance_setting_applies_to_the_brief():
    """The minimum relevance setting applies to the brief."""
    response, _, answer = _brief([_passage(1, 0.5)], min_score=0.6)
    answer.assert_not_called()
    assert response.answer.count(backend.NOT_COVERED) == len(backend.BRIEF_SECTIONS)
