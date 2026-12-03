"""Tests for page numbers: kept at upload, labelled for the model, shown and checked."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace
from typing import Any
from unittest import mock

import fitz
from pptx import Presentation

from serverless.backend import index as backend


def _pdf(pages: list[str]) -> bytes:
    """A PDF with one page per string (an empty string leaves that page blank)."""
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    return doc.tobytes()


def _upload(name: str, content: bytes) -> Any:
    """A stand-in for the uploaded file object the extractor reads."""
    return SimpleNamespace(file=io.BytesIO(content), filename=name)


def test_a_pdf_keeps_the_real_page_number_of_each_page_with_text():
    """A blank page is skipped but still counts, so page 3 stays page 3."""
    pages = backend._extract_pdf_pages(_pdf(["first page", "", "third page"]))
    assert [(n, text.strip()) for n, text in pages] == [(1, "first page"), (3, "third page")]


def test_every_passage_belongs_to_one_page():
    """A long page splits into several passages, all with that page's number."""
    long_page = " ".join(f"word{i}" for i in range(1500))
    chunks = backend.chunk_pages([(4, "short"), (7, long_page)])
    assert chunks[0] == {"text": "short", "chunk_index": 0, "page": 4}
    assert {c["page"] for c in chunks[1:]} == {7}
    assert len(chunks) > 3
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_a_pdf_upload_returns_passages_with_pages():
    """Extraction returns a page on every passage of a PDF."""
    content = _pdf(["alpha", "beta", "gamma"])
    chunks = backend.extract_structured_chunks(_upload("deck.pdf", content))
    assert [c["page"] for c in chunks] == [1, 2, 3]


def test_a_slide_deck_upload_returns_passages_with_slide_numbers():
    """Slide numbers are the pages of a PowerPoint file."""
    prs = Presentation()
    for title in ("One", "Two"):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        box = slide.shapes.add_textbox(0, 0, 100, 100)
        box.text_frame.text = title
    out = io.BytesIO()
    prs.save(out)
    chunks = backend.extract_structured_chunks(_upload("deck.pptx", out.getvalue()))
    assert [c["page"] for c in chunks] == [1, 2]


def test_a_text_file_has_no_pages():
    """Files without pages give passages without a page, as before."""
    chunks = backend.extract_structured_chunks(_upload("notes.txt", b"just some notes"))
    assert chunks == [{"text": "just some notes", "chunk_index": 0}]


def _stored(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The records _embed_and_store sends to Pinecone for these chunks."""
    stored = mock.MagicMock()
    with (
        mock.patch.object(
            backend, "generate_embeddings_batch", mock.AsyncMock(return_value=[[0.0]] * len(chunks))
        ),
        mock.patch.object(backend, "store_chunks", stored),
    ):
        asyncio.run(backend._embed_and_store("doc_1", "f.pdf", "now", len(chunks), chunks))
    return stored.call_args.args[0]


def test_the_page_is_stored_in_pinecone_metadata():
    """Each record keeps its page; a chunk without one stores none."""
    records = _stored(
        [{"text": "a", "chunk_index": 0, "page": 29}, {"text": "b", "chunk_index": 1}]
    )
    assert records[0]["metadata"]["page"] == 29
    assert "page" not in records[1]["metadata"]


def test_a_bad_page_value_is_not_stored():
    """Only whole page numbers of 1 or more are kept."""
    records = _stored(
        [{"text": "a", "chunk_index": 0, "page": 0}, {"text": "b", "chunk_index": 1, "page": True}]
    )
    assert all("page" not in r["metadata"] for r in records)


def test_search_results_carry_the_page_as_a_whole_number():
    """Pinecone returns 29.0; the app gets 29."""

    def match(page: Any) -> Any:
        md = {"text": "t", "filename": "f.pdf", "document_id": "d"}
        if page is not None:
            md["page"] = page
        return SimpleNamespace(id="x", score=0.9, metadata=md)

    index = SimpleNamespace(query=lambda **_: SimpleNamespace(matches=[match(29.0), match(None)]))
    with mock.patch.object(backend, "get_pinecone_index", return_value=index):
        found = backend.query_similar([0.0])
    assert [c["page"] for c in found] == [29, None]


def _passage(page: int | None) -> dict[str, Any]:
    """A retrieved passage from one page."""
    return {
        "id": f"d_chunk_{page}",
        "score": 0.8,
        "text": f"text of page {page}",
        "filename": "Class 22.pdf",
        "document_id": "d",
        "page": page,
        "metadata": {},
    }


def test_each_passage_is_labelled_with_its_page_for_the_model():
    """The model reads the page in each passage's label, and none for a file without pages."""
    messages = backend.build_messages("q", [_passage(29), _passage(None)])
    turn = messages[-1]["content"]
    assert "[Source: Class 22.pdf, p. 29]" in turn
    assert "[Source: Class 22.pdf]\n" in turn


def test_the_default_instructions_ask_for_pages_and_forbid_pages_not_given():
    """The page rule is in the default instructions."""
    prompt = backend.DEFAULT_SYSTEM_PROMPT
    assert "p. 29" in prompt
    assert "never" in prompt and "not given" in prompt


def test_sources_used_carry_the_page():
    """The Sources Used data has a page for each passage."""
    assert backend._source(_passage(29))["page"] == 29
    assert backend._source(_passage(None))["page"] is None


def test_cited_pages_reads_the_ways_a_page_can_be_cited():
    """Single pages, ranges and several pages are all read."""
    cited = backend._cited_pages
    assert cited("A point. (p. 29)") == {29}
    assert cited("A point. (pp. 36-37)") == {36, 37}
    assert cited("A point. (pp. 36\u201338)") == {36, 37, 38}
    assert cited("A point. (pp. 5, 9)") == {5, 9}
    assert cited("A point. (Source: Class 22.pdf, p. 29)") == {29}
    assert cited("A point with no citation.") == set()


def test_a_bullet_citing_a_page_it_was_not_given_is_dropped():
    """Page 99 was never given, so the bullet citing it goes; pages given stay."""
    excerpts = [_passage(29), _passage(36), _passage(37)]
    bullets = [
        "- Real. (p. 29)",
        "- Two pages. (pp. 36-37)",
        "- Invented. (p. 99)",
        "- Half invented. (pp. 36, 99)",
    ]
    kept = backend._only_pages_given(bullets, excerpts)
    assert kept == ["- Real. (p. 29)", "- Two pages. (pp. 36-37)"]


def test_the_brief_drops_a_bullet_with_an_invented_page_and_says_not_covered_if_none_remain():
    """End to end: a brief section whose only bullet cites an unseen page is 'Not covered'."""
    reply = "- Something. (p. 99)"
    with (
        mock.patch.object(backend, "generate_embedding", return_value=[0.0]),
        mock.patch.object(backend, "query_similar", return_value=[_passage(29)]),
        mock.patch.object(backend, "generate_answer", return_value=reply),
    ):
        response = asyncio.run(
            backend.brief(backend.BriefRequest(document_id="d", settings=backend.ChatSettings()))
        )
    assert response.answer.count(backend.NOT_COVERED) == len(backend.BRIEF_SECTIONS)
    assert response.sources == []
    assert "p. 99" not in response.answer


def test_the_brief_keeps_bullets_with_pages_it_was_given_and_lists_their_pages():
    """A valid page citation stays, and the source carries that page."""
    reply = "- A fact. (p. 29)"
    with (
        mock.patch.object(backend, "generate_embedding", return_value=[0.0]),
        mock.patch.object(backend, "query_similar", return_value=[_passage(29)]),
        mock.patch.object(backend, "generate_answer", return_value=reply),
    ):
        response = asyncio.run(
            backend.brief(backend.BriefRequest(document_id="d", settings=backend.ChatSettings()))
        )
    assert "- A fact. (p. 29)" in response.answer
    assert [s["page"] for s in response.sources] == [29]
