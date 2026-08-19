"""Phase 8 unit tests for the vision-OCR fallback module itself (as
opposed to tests/test_extract.py's orchestration-level tests, which cover
`run_extract` routing pdf_only/malformed papers into this path)."""

import fitz
import pytest

from arxiv_digest.errors import TerminalError
from arxiv_digest.models import Artifact
from arxiv_digest.stages.extract.vision import (
    MAX_PAGES,
    _extract_equations_from_text,
    _rasterize_pages,
    vision_ocr_extract,
)


def make_pdf_path(tmp_path, pages: int = 1, text: str = "hello") -> str:
    doc = fitz.open()
    for _ in range(pages):
        doc.new_page().insert_text((72, 72), text)
    path = tmp_path / "paper.pdf"
    doc.save(str(path))
    return str(path)


class FakeVisionOCRClient:
    def __init__(self, texts: list[str]) -> None:
        self._texts = iter(texts)
        self.calls = 0

    def transcribe_page(self, image_bytes: bytes) -> str:
        self.calls += 1
        return next(self._texts, "")


def test_rasterize_pages_returns_png_bytes_per_page(tmp_path):
    pdf_path = make_pdf_path(tmp_path, pages=3)

    pages = _rasterize_pages(pdf_path, max_pages=10)

    assert len(pages) == 3
    assert all(page.startswith(b"\x89PNG") for page in pages)


def test_rasterize_pages_respects_max_pages_bound(tmp_path):
    pdf_path = make_pdf_path(tmp_path, pages=10)

    pages = _rasterize_pages(pdf_path, max_pages=4)

    assert len(pages) == 4


def test_extract_equations_from_text_finds_display_and_inline():
    text = "Some text $a + b$ then $$c = d^2$$ and another $e$."

    equations = _extract_equations_from_text(text)

    displays = [e for e in equations if e["env"] == "displaymath"]
    inlines = [e for e in equations if e["env"] == "inline"]
    assert len(displays) == 1
    assert displays[0]["latex"] == "c = d^2"
    assert len(inlines) == 2
    assert {e["latex"] for e in inlines} == {"a + b", "e"}


def test_extract_equations_from_text_no_math_returns_empty():
    assert _extract_equations_from_text("no math anywhere in this text") == []


def test_vision_ocr_extract_success(tmp_path):
    pdf_path = make_pdf_path(tmp_path, pages=2)
    artifact = Artifact(paper_id=1, pdf_path=pdf_path)
    fake_client = FakeVisionOCRClient(["page one with $x$", "page two, no math"])

    result = vision_ocr_extract(artifact, ocr_client=fake_client)

    assert result.method == "vision_ocr"
    assert "page one" in result.body_text
    assert "page two" in result.body_text
    assert fake_client.calls == 2
    assert len(result.equations) == 1
    assert result.equations[0]["env"] == "inline"


def test_vision_ocr_extract_no_pdf_path_raises_terminal_error():
    artifact = Artifact(paper_id=1, pdf_path=None)

    with pytest.raises(TerminalError):
        vision_ocr_extract(artifact)


def test_vision_ocr_extract_unrasterizable_pdf_raises(tmp_path):
    bad_path = tmp_path / "not_a_pdf.pdf"
    bad_path.write_bytes(b"not a real pdf")
    artifact = Artifact(paper_id=1, pdf_path=str(bad_path))

    with pytest.raises(Exception):
        vision_ocr_extract(artifact, ocr_client=FakeVisionOCRClient(["irrelevant"]))


def test_vision_ocr_extract_empty_transcript_raises_terminal_error(tmp_path):
    pdf_path = make_pdf_path(tmp_path, pages=1)
    artifact = Artifact(paper_id=1, pdf_path=pdf_path)
    fake_client = FakeVisionOCRClient(["   "])  # whitespace-only, treated as empty

    with pytest.raises(TerminalError):
        vision_ocr_extract(artifact, ocr_client=fake_client)


def test_max_pages_bound_is_reasonable():
    assert 1 <= MAX_PAGES <= 20
