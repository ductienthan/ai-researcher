"""Stage 4 fallback — vision-based OCR for PDF-only papers (~<10% of cs.*)
and malformed-source papers (broken tar, no \\documentclass found).

Rasterizes up to MAX_PAGES pages with PyMuPDF and feeds each page image to
the local Gemma multimodal model via Ollama's chat API, asking for a
Markdown transcription with math kept as LaTeX. Equations are extracted
from the OCR'd text with a best-effort regex over $...$/$$...$$ spans --
unlike the LaTeX-source path (extract/equations.py), there's no AST to
walk here, so equation IDs are just OCR-order integers rather than stable
placeholder IDs tied to a parse tree. `method='vision_ocr'` on the written
`Extraction` row is what downstream consumers use to treat this as
lower-confidence than `latex_source`.

Marker/Nougat (or Mathpix as a paid last resort) are the documented
fallback if Gemma's OCR underperforms on dense two-column math -- not
built here; swap `OllamaVisionClient` for an equivalent `VisionOCRClient`
if that turns out to be needed.
"""

from __future__ import annotations

import re
from typing import Protocol

import fitz  # PyMuPDF
import ollama

from arxiv_digest.errors import TerminalError
from arxiv_digest.models import Artifact
from arxiv_digest.stages.extract.latex import ExtractionResult

MAX_PAGES = 6

TRANSCRIBE_PROMPT = (
    "Transcribe this academic paper page to Markdown. Keep all mathematical "
    "notation as LaTeX (inline as $...$, display as $$...$$). Do not "
    "summarize or omit content -- transcribe it as faithfully as possible."
)

# Display math first, so its dollar signs never get double-counted as
# inline math -- see module docstring on the negative lookaround trick
# used by INLINE_MATH_RE below.
DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", re.DOTALL)


class VisionOCRClient(Protocol):
    def transcribe_page(self, image_bytes: bytes) -> str: ...


class OllamaVisionClient:
    """Wraps Ollama's multimodal chat endpoint -- same model the scout
    uses (settings.ollama_model), assumed to support image input."""

    def __init__(self, model: str, host: str) -> None:
        self.model = model
        self._client = ollama.Client(host=host)

    def transcribe_page(self, image_bytes: bytes) -> str:
        response = self._client.chat(
            model=self.model,
            messages=[{"role": "user", "content": TRANSCRIBE_PROMPT, "images": [image_bytes]}],
            options={"temperature": 0},
        )
        return response["message"].get("content", "") or ""


def _rasterize_pages(pdf_path: str, max_pages: int) -> list[bytes]:
    doc = fitz.open(pdf_path)
    try:
        return [
            doc.load_page(i).get_pixmap().tobytes("png")
            for i in range(min(max_pages, doc.page_count))
        ]
    finally:
        doc.close()


def _extract_equations_from_text(text: str) -> list[dict]:
    equations: list[dict] = []
    next_id = 1
    for match in DISPLAY_MATH_RE.finditer(text):
        equations.append(
            {"id": next_id, "env": "displaymath", "latex": match.group(1).strip(), "label": None, "section": None}
        )
        next_id += 1
    for match in INLINE_MATH_RE.finditer(text):
        equations.append(
            {"id": next_id, "env": "inline", "latex": match.group(1).strip(), "label": None, "section": None}
        )
        next_id += 1
    return equations


def vision_ocr_extract(
    artifact: Artifact,
    ocr_client: VisionOCRClient | None = None,
    ollama_model: str = "gemma4:12b",
    ollama_host: str = "http://localhost:11434",
) -> ExtractionResult:
    if not artifact.pdf_path:
        raise TerminalError(f"no pdf_path recorded for paper_id={artifact.paper_id} -- can't run vision OCR")

    client = ocr_client or OllamaVisionClient(model=ollama_model, host=ollama_host)
    pages = _rasterize_pages(artifact.pdf_path, MAX_PAGES)
    if not pages:
        raise TerminalError(f"PDF at {artifact.pdf_path!r} has no pages")

    transcripts = [client.transcribe_page(page) for page in pages]
    body_text = "\n\n".join(t for t in transcripts if t)
    if not body_text.strip():
        raise TerminalError("vision OCR produced no text")

    equations = _extract_equations_from_text(body_text)

    return ExtractionResult(
        method="vision_ocr",
        sections=[{"title": None, "level": 0, "text_with_placeholders": body_text}],
        equations=equations,
        body_text=body_text,
        raw_token_est=max(1, len(body_text) // 4),
    )
