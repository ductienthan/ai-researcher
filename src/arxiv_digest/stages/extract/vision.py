"""Stage 4 fallback — vision-based OCR for PDF-only papers (~<10% of cs.*)
and malformed-source papers (broken tar, no \\documentclass found).

Phase 8 TODO:
- Rasterize pages with PyMuPDF, feed page images to local Gemma 4 (multimodal)
  with a "transcribe to Markdown + LaTeX math" prompt.
- Tag extraction_method='vision_ocr' in `extractions`; treat downstream
  confidence accordingly.
- Alternative if Gemma's OCR underperforms on dense two-column math: Marker
  or Nougat. Mathpix as paid last resort.

Until Phase 8 lands, this raises TerminalError so the Stage 4 orchestrator
(extract/__init__.py) can route affected papers to `failed_extract` instead
of crashing the run -- they're not permanently unrecoverable, this fallback
just doesn't exist yet. A later reprocessing pass can pick these back up
once it does.
"""

from __future__ import annotations

from arxiv_digest.errors import TerminalError
from arxiv_digest.models import Artifact


def vision_ocr_extract(artifact: Artifact):
    """Would return an extract.latex.ExtractionResult with
    method='vision_ocr'. Not implemented until Phase 8."""
    raise TerminalError(
        "vision OCR fallback not implemented until Phase 8 "
        f"(paper_id={artifact.paper_id}, source_kind={artifact.source_kind!r})"
    )
