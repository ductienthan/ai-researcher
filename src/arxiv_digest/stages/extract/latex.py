"""Stage 4 — Extract (LaTeX source path). ~90%+ of cs.* submissions include
LaTeX source; this is that path (§3 of the design doc).

Pipeline: find the main .tex (containing \\documentclass) -> flatten
\\input/\\include recursively, stripping comments as each file is inlined
(so a commented-out \\input isn't accidentally pulled in) -> strip the
bibliography and acknowledgments -> hand off to equations.py, which needs
the real parse tree to safely capture math with nested braces -> split the
resulting placeholder text into sections.

Section splitting here is a deliberate simplification: unlike equations
(which need AST-safe nested-brace handling), \\section{...} titles are
almost always single-line and brace-free, so a regex split is safe and much
simpler than a full AST walk. A title containing nested braces
(`\\section{A \\textbf{Bold} Title}`) is the known edge case this won't
handle perfectly.

Avoids pandoc -- it normalizes math in ways that lose fidelity (§3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from arxiv_digest.errors import TerminalError
from arxiv_digest.stages.extract.equations import EquationRecord, extract_equations

DOCUMENTCLASS_RE = re.compile(r"\\documentclass")
INPUT_INCLUDE_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")
COMMENT_RE = re.compile(r"(?<!\\)%.*")
BIBLIOGRAPHY_RE = re.compile(
    r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", re.DOTALL
)
ACK_ENV_RE = re.compile(
    r"\\begin\{acknowledg(?:e)?ments?\}.*?\\end\{acknowledg(?:e)?ments?\}",
    re.DOTALL | re.IGNORECASE,
)
ACK_CMD_RE = re.compile(r"\\acknowledg(?:e)?ments?\*?\{[^{}]*\}", re.IGNORECASE)
SECTION_RE = re.compile(r"\\(section|subsection|subsubsection)\*?\{([^{}]*)\}")
SECTION_LEVEL = {"section": 1, "subsection": 2, "subsubsection": 3}

MAX_INCLUDE_DEPTH = 25


@dataclass
class ExtractionResult:
    method: str
    sections: list[dict]
    equations: list[dict]
    body_text: str
    raw_token_est: int


def _decode(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace")


def find_main_tex(files: dict[str, bytes]) -> str:
    """Prefer a file containing \\documentclass; among ties, prefer one that
    also has \\begin{document}, then the shortest path (least likely to be
    a subdirectory include)."""
    candidates = [
        name
        for name, content in files.items()
        if name.endswith(".tex") and DOCUMENTCLASS_RE.search(_decode(content))
    ]
    if not candidates:
        raise TerminalError("no file containing \\documentclass found in source archive")

    def score(name: str) -> tuple[int, int]:
        content = _decode(files[name])
        has_begin_doc = 0 if "\\begin{document}" in content else 1
        return (has_begin_doc, len(name))

    candidates.sort(key=score)
    return candidates[0]


def _resolve_include(target: str, base_dir: PurePosixPath, files: dict[str, bytes]) -> str | None:
    for candidate in (target, f"{target}.tex"):
        combined = str(base_dir / candidate) if str(base_dir) != "." else candidate
        if combined in files:
            return combined
        if candidate in files:
            return candidate
    return None


def flatten_tex(
    main_path: str,
    files: dict[str, bytes],
    _seen: set[str] | None = None,
    _depth: int = 0,
) -> str:
    """Recursively inline \\input{...} / \\include{...}, resolved relative
    to the including file's directory. Comments are stripped per-file as it
    is read, *before* \\input/\\include substitution -- otherwise a
    commented-out include (`% \\input{old_draft}`) would still get pulled
    in, since the regex has no notion of "this line is commented out"
    without that ordering.

    Missing includes or cycles are skipped with an inline marker rather
    than raising -- a single broken \\input shouldn't kill extraction for
    the rest of the paper.
    """
    seen = _seen if _seen is not None else set()
    if main_path in seen or _depth > MAX_INCLUDE_DEPTH:
        return f"% [skipped cyclic or too-deep include: {main_path}]"
    seen.add(main_path)

    text = COMMENT_RE.sub("", _decode(files[main_path]))
    base_dir = PurePosixPath(main_path).parent

    def replace(match: re.Match) -> str:
        target = match.group(1)
        resolved = _resolve_include(target, base_dir, files)
        if resolved is None:
            return f"% [missing include: {target}]"
        return flatten_tex(resolved, files, seen, _depth + 1)

    return INPUT_INCLUDE_RE.sub(replace, text)


def strip_bibliography(text: str) -> str:
    return BIBLIOGRAPHY_RE.sub("", text)


def strip_acknowledgments(text: str) -> str:
    return ACK_CMD_RE.sub("", ACK_ENV_RE.sub("", text))


def extract_sections(text: str) -> list[dict]:
    matches = list(SECTION_RE.finditer(text))
    if not matches:
        return [{"title": None, "level": 0, "text_with_placeholders": text.strip()}]

    sections: list[dict] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append({"title": None, "level": 0, "text_with_placeholders": preamble})

    for i, match in enumerate(matches):
        level = SECTION_LEVEL[match.group(1)]
        title = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append(
            {"title": title, "level": level, "text_with_placeholders": text[start:end].strip()}
        )
    return sections


def assign_equation_sections(equations: list[EquationRecord], sections: list[dict]) -> None:
    for eq in equations:
        token = f"[EQ_{eq.id}]"
        for section in sections:
            if token in section["text_with_placeholders"]:
                eq.section = section["title"]
                break


def extract_from_source(files: dict[str, bytes], inline_threshold: int = 8) -> ExtractionResult:
    """Full LaTeX-source extraction pipeline for one paper's file set."""
    main_path = find_main_tex(files)
    flattened = flatten_tex(main_path, files)
    cleaned = strip_acknowledgments(strip_bibliography(flattened))

    body_text, equations = extract_equations(cleaned, inline_threshold=inline_threshold)
    sections = extract_sections(body_text)
    assign_equation_sections(equations, sections)

    return ExtractionResult(
        method="latex_source",
        sections=sections,
        equations=[eq.__dict__ for eq in equations],
        body_text=body_text,
        # Rough char/4 heuristic -- real counts come from Claude's
        # count_tokens pre-flight call in Phase 5, this is only for early
        # visibility / the compression_ratio data-quality alarm.
        raw_token_est=max(1, len(body_text) // 4),
    )
