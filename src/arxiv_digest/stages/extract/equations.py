"""Equation environment capture + placeholder substitution.

Equations need the real LaTeX parse tree, not regex, because nested braces
inside math (\\frac{a}{b}, \\text{...}, matrices, sub/superscripts) make
naive delimiter-matching unreliable. pylatexenc's LatexWalker gives us that
tree, plus `latex_verbatim()` for an exact, lossless substring of the
original source -- the equation exactly as the author typed it.

Captures: equation, equation*, align, align*, gather, gather*, multline,
multline*, eqnarray, eqnarray*, displaymath (all via LatexEnvironmentNode),
plus $$...$$ and \\[...\\] (LatexMathNode, displaytype='display'). Inline
math ($...$, \\(...\\)) is only kept if longer than `inline_threshold`
characters -- inline `$k$` is noise, `$\\mathcal{O}(n \\log n)$` is signal.

Never let a downstream model rewrite captured LaTeX -- callers should pass
these by `[EQ_n]` ID reference only, to avoid silently corrupted subscripts
(design doc §5.3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pylatexenc.latexwalker import LatexEnvironmentNode, LatexMathNode, LatexWalker

EQUATION_ENVIRONMENTS = {
    "equation",
    "equation*",
    "align",
    "align*",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "eqnarray",
    "eqnarray*",
    "displaymath",
}

LABEL_RE = re.compile(r"\\label\{([^}]*)\}")


@dataclass
class EquationRecord:
    id: int
    env: str
    latex: str
    label: str | None = None
    section: str | None = None


def _walk_node(node: object, target: list) -> None:
    if node is None:
        return
    if isinstance(node, LatexEnvironmentNode) and node.environmentname in EQUATION_ENVIRONMENTS:
        target.append(node)
        return  # don't descend further -- this whole span is one capture
    if isinstance(node, LatexMathNode):
        target.append(node)
        return

    children = getattr(node, "nodelist", None)
    if children:
        for child in children:
            _walk_node(child, target)

    # Macro arguments (e.g. \footnote{$x^2$}) aren't part of `nodelist` --
    # they hang off nodeargd.argnlist, so math inside them would otherwise
    # be missed entirely.
    argd = getattr(node, "nodeargd", None)
    if argd is not None:
        for arg in getattr(argd, "argnlist", None) or []:
            _walk_node(arg, target)


def extract_equations(
    text: str, inline_threshold: int = 8
) -> tuple[str, list[EquationRecord]]:
    """Returns (text_with_[EQ_n]_placeholders, equations_in_document_order).

    `section` on each EquationRecord is left unset here -- the caller
    (latex.py) fills it in once section boundaries are known, by checking
    which section's text contains each placeholder token.
    """
    walker = LatexWalker(text)
    nodelist, _pos, _len = walker.get_latex_nodes()

    candidates: list = []
    for node in nodelist or []:
        _walk_node(node, candidates)

    kept = []
    for node in candidates:
        if isinstance(node, LatexMathNode) and node.displaytype == "inline":
            inner = node.latex_verbatim().strip()
            inner = inner[2:-2] if inner.startswith(r"\(") else inner.strip("$")
            if len(inner.strip()) <= inline_threshold:
                continue
        kept.append(node)

    kept.sort(key=lambda n: n.pos)

    records: list[EquationRecord] = []
    for i, node in enumerate(kept, start=1):
        latex = node.latex_verbatim()
        env = (
            node.environmentname
            if isinstance(node, LatexEnvironmentNode)
            else ("display_math" if node.displaytype == "display" else "inline_math")
        )
        label_match = LABEL_RE.search(latex)
        records.append(
            EquationRecord(
                id=i,
                env=env,
                latex=latex,
                label=label_match.group(1) if label_match else None,
            )
        )

    # Substitute placeholders back-to-front so earlier offsets stay valid.
    result_text = text
    for node, record in sorted(
        zip(kept, records), key=lambda pair: pair[0].pos, reverse=True
    ):
        start, end = node.pos, node.pos + node.len
        result_text = result_text[:start] + f"[EQ_{record.id}]" + result_text[end:]

    return result_text, records
