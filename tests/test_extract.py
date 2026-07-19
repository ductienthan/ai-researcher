"""Phase 2 tests for the Extract stage (LaTeX-source path + orchestration).

This sandbox has no network access to export.arxiv.org (confirmed while
building Phase 1 -- the proxy blocks it), so the "5 known math-heavy
papers" done-criterion from PROJECT_PLAN.md is exercised against five
synthetic but representative math-heavy LaTeX sources instead of live
downloads: a KL-divergence training objective, a coupled `align` update
rule, an `eqnarray` derivation (legacy but still seen in the wild), a
`gather`+displaymath spectral-analysis snippet, and a multi-file paper
(`\\input`, bibliography, acknowledgments) with a `\\frac{}{}`-nested
attention equation -- specifically chosen because nested braces are what
regex-based equation capture gets wrong and pylatexenc's parse tree
doesn't.

Equation round-trip is checked by re-parsing each captured equation's raw
latex with pylatexenc and confirming the environment wrapper survived
intact -- proof placeholder substitution didn't corrupt anything (§5.3:
"never let a model rewrite captured LaTeX").
"""

import gzip
import io
import tarfile
from datetime import date

import pytest
from pylatexenc.latexwalker import LatexWalker
from sqlalchemy import create_engine, select
from sqlalchemy.pool import StaticPool

from arxiv_digest.db import init_db, make_session_factory
from arxiv_digest.errors import TerminalError
from arxiv_digest.models import Artifact, Extraction, Paper, PipelineError
from arxiv_digest.stages.extract import run_extract
from arxiv_digest.stages.extract.latex import extract_from_source, find_main_tex


def make_test_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    return make_session_factory(engine)


def make_tar_gz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def seed_acquired_paper(session_factory, tmp_path, arxiv_id: str, source_kind: str, source_bytes: bytes | None) -> int:
    with session_factory() as session:
        paper = Paper(
            arxiv_id=arxiv_id,
            title="t",
            abstract="a",
            authors=[],
            primary_category="cs.AI",
            categories=["cs.AI"],
            datestamp=date(2026, 7, 15),
            status="acquired",
        )
        session.add(paper)
        session.flush()

        pdf_path = tmp_path / arxiv_id / "paper.pdf"
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(b"%PDF-fake")

        source_path = None
        if source_bytes is not None:
            source_path = tmp_path / arxiv_id / ("source.bin")
            source_path.write_bytes(source_bytes)

        session.add(
            Artifact(
                paper_id=paper.id,
                pdf_path=str(pdf_path),
                source_path=str(source_path) if source_path else None,
                source_kind=source_kind,
                bytes=len(source_bytes or b""),
            )
        )
        session.commit()
        return paper.id


# --------------------------------------------------------------------------
# Five math-heavy synthetic "papers"
# --------------------------------------------------------------------------

PAPER_KL_LOSS = rb"""
\documentclass{article}
\begin{document}
\section{Training Objective}
We minimize \begin{equation}\label{eq:objective}
\mathcal{L}(\theta) = \mathbb{E}_{(x,y)\sim D}[-\log p_\theta(y|x)] + \beta \mathrm{KL}[p_\theta \| p_{\mathrm{ref}}]
\end{equation}
where $\beta$ controls regularization strength.
\end{document}
"""

PAPER_ALIGN_SYSTEM = rb"""
\documentclass{article}
\begin{document}
\section{Update Rules}
The coupled update is
\begin{align}
\theta_{t+1} &= \theta_t - \eta \nabla_\theta \mathcal{L}(\theta_t) \\
\phi_{t+1} &= \phi_t - \eta \nabla_\phi \mathcal{L}(\phi_t)
\end{align}
with learning rate $\eta$.
\end{document}
"""

PAPER_EQNARRAY_LEGACY = rb"""
\documentclass{article}
\begin{document}
\section{Legacy Derivation}
\begin{eqnarray}
f(x) & = & x^2 + 2x + 1 \\
     & = & (x+1)^2
\end{eqnarray}
\end{document}
"""

PAPER_EIGENVALUE = rb"""
\documentclass{article}
\begin{document}
\section{Spectral Analysis}
The dominant eigenvalue satisfies
\begin{gather}
A v = \lambda v \\
\|v\|_2 = 1
\end{gather}
and displaymath: \[ \lambda_{\max} = \max_i |\lambda_i| \]
\end{document}
"""

PAPER_MULTIFILE_ATTENTION = {
    "main.tex": rb"""
\documentclass{article}
\begin{document}
\input{sections/attention}
\begin{thebibliography}{9}
\bibitem{vaswani} Vaswani et al. 2017.
\end{thebibliography}
\begin{acknowledgments}
Thanks to our GPU sponsor.
\end{acknowledgments}
\end{document}
""",
    "sections/attention.tex": rb"""
\section{Scaled Dot-Product Attention}
\begin{equation*}
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\end{equation*}
""",
}

MATH_HEAVY_PAPERS = {
    "kl_loss": {"main.tex": PAPER_KL_LOSS},
    "align_system": {"main.tex": PAPER_ALIGN_SYSTEM},
    "eqnarray_legacy": {"main.tex": PAPER_EQNARRAY_LEGACY},
    "eigenvalue": {"main.tex": PAPER_EIGENVALUE},
    "multifile_attention": PAPER_MULTIFILE_ATTENTION,
}


@pytest.mark.parametrize("name,files", list(MATH_HEAVY_PAPERS.items()))
def test_equations_round_trip_on_math_heavy_papers(name, files):
    result = extract_from_source(files)
    assert result.equations, f"{name}: expected at least one captured equation"

    for eq in result.equations:
        nodelist, _pos, _len = LatexWalker(eq["latex"]).get_latex_nodes()
        assert nodelist, f"{name}: equation {eq['id']} re-parsed to nothing"

        if eq["env"] not in ("inline_math", "display_math"):
            assert eq["latex"].startswith(f"\\begin{{{eq['env']}}}"), name
            assert eq["latex"].rstrip().endswith(f"\\end{{{eq['env']}}}"), name

        # Placeholder landed in the body exactly once, and the raw equation
        # text itself no longer appears verbatim (fully swapped out).
        assert result.body_text.count(f"[EQ_{eq['id']}]") == 1, name
        assert eq["latex"] not in result.body_text, name


def test_kl_loss_equation_has_label_and_content():
    result = extract_from_source({"main.tex": PAPER_KL_LOSS})
    assert len(result.equations) == 1
    eq = result.equations[0]
    assert eq["env"] == "equation"
    assert eq["label"] == "eq:objective"
    assert "KL" in eq["latex"]
    assert eq["section"] == "Training Objective"


def test_eigenvalue_paper_captures_gather_and_displaymath():
    result = extract_from_source({"main.tex": PAPER_EIGENVALUE})
    envs = sorted(eq["env"] for eq in result.equations)
    assert envs == ["display_math", "gather"]


def test_multifile_attention_flattens_input_strips_bib_and_acks():
    result = extract_from_source(PAPER_MULTIFILE_ATTENTION)
    assert "thebibliography" not in result.body_text
    assert "bibitem" not in result.body_text
    assert "GPU sponsor" not in result.body_text
    assert len(result.equations) == 1
    assert result.equations[0]["env"] == "equation*"
    assert "softmax" in result.equations[0]["latex"]
    # Nested braces inside \frac{QK^\top}{\sqrt{d_k}} survived intact --
    # the exact case naive regex-based capture gets wrong.
    assert r"\frac{QK^\top}{\sqrt{d_k}}" in result.equations[0]["latex"]


def test_find_main_tex_raises_terminal_on_missing_documentclass():
    with pytest.raises(TerminalError):
        find_main_tex({"notes.tex": b"just some prose, no documentclass"})


# --------------------------------------------------------------------------
# End-to-end orchestration: run_extract against real files on disk
# --------------------------------------------------------------------------


def test_run_extract_tar_writes_extraction_and_updates_status(tmp_path):
    session_factory = make_test_session_factory()
    paper_id = seed_acquired_paper(
        session_factory, tmp_path, "2507.00010", "tar", make_tar_gz(PAPER_MULTIFILE_ATTENTION)
    )

    result = run_extract(session_factory)

    assert (result.extracted, result.deferred, result.failed) == (1, 0, 0)
    with session_factory() as session:
        paper = session.get(Paper, paper_id)
        assert paper.status == "extracted"
        extraction = session.get(Extraction, paper_id)
        assert extraction.method == "latex_source"
        assert len(extraction.equations) == 1
        assert extraction.raw_token_est > 0


def test_run_extract_gz_tex_single_file(tmp_path):
    session_factory = make_test_session_factory()
    paper_id = seed_acquired_paper(
        session_factory, tmp_path, "2507.00011", "gz_tex", gzip.compress(PAPER_EIGENVALUE)
    )

    result = run_extract(session_factory)

    assert result.extracted == 1
    with session_factory() as session:
        extraction = session.get(Extraction, paper_id)
        assert len(extraction.equations) == 2  # gather env + displaymath


def test_run_extract_pdf_only_defers_to_failed_extract(tmp_path):
    session_factory = make_test_session_factory()
    paper_id = seed_acquired_paper(session_factory, tmp_path, "2507.00012", "pdf_only", None)

    result = run_extract(session_factory)

    assert (result.extracted, result.deferred) == (0, 1)
    with session_factory() as session:
        paper = session.get(Paper, paper_id)
        assert paper.status == "failed_extract"
        errors = session.execute(
            select(PipelineError).where(PipelineError.paper_id == paper_id)
        ).scalars().all()
        assert len(errors) == 1
        assert "Phase 8" in errors[0].message


def test_run_extract_malformed_source_defers_to_failed_extract(tmp_path):
    session_factory = make_test_session_factory()
    paper_id = seed_acquired_paper(
        session_factory,
        tmp_path,
        "2507.00013",
        "tar",
        make_tar_gz({"notes.tex": b"no documentclass here"}),
    )

    result = run_extract(session_factory)

    assert result.deferred == 1
    with session_factory() as session:
        paper = session.get(Paper, paper_id)
        assert paper.status == "failed_extract"


def test_run_extract_isolates_per_paper_failures(tmp_path):
    """One paper's failure must never kill the run (§8.1) -- seed one good
    paper and one malformed paper, confirm the good one still succeeds."""
    session_factory = make_test_session_factory()
    good_id = seed_acquired_paper(
        session_factory, tmp_path, "2507.00014", "tar", make_tar_gz({"main.tex": PAPER_KL_LOSS})
    )
    bad_id = seed_acquired_paper(session_factory, tmp_path, "2507.00015", "unknown", b"garbage")

    result = run_extract(session_factory)

    assert result.extracted == 1
    assert result.deferred == 1
    with session_factory() as session:
        assert session.get(Paper, good_id).status == "extracted"
        assert session.get(Paper, bad_id).status == "failed_extract"
