"""FastAPI app.

Phase 7 TODO:
- GET /digest/{date}
- GET /papers/{id}
- GET /runs/{id}
- GET /health
"""

from fastapi import FastAPI

app = FastAPI(title="arXiv Daily AI Research Digest")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
