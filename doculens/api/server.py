"""DocuLens HTTP API.

    uvicorn doculens.api.server:app --host 127.0.0.1 --port 8000
    python -m doculens.api                      # same thing

Interactive documentation is served at /docs. The Streamlit frontend
(frontend/app.py) is a client of this API and nothing else.

The routes are thin: they validate the request shape and hand over to
DocuLensService, which holds the indexes and agents.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .service import DocuLensService, ServiceError

app = FastAPI(
    title="DocuLens API",
    version="1.0.0",
    description=(
        "Question answering over PDFs across text, tables and figures. A LangGraph agent "
        "routes each question to MCP tools, two guardrails check the question, the retrieved "
        "passages and the answer, and every answer cites its pages."
    ),
)
service = DocuLensService()


@app.exception_handler(ServiceError)
async def _service_error(_request: Request, exc: ServiceError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"detail": str(exc)})


# --------------------------------------------------------------------------- #
# request bodies
# --------------------------------------------------------------------------- #
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, examples=["How much current does burst mode draw?"])
    collection: str = Field("sample", examples=["sample"])
    pipeline: Literal["agentic", "unified", "compare"] = "agentic"
    llm: Literal["extractive", "ollama"] = "extractive"
    document_id: str | None = Field(None, description="Restrict the search to one document.")


class ToolCallRequest(BaseModel):
    collection: str = "sample"
    arguments: dict[str, Any] = Field(default_factory=dict, examples=[{"query": "warranty period", "k": 3}])


class BenchmarkRunRequest(BaseModel):
    llm: Literal["extractive", "ollama"] = "extractive"


# --------------------------------------------------------------------------- #
# routes
# --------------------------------------------------------------------------- #
@app.get("/health", tags=["system"])
def health() -> dict[str, Any]:
    """Backend status, available generation backends and whether Ollama is reachable."""
    return service.health()


@app.get("/collections", tags=["documents"])
def collections() -> list[dict[str, Any]]:
    """The document collections, their files and whether each is indexed."""
    return service.collections()


@app.post("/collections/{collection}/index", tags=["documents"])
def reindex(collection: str) -> dict[str, Any]:
    """Parse, chunk, embed and index every PDF in the collection."""
    return service.reindex(collection)


@app.get("/collections/{collection}/documents", tags=["documents"])
def documents(collection: str) -> list[dict[str, Any]]:
    """The indexed documents of a collection."""
    return service.documents(collection)


@app.post("/collections/{collection}/documents", tags=["documents"])
async def upload(collection: str, files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Upload PDFs to the uploads collection and re-index it. Files that are not
    readable PDFs, are password-protected or have no extractable text are skipped."""
    payload = [(f.filename or "document.pdf", await f.read()) for f in files]
    return service.upload(collection, payload)


@app.delete("/collections/{collection}/documents/{filename}", tags=["documents"])
def delete(collection: str, filename: str) -> dict[str, Any]:
    """Remove an uploaded PDF and re-index the collection."""
    return service.delete(collection, filename)


@app.get("/collections/{collection}/documents/{document_id}", tags=["documents"])
def document(collection: str, document_id: str) -> dict[str, Any]:
    """One document with the tables and figures extracted from it."""
    return service.document(collection, document_id)


@app.get(
    "/collections/{collection}/documents/{document_id}/pages/{page}.png",
    tags=["documents"],
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def page_image(
    collection: str,
    document_id: str,
    page: int,
    highlight: list[str] = Query(default=[], description="Rectangles to outline, each 'x0,y0,x1,y1' in PDF points."),
    outline_detected: bool = Query(False, description="Also outline the tables and figures found on the page."),
    dpi: int = Query(110, ge=50, le=200),
) -> Response:
    """A rendered page, optionally with regions outlined (e.g. an answer's evidence)."""
    rects = []
    for h in highlight:
        try:
            x0, y0, x1, y1 = (float(v) for v in h.split(","))
        except ValueError:
            raise ServiceError("highlight must be 'x0,y0,x1,y1', got %r" % h)
        rects.append((x0, y0, x1, y1))
    png = service.page_png(collection, document_id, page, rects, outline_detected, dpi)
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=300"})


@app.get(
    "/collections/{collection}/figures/{figure_id}.png",
    tags=["documents"],
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def figure_image(collection: str, figure_id: str) -> Response:
    """The cropped image of an extracted figure."""
    return Response(service.figure_png(collection, figure_id), media_type="image/png")


@app.post("/ask", tags=["question answering"])
def ask(req: AskRequest) -> dict[str, Any]:
    """Answer a question with the agentic pipeline, the unified baseline, or both.

    Each answer carries its text, status (answered / declined / withheld /
    blocked), the route, both guardrail reports, the MCP tool calls, the timed
    trace, and the evidence with the page region to highlight."""
    return service.ask(req.collection, req.question, req.pipeline, req.llm, req.document_id)


@app.get("/benchmarks", tags=["evaluation"])
def benchmarks() -> list[dict[str, Any]]:
    """The question sets and which saved results exist for each."""
    return service.question_sets()


@app.get("/benchmarks/{name}/results", tags=["evaluation"])
def benchmark_results(
    name: str,
    llm: Literal["extractive", "ollama"] = "ollama",
    specialists: Literal["additive", "replace"] = "additive",
) -> dict[str, Any]:
    """Saved results for a question set: summary metrics and every question."""
    return service.results(name, llm, specialists)


@app.post("/benchmarks/{name}/runs", tags=["evaluation"], status_code=202)
def run_benchmark(name: str, req: BenchmarkRunRequest) -> dict[str, Any]:
    """Start a run of both pipelines over a question set. Returns a job to poll."""
    return service.start_benchmark(name, req.llm)


@app.get("/jobs/{job_id}", tags=["evaluation"])
def job(job_id: str) -> dict[str, Any]:
    """Status of a benchmark run; `result` is filled in when it is done."""
    return service.job(job_id)


@app.get("/tools", tags=["mcp tools"])
def tools(collection: str = "sample") -> list[dict[str, Any]]:
    """The five MCP tool declarations the agent uses."""
    return service.tools(collection)


@app.post("/tools/{name}", tags=["mcp tools"])
def call_tool(name: str, req: ToolCallRequest) -> dict[str, Any]:
    """Call one MCP tool directly, with schema validation."""
    return service.call_tool(req.collection, name, req.arguments)
