"""A thin client for the DocuLens HTTP API. The frontend talks to the backend
only through this class."""

from __future__ import annotations

import os
from typing import Any

import httpx

API_URL = os.environ.get("DOCULENS_API_URL", "http://127.0.0.1:8000").rstrip("/")


class APIError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class DocuLensClient:
    def __init__(self, base_url: str = API_URL) -> None:
        self.base_url = base_url
        # answering with a local model on a laptop can take a while
        self._http = httpx.Client(base_url=base_url, timeout=httpx.Timeout(10.0, read=600.0))

    def _request(self, method: str, path: str, **kw) -> httpx.Response:
        try:
            r = self._http.request(method, path, **kw)
        except httpx.TransportError as exc:
            raise APIError("cannot reach the DocuLens API at %s (%s)" % (self.base_url, exc)) from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text
            raise APIError(str(detail), r.status_code)
        return r

    def _json(self, method: str, path: str, **kw) -> Any:
        return self._request(method, path, **kw).json()

    # system
    def health(self) -> dict:
        return self._json("GET", "/health")

    # documents
    def collections(self) -> list[dict]:
        return self._json("GET", "/collections")

    def reindex(self, collection: str) -> dict:
        return self._json("POST", "/collections/%s/index" % collection)

    def documents(self, collection: str) -> list[dict]:
        return self._json("GET", "/collections/%s/documents" % collection)

    def document(self, collection: str, document_id: str) -> dict:
        return self._json("GET", "/collections/%s/documents/%s" % (collection, document_id))

    def upload(self, collection: str, files: list[tuple[str, bytes]]) -> dict:
        payload = [("files", (name, data, "application/pdf")) for name, data in files]
        return self._json("POST", "/collections/%s/documents" % collection, files=payload)

    def delete(self, collection: str, filename: str) -> dict:
        return self._json("DELETE", "/collections/%s/documents/%s" % (collection, filename))

    def page_png(self, collection: str, document_id: str, page: int, highlight=(), outline_detected=False) -> bytes:
        params: dict[str, Any] = {"outline_detected": outline_detected}
        if highlight:
            params["highlight"] = [",".join("%.2f" % v for v in r) for r in highlight]
        path = "/collections/%s/documents/%s/pages/%d.png" % (collection, document_id, page)
        return self._request("GET", path, params=params).content

    def image(self, url: str) -> bytes:
        return self._request("GET", url).content

    # answers
    def ask(self, collection: str, question: str, pipeline: str, llm: str, document_id: str | None) -> dict:
        return self._json(
            "POST",
            "/ask",
            json={
                "question": question,
                "collection": collection,
                "pipeline": pipeline,
                "llm": llm,
                "document_id": document_id,
            },
        )

    # evaluation
    def benchmarks(self) -> list[dict]:
        return self._json("GET", "/benchmarks")

    def results(self, name: str, llm: str, specialists: str) -> dict:
        return self._json("GET", "/benchmarks/%s/results" % name, params={"llm": llm, "specialists": specialists})

    def run_benchmark(self, name: str, llm: str) -> dict:
        return self._json("POST", "/benchmarks/%s/runs" % name, json={"llm": llm})

    def job(self, job_id: str) -> dict:
        return self._json("GET", "/jobs/%s" % job_id)

    # tools
    def tools(self, collection: str) -> list[dict]:
        return self._json("GET", "/tools", params={"collection": collection})

    def call_tool(self, collection: str, name: str, arguments: dict) -> dict:
        return self._json("POST", "/tools/%s" % name, json={"collection": collection, "arguments": arguments})
