"""The MCP tool registry: validation, dispatch and a call log.

This is the in-process transport for the tool layer. It does what an MCP client
does - reads the declarations, validates arguments against the schema, invokes
the tool, records the result - so the agent's tool calls are identical whether
they travel through this registry or over stdio to `server.py`.

The call log is not incidental. It is the record of what the agent actually did,
which is what the trace in the terminal shows and what the evaluation counts.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .tools import TOOL_SCHEMAS, DocumentTools


class ToolError(Exception):
    pass


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    duration_ms: float
    ok: bool
    summary: str
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def as_row(self) -> tuple[str, str, str, str]:
        args = ", ".join(
            "%s=%s" % (k, json.dumps(v) if not isinstance(v, str) else v)
            for k, v in self.arguments.items()
        )
        return (self.name, args, "%.1f ms" % self.duration_ms, self.summary)


def _summarise(name: str, result: dict[str, Any]) -> str:
    if result.get("error"):
        return "error: %s" % result["error"]
    if name == "pdf_search":
        rows = result.get("results", [])
        kinds = {}
        for r in rows:
            kinds[r["content_type"]] = kinds.get(r["content_type"], 0) + 1
        mix = ", ".join("%d %s" % (v, k) for k, v in sorted(kinds.items()))
        best = ("top %.3f" % rows[0]["score"]) if rows else "no hits"
        return "%d passages (%s), %s" % (len(rows), mix or "none", best)
    if name == "pdf_get_page":
        return "%d chars text, %d tables, %d figures" % (
            len(result.get("text", "")),
            len(result.get("tables", [])),
            len(result.get("figures", [])),
        )
    if name == "table_extract":
        tables = result.get("tables", [])
        derived = next((t.get("derived") for t in tables if t.get("derived")), "")
        return "%d table(s)%s" % (len(tables), (" -> " + derived[:70]) if derived else "")
    if name == "image_analyze":
        figs = result.get("figures", [])
        if not figs:
            return "no figures"
        first = figs[0]
        return "%d figure(s), read by %s, %d categories" % (
            len(figs),
            first.get("read_by", "?"),
            len(first.get("categories", []) or []),
        )
    if name == "document_metadata":
        return "%d document(s), %d chunks" % (
            len(result.get("documents", [])),
            result.get("index", {}).get("chunks_total", 0),
        )
    return "ok"


class ToolRegistry:
    def __init__(self, tools: DocumentTools) -> None:
        self.tools = tools
        self.schemas = {s["name"]: s for s in TOOL_SCHEMAS}
        self.handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "pdf_search": tools.pdf_search,
            "pdf_get_page": tools.pdf_get_page,
            "table_extract": tools.table_extract,
            "image_analyze": tools.image_analyze,
            "document_metadata": tools.document_metadata,
        }
        self.log: list[ToolCall] = []

    # ------------------------------------------------------------- discovery
    def list_tools(self) -> list[dict[str, Any]]:
        """The tools/list response an MCP client receives."""
        return [dict(s) for s in TOOL_SCHEMAS]

    def manifest(self) -> str:
        return json.dumps({"tools": self.list_tools()}, indent=2)

    def as_langchain_tools(self) -> list:
        """The same tools as LangChain `StructuredTool`s, for use by any
        LangChain or LangGraph tool-calling agent (e.g. `model.bind_tools(...)`).

        Each one dispatches through `call`, so arguments are still validated
        against the MCP schema and every call lands in the call log.
        """
        from langchain_core.tools import StructuredTool

        def bind(name: str):
            def invoke(**arguments: Any) -> dict[str, Any]:
                return self.call(name, {k: v for k, v in arguments.items() if v is not None})

            return invoke

        return [
            StructuredTool.from_function(
                func=bind(s["name"]),
                name=s["name"],
                description=s["description"],
                args_schema=s["input_schema"],
            )
            for s in TOOL_SCHEMAS
        ]

    # -------------------------------------------------------------- dispatch
    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        arguments = dict(arguments or {})
        if name not in self.handlers:
            raise ToolError("unknown tool %r; available: %s" % (name, ", ".join(self.handlers)))
        self._validate(name, arguments)

        start = time.perf_counter()
        try:
            result = self.handlers[name](**arguments)
            ok = not bool(result.get("error"))
            error = result.get("error")
        except TypeError as exc:
            result, ok, error = {"error": str(exc)}, False, str(exc)
        except Exception as exc:
            result, ok, error = {"error": repr(exc)}, False, repr(exc)
        duration = (time.perf_counter() - start) * 1000

        self.log.append(
            ToolCall(
                name=name,
                arguments=arguments,
                duration_ms=duration,
                ok=ok,
                summary=_summarise(name, result),
                result=result,
                error=error,
            )
        )
        return result

    def _validate(self, name: str, arguments: dict[str, Any]) -> None:
        """Enforce the declared schema: required keys, unknown keys, types and
        numeric bounds. A tool boundary that does not validate is not a boundary.
        """
        schema = self.schemas[name]["input_schema"]
        props: dict[str, Any] = schema.get("properties", {})
        required: list[str] = schema.get("required", [])

        missing = [r for r in required if r not in arguments]
        if missing:
            raise ToolError("%s: missing required argument(s): %s" % (name, ", ".join(missing)))
        if not schema.get("additionalProperties", True):
            unknown = [k for k in arguments if k not in props]
            if unknown:
                raise ToolError(
                    "%s: unknown argument(s) %s; accepted: %s"
                    % (name, ", ".join(unknown), ", ".join(props))
                )

        for key, value in list(arguments.items()):
            spec = props.get(key)
            if not spec or value is None:
                continue
            expected = spec.get("type")
            if expected == "integer":
                if isinstance(value, bool) or not isinstance(value, int):
                    try:
                        arguments[key] = value = int(value)
                    except (TypeError, ValueError):
                        raise ToolError("%s.%s must be an integer, got %r" % (name, key, value))
                lo, hi = spec.get("minimum"), spec.get("maximum")
                if lo is not None and value < lo:
                    raise ToolError("%s.%s must be >= %s" % (name, key, lo))
                if hi is not None and value > hi:
                    raise ToolError("%s.%s must be <= %s" % (name, key, hi))
            elif expected == "string":
                if not isinstance(value, str):
                    raise ToolError("%s.%s must be a string, got %r" % (name, key, value))
                if "enum" in spec and value not in spec["enum"]:
                    raise ToolError(
                        "%s.%s must be one of %s, got %r"
                        % (name, key, ", ".join(spec["enum"]), value)
                    )

    # ------------------------------------------------------------------ log
    def reset_log(self) -> None:
        self.log.clear()

    def recent(self, n: int | None = None) -> list[ToolCall]:
        return self.log[-n:] if n else list(self.log)

    def as_dicts(self) -> list[dict[str, Any]]:
        return [
            {
                "tool": c.name,
                "arguments": c.arguments,
                "duration_ms": round(c.duration_ms, 2),
                "ok": c.ok,
                "summary": c.summary,
            }
            for c in self.log
        ]
