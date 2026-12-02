"""Stdio MCP server exposing the same five document tools over the wire.

The declarations and implementations are shared with the in-process registry -
this module only adds the transport, so an external MCP client (Claude Desktop,
an IDE, another agent) gets exactly the tools DocuLens's own agent uses.

Requires the `mcp` package:

    pip install mcp
    python -m doculens.mcp_layer.server

Configure a client to launch that command with this project as its working
directory. If `mcp` is not installed, the module reports the tool declarations
it would serve and exits, so the tool contract is still inspectable.
"""

from __future__ import annotations

import json
import sys

from ..config import SETTINGS
from ..ingestion.indexer import Corpus
from .registry import ToolRegistry
from .tools import TOOL_SCHEMAS, DocumentTools


def build_registry() -> ToolRegistry:
    if not Corpus.exists():
        raise SystemExit(
            "No index found in %s. Run `python -m doculens.cli ingest` first."
            % SETTINGS.index_dir
        )
    corpus = Corpus.load()
    return ToolRegistry(DocumentTools(corpus))


def main() -> None:
    try:
        import anyio
        from mcp.server import Server
        from mcp.server.stdio import stdio_server
        from mcp.types import TextContent, Tool
    except ImportError:
        print(
            "The `mcp` package is not installed, so the stdio server cannot start.\n"
            "Install it with `pip install mcp`, then run this module again.\n"
            "The tool declarations that would be served are printed below; the same\n"
            "tools are available in-process through doculens.mcp_layer.registry.\n",
            file=sys.stderr,
        )
        print(json.dumps({"tools": TOOL_SCHEMAS}, indent=2))
        raise SystemExit(1)

    registry = build_registry()
    server = Server("doculens")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name=s["name"],
                description=s["description"],
                inputSchema=s["input_schema"],
            )
            for s in registry.list_tools()
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        result = registry.call(name, arguments)
        return [TextContent(type="text", text=json.dumps(result, indent=2, ensure_ascii=False))]

    async def run() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    anyio.run(run)


if __name__ == "__main__":
    main()
