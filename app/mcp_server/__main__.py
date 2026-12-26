"""Run the Perfect Engine MCP server over stdio.

    python -m app.mcp_server --project <project_api_id>

stdout carries the JSON-RPC stream, so nothing else may write to it. The
engine logs JSON lines to ``sys.stdout``; it is pointed at stderr here,
before any engine module is imported.
"""

import sys

_protocol_stdout = sys.stdout
sys.stdout = sys.stderr

import argparse  # noqa: E402
import asyncio  # noqa: E402
from io import TextIOWrapper  # noqa: E402

import anyio  # noqa: E402


async def _serve(project_api_id: str) -> None:
    from mcp.server.stdio import stdio_server

    from app.mcp_server.server import build_mcp_server
    from app.services import start_execution_services, stop_execution_services

    server = build_mcp_server(project_api_id)
    stdout = anyio.wrap_file(
        TextIOWrapper(_protocol_stdout.buffer, encoding="utf-8", newline="\n")
    )
    await start_execution_services()
    try:
        async with stdio_server(stdout=stdout) as (read_stream, write_stream):
            await server.run(
                read_stream, write_stream, server.create_initialization_options()
            )
    finally:
        await stop_execution_services()


def main() -> None:
    parser = argparse.ArgumentParser(description="Perfect Engine MCP server (stdio)")
    parser.add_argument("--project", required=True, help="project_api_id to expose")
    args = parser.parse_args()
    asyncio.run(_serve(args.project))


if __name__ == "__main__":
    main()
