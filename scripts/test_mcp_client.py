#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["mcp[cli]>=1.2"]
# ///
"""
End-to-end smoke test for the autoTranscribe MCP server.

Spawns ../mcp_server.py over stdio, confirms the `transcribe_audio` tool is
present, and calls it with the audio file passed in argv. Uses the cheapest
model and skips the summary block to keep the test fast and inexpensive.

Usage:
    OPENROUTER_API_KEY=... uv run scripts/test_mcp_client.py path/to/short.m4a
"""

import asyncio
import base64
import json
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = Path(__file__).resolve().parent.parent / "mcp_server.py"


async def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: test_mcp_client.py <audio-file>", file=sys.stderr)
        return 2
    audio_path = Path(sys.argv[1])
    if not audio_path.exists():
        print(f"File not found: {audio_path}", file=sys.stderr)
        return 2

    server_params = StdioServerParameters(
        command="uv",
        args=["run", str(SERVER_SCRIPT)],
        env=None,
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            tool_names = [t.name for t in tools.tools]
            print(f"Tools advertised by server: {tool_names}")
            assert "transcribe_audio" in tool_names, "transcribe_audio tool missing"

            audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
            size_kb = audio_path.stat().st_size / 1024
            print(
                f"Calling transcribe_audio on {audio_path.name} ({size_kb:.1f} KB)…"
            )

            t0 = time.monotonic()
            result = await session.call_tool(
                "transcribe_audio",
                arguments={
                    "audio_base64": audio_b64,
                    "filename": audio_path.name,
                    "model_id": "google/gemini-3.5-flash-lite",
                    "include_summary": False,
                },
            )
            elapsed = time.monotonic() - t0

            if result.isError:
                print(f"Tool returned error: {result.content}", file=sys.stderr)
                return 1

            text = result.content[0].text if result.content else ""
            data = json.loads(text)

            print(f"\nElapsed:   {elapsed:.1f}s")
            print(
                f"Duration:  {data['duration_formatted']} "
                f"({data['duration_seconds']:.1f}s)"
            )
            print(f"Model:     {data['model_label']} ({data['model_id']})")
            print(f"Chunks:    {data['chunks_processed']}")
            print(f"Est cost:  ${data['estimated_cost_usd']}")
            print(f"Codec:     {data['source_codec']} @ {data['source_sample_rate']} Hz")
            print("\nTranscript preview (first 300 chars):")
            print(data["transcript_markdown"][:300])
            return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
