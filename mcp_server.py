#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "openai>=1.40",
#   "python-dotenv>=1.0",
#   "mcp[cli]>=1.2",
# ]
# ///
"""
autoTranscribe MCP server — exposes `transcribe_audio` as a tool over stdio.

Designed to be spawned as a subprocess by an MCP-capable agent (e.g. Hermes).
The agent supplies audio as base64 inline; the server returns structured JSON
(transcript, optional summary, model metadata, source metadata, cost estimate).

Run standalone:
    uv run mcp_server.py

Hermes-side MCP client config:
    {
      "mcpServers": {
        "transcribe": {
          "command": "uv",
          "args": ["run", "/abs/path/to/mcp_server.py"],
          "env": {"OPENROUTER_API_KEY": "sk-or-..."}
        }
      }
    }
"""

import asyncio
import base64
import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import Context, FastMCP
from openai import OpenAI

from transcribe import (
    DEFAULT_CHUNK_SECONDS,
    SINGLE_CALL_MAX_SECONDS,
    chunk_audio,
    estimate_cost,
    find_model,
    format_duration,
    inspect_audio,
    normalize_to_mp3,
    shift_timestamps,
    summarize,
)
from transcribe import transcribe_audio as transcribe_audio_fn

load_dotenv()

API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not API_KEY:
    print(
        "Error: OPENROUTER_API_KEY not set. Pass it via the MCP client's env "
        "config (recommended for Hermes) or place it in a .env file next to "
        "mcp_server.py.",
        file=sys.stderr,
    )
    sys.exit(1)

mcp = FastMCP("autoTranscribe")


def _make_client() -> OpenAI:
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=API_KEY,
        default_headers={
            "HTTP-Referer": "https://github.com/nayot/autoTranscribe",
            "X-Title": "autoTranscribe",
        },
    )


@mcp.tool()
async def transcribe_audio(
    audio_base64: str,
    filename: str,
    model_id: str = "google/gemini-3.8-flash",
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
    include_summary: bool = True,
    ctx: Context | None = None,
) -> dict:
    """Transcribe an audio file to Markdown via an audio-capable OpenRouter model.

    Args:
        audio_base64: Base64-encoded raw bytes of the audio file.
        filename: Original filename (e.g. "meeting.m4a"). Its suffix becomes the
            temp-file suffix so ffprobe/ffmpeg select the right demuxer.
        model_id: OpenRouter model id. Must be audio-capable (Gemini 2.5 family
            or GPT-4o audio variants).
        chunk_seconds: Chunk length when audio exceeds ~20 min. Default 900s.
        include_summary: Also generate a short summary block.

    Returns:
        dict with transcript_markdown, summary_markdown (or null), model_id,
        model_label, duration_seconds, duration_formatted, chunks_processed,
        estimated_cost_usd, source_filename, source_codec, source_sample_rate,
        source_channels.
    """
    raw = base64.b64decode(audio_base64)

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        suffix = Path(filename).suffix or ".bin"
        src = td / f"input{suffix}"
        src.write_bytes(raw)

        info = await asyncio.to_thread(inspect_audio, src)
        model = find_model(model_id)
        client = _make_client()

        summary_steps = 1 if include_summary else 0

        if info.duration_s <= SINGLE_CALL_MAX_SECONDS:
            total = 1 + summary_steps
            if ctx is not None:
                await ctx.report_progress(progress=0, total=total, message="transcribing")
            normalized = td / "audio.mp3"
            await asyncio.to_thread(normalize_to_mp3, src, normalized)
            transcript = await asyncio.to_thread(
                transcribe_audio_fn, client, model["id"], normalized
            )
            chunks_n = 1
            if ctx is not None:
                await ctx.report_progress(progress=1, total=total, message="transcribed")
        else:
            chunks = await asyncio.to_thread(
                chunk_audio, src, info.duration_s, chunk_seconds, td
            )
            chunks_n = len(chunks)
            total = chunks_n + summary_steps
            parts: list[str] = []
            for i, (chunk_path, offset) in enumerate(chunks, 1):
                if ctx is not None:
                    await ctx.report_progress(
                        progress=i - 1,
                        total=total,
                        message=f"chunk {i}/{chunks_n}",
                    )
                text = await asyncio.to_thread(
                    transcribe_audio_fn, client, model["id"], chunk_path
                )
                parts.append(shift_timestamps(text, offset))
            transcript = "\n\n".join(parts)
            if ctx is not None:
                await ctx.report_progress(
                    progress=chunks_n, total=total, message="transcribed"
                )

        summary: str | None = None
        if include_summary:
            summary = await asyncio.to_thread(
                summarize, client, model["id"], transcript
            )
            if ctx is not None:
                await ctx.report_progress(
                    progress=chunks_n + 1, total=total, message="done"
                )

    return {
        "transcript_markdown": transcript,
        "summary_markdown": summary,
        "model_id": model["id"],
        "model_label": model["label"],
        "duration_seconds": info.duration_s,
        "duration_formatted": format_duration(info.duration_s),
        "chunks_processed": chunks_n,
        "estimated_cost_usd": round(estimate_cost(model, info.duration_min), 4),
        "source_filename": filename,
        "source_codec": info.codec,
        "source_sample_rate": info.sample_rate,
        "source_channels": info.channels,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
