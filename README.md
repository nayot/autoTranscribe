# autoTranscribe

A small Python CLI that turns audio recordings into structured Markdown transcripts using audio-capable LLMs (Gemini 2.5, GPT-4o audio) routed through [OpenRouter](https://openrouter.ai). Built for **Thai, English, or mixed Thai/English** meetings, interviews, and lectures.

Output includes:

- A short **summary** with key points and identified participants
- A **verbatim transcript** with `[MM:SS]` timestamps and `**Speaker N**` labels
- Same language as the original — no translation

---

## Prerequisites

- **[uv](https://docs.astral.sh/uv/)** — handles Python and dependencies (`brew install uv`)
- **ffmpeg** — used for inspection, normalization, and chunking long files (`brew install ffmpeg`)
- An **OpenRouter API key** with credits — get one at <https://openrouter.ai/keys>

No `pip install` or virtualenv setup is required — the script declares its dependencies inline (PEP 723) and `uv run` resolves them on first run.

## Setup

```bash
git clone <this-repo> autoTranscribe
cd autoTranscribe
cp .env.example .env
# edit .env and paste your OPENROUTER_API_KEY
```

## Usage

### Interactive (recommended)

```bash
uv run transcribe.py path/to/recording.m4a
```

You'll see:

1. **File inspection** — duration, codec, sample rate, channels, bitrate, size
2. **Model menu** — five curated models, each with a precision hint and an estimated cost computed for *your specific file*
3. **Confirmation** — press `y` to spend the credits, anything else to cancel

The transcript is written next to the source file as `<name>.md` (override with `-o`).

### Non-interactive

Skip the menu and confirmation — useful for batch jobs:

```bash
uv run transcribe.py recording.m4a --model google/gemini-3.8-flash --yes
```

### All options

| Flag | Description |
|---|---|
| `audio` | Path to the audio file (positional, required) |
| `-o, --output PATH` | Output Markdown path. Default: `<audio>.md` |
| `--model ID` | OpenRouter model ID. Skips the interactive menu. |
| `--chunk-seconds N` | Chunk length for files > 20 min. Default: 900 (15 min). |
| `--no-summary` | Skip the summary block; output transcript only. |
| `-y, --yes` | Skip the confirmation prompt. |

## Models

The interactive menu offers these by default (cost shown is **per minute of audio**, approximate, ±50%):

| Model | Precision | ~Cost / min |
|---|---|---|
| `google/gemini-3.5-flash-lite` | Good for clean recordings; weaker on Thai accents & overlap | $0.0011 |
| **`google/gemini-3.8-flash`** *(default)* | Strong Thai + English, decent speaker labels, fast | $0.0024 |
| `google/gemini-3.1-pro-preview` | Highest precision; best for noisy audio or jargon | $0.0062 |
| `openai/gpt-audio-mini` | Good English; Thai noticeably weaker than Gemini | $0.0017 |
| `openai/gpt-audio` | Premium English; not recommended for Thai-heavy content | $0.063 |

Prices from OpenRouter's model list on 08.12.2026. OpenRouter retires models; if a call fails with a 404, list the
current audio-capable models at https://openrouter.ai/api/v1/models and update `MODELS` in `transcribe.py`.

Picking option `6` in the menu lets you type any OpenRouter model ID, but the model must support `input_audio` content — most don't.

### Cost estimates are approximate

Estimates assume Gemini's ~32 audio tokens/sec convention and ~200 output tokens/min of speech. Real costs depend on speech density, silence, and OpenRouter routing — expect actual billing to land within ±50% of the displayed estimate. Check your OpenRouter dashboard after the first few runs and tune the `cost_per_min_usd` values in `transcribe.py` if needed.

## How long files are handled

| Duration | Behavior |
|---|---|
| ≤ 20 min | Single API call |
| > 20 min | Split into 15-min chunks via ffmpeg, transcribed sequentially, timestamps re-aligned to absolute positions, then concatenated |

All audio is re-encoded to mono 16 kHz 64 kbps mp3 before upload to keep payloads compact — this doesn't affect transcription quality and speeds up large files significantly.

## Output format

```markdown
# Transcript: meeting-2026-05-22

## Summary

Brief 2–3 sentence overview of what was discussed…

- Key point one
- Key point two
- Key point three

**Participants:** Nayot, Somchai

## Transcript

[00:00] **Speaker 1**: สวัสดีครับ ขอบคุณที่มาประชุมวันนี้…

[00:14] **Speaker 2**: Yes, thank you. Let me start with the budget update…

…

---

*Transcribed with `google/gemini-3.8-flash` via OpenRouter. Source: `meeting-2026-05-22.m4a` (0:47:12).*
```

## Troubleshooting

**`OPENROUTER_API_KEY not set`** — ensure `.env` exists in the working directory with your key, or `export OPENROUTER_API_KEY=…` in your shell.

**`No audio stream found`** — the file may be a video container. Extract the audio first: `ffmpeg -i input.mp4 -vn -c:a copy output.m4a`.

**Empty response from model** — usually means the chosen model doesn't actually accept `input_audio`. Switch to a Gemini 2.5 or GPT-4o-audio variant.

**Speaker labels are inconsistent across chunks** — expected for long files; the model can't see prior chunks. For critical recordings, use `--chunk-seconds 1800` (30 min) to reduce the number of chunk boundaries, or transcribe with Gemini 2.5 Pro.

## MCP server (for AI agents)

`mcp_server.py` exposes the same transcription pipeline as an [MCP](https://modelcontextprotocol.io) tool over stdio, so an MCP-capable agent (e.g. Hermes) can call it as a subagent. Audio is uploaded inline as base64; the response is structured JSON.

### Register with the agent

```json
{
  "mcpServers": {
    "transcribe": {
      "command": "uv",
      "args": ["run", "/abs/path/to/autoTranscribe/mcp_server.py"],
      "env": { "OPENROUTER_API_KEY": "sk-or-..." }
    }
  }
}
```

The `env` block is the recommended place to supply the API key — it's injected into the subprocess at spawn time, no `.env` file required on the transcribe host. If the key is missing the server prints an error and exits immediately (the agent sees the subprocess die).

### Tool: `transcribe_audio`

| Parameter | Type | Default | Notes |
|---|---|---|---|
| `audio_base64` | string | — | Base64-encoded audio bytes |
| `filename` | string | — | e.g. `"meeting.m4a"`; suffix is used for the demuxer |
| `model_id` | string | `google/gemini-3.8-flash` | OpenRouter audio-capable model |
| `chunk_seconds` | int | `900` | Chunk length for audio > 20 min |
| `include_summary` | bool | `true` | Generate a summary block |

Progress notifications are emitted between chunks so the agent can show a live counter.

Response:

```json
{
  "transcript_markdown": "...",
  "summary_markdown": "..." ,
  "model_id": "google/gemini-3.8-flash",
  "model_label": "Gemini 2.5 Flash",
  "duration_seconds": 3527.4,
  "duration_formatted": "58:47",
  "chunks_processed": 4,
  "estimated_cost_usd": 0.0705,
  "source_filename": "meeting.m4a",
  "source_codec": "aac",
  "source_sample_rate": 48000,
  "source_channels": 2
}
```

### Smoke-test without the agent

```bash
uv run scripts/test_mcp_client.py samples/30s_boosted.m4a
```

This spawns the MCP server, lists its tools, calls `transcribe_audio` with the cheapest model, and prints elapsed time, cost, and a transcript preview. `OPENROUTER_API_KEY` is read from `.env` automatically.

## License

Personal project — no license specified.
