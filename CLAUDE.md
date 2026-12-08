# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A single-file Python CLI (`transcribe.py`) that transcribes audio files to Markdown by sending them to audio-capable LLMs (Gemini 2.5 family, GPT-4o audio) via OpenRouter. Target use case is meeting / interview recordings in Thai, English, or mixed.

## Running

The script uses PEP 723 inline script metadata — `uv` resolves dependencies automatically, no venv or `pip install` needed:

```bash
uv run transcribe.py path/to/audio.m4a            # interactive: shows file info + model menu
uv run transcribe.py audio.wav --model google/gemini-3.1-pro-preview --yes   # non-interactive
uv run transcribe.py audio.mp3 -o out.md --no-summary
```

Requires `OPENROUTER_API_KEY` in environment or `.env`. Requires `ffmpeg` + `ffprobe` on PATH (used for inspection, normalization, and chunking).

There is no test suite, no linter config, and no build step. Validate changes by running the CLI against a short real audio file end-to-end.

## Architecture

The script is one file organized into four sequential stages — keep this separation when extending:

1. **Inspection** (`inspect_audio` → `AudioInfo`): `ffprobe` JSON → duration, codec, sample rate, channels, bitrate. Always runs first; its output drives cost estimation.

2. **Model selection** (`MODELS` catalog + `select_model`): Hardcoded curated list of audio-capable OpenRouter models. Each entry has `id`, `label`, `precision` hint, and `cost_per_min_usd`. The menu shows a per-file cost estimate = `duration_min × cost_per_min_usd`. `--model` bypasses the menu; `--yes` skips the confirmation prompt.

3. **Transcription** (`transcribe_audio` + optional chunking):
   - All audio is normalized to **mono 16 kHz 64 kbps mp3** via ffmpeg before upload (compact payload).
   - Files ≤ `SINGLE_CALL_MAX_SECONDS` (1200s) go in one call. Longer files are split by `chunk_audio` into `DEFAULT_CHUNK_SECONDS` (900s) segments.
   - Per-chunk transcripts have `[MM:SS]` markers; `shift_timestamps` rewrites them by adding the chunk's start offset before concatenation. **If you change the chunk timestamp format in the prompt, update the regex in `shift_timestamps` to match.**
   - Audio is sent via OpenAI SDK's `input_audio` multimodal content type (base64). This is what `https://openrouter.ai/api/v1` accepts for audio-capable models.

4. **Summary + output assembly**: A second LLM call (same model) summarizes the assembled transcript. Final Markdown is `# Transcript: <stem>` → optional `## Summary` → `## Transcript` → trailing attribution line with model ID and source duration.

## Cost estimates are heuristic

The `cost_per_min_usd` values in `MODELS` are derived assuming Gemini's ~32 audio tokens/sec convention and ~200 output tokens/min of speech. They are intentionally rough (±50%). If you notice consistent drift between estimates and OpenRouter's actual billing, **tune the values in the `MODELS` list** rather than rewriting the estimation logic. The menu and confirmation explicitly label the estimate as approximate.

## Prompts

`TRANSCRIBE_PROMPT` and `SUMMARY_PROMPT` are module-level constants. The transcription prompt commits the model to: original-language fidelity (no translation of Thai↔English), `**Speaker N**` labels, `[MM:SS]` timestamps per turn or ~30s, verbatim output. Changing speaker label format or timestamp format means the consuming code (`shift_timestamps`) may also need updating.

## MCP server sibling

`mcp_server.py` is a stdio MCP server that reuses the pipeline functions from `transcribe.py` (everything from `inspect_audio` through `summarize`). It is intended to be spawned as a subprocess by an MCP-capable agent (e.g. Hermes). When extending the pipeline, prefer touching shared helpers in `transcribe.py` so both entry points pick up the change. **Do not import the CLI-only functions** `select_model`, `confirm`, `print_audio_info`, or `main` into the server — they are stdin/stdout-coupled and will corrupt the MCP JSON-RPC stream. The smoke test at `scripts/test_mcp_client.py` exercises the server end-to-end.
