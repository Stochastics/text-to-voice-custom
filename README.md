# Local Voice-to-Text (Custom Wispr Alternative)

100% local push-to-talk dictation for Apple Silicon macOS using **MLX** (`parakeet-mlx` / `mlx-whisper` + `mlx-lm`). No API fees or cloud calls.

## Quick Start

Requires an Apple Silicon Mac (M1/M2/M3/M4) with Python 3.10+.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python dictate.py
```

(Models download and cache automatically from Hugging Face on first run.)

- **Hold `Right Option (⌥)`** to record.
- **Release** to transcribe, optionally clean up filler words/self-corrections, and auto-paste into any active window (emails, browsers, chat, editors, etc.).
- Press `Ctrl+C` in the terminal to quit.

## First-Time macOS Permissions

Under **System Settings → Privacy & Security**, enable your Terminal app for:
- **Microphone**
- **Accessibility**
- **Input Monitoring**

(macOS requires restarting the Terminal app after granting these permissions.)

## Useful Flags

```bash
.venv/bin/python dictate.py --no-llm                                          # Instant (~0.1-0.2s) raw Parakeet output (already punctuated)
.venv/bin/python dictate.py --llm-model mlx-community/Qwen2.5-3B-Instruct-4bit # Use a larger cleanup LLM (great on 32GB+ Pro/Max)
.venv/bin/python dictate.py --asr-backend whisper                             # Use mlx-whisper instead of Parakeet
.venv/bin/python dictate.py --hotkey f8                                       # Use F8 (or left_option, option, right_cmd)
.venv/bin/python dictate.py --no-paste                                        # Print in terminal without pasting
.venv/bin/python dictate.py --no-trailing-space                               # Don't append a space after pasted text
```

## Current Stack

- **ASR (default):** `mlx-community/parakeet-tdt-0.6b-v2` via `parakeet-mlx` (~0.1–0.2s on Apple Silicon, built-in punctuation/capitalization)
- **ASR (fallback):** `mlx-community/whisper-large-v3-turbo` via `mlx-whisper`
- **Cleanup LLM:** `mlx-community/Qwen2.5-1.5B-Instruct-4bit` via `mlx-lm` with a pre-cached system prompt KV cache

See [PLAN.md](PLAN.md) for the high-level architecture and roadmap.
