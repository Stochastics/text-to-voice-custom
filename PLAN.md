# Local Voice-to-Text (Custom Wispr Alternative) — High-Level Plan

A lightweight, 100% local push-to-talk dictation tool for macOS (Apple Silicon) with zero monthly subscription or API costs.

## Architecture (2-Stage Local Pipeline)

```
[Global Hotkey Hold] -> [Record Mic Audio]
        |
        v (on key release)
[Stage 1: Local Speech-to-Text (ASR)]  --> Raw transcript
        |
        v
[Stage 2: Local LLM Cleanup]           --> Punctuation, filler removal, self-corrections
        |
        v
[Paste into Active Window]             --> Via clipboard + Cmd+V (restoring prior clipboard)
```

## Model & Hardware Sizing (Apple Silicon)

| Component | Recommended (16GB MacBook Air) | Upgraded (32GB+ MacBook Pro) |
| :--- | :--- | :--- |
| **Speech-to-Text (ASR)** | `parakeet-mlx` or `mlx-whisper` (`large-v3-turbo` 4-bit) (~1 GB RAM) | Same (already near-SOTA and sub-second) |
| **Cleanup LLM (4-bit)** | 3B–4B model (e.g. Qwen 3B/4B, Llama 3.2 3B, Gemma 4B) (~2.5 GB RAM) | 7B–14B model (e.g. Qwen 8B/14B) (~5–9 GB RAM) |
| **Total RAM Footprint** | **~3.5–4 GB** (fits comfortably on 16GB Air) | **~6–10 GB** (can stay warm in RAM alongside heavy apps) |
| **Runtime** | `mlx` (`mlx-whisper` / `mlx-lm`) or `Ollama` | Same |

## App Format: Python First, Native Later (Optional)

You do **not** need a native Swift/Xcode app to get started. A Python program can handle everything:
- **Global Hotkey:** `pynput` or `pyobjc` (`Quartz`) for push-to-talk (e.g., Right Option key).
- **Audio Capture:** `sounddevice` + `numpy`.
- **Menu Bar UI (Optional):** `rumps` for a minimal status icon (Idle / Listening / Processing).
- **Text Injection:** Save clipboard -> copy cleaned text -> simulate `Cmd+V` -> restore clipboard.
- **macOS Permissions Needed:** Microphone, Accessibility, and Input Monitoring (granted to Terminal or a packaged `.app`).

## Phased Roadmap

1. **Phase 1 — Benchmark on 16GB MacBook Air (CLI Prototype)**
   - Test a 5–10s audio recording through `mlx-whisper` / `parakeet-mlx` + a 3B–4B 4-bit LLM.
   - Measure total latency (target: < 2 seconds) and RAM usage.
   - Tune the cleanup system prompt (remove "um/uh", handle "wait, actually..." self-corrections, preserve tone).
2. **Phase 2 — Push-to-Talk Background Script**
   - Add global push-to-talk hotkey listener + automatic paste into the active text field.
   - Add audio feedback chimes (start/stop recording).
3. **Phase 3 — Daily Driver Polish**
   - Wrap in a macOS menu bar icon (`rumps`) or `launchd` background agent so no terminal window stays open.
   - Optional: custom vocabulary/dictionary (names, code terms) and per-app formatting modes (Slack vs. Email vs. IDE).
