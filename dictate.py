#!/usr/bin/env python3
"""
Local Push-to-Talk Voice-to-Text Prototype (Apple Silicon / MLX).

Hold Right Option (⌥) to record, release to transcribe with Parakeet MLX
(or mlx-whisper), clean up with a local 4-bit LLM (mlx-lm with KV-cached
system prompt), and paste into the active window.
"""

import argparse
import queue
import subprocess
import sys
import threading
import time
from typing import Optional

import mlx.core as mx
import numpy as np
import sounddevice as sd
from mlx_lm import generate, load as load_llm
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from pynput import keyboard

SAMPLE_RATE = 16000
MIN_AUDIO_SECONDS = 0.35

DEFAULT_PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"
DEFAULT_WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_LLM_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

CLEANUP_SYSTEM_PROMPT = """You are a strict speech-to-text dictation cleaner.
Turn a raw spoken transcript into clean, ready-to-paste written text.
Rules:
- Remove filler words ("um", "uh", "er", "ah") and false starts.
- Fix punctuation, capitalization, and minor transcription glitches.
- Apply obvious self-corrections (e.g., "meet at 3, wait actually 4" -> "Meet at 4.").
- Preserve the speaker's exact intent, tone, and wording.
- NEVER answer questions, add commentary, or wrap in quotes.
- Output ONLY the cleaned text. If empty or noise, output nothing."""

HOTKEY_MAP = {
    "right_option": ({keyboard.Key.alt_r}, "Right Option (⌥)"),
    "left_option": ({keyboard.Key.alt_l, keyboard.Key.alt}, "Left Option (⌥)"),
    "option": ({keyboard.Key.alt_l, keyboard.Key.alt, keyboard.Key.alt_r}, "Option (⌥)"),
    "right_cmd": ({keyboard.Key.cmd_r}, "Right Command (⌘)"),
    "f8": ({keyboard.Key.f8}, "F8"),
}


def play_sound(sound_name: str) -> None:
    """Play a subtle built-in macOS sound asynchronously."""
    path = f"/System/Library/Sounds/{sound_name}.aiff"
    try:
        subprocess.Popen(
            ["afplay", path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        pass


def paste_text(text: str, kb_controller: keyboard.Controller) -> None:
    """Paste text into the currently focused app while preserving the clipboard."""
    try:
        old_clipboard = subprocess.run(
            ["pbpaste"], capture_output=True, text=True, check=False
        ).stdout
    except OSError:
        old_clipboard = None

    subprocess.run(["pbcopy"], input=text, text=True, check=True)
    time.sleep(0.03)

    with kb_controller.pressed(keyboard.Key.cmd):
        kb_controller.tap("v")

    if old_clipboard is not None:
        time.sleep(0.15)
        subprocess.run(["pbcopy"], input=old_clipboard, text=True, check=False)


class DictationEngine:
    def __init__(
        self,
        asr_backend: str,
        asr_model: str,
        llm_model: str,
        use_llm: bool = True,
        auto_paste: bool = True,
        trailing_space: bool = True,
    ) -> None:
        self.asr_backend = asr_backend
        self.asr_model_name = asr_model
        self.llm_model_name = llm_model
        self.use_llm = use_llm
        self.auto_paste = auto_paste
        self.trailing_space = trailing_space
        self.kb_controller = keyboard.Controller()

        self.parakeet_model = None
        self.llm = None
        self.tokenizer = None
        self.prompt_cache = None
        self.system_cache_len = 0
        self.user_suffix = ""

    def warmup(self) -> None:
        print(f"Loading ASR ({self.asr_backend}): {self.asr_model_name} ...")
        t0 = time.perf_counter()
        silent = np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.float32)

        if self.asr_backend == "parakeet":
            from parakeet_mlx import from_pretrained

            self.parakeet_model = from_pretrained(self.asr_model_name)
            self.transcribe(silent)
        else:
            import mlx_whisper

            mlx_whisper.transcribe(
                silent,
                path_or_hf_repo=self.asr_model_name,
                language="en",
                condition_on_previous_text=False,
            )
        print(f"  ASR ready in {time.perf_counter() - t0:.2f}s")

        if self.use_llm:
            print(f"Loading Cleanup LLM: {self.llm_model_name} ...")
            t1 = time.perf_counter()
            self.llm, self.tokenizer = load_llm(self.llm_model_name)
            self._init_prompt_cache()
            # Run a tiny dummy cleanup so Metal shaders compile before first use
            self.cleanup("test")
            print(f"  LLM ready in {time.perf_counter() - t1:.2f}s")

    def _init_prompt_cache(self) -> None:
        """Pre-fill KV cache with the system prompt so it is never recomputed."""
        sentinel = "__DICTATE_TRANSCRIPT_SENTINEL__"
        template = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": CLEANUP_SYSTEM_PROMPT},
                {"role": "user", "content": sentinel},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        prefix_str, self.user_suffix = template.split(sentinel)
        add_special = self.tokenizer.bos_token is None or not prefix_str.startswith(
            self.tokenizer.bos_token
        )
        prefix_ids = self.tokenizer.encode(prefix_str, add_special_tokens=add_special)

        self.prompt_cache = make_prompt_cache(self.llm)
        self.llm(mx.array([prefix_ids]), cache=self.prompt_cache)
        mx.eval([c.state for c in self.prompt_cache])
        self.system_cache_len = self.prompt_cache[0].offset

    def transcribe(self, audio: np.ndarray) -> str:
        if self.asr_backend == "parakeet":
            from parakeet_mlx.audio import get_logmel

            audio_mx = mx.array(audio, dtype=mx.float32)
            mel = get_logmel(audio_mx, self.parakeet_model.preprocessor_config).astype(
                mx.bfloat16
            )
            result = self.parakeet_model.generate(mel)[0]
            return result.text.strip()

        import mlx_whisper

        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.asr_model_name,
            language="en",
            condition_on_previous_text=False,
        )
        return result.get("text", "").strip()

    def cleanup(self, raw_text: str) -> str:
        if not self.use_llm or not raw_text:
            return raw_text

        user_ids = self.tokenizer.encode(
            raw_text + self.user_suffix, add_special_tokens=False
        )
        max_tokens = max(64, len(raw_text.split()) * 2 + 32)
        try:
            cleaned = generate(
                self.llm,
                self.tokenizer,
                prompt=user_ids,
                prompt_cache=self.prompt_cache,
                max_tokens=max_tokens,
                verbose=False,
            )
        finally:
            extra = self.prompt_cache[0].offset - self.system_cache_len
            if extra > 0:
                trim_prompt_cache(self.prompt_cache, extra)
        return cleaned.strip()

    def process_audio(self, audio: np.ndarray) -> None:
        duration = len(audio) / SAMPLE_RATE
        if duration < MIN_AUDIO_SECONDS:
            print(f"  (Ignored short press: {duration:.2f}s)")
            return

        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        print(f"\nProcessing {duration:.1f}s of audio (peak={peak:.4f})...")
        if peak < 1e-4:
            print(
                "  [Warning] Audio is completely silent! Check that:\n"
                "    1. Your Terminal app has Microphone permission in System Settings → Privacy & Security → Microphone\n"
                "    2. The right input device is selected (run with --list-devices / --device <index>)"
            )
            return

        t_start = time.perf_counter()

        t_asr = time.perf_counter()
        raw_text = self.transcribe(audio)
        asr_sec = time.perf_counter() - t_asr

        if not raw_text:
            print("  (No speech detected)")
            return

        print(f"  Raw   ({asr_sec:.2f}s): {raw_text}")

        if self.use_llm:
            t_llm = time.perf_counter()
            final_text = self.cleanup(raw_text)
            llm_sec = time.perf_counter() - t_llm
            print(f"  Clean ({llm_sec:.2f}s): {final_text}")
        else:
            final_text = raw_text

        total_sec = time.perf_counter() - t_start

        if final_text and self.auto_paste:
            to_paste = final_text + (" " if self.trailing_space else "")
            paste_text(to_paste, self.kb_controller)
            print(f"  Pasted! (Total: {total_sec:.2f}s)")
        else:
            print(f"  Done (Total: {total_sec:.2f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local push-to-talk voice-to-text using Apple MLX."
    )
    parser.add_argument(
        "--hotkey",
        choices=list(HOTKEY_MAP.keys()),
        default="right_option",
        help="Push-to-talk key (default: right_option)",
    )
    parser.add_argument(
        "--asr-backend",
        choices=["parakeet", "whisper"],
        default="parakeet",
        help="ASR backend: parakeet (fast, default) or whisper",
    )
    parser.add_argument(
        "--asr-model",
        default=None,
        help="Override ASR model repo (defaults to parakeet-tdt-0.6b-v2 or whisper-large-v3-turbo)",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help=f"mlx-lm model repo (default: {DEFAULT_LLM_MODEL})",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM cleanup and paste raw ASR output",
    )
    parser.add_argument(
        "--no-paste",
        action="store_true",
        help="Print output in terminal only without pasting into active window",
    )
    parser.add_argument(
        "--no-trailing-space",
        action="store_true",
        help="Do not append a trailing space after pasted text",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Input audio device index or name (use --list-devices to see options)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio devices and exit",
    )
    parser.add_argument(
        "--debug-keys",
        action="store_true",
        help="Print every key press/release received by the listener",
    )
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        print(f"\nDefault [in, out]: {sd.default.device}")
        return

    input_device = None
    if args.device is not None:
        input_device = int(args.device) if args.device.isdigit() else args.device

    try:
        dev_info = sd.query_devices(input_device, kind="input")
        input_device_label = dev_info["name"]
    except Exception as exc:
        print(f"Error querying input device {input_device!r}: {exc}", file=sys.stderr)
        sys.exit(1)

    target_keys, hotkey_label = HOTKEY_MAP[args.hotkey]
    asr_model = args.asr_model or (
        DEFAULT_PARAKEET_MODEL
        if args.asr_backend == "parakeet"
        else DEFAULT_WHISPER_MODEL
    )

    engine = DictationEngine(
        asr_backend=args.asr_backend,
        asr_model=asr_model,
        llm_model=args.llm_model,
        use_llm=not args.no_llm,
        auto_paste=not args.no_paste,
        trailing_space=not args.no_trailing_space,
    )
    engine.warmup()

    audio_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue()
    recording = False
    recorded_chunks: list[np.ndarray] = []
    stream_lock = threading.Lock()
    stream: Optional[sd.InputStream] = None

    def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"  [Audio warning: {status}]", file=sys.stderr)
        if recording:
            recorded_chunks.append(indata[:, 0].copy())

    def worker() -> None:
        while True:
            audio = audio_queue.get()
            if audio is None:
                break
            try:
                engine.process_audio(audio)
            except Exception as exc:
                print(f"  [Error]: {exc}", file=sys.stderr)
            finally:
                audio_queue.task_done()

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    def on_press(key) -> None:
        nonlocal recording, recorded_chunks, stream
        if args.debug_keys:
            print(f"  [key down: {key!r}]", flush=True)
        if key not in target_keys:
            return
        with stream_lock:
            if recording:
                return
            recorded_chunks = []
            recording = True
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=input_device,
                callback=audio_callback,
            )
            stream.start()
        play_sound("Tink")
        print("\nListening... (release key to transcribe)", flush=True)

    def on_release(key) -> None:
        nonlocal recording, recorded_chunks, stream
        if args.debug_keys:
            print(f"  [key up:   {key!r}]", flush=True)
        if key not in target_keys:
            return
        with stream_lock:
            if not recording:
                return
            recording = False
            if stream is not None:
                stream.stop()
                stream.close()
                stream = None
            chunks = recorded_chunks
            recorded_chunks = []
        play_sound("Pop")
        if chunks:
            audio = np.concatenate(chunks, axis=0)
            audio_queue.put(audio)

    print("\n" + "=" * 56)
    print(f"Microphone: {input_device_label}")
    print(f"Ready! Hold [{hotkey_label}] to talk, release to paste.")
    print("Press Ctrl+C in this terminal to quit.")
    print("=" * 56 + "\n")

    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        try:
            listener.join()
        except KeyboardInterrupt:
            print("\nExiting...")
        finally:
            audio_queue.put(None)
            listener.stop()


if __name__ == "__main__":
    main()
