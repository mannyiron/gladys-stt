import os
import sys

# Add nvidia DLL paths so CTranslate2 can find cublas64_12.dll
try:
    import nvidia.cublas
    for p in nvidia.cublas.__path__:
        bin_dir = os.path.join(p, "bin")
        if os.path.isdir(bin_dir):
            os.add_dll_directory(bin_dir)
except (ImportError, AttributeError):
    pass

from faster_whisper import WhisperModel
import pyaudio
import numpy as np
import threading
import collections
import queue
import re
import time
import logging
from word2number import w2n
import pyttsx3
import yaml

try:
    import keyboard as kb_lib
    HAS_KEYBOARD = True
except ImportError:
    HAS_KEYBOARD = False

try:
    from rapidfuzz import fuzz as _rfuzz
    HAS_RAPIDFUZZ = True
except ImportError:
    from difflib import SequenceMatcher as _SM
    HAS_RAPIDFUZZ = False

    class _rfuzz:
        @staticmethod
        def ratio(s1, s2):
            return _SM(None, s1, s2).ratio() * 100

# ── Default Configuration ─────────────────────────────────────
DEFAULTS = {
    "whisper": {
        "hotword_model": "tiny",
        "transcribe_model": "small",
        "language": "en",
    },
    "audio": {
        "sample_rate": 16000,
        "chunk_duration": 1.5,
        "silence_threshold": 0.005,
        "speech_silence_limit": 1.5,
        "frame_duration": 0.1,
        "beeps_enabled": True,
    },
    "hotwords": {
        "wake": "okay gladys",
        "continue": "gladys continue",
        "stop": "stop listening",
        "scratch_all": "delete all",
        "scratch_last": "delete last",
        "undo": "gladys undo",
        "pause": "gladys pause",
        "resume": "gladys resume",
        "read_back": "gladys read back",
    },
    "output": {
        "file": "transcription.txt",
        "log_file": "gladys.log",
        "history_file": "history.txt",
        "history_enabled": True,
    },
    "keyboard": {
        "toggle": "ctrl+space",
        "undo": "ctrl+z",
        "scratch_one": "ctrl+backspace",
    },
}

CONFIG_FILE = "config.yaml"

# ── Normalization Tables ─────────────────────────────────────
# Table-driven misrecognition corrections. Add new variants here instead of
# writing regex by hand. Each variant is a known Whisper output for the target word.
COMMAND_WORD_VARIANTS = {
    "gladys":  ["glad is", "glad i", "glad its", "glad it", "glad this", "glad it was"],
    "pause":   ["paws", "haas", "paus", "poss"],
    "resume":  ["re zoom"],
    "undo":    ["un do"],
    "delete":  ["the lead", "de leet", "the leet"],
}

# Phrase-level corrections (context-dependent — only correct within the phrase)
PHRASE_VARIANTS = {
    "okay gladys":      ["ok gladys"],
    "gladys continue":  ["gladys can continue"],
    "stop listening":   ["stop lessening", "stop listing"],
    "read back":        ["rain back"],
}

# Full command phrases used for fuzzy matching validation
COMMAND_PHRASES = [
    "okay gladys",
    "gladys continue",
    "stop listening",
    "delete all",
    "delete last",
    "gladys undo",
    "gladys pause",
    "gladys resume",
    "gladys read back",
]


def _build_deterministic_patterns():
    """Build compiled regex patterns from the variant tables. Called once at module load."""
    patterns = []
    # Word-level variants
    for target, variants in COMMAND_WORD_VARIANTS.items():
        for variant in variants:
            escaped = re.escape(variant).replace(r"\ ", r"\s+")
            patterns.append((re.compile(r"\b" + escaped + r"\b"), target))
    # Phrase-level variants (longer patterns first to avoid partial matches)
    phrase_list = sorted(PHRASE_VARIANTS.items(), key=lambda x: -len(x[0]))
    for target, variants in phrase_list:
        for variant in variants:
            escaped = re.escape(variant).replace(r"\ ", r"\s+")
            patterns.append((re.compile(r"\b" + escaped + r"\b"), target))
    return patterns


DETERMINISTIC_PATTERNS = _build_deterministic_patterns()


def _apply_deterministic_corrections(text):
    """Apply table-driven regex corrections for known Whisper misrecognitions."""
    for pattern, replacement in DETERMINISTIC_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _fuzzy_command_recovery(text):
    """Attempt to recover garbled command phrases using fuzzy matching.

    Only runs when deterministic corrections haven't produced a recognizable
    command. Matches against complete command phrases to prevent false positives
    on normal dictation text.
    """
    # Quick exit: if text already contains a recognized command (word-boundary
    # match), no fuzzy needed. Simple `in` would false-match "gladys undo" inside
    # "gladys undoo", so use regex with word boundaries.
    for phrase in COMMAND_PHRASES:
        if re.search(r"\b" + re.escape(phrase) + r"\b", text):
            return text

    words = text.split()
    if not words:
        return text

    best_overall_score = 0
    best_replacement = None
    best_span = None
    best_phrase = None

    for target_phrase in COMMAND_PHRASES:
        target_words = target_phrase.split()
        n_target = len(target_words)

        # Try word-aligned windows of similar length to the target phrase
        for window_len in range(max(1, n_target - 1), n_target + 3):
            for i in range(max(0, len(words) - window_len + 1)):
                candidate = " ".join(words[i:i + window_len])
                score = _rfuzz.ratio(candidate, target_phrase)
                if score > best_overall_score:
                    best_overall_score = score
                    best_replacement = target_phrase
                    best_span = (i, i + window_len)
                    best_phrase = target_phrase

    # Threshold: require high similarity to avoid false positives
    # Longer phrases can tolerate slightly lower scores
    if best_phrase and best_span:
        n_words = len(best_phrase.split())
        threshold = 80 if n_words <= 2 else 75
        if best_overall_score >= threshold:
            before = " ".join(words[:best_span[0]])
            after = " ".join(words[best_span[1]:])
            parts = [p for p in [before, best_replacement, after] if p]
            return " ".join(parts)

    return text


def _deep_merge(base, override):
    """Recursively merge override dict into base dict. Returns new dict."""
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def load_config(config_path=None):
    """Load config from YAML file, merged over defaults.

    If config_path is None, uses CONFIG_FILE. If file is missing, returns defaults.
    """
    path = config_path or CONFIG_FILE
    try:
        with open(path, "r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
    except FileNotFoundError:
        user_config = {}
    return _deep_merge(DEFAULTS, user_config)


def apply_config(cfg):
    """Set module-level constants from a config dict."""
    global WHISPER_MODEL_HOTWORD, WHISPER_MODEL_TRANSCRIBE
    global SAMPLE_RATE, CHANNELS, CHUNK_DURATION, CHUNK_SAMPLES, SILENCE_THRESHOLD
    global OUTPUT_FILE, LOG_FILE, BEEP_SAMPLE_RATE
    global SPEECH_SILENCE_LIMIT, FRAME_DURATION, FRAME_SAMPLES
    global HOT_START, HOT_CONTINUE, HOT_STOP
    global HOT_SCRATCH_ALL, HOT_SCRATCH_LAST, HOT_UNDO
    global HOT_PAUSE, HOT_RESUME, HOT_READBACK
    global BEEPS_ENABLED, KB_TOGGLE, KB_UNDO, KB_SCRATCH_ONE
    global HISTORY_FILE, HISTORY_ENABLED

    # Whisper
    WHISPER_MODEL_HOTWORD = cfg["whisper"]["hotword_model"]
    WHISPER_MODEL_TRANSCRIBE = cfg["whisper"]["transcribe_model"]

    # Audio
    SAMPLE_RATE = cfg["audio"]["sample_rate"]
    CHANNELS = 1
    CHUNK_DURATION = cfg["audio"]["chunk_duration"]
    CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)
    SILENCE_THRESHOLD = cfg["audio"]["silence_threshold"]
    BEEP_SAMPLE_RATE = 44100
    SPEECH_SILENCE_LIMIT = cfg["audio"]["speech_silence_limit"]
    FRAME_DURATION = cfg["audio"]["frame_duration"]
    FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_DURATION)
    BEEPS_ENABLED = cfg["audio"]["beeps_enabled"]

    # Hotwords
    HOT_START = cfg["hotwords"]["wake"]
    HOT_CONTINUE = cfg["hotwords"]["continue"]
    HOT_STOP = cfg["hotwords"]["stop"]
    HOT_SCRATCH_ALL = cfg["hotwords"]["scratch_all"]
    HOT_SCRATCH_LAST = cfg["hotwords"]["scratch_last"]
    HOT_UNDO = cfg["hotwords"]["undo"]
    HOT_PAUSE = cfg["hotwords"]["pause"]
    HOT_RESUME = cfg["hotwords"]["resume"]
    HOT_READBACK = cfg["hotwords"]["read_back"]

    # Output
    OUTPUT_FILE = cfg["output"]["file"]
    LOG_FILE = cfg["output"]["log_file"]
    HISTORY_FILE = cfg["output"]["history_file"]
    HISTORY_ENABLED = cfg["output"]["history_enabled"]

    # Keyboard
    KB_TOGGLE = cfg["keyboard"]["toggle"]
    KB_UNDO = cfg["keyboard"]["undo"]
    KB_SCRATCH_ONE = cfg["keyboard"]["scratch_one"]


# Apply defaults immediately so module-level constants exist at import time
apply_config(DEFAULTS)

# ── Non-configurable constants ────────────────────────────────
CHANNELS = 1
BEEP_SAMPLE_RATE = 44100  # higher rate for cleaner tones

# ── Globals ────────────────────────────────────────────────────
hotword_model = None
transcribe_model = None
log = None  # logger instance
reading_back = False  # True while TTS is speaking (suppress mic pickup)


def setup_logging(enable_log_file):
    """Set up logging to console + optional file."""
    global log
    log = logging.getLogger("gladys")
    log.setLevel(logging.DEBUG)

    # Console handler — always on
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG)
    console.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(console)

    # File handler — when --log is passed
    if enable_log_file:
        fh = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        log.addHandler(fh)
        log.info(f"Logging to {LOG_FILE}")


def list_devices():
    """List all available audio input devices."""
    pa = pyaudio.PyAudio()
    print("\nAvailable audio input devices:")
    print("-" * 60)
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info["maxInputChannels"] > 0:
            default = " (DEFAULT)" if i == pa.get_default_input_device_info()["index"] else ""
            print(f"  [{i}] {info['name']}{default}")
            print(f"       Channels: {info['maxInputChannels']}, "
                  f"Sample Rate: {int(info['defaultSampleRate'])}Hz")
    print("-" * 60)
    print("Usage: python t2s.py --device <index>")
    pa.terminate()


def load_whisper(model_name):
    """Load a faster-whisper model. Tries CUDA, falls back to CPU."""
    attempts = []
    try:
        import torch
        if torch.cuda.is_available():
            attempts.append(("cuda", "float32"))
    except ImportError:
        pass
    attempts.append(("cpu", "int8"))

    t0 = time.time()
    test_audio = np.zeros(SAMPLE_RATE, dtype=np.float32)

    for device, compute_type in attempts:
        log.info(f"  Trying '{model_name}' on {device} ({compute_type})...")
        try:
            candidate = WhisperModel(model_name, device=device, compute_type=compute_type)
            list(candidate.transcribe(test_audio, beam_size=1, language="en")[0])
            log.info(f"  Loaded in {time.time() - t0:.1f}s ({device}, {compute_type})")
            return candidate
        except (ValueError, RuntimeError) as e:
            log.info(f"  Failed: {e}")

    raise RuntimeError(f"Could not load whisper model '{model_name}' on any device")


def load_models():
    """Load both hotword and transcription models."""
    global hotword_model, transcribe_model
    log.info(f"Loading hotword model ({WHISPER_MODEL_HOTWORD})...")
    hotword_model = load_whisper(WHISPER_MODEL_HOTWORD)
    log.info(f"Loading transcription model ({WHISPER_MODEL_TRANSCRIBE})...")
    transcribe_model = load_whisper(WHISPER_MODEL_TRANSCRIBE)
    log.info("")


def record_thread(stream, audio_queue, stop_event):
    """Continuously capture audio into a queue so no frames are lost during inference."""
    frames_per_read = 1024
    while not stop_event.is_set():
        try:
            data = stream.read(frames_per_read, exception_on_overflow=False)
            audio_queue.append(data)
        except Exception:
            break


def record_thread_from_file(filepath, audio_queue, stop_event):
    """Read a WAV file and feed chunks into the queue at real-time rate."""
    import wave
    wf = wave.open(filepath, "rb")
    assert wf.getnchannels() == CHANNELS, f"WAV must be mono, got {wf.getnchannels()} channels"
    assert wf.getsampwidth() == 2, f"WAV must be 16-bit, got {wf.getsampwidth()*8}-bit"
    file_rate = wf.getframerate()

    frames_per_read = 1024
    sleep_per_read = frames_per_read / file_rate  # real-time pacing

    while not stop_event.is_set():
        data = wf.readframes(frames_per_read)
        if not data:
            break
        # Resample if file rate differs from expected
        if file_rate != SAMPLE_RATE:
            samples = np.frombuffer(data, dtype=np.int16)
            indices = np.round(np.linspace(0, len(samples) - 1, int(len(samples) * SAMPLE_RATE / file_rate))).astype(int)
            data = samples[indices].tobytes()
        audio_queue.append(data)
        time.sleep(sleep_per_read)

    wf.close()
    # Wait for main loop to process remaining audio, then signal exit
    time.sleep(SPEECH_SILENCE_LIMIT + 1.0)
    stop_event.set()


def get_chunk_from_queue(audio_queue, num_samples):
    """Drain the queue and return the most recent chunk of num_samples samples."""
    raw = b"".join(audio_queue)
    audio_queue.clear()

    if len(raw) == 0:
        return None

    samples = np.frombuffer(raw, dtype=np.int16)

    # Take the most recent num_samples (drop old audio to stay real-time)
    if len(samples) > num_samples:
        samples = samples[-num_samples:]

    return samples


def get_all_audio_from_queue(audio_queue):
    """Drain the queue and return ALL buffered audio (don't drop anything)."""
    raw = b"".join(audio_queue)
    audio_queue.clear()

    if len(raw) == 0:
        return None

    return np.frombuffer(raw, dtype=np.int16)


def transcribe_audio(audio_int16, whisper_model, initial_prompt="Okay Gladys", debug=False):
    """Run faster-whisper on audio. Returns (text, elapsed)."""
    audio_f32 = audio_int16.astype(np.float32) / 32768.0

    # Silence gate
    rms = np.sqrt(np.mean(audio_f32 ** 2))
    if rms < SILENCE_THRESHOLD:
        if debug:
            log.debug(f"  [debug] RMS: {rms:.4f} — silent, skipping")
        return "", 0.0

    if debug:
        log.debug(f"  [debug] RMS: {rms:.4f} — processing {len(audio_f32)/SAMPLE_RATE:.2f}s audio...")

    t0 = time.time()
    segments, _ = whisper_model.transcribe(
        audio_f32,
        beam_size=1,
        language="en",
        initial_prompt=initial_prompt,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=300),
    )
    text = " ".join(seg.text for seg in segments).strip()
    elapsed = time.time() - t0

    if debug and text:
        log.debug(f"  [debug] {elapsed:.2f}s | heard: \"{text}\"")
    elif debug:
        log.debug(f"  [debug] {elapsed:.2f}s | (nothing)")

    return text, elapsed


def parse_scratch_count(text_after):
    """Parse the number N from text after 'scratch last'. Returns int."""
    m = re.match(r"\s*(\w+)\s+sentence", text_after)
    if not m:
        return 1
    token = m.group(1)
    if token.isdigit():
        return int(token)
    try:
        return w2n.word_to_num(token)
    except ValueError:
        return 1


def split_commands(text_clean):
    """Split transcribed text into a sequence of (type, content) segments.

    Returns list of tuples:
      ("text", "some dictated words")
      ("scratch_last", "two sentences")   — raw text after 'scratch last'
      ("scratch_all", "")
      ("undo", "")
      ("stop", "")
    """
    # Command patterns in priority order (longest match first to avoid partial hits)
    # Each is (label, pattern string for re)
    commands = [
        ("scratch_all", HOT_SCRATCH_ALL),
        ("scratch_last", HOT_SCRATCH_LAST),
        ("readback", HOT_READBACK),
        ("undo", HOT_UNDO),
        ("pause", HOT_PAUSE),
        ("resume", HOT_RESUME),
        ("stop", HOT_STOP),
    ]

    segments = []
    remaining = text_clean

    while remaining:
        # Find the earliest command in the remaining text
        best_pos = len(remaining)
        best_cmd = None
        best_pattern = ""

        for label, pattern in commands:
            idx = remaining.find(pattern)
            if idx != -1 and idx < best_pos:
                best_pos = idx
                best_cmd = label
                best_pattern = pattern

        if best_cmd is None:
            # No more commands — rest is plain text
            text = remaining.strip()
            if text:
                segments.append(("text", text))
            break

        # Text before the command
        before = remaining[:best_pos].strip()
        if before:
            segments.append(("text", before))

        # The command itself — for scratch_last, capture trailing text for count parsing
        after_cmd = remaining[best_pos + len(best_pattern):]

        if best_cmd == "scratch_last":
            # Grab "N sentence(s)" or just "sentence(s)" portion
            m = re.match(r"(\s+\w+\s+sentences?\b)", after_cmd)
            if not m:
                # "delete last sentence" with no number (handle zero or more leading whitespace)
                m = re.match(r"(\s*sentences?\b)", after_cmd)
            tail = m.group(1) if m else ""
            segments.append(("scratch_last", tail.strip()))
            remaining = after_cmd[len(tail):]
        else:
            segments.append((best_cmd, ""))
            remaining = after_cmd

    return segments


def normalize_text(text):
    """Normalize transcribed text to fix common Whisper misrecognitions.

    Applied after lowering + stripping punctuation, before command parsing.
    Uses a two-phase approach:
      Phase A: Table-driven deterministic corrections (known variants)
      Phase B: Fuzzy matching fallback (catches novel misrecognitions)
    Then cleans up Whisper phantom hallucinations.
    """
    # Phase A: deterministic corrections from COMMAND_WORD_VARIANTS + PHRASE_VARIANTS
    text = _apply_deterministic_corrections(text)

    # Phase B: fuzzy recovery for unknown variants (only runs if no command found)
    text = _fuzzy_command_recovery(text)

    # Whisper phantom/hallucination patterns (repeated short phrases, thanks, etc.)
    text = re.sub(r"\b(?:thank(?:s| you)[\s,.!]*){2,}", "", text)
    text = re.sub(r"\b(?:you|bye|okay)[\s,.!]*$", "", text)
    # Strip leading/trailing whitespace from cleanup
    text = text.strip()
    return text


def apply_voice_punctuation(text):
    """Replace voice punctuation phrases with actual formatting.

    Applied before adding text to the buffer.
    Handles both "new line" (two words) and "newline" (one word, common Whisper output).
    """
    # Multi-word patterns first (longest match to avoid partial hits)
    text = re.sub(r"\bnew\s*paragraph\b", "\n\n", text)
    text = re.sub(r"\bnew\s*line\b", "\n", text)
    text = re.sub(r"\bquestion\s*mark\b", "?", text)
    text = re.sub(r"\bexclamation\s*(point|mark)\b", "!", text)
    text = re.sub(r"\bopen\s*paren(?:thesis)?\b", "(", text)
    text = re.sub(r"\bclose\s*paren(?:thesis)?\b", ")", text)
    text = re.sub(r"\bopen\s*bracket\b", "[", text)
    text = re.sub(r"\bclose\s*bracket\b", "]", text)
    text = re.sub(r"\bopen\s*quote\b", '"', text)
    text = re.sub(r"\b(?:close|end)\s*quote\b", '"', text)
    # Single-word punctuation
    text = re.sub(r"\bperiod\b", ".", text)
    text = re.sub(r"\bcomma\b", ",", text)
    text = re.sub(r"\bcolon\b", ":", text)
    text = re.sub(r"\bsemicolon\b", ";", text)
    text = re.sub(r"\bdash\b", "-", text)
    text = re.sub(r"\bhyphen\b", "-", text)
    text = re.sub(r"\bellipsis\b", "...", text)
    return text


def process_commands(segments, transcript_buffer, undo_stack, debug=False):
    """Process a list of (type, content) segments against the buffer.

    Returns a signal string: "stop", "pause", "readback", or None.
    """
    for seg_type, seg_content in segments:
        if seg_type == "text":
            # Apply voice punctuation before buffering
            seg_content = apply_voice_punctuation(seg_content)
            # Split on double spaces (Whisper's sentence boundaries)
            sentences = [s.strip() for s in re.split(r"  +", seg_content) if s.strip()]
            for sent in sentences:
                # If sentence is only newlines, append to previous buffer entry
                if sent.replace("\n", "") == "":
                    if transcript_buffer:
                        transcript_buffer[-1] += sent
                        log.info(f"  >> (line break)")
                    continue
                transcript_buffer.append(sent)
                log.info(f"  >> {sent}")
            log_buffer_status(transcript_buffer)

        elif seg_type == "undo":
            if undo_stack:
                removed, pos = undo_stack.pop()
                for i, sent in enumerate(removed):
                    transcript_buffer.insert(pos + i, sent)
                log.info(f"  [undo] Restored {len(removed)} sentence{'s' if len(removed) != 1 else ''}")
            else:
                log.info("  [undo] Nothing to undo")
            log_buffer_status(transcript_buffer)

        elif seg_type == "scratch_all":
            if transcript_buffer:
                undo_stack.append((list(transcript_buffer), 0))
                transcript_buffer.clear()
                log.info("  [scratch all] Buffer cleared")
            else:
                log.info("  [scratch all] Buffer already empty")
            log_buffer_status(transcript_buffer)

        elif seg_type == "scratch_last":
            n = parse_scratch_count(seg_content)
            n = min(n, len(transcript_buffer))
            if n > 0:
                removed = transcript_buffer[-n:]
                pos = len(transcript_buffer) - n
                undo_stack.append((removed, pos))
                del transcript_buffer[-n:]
                log.info(f"  [scratch] Removed last {n} sentence{'s' if n != 1 else ''}")
            else:
                log.info("  [scratch] Buffer is empty, nothing to scratch")
            log_buffer_status(transcript_buffer)

        elif seg_type == "pause":
            return "pause"

        elif seg_type == "resume":
            # Resume is handled in main loop (only meaningful when paused)
            log.info("  [resume] Not paused — ignoring")

        elif seg_type == "readback":
            return "readback"

        elif seg_type == "stop":
            return "stop"

    return None


def log_buffer_status(buffer):
    """Print current buffer status after a command."""
    count = len(buffer)
    if count == 0:
        log.info("  Buffer: empty")
    else:
        log.info(f"  Buffer: {count} sentence{'s' if count != 1 else ''}")
        log.info(f"  Last: \"{buffer[-1][:80]}{'...' if len(buffer[-1]) > 80 else ''}\"")


def _generate_tone(freq, duration, volume=0.3):
    """Generate a sine wave tone as int16 samples at BEEP_SAMPLE_RATE."""
    t = np.linspace(0, duration, int(BEEP_SAMPLE_RATE * duration), endpoint=False)
    # Apply fade in/out (10ms) to avoid click artifacts
    fade_samples = int(BEEP_SAMPLE_RATE * 0.01)
    wave = np.sin(2 * np.pi * freq * t) * volume
    wave[:fade_samples] *= np.linspace(0, 1, fade_samples)
    wave[-fade_samples:] *= np.linspace(1, 0, fade_samples)
    return (wave * 32767).astype(np.int16).tobytes()


def play_beep(kind="start"):
    """Play a beep in a background thread. Kinds: start, stop, pause, resume."""
    if not BEEPS_ENABLED:
        return
    def _play():
        pa = pyaudio.PyAudio()
        stream = pa.open(format=pyaudio.paInt16, channels=1,
                         rate=BEEP_SAMPLE_RATE, output=True)
        if kind == "start":
            # High beep
            stream.write(_generate_tone(880, 0.15))
        elif kind == "stop":
            # Double low beep
            stream.write(_generate_tone(440, 0.12))
            stream.write(_generate_tone(0, 0.06))  # short gap
            stream.write(_generate_tone(440, 0.12))
        elif kind == "pause":
            # Single low beep
            stream.write(_generate_tone(440, 0.15))
        elif kind == "resume":
            # Single mid beep
            stream.write(_generate_tone(660, 0.15))
        stream.stop_stream()
        stream.close()
        pa.terminate()
    threading.Thread(target=_play, daemon=True).start()


def read_back(buffer):
    """Use TTS to read the current buffer aloud in a background thread."""
    text = " ".join(buffer).strip()
    if not text:
        log.info("  [read back] Buffer is empty")
        return
    log.info(f"  [read back] Reading {len(buffer)} sentence{'s' if len(buffer) != 1 else ''}...")
    def _speak():
        global reading_back
        reading_back = True
        engine = pyttsx3.init()
        voices = engine.getProperty('voices')
        # Pick first female voice (usually index 1 on Windows SAPI5)
        for v in voices:
            if "female" in v.name.lower() or "zira" in v.name.lower():
                engine.setProperty('voice', v.id)
                break
        engine.say(text)
        engine.runAndWait()
        engine.stop()
        reading_back = False
    threading.Thread(target=_speak, daemon=True).start()


def process_keyboard_event(event, state, transcript_buffer, undo_stack, debug=False):
    """Process a keyboard shortcut event.

    Returns (signal, message):
      signal: "start", "stop", "undo_done", "scratch_done", or None
      message: human-readable description, or None
    """
    if event == "toggle":
        if state == "idle":
            return "start", "Ctrl+Space \u2192 starting transcription"
        elif state in ("transcribing", "paused"):
            return "stop", "Ctrl+Space \u2192 stopping transcription"
    elif event == "undo":
        if state in ("transcribing", "paused"):
            if undo_stack:
                removed, pos = undo_stack.pop()
                for i, sent in enumerate(removed):
                    transcript_buffer.insert(pos + i, sent)
                count = len(removed)
                return "undo_done", f"Ctrl+Z \u2192 restored {count} sentence{'s' if count != 1 else ''}"
            return None, "Ctrl+Z \u2192 nothing to undo"
        return None, None
    elif event == "scratch_one":
        if state in ("transcribing", "paused"):
            if transcript_buffer:
                removed = transcript_buffer[-1]
                pos = len(transcript_buffer) - 1
                undo_stack.append(([removed], pos))
                transcript_buffer.pop()
                return "scratch_done", "Ctrl+Backspace \u2192 scratched last sentence"
            return None, "Ctrl+Backspace \u2192 buffer empty"
        return None, None
    return None, None


def setup_keyboard(kb_queue):
    """Register keyboard hotkeys. Returns True if successful."""
    if not HAS_KEYBOARD:
        return False
    try:
        kb_lib.add_hotkey(KB_TOGGLE, lambda: kb_queue.put('toggle'))
        kb_lib.add_hotkey(KB_UNDO, lambda: kb_queue.put('undo'))
        kb_lib.add_hotkey(KB_SCRATCH_ONE, lambda: kb_queue.put('scratch_one'))
        return True
    except Exception as e:
        if log:
            log.info(f"  Warning: could not register keyboard shortcuts: {e}")
        return False


def cleanup_keyboard():
    """Remove all keyboard hooks."""
    if HAS_KEYBOARD:
        try:
            kb_lib.unhook_all()
        except Exception:
            pass


def drain_keyboard_queue(kb_queue):
    """Drain all pending keyboard events from the queue."""
    events = []
    while True:
        try:
            events.append(kb_queue.get_nowait())
        except queue.Empty:
            break
    return events


def save_transcription(buffer, debug=False):
    """Save the transcription buffer to the output file."""
    text = " ".join(buffer).strip()
    if not text:
        log.info("  (nothing to save — buffer empty)")
        return

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    log.info(f"\n  Saved to {OUTPUT_FILE} ({len(text)} chars)")
    if debug:
        log.info(f"  Content: \"{text[:200]}{'...' if len(text) > 200 else ''}\"")

    append_history(text)


def append_history(text):
    """Append a timestamped entry to the history file.

    Skips if history is disabled or text is empty.
    """
    if not HISTORY_ENABLED:
        return
    if not text:
        return
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # Truncate very long entries for readability in history
    preview = text[:200] + ("..." if len(text) > 200 else "")
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {preview}\n")
    if log:
        log.info(f"  Appended to {HISTORY_FILE}")


INTENT_KEYWORDS = {
    "write": "write",
    "fix": "fix",
    "refactor": "refactor",
    "add": "add",
    "remove": "remove",
    "update": "update",
    "explain": "explain",
    "find": "find",
    "review": "review",
    "test": "test",
    "note": "note",
    "remember": "remember",
    "summarize": "summarize",
    "commit": "commit",
    "plan": "plan",
}


def parse_intent(text):
    """Parse a 'Gladys [intent]' prefix from transcription text.

    Returns (intent, body) where intent is a keyword string or "general",
    and body is the remaining text after the prefix.
    """
    if not text or not text.strip():
        return None, ""

    text = text.strip()
    lower = text.lower()

    # Check for "gladys <keyword> ..." prefix
    m = re.match(r"gladys\s+(\w+)\s*(.*)", lower, re.DOTALL)
    if m:
        keyword = m.group(1)
        if keyword in INTENT_KEYWORDS:
            # Preserve original casing for the body
            prefix_len = m.start(2)
            body = text[prefix_len:].strip()
            return INTENT_KEYWORDS[keyword], body

    # No recognized intent prefix — treat as general instruction
    return "general", text


def clear_transcription_file(filepath=None):
    """Clear the transcription file after it's been processed."""
    filepath = filepath or OUTPUT_FILE
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("")
    except OSError:
        pass


def main():
    # Parse args
    if "--list-devices" in sys.argv:
        list_devices()
        return

    if "--parse-intent" in sys.argv:
        # Utility: parse intent from transcription.txt and print result
        setup_logging(False)
        try:
            with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
                text = f.read().strip()
        except FileNotFoundError:
            text = ""
        if not text:
            print("empty")
        else:
            intent, body = parse_intent(text)
            print(f"intent: {intent}")
            print(f"body: {body}")
        return

    if "--clear" in sys.argv:
        # Utility: clear transcription.txt after /stt processes it
        clear_transcription_file()
        return

    device_index = None
    if "--device" in sys.argv:
        idx = sys.argv.index("--device")
        if idx + 1 < len(sys.argv):
            device_index = int(sys.argv[idx + 1])

    input_file = None
    if "--input-file" in sys.argv:
        idx = sys.argv.index("--input-file")
        if idx + 1 < len(sys.argv):
            input_file = sys.argv[idx + 1]

    config_path = None
    if "--config" in sys.argv:
        idx = sys.argv.index("--config")
        if idx + 1 < len(sys.argv):
            config_path = sys.argv[idx + 1]

    debug = "--debug" in sys.argv
    enable_log = "--log" in sys.argv
    no_keyboard = "--no-keyboard" in sys.argv

    # Load and apply configuration
    cfg = load_config(config_path)
    apply_config(cfg)

    setup_logging(enable_log)
    load_models()

    # Start audio source: file or mic
    audio_queue = collections.deque()
    stop_event = threading.Event()
    pa = None
    stream = None

    if input_file:
        log.info(f"Reading audio from file: {input_file}\n")
        rec_thread = threading.Thread(
            target=record_thread_from_file, args=(input_file, audio_queue, stop_event), daemon=True
        )
    else:
        # Initialize PyAudio for mic input
        pa = pyaudio.PyAudio()

        try:
            if device_index is not None:
                dev_info = pa.get_device_info_by_index(device_index)
            else:
                dev_info = pa.get_default_input_device_info()
                device_index = dev_info["index"]
        except (IOError, OSError) as e:
            log.error(f"No microphone found: {e}")
            log.error("Connect a microphone or use --list-devices to check available devices.")
            pa.terminate()
            return

        log.info(f"Using input device [{device_index}]: {dev_info['name']}\n")

        try:
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=1024,
            )
        except (IOError, OSError) as e:
            log.error(f"Could not open audio device [{device_index}]: {e}")
            log.error("Try a different device with --device N or check --list-devices.")
            pa.terminate()
            return
        rec_thread = threading.Thread(
            target=record_thread, args=(stream, audio_queue, stop_event), daemon=True
        )

    rec_thread.start()

    # Set up keyboard hotkeys
    kb_queue = queue.Queue()
    kb_active = False
    if not no_keyboard:
        kb_active = setup_keyboard(kb_queue)

    log.info("=" * 50)
    log.info("  Gladys — Speech-to-Text Dictation System")
    log.info("=" * 50)
    log.info(f'  Say "{HOT_START}" to start transcribing')
    log.info(f'  Say "{HOT_STOP}" to stop and save')
    if kb_active:
        log.info(f"  {KB_TOGGLE:<12} = toggle start/stop")
        log.info(f"  {KB_UNDO:<12} = undo last scratch")
        log.info(f"  {KB_SCRATCH_ONE:<12} = scratch last sentence")
    log.info("  Press Ctrl+C to quit")
    log.info("=" * 50)
    log.info("\nListening for wake word...\n")

    # States: "idle", "transcribing", "paused"
    state = "idle"
    transcript_buffer = []  # accumulated sentences
    undo_stack = []  # stack of (removed_sentences, insert_position) for undo
    speech_audio = []  # raw audio frames during speech
    silence_counter = 0  # frames of consecutive silence

    try:
        while not stop_event.is_set():
            # ── KEYBOARD EVENTS ──────────────────────────────────
            for event in drain_keyboard_queue(kb_queue):
                signal, msg = process_keyboard_event(event, state, transcript_buffer, undo_stack, debug)
                if msg:
                    log.info(f"  [keyboard] {msg}")
                if signal == "start":
                    state = "transcribing"
                    transcript_buffer = []
                    undo_stack = []
                    speech_audio = []
                    silence_counter = 0
                    audio_queue.clear()
                    play_beep("start")
                    log.info("\nTranscription STARTED (keyboard) — speak now...")
                    log.info(f'  (say "{HOT_STOP}" or press Ctrl+Space to stop)\n')
                    break
                elif signal == "stop":
                    state = "idle"
                    play_beep("stop")
                    save_transcription(transcript_buffer, debug=debug)
                    transcript_buffer = []
                    undo_stack = []
                    speech_audio = []
                    silence_counter = 0
                    log.info(f"\nListening for wake word...\n")
                    break
                elif signal in ("undo_done", "scratch_done"):
                    log_buffer_status(transcript_buffer)

            if state == "idle":
                # ── IDLE MODE: listen for wake word or "Gladys continue" ──
                time.sleep(CHUNK_DURATION)

                chunk = get_chunk_from_queue(audio_queue, CHUNK_SAMPLES)
                if chunk is None:
                    continue

                text, _ = transcribe_audio(chunk, hotword_model, initial_prompt="Okay Gladys. Gladys continue.", debug=debug)
                if not text:
                    continue

                text_clean = re.sub(r"[^\w\s]", "", text.lower())
                text_clean = normalize_text(text_clean)

                is_continue = HOT_CONTINUE in text_clean
                is_start = HOT_START in text_clean

                if is_continue or is_start:
                    state = "transcribing"
                    if not is_continue:
                        transcript_buffer = []
                        undo_stack = []
                    speech_audio = []
                    silence_counter = 0
                    audio_queue.clear()
                    play_beep("start")
                    if is_continue:
                        log.info("\nTranscription CONTINUED — speak now...")
                        log.info(f"  Buffer: {len(transcript_buffer)} sentence{'s' if len(transcript_buffer) != 1 else ''}")
                    else:
                        log.info("\nTranscription STARTED — speak now...")
                    log.info(f'  (say "{HOT_STOP}" to stop and save)\n')

            elif state == "paused":
                # ── PAUSED MODE: listen for resume or stop only ──
                time.sleep(CHUNK_DURATION)

                chunk = get_chunk_from_queue(audio_queue, CHUNK_SAMPLES)
                if chunk is None:
                    continue

                text, _ = transcribe_audio(chunk, hotword_model, initial_prompt="Gladys resume. Stop listening.", debug=debug)
                if not text:
                    continue

                text_clean = re.sub(r"[^\w\s]", "", text.lower())
                text_clean = normalize_text(text_clean)

                if HOT_RESUME in text_clean:
                    state = "transcribing"
                    speech_audio = []
                    silence_counter = 0
                    audio_queue.clear()
                    play_beep("resume")
                    log.info("\nTranscription RESUMED — speak now...\n")
                elif HOT_STOP in text_clean:
                    state = "idle"
                    play_beep("stop")
                    save_transcription(transcript_buffer, debug=debug)
                    transcript_buffer = []
                    undo_stack = []
                    log.info(f"\nListening for wake word...\n")

            else:
                # ── TRANSCRIPTION MODE: accumulate speech, transcribe on silence gap ──
                time.sleep(FRAME_DURATION)

                # Discard audio while TTS is speaking to avoid transcribing playback
                if reading_back:
                    audio_queue.clear()
                    speech_audio = []
                    silence_counter = 0
                    continue

                audio = get_all_audio_from_queue(audio_queue)
                if audio is None:
                    silence_counter += 1
                    continue

                # Check if this frame has speech
                audio_f32 = audio.astype(np.float32) / 32768.0
                rms = np.sqrt(np.mean(audio_f32 ** 2))

                if rms < SILENCE_THRESHOLD:
                    silence_counter += 1
                    if debug and silence_counter == 1:
                        log.debug(f"  [debug] RMS: {rms:.4f} — silence detected")
                else:
                    speech_audio.append(audio)
                    silence_counter = 0

                # If we have speech audio and hit a silence gap, transcribe it
                silence_seconds = silence_counter * FRAME_DURATION
                if speech_audio and silence_seconds >= SPEECH_SILENCE_LIMIT:
                    # Combine all speech frames
                    combined = np.concatenate(speech_audio)
                    speech_audio = []
                    silence_counter = 0

                    # Use buffer context as prompt for better continuity
                    prompt = " ".join(transcript_buffer[-3:]) if transcript_buffer else ""
                    text, elapsed = transcribe_audio(combined, transcribe_model, initial_prompt=prompt, debug=debug)

                    if not text:
                        continue

                    text_clean = re.sub(r"[^\w\s]", "", text.lower())
                    text_clean = normalize_text(text_clean)

                    # Split text into interleaved text + command segments
                    segments = split_commands(text_clean)
                    signal = process_commands(segments, transcript_buffer, undo_stack, debug=debug)

                    if signal == "stop":
                        state = "idle"
                        play_beep("stop")
                        save_transcription(transcript_buffer, debug=debug)
                        transcript_buffer = []
                        undo_stack = []
                        log.info(f"\nListening for wake word...\n")
                    elif signal == "pause":
                        state = "paused"
                        speech_audio = []
                        silence_counter = 0
                        play_beep("pause")
                        log.info("\nTranscription PAUSED")
                        log.info(f'  Say "{HOT_RESUME}" to resume or "{HOT_STOP}" to stop\n')
                    elif signal == "readback":
                        read_back(transcript_buffer)

    except KeyboardInterrupt:
        log.info("\n\nShutting down Gladys...")
    finally:
        if transcript_buffer:
            log.info("  Saving unsaved transcription before exit...")
            save_transcription(transcript_buffer, debug=debug)
        cleanup_keyboard()
        stop_event.set()
        rec_thread.join(timeout=2)
        if stream:
            stream.stop_stream()
            stream.close()
        if pa:
            pa.terminate()
        log.info("Goodbye.")


if __name__ == "__main__":
    main()
