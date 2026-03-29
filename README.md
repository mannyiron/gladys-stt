# Gladys STT

Voice-controlled dictation system for [Claude Code](https://docs.anthropic.com/en/docs/claude-code) using local speech-to-text. Say "Okay Gladys" to start dictating, and your words appear in a text file that Claude Code reads via the `/stt` slash command.

Everything runs locally on your machine using [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — no cloud STT services required.

## Features

- **Wake word activation** — "Okay Gladys" triggers listening (faster-whisper tiny model, ~0.14s detection)
- **Continuous transcription** — Silence-gap chunking with faster-whisper small model
- **Voice commands** — Delete last/all, undo, pause, resume, read back
- **Voice punctuation** — Period, comma, question mark, exclamation, colon, semicolon, dash, ellipsis, parentheses, brackets, quotes
- **Keyboard fallback** — Ctrl+Space toggle, Ctrl+Z undo, Ctrl+Backspace scratch
- **Fuzzy command recognition** — Table-driven normalization + rapidfuzz fallback for garbled Whisper output
- **Claude Code integration** — `/stt` slash command with intent parsing (15 keywords)
- **Configurable** — `config.yaml` with deep merge over defaults
- **Session history** — Transcriptions logged to `history.txt`

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA (see [GPU Compatibility](#gpu-compatibility) below)
- Windows (macOS support planned)
- A microphone

## GPU Compatibility

Gladys works with **any NVIDIA GPU that supports CUDA**. Both Whisper models together use ~1.8 GB of VRAM, so any GPU with 4+ GB VRAM is sufficient.

| GPU Generation | Architecture | Compute Type | Notes |
|---|---|---|---|
| GTX 10xx (Pascal) | sm_61 | float32 | Tested. No float16 support. |
| RTX 20xx (Turing) | sm_75 | float32 (float16 capable) | Works out of the box. |
| RTX 30xx (Ampere) | sm_86 | float32 (float16 capable) | Works out of the box. |
| RTX 40xx (Ada Lovelace) | sm_89 | float32 (float16 capable) | Works out of the box. |
| RTX 50xx (Blackwell) | sm_100 | float32 (float16 capable) | Works out of the box. |

The code currently defaults to `float32` compute type for broad compatibility. RTX 20xx and newer GPUs support `float16`, which uses less VRAM and runs faster — a future update will auto-detect this.

**No NVIDIA GPU?** Gladys falls back to CPU mode (`int8` compute) automatically, though transcription will be slower.

## Installation

```bash
pip install -r requirements.txt
```

> **Note:** `pyaudio` may require additional system dependencies. On Windows, `pip install pyaudio` usually works directly. On Linux, install `portaudio19-dev` first.

## Usage

### Start Gladys

```bash
python t2s.py
```

### Voice workflow

1. Say **"Okay Gladys"** — beep confirms listening started
2. Speak naturally — text is transcribed to `transcription.txt`
3. Use voice commands during dictation:
   - **"Gladys delete last"** — remove last sentence
   - **"Gladys delete all"** — clear entire buffer
   - **"Gladys undo"** — undo the last delete
   - **"Gladys pause"** / **"Gladys resume"** — pause/resume transcription
   - **"Gladys read back"** — hear your transcription read aloud
4. Say **"Stop listening"** — beep confirms, transcription saved

### With Claude Code

Add the `/stt` slash command (included in `.claude/commands/stt.md`), then:

1. Start Gladys in a terminal: `python t2s.py`
2. In Claude Code, type `/stt` — it reads `transcription.txt` and parses your intent
3. Gladys auto-clears the file after Claude reads it

### Keyboard shortcuts

| Shortcut | Action |
|---|---|
| Ctrl+Space | Toggle transcription on/off |
| Ctrl+Z | Undo last delete |
| Ctrl+Backspace | Delete last sentence |

## Configuration

Create a `config.yaml` to override defaults:

```yaml
whisper:
  hotword_model: tiny
  transcribe_model: small

audio:
  silence_threshold: 0.005
  beeps_enabled: true

hotwords:
  wake: "okay gladys"

keyboard:
  toggle: "ctrl+space"

output:
  file: transcription.txt
  history_enabled: true
```

Or pass a custom config path:

```bash
python t2s.py --config my_config.yaml
```

## Testing

```bash
# Unit tests (221 tests)
pytest test_gladys.py -v

# Integration tests
pytest test_integration.py -v
```

## Architecture

- **Two-model setup:** tiny model for wake word detection (~0.14s), small model for transcription accuracy
- **State machine:** idle → transcribing → paused, with voice and keyboard transitions
- **Normalization pipeline:** Phase A deterministic table lookups (zero false positives) → Phase B fuzzy recovery via rapidfuzz (catches novel Whisper garbling)
- **Silence-gap chunking:** Avoids mid-sentence splitting by using RMS-based silence detection

## License

MIT
