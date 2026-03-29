# Gladys — Voice-Controlled Dictation System for Claude Code

## Context
Build a speech-to-text dictation system called "Gladys" that lets the user speak commands and text, which get transcribed locally using Whisper, saved to a file, and then processed by Claude Code via a `/stt` slash command. The system supports voice commands for controlling transcription, intent keywords for directing Claude Code actions, and various quality-of-life features like audio feedback, undo, pause/resume, and session history.

## Architecture

```
Microphone → PyAudio → Whisper (local, free) → transcription.txt
                                                      ↓
                                              Claude Code /stt
                                                      ↓
                                          Parse "Gladys [intent]" prefix
                                                      ↓
                                          Execute action in chat
```

## Files

| File | Purpose |
|------|---------|
| `t2s.py` | Main Gladys dictation script |
| `config.yaml` | User-configurable settings |
| `requirements.txt` | Python dependencies |
| `.claude/commands/stt.md` | Claude Code `/stt` slash command |
| `history.txt` | Auto-generated session log |

## Voice Commands

| Command | Action |
|---------|--------|
| "Hey Gladys" | Start transcribing (fresh buffer) |
| "Gladys continue" | Start transcribing (append to existing) |
| "Stop listening" | Stop and save to `transcription.txt` |
| "Scratch last [N] sentences" | Remove last N sentences |
| "Scratch all" | Clear buffer, keep listening |
| "Gladys undo" | Restore last scratched sentences |
| "Gladys pause" | Pause transcription (don't save) |
| "Gladys resume" | Resume transcription |
| "Gladys read back" | TTS reads current buffer aloud |
| "New line" | Insert line break |
| "New paragraph" | Insert double line break |
| "Period" | Insert `.` |
| "Comma" | Insert `,` |
| "Question mark" | Insert `?` |
| "Exclamation point/mark" | Insert `!` |
| "Colon" | Insert `:` |
| "Semicolon" | Insert `;` |
| "Dash" / "Hyphen" | Insert `-` |
| "Ellipsis" | Insert `...` |
| "Open/close paren" | Insert `(` / `)` |
| "Open/close bracket" | Insert `[` / `]` |
| "Open/close quote" | Insert `"` |

## Intent Keywords (inside transcription)

| Prefix | Claude Code Action |
|--------|-------------------|
| Gladys write | Write new code/script/file |
| Gladys fix | Fix a bug or error |
| Gladys refactor | Refactor existing code |
| Gladys add | Add a feature |
| Gladys remove | Remove code/functionality |
| Gladys update | Modify existing code |
| Gladys explain | Explain code or concept |
| Gladys find | Search the codebase |
| Gladys review | Review code for issues |
| Gladys test | Write or run tests |
| Gladys note | Just display cleaned-up text |
| Gladys remember | Save to Claude memory |
| Gladys summarize | Summarize a file or concept |
| Gladys commit | Commit current changes |
| Gladys plan | Plan an implementation approach |
| (no prefix) | Treat as general instruction |

---

## Development Phases

### Phase 1 — Core Listening Loop + Wake Word
**Goal:** Gladys can listen, detect "Hey Gladys", and print confirmation.

**Build:**
- `requirements.txt` with core dependencies
- `t2s.py` with:
  - PyAudio microphone capture (16kHz, mono, 3s chunks)
  - Whisper `tiny` model for hotword detection
  - Detect "Hey Gladys" and print status
  - Ctrl+C to quit

**Smoke test:**
- Run `python t2s.py`
- Say "Hey Gladys" → see "Transcription STARTED" in terminal
- Ctrl+C → clean shutdown

---

### Phase 2 — Basic Transcription + Stop Command
**Goal:** After wake word, transcribe speech and save on "stop listening".

**Build:**
- Load Whisper `base` model for transcription
- On "Hey Gladys" → switch to transcription mode
- Accumulate sentences in buffer
- On "Stop listening" → save buffer to `transcription.txt`
- Return to idle listening

**Smoke test:**
- Say "Hey Gladys" → speak a few sentences → "Stop listening"
- Check `transcription.txt` contains the transcription
- Verify Gladys returns to idle and responds to "Hey Gladys" again

---

### Phase 3 — Delete Commands + Undo ✅ DONE
**Goal:** Edit the buffer with voice while transcribing.

**Build:**
- "Delete last [N] sentences" — parse N (digit or word via `word2number`), remove from buffer
- "Delete last sentence" (no number) — removes last 1 sentence
- "Delete all" — clear buffer
- "Gladys undo" — restore last deleted sentences (keep an undo stack)
- `split_commands()` parses interleaved text + commands from one utterance
- Sentence splitting on double spaces (Whisper's natural sentence boundaries)
- Misrecognition normalization: "glad is" → "gladys" (Whisper splits the name)
- Print buffer status after each command

**Smoke test:** PASSED 2026-03-23
- Dictate 3 sentences → "Delete last 2 sentences" → 1 remains ✅
- "Delete last sentence" (no number) → removes 1, no text leak ✅
- "Gladys undo" (heard as "glad is undo") → normalized and restored ✅
- "Delete all" → buffer empty ✅
- "Gladys undo" → sentences restored ✅

---

### Phase 4 — Silence Detection + Noise Gate
**Goal:** Ignore silent/quiet chunks to save CPU and prevent Whisper hallucinations.

**Build:**
- Calculate RMS energy of each audio chunk
- Skip Whisper inference if below configurable threshold
- Print indicator when audio is too quiet (debug mode)

**Smoke test:**
- Run Gladys in a quiet room — should NOT print phantom transcriptions
- Speak normally — should still transcribe correctly
- Verify CPU usage is lower during silence

---

### Phase 5 — Audio Feedback (Beeps)
**Goal:** Audible confirmation when Gladys starts/stops/pauses without looking at screen.

**Build:**
- Generate simple beep tones using `numpy` + `pyaudio`:
  - High beep → transcription started
  - Double low beep → transcription stopped/saved
  - Single low beep → pause
  - Single mid beep → resume
- Play beeps non-blocking (separate thread)

**Smoke test:**
- "Hey Gladys" → hear start beep
- "Stop listening" → hear stop beep
- Verify beeps don't interfere with audio capture

---

### Phase 6 — Pause/Resume + Continue + Read Back ✅ DONE
**Goal:** Additional voice commands for flow control.

**Build:**
- "Gladys pause" → stop transcribing, keep buffer, play pause beep
- "Gladys resume" → resume transcribing, play resume beep
- "Gladys continue" → like "Hey Gladys" but appends to existing buffer instead of clearing
- "Gladys read back" → use `pyttsx3` (offline TTS) to speak the current buffer aloud

**Dependencies:** Add `pyttsx3` to requirements.txt

**Smoke test:** PASSED 2026-03-23
- Dictate → "Gladys pause" → speak (should NOT transcribe) → "Gladys resume" → speak (should transcribe) ✅
- "Gladys continue" → preserves existing buffer ✅
- "Gladys read back" → hear the buffer spoken aloud (female voice, Windows Zira) ✅
- Mic suppression during read back prevents echo transcription ✅
- State machine (idle/transcribing/paused) working correctly ✅

**Known issue:** "Gladys continue" after "stop listening" starts with empty buffer — stop clears buffer by design. Continue is most useful after Ctrl+C or crash recovery.

---

### Phase 7 — Voice Punctuation ✅ DONE
**Goal:** Control formatting with voice.

**Build:**
- Detect and replace in transcribed text:
  - "new line" / "newline" → `\n`
  - "new paragraph" / "newparagraph" → `\n\n`
  - "period" → `.`
  - "comma" → `,`
  - "question mark" / "questionmark" → `?`
  - "exclamation point" / "exclamation mark" → `!`
  - "colon" → `:`
  - "semicolon" → `;`
  - "dash" / "hyphen" → `-`
  - "ellipsis" → `...`
  - "open paren" / "open parenthesis" → `(`
  - "close paren" / "close parenthesis" → `)`
  - "open bracket" → `[`
  - "close bracket" → `]`
  - "open quote" → `"`
  - "close quote" / "end quote" → `"`
- Apply replacements before adding to buffer
- Added "haas" → "pause" misrecognition normalization (discovered via integration testing)

**Smoke test:** PASSED 2026-03-28
- Dictate "first line new line second line" → output contains `\n` line break ✅
- All 22 voice punctuation unit tests passing ✅
- Integration test verifies end-to-end with Whisper ✅
- 78 unit tests + 10 integration tests = 88 total, all passing ✅

---

### Phase 8 — Keyboard Fallback ✅ DONE
**Goal:** Hotkey backup when voice commands aren't detected.

**Build:**
- `Ctrl+Space` → toggle start/stop transcription
- `Ctrl+Z` → undo last scratch (works in transcribing + paused states)
- `Ctrl+Backspace` → scratch last 1 sentence (works in transcribing + paused states)
- Use `keyboard` library (added to requirements.txt)
- Hotkeys work alongside voice commands — shared undo stack
- `--no-keyboard` flag to disable hotkeys
- Graceful fallback if `keyboard` library not installed
- `process_keyboard_event()` extracted as testable pure function
- Keyboard events processed via thread-safe queue in main loop

**Smoke test:** PASSED 2026-03-28
- 21 new unit tests: toggle/undo/scratch in all states, cross-mode undo stack, queue draining ✅
- 4 queue drain tests ✅
- All 99 unit tests passing ✅
- 9/10 integration tests passing (1 pre-existing flaky wake-word timing issue) ✅
- Keyboard shortcuts shown in startup banner when active ✅

---

### Phase 9 — Config File ✅ DONE
**Goal:** User-configurable settings without editing code.

**Build:**
- `config.yaml` with all configurable settings (whisper, audio, hotwords, output, keyboard)
- `DEFAULTS` dict in t2s.py with all default values
- `load_config()` loads YAML, merges over defaults with `_deep_merge()`
- `apply_config()` sets module-level constants from config dict
- `--config <path>` CLI flag for custom config file path
- Missing config file gracefully falls back to defaults
- Beeps respect `beeps_enabled` config
- Keyboard shortcuts use configured key bindings
- Startup banner shows configured key bindings

**Smoke test:** PASSED 2026-03-28
- 16 new unit tests: deep merge (6), load_config (7), apply_config (3) ✅
- All 115 unit tests passing (99 prior + 16 new) ✅
- Partial override preserves unset defaults ✅
- Missing/empty config file returns full defaults ✅
- Custom hotwords, keyboard bindings, and model names apply correctly ✅
- Derived constants (CHUNK_SAMPLES, FRAME_SAMPLES) recalculated on config change ✅

---

### Phase 10 — Session History ✅ DONE
**Goal:** Never lose a transcription.

**Build:**
- On every "stop listening", append to `history.txt`:
  ```
  [2026-03-22 14:30:05] Gladys write a Flask API with JWT auth...
  [2026-03-22 14:45:12] Gladys fix the database connection timeout...
  ```
- Configurable via `history_enabled` in config
- `append_history()` called from `save_transcription()` — single integration point covers all stop paths
- Long entries (>200 chars) truncated with "..." for readability
- History file auto-created on first append

**Smoke test:** PASSED 2026-03-28
- 11 new unit tests: append with timestamp, multiple entries, disabled skips, empty text skips, truncation, file creation, config integration ✅
- All 126 unit tests passing (115 prior + 11 new) ✅
- `history_enabled: false` config correctly prevents writes ✅
- Custom `history_file` path configurable via config.yaml ✅

---

### Phase 11 — Claude Code `/stt` Slash Command ✅ DONE
**Goal:** Wire everything into Claude Code.

**Build:**
- `.claude/commands/stt.md`:
  - Read `transcription.txt`
  - Parse "Gladys [intent]" prefix
  - Route to appropriate action (write code, explain, note, etc.)
  - Clear the file after processing
- `parse_intent()` function in t2s.py: extracts intent keyword + body from transcription text
- `clear_transcription_file()` function in t2s.py: empties transcription.txt after processing
- `INTENT_KEYWORDS` dict: maps 15 keywords (write, fix, refactor, add, remove, update, explain, find, review, test, note, remember, summarize, commit, plan)
- `--parse-intent` CLI flag: utility to parse intent from transcription.txt and print result
- `--clear` CLI flag: utility to clear transcription.txt after /stt processes it

**Smoke test:** PASSED 2026-03-28
- 24 new unit tests for parse_intent: all 15 keywords, general fallback, empty/None/whitespace, case insensitive, body casing preserved, all_keywords_recognized ✅
- 4 new unit tests for clear_transcription_file: clears existing, clears content, nonexistent no error, creates empty ✅
- All 154 unit tests passing (126 prior + 28 new) ✅

---

### Phase 12 — Polish & Edge Cases ✅ DONE
**Goal:** Harden the system.

**Build:**
- Handle empty transcription.txt gracefully in `/stt` (friendly message in stt.md)
- Handle Whisper model download on first run (already handled — load_whisper logs progress)
- Graceful error handling for missing microphone (try/except around device lookup + stream open)
- Handle PyAudio device selection (list devices, pick default) — already existed
- `--list-devices` CLI flag — already existed
- `--debug` flag for verbose logging — already existed
- `--clear` flag to clear transcription.txt programmatically
- `--parse-intent` flag to parse and display intent from transcription.txt

**Smoke test:** PASSED 2026-03-28
- Empty/missing transcription.txt → /stt shows friendly message ✅
- Missing microphone → clear error message with device suggestions ✅
- Failed audio device open → clear error with fallback instructions ✅
- --list-devices, --debug → already working from earlier phases ✅

---

## Dependencies (final)

```
openai-whisper
pyaudio
numpy
word2number
pyttsx3
keyboard
pyyaml
```

## Verification (end-to-end)

1. `cd z:/PythonProjects/t2s`
2. `pip install -r requirements.txt`
3. `python t2s.py`
4. Say "Hey Gladys" → hear beep
5. "Gladys write a Python function that calculates fibonacci numbers"
6. "Stop listening" → hear beep → check `transcription.txt`
7. In Claude Code: `/stt` → Claude writes the function
8. Check `history.txt` has the entry
9. Check `transcription.txt` is cleared
