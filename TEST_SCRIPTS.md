# Gladys — Standard Test Scripts

Standard text and command sequences for consistent testing across all phases.

---

## Standard Passages

Use these same passages every time so you can compare transcription accuracy across changes.

### Passage A — Short (1 sentence)
> The quick brown fox jumps over the lazy dog near the old stone bridge.

### Passage B — Medium (3 sentences)
> Python is a popular programming language used for web development and data science. Many developers prefer it because the syntax is clean and easy to read. Libraries like NumPy and Flask make it even more powerful.

### Passage C — Long (5 sentences)
> The server crashed at three in the morning because the database connection pool was exhausted. We traced the issue back to a missing timeout on the Redis client. After adding a thirty second timeout and a retry with exponential backoff the service stabilized. The fix was deployed at five fifteen and all health checks passed. We should add monitoring alerts for connection pool usage going forward.

### Passage D — Code-like (technical terms)
> Create a function called calculate total that takes a list of integers and returns the sum. It should handle empty lists by returning zero. Add a doc string that explains the parameters and return type. Import it in the main module and write a unit test using pytest.

### Passage E — Intent prefixed
> Gladys write a Python function that checks if a string is a valid email address using regex.

### Passage F — Intent prefixed (fix)
> Gladys fix the database connection timeout in the user service module.

### Passage G — No prefix (general instruction)
> Look at the authentication middleware and tell me if there are any security issues.

---

## Phase Test Sequences

Each phase lists the exact steps to follow. Read the passages exactly as written above.

---

### Phase 1 — Wake Word

| Step | Action | Expected |
|------|--------|----------|
| 1 | Say "Okay Gladys" | "Transcription STARTED" in terminal |
| 2 | Wait 3 seconds, Ctrl+C | Clean shutdown |
| 3 | Say "Okay Gladys" clearly | Detected within ~0.2s |
| 4 | Say "Hello there" (negative test) | No trigger |
| 5 | Say "Okay Gladys" quietly | Still triggers |
| 6 | Say "Okay Gladys" quickly | Still triggers |

---

### Phase 2 — Transcription + Stop

| Step | Action | Expected |
|------|--------|----------|
| 1 | "Okay Gladys" | Transcription starts |
| 2 | Read **Passage A** | See text appear in terminal |
| 3 | "Stop listening" | Saves to `transcription.txt`, returns to idle |
| 4 | Verify `transcription.txt` | Contains Passage A text |
| 5 | "Okay Gladys" | Triggers again (idle loop works) |
| 6 | Read **Passage B** | All 3 sentences appear |
| 7 | "Stop listening" | Saves to `transcription.txt` |
| 8 | Verify `transcription.txt` | Contains Passage B (replaced, not appended) |
| 9 | "Okay Gladys" → **Passage C** → "Stop listening" | 5 sentences transcribed correctly |

---

### Phase 3 — Scratch + Undo

| Step | Action | Expected |
|------|--------|----------|
| 1 | "Okay Gladys" | Start |
| 2 | Read **Passage B** (3 sentences) | 3 sentences in buffer |
| 3 | "Scratch last one sentence" | 2 sentences remain, last removed |
| 4 | "Gladys undo" | 3 sentences restored |
| 5 | "Scratch last two sentences" | 1 sentence remains |
| 6 | "Gladys undo" | 3 sentences restored |
| 7 | "Scratch all" | Buffer empty |
| 8 | "Gladys undo" | 3 sentences restored |
| 9 | Read **Passage A** (1 sentence) | Now 4 sentences in buffer |
| 10 | "Scratch last three sentences" | 1 sentence remains (Passage B first sentence) |
| 11 | "Stop listening" | Saves 1 sentence to file |

---

### Phase 4 — Silence + Noise Gate

| Step | Action | Expected |
|------|--------|----------|
| 1 | "Okay Gladys" | Start |
| 2 | Stay silent for 10 seconds | No phantom text, debug shows "below threshold" |
| 3 | Read **Passage A** | Transcribes normally |
| 4 | Stay silent for 5 seconds | No phantom text added |
| 5 | Read **Passage D** | Transcribes normally |
| 6 | "Stop listening" | Only Passages A and D in file, no hallucinated text |

---

### Phase 5 — Beeps

| Step | Action | Expected |
|------|--------|----------|
| 1 | "Okay Gladys" | High beep plays |
| 2 | Read **Passage A** | Transcribes (beep didn't corrupt audio) |
| 3 | "Stop listening" | Double low beep plays |
| 4 | "Okay Gladys" | High beep again |
| 5 | Read **Passage B** | All 3 sentences correct (beeps don't interfere) |
| 6 | "Stop listening" | Double low beep |

---

### Phase 6 — Pause/Resume + Continue + Read Back

**Test 1: Pause/Resume**

| Step | Action | Expected |
|------|--------|----------|
| 1 | "Okay Gladys" | Start |
| 2 | Read **Passage A** | Transcribed |
| 3 | "Gladys pause" | Pause beep, stops transcribing |
| 4 | Say "This should not appear" | NOT transcribed |
| 5 | "Gladys resume" | Resume beep |
| 6 | Read **Passage D** | Transcribed |
| 7 | "Stop listening" | File has Passage A + D, not the ignored text |

**Test 2: Continue**

| Step | Action | Expected |
|------|--------|----------|
| 1 | "Okay Gladys" | Start (fresh buffer) |
| 2 | Read **Passage A** | Transcribed |
| 3 | "Stop listening" | Saved |
| 4 | "Gladys continue" | Start (appends to existing buffer) |
| 5 | Read **Passage D** | Transcribed |
| 6 | "Stop listening" | File has Passage A + D combined |

**Test 3: Read Back**

| Step | Action | Expected |
|------|--------|----------|
| 1 | "Okay Gladys" | Start |
| 2 | Read **Passage B** | Transcribed |
| 3 | "Gladys read back" | TTS speaks Passage B aloud |
| 4 | "Stop listening" | Saves normally |

---

### Phase 7 — Voice Punctuation

| Step | Action | Expected |
|------|--------|----------|
| 1 | "Okay Gladys" | Start |
| 2 | Say: "First item new line second item new line third item" | Buffer has 3 lines |
| 3 | Say: "Introduction new paragraph Main body new paragraph Conclusion" | Double line breaks between sections |
| 4 | "Stop listening" | File has correct `\n` and `\n\n` formatting |

---

### Phase 8 — Keyboard Fallback

| Step | Action | Expected |
|------|--------|----------|
| 1 | Press `Ctrl+Space` | Transcription starts (with beep) |
| 2 | Read **Passage B** | Transcribed |
| 3 | Press `Ctrl+Space` | Stops and saves (with beep) |
| 4 | Verify file | Contains Passage B |
| 5 | "Okay Gladys" | Voice still works after keyboard use |
| 6 | Read **Passage A** | Transcribed |
| 7 | Press `Ctrl+Backspace` | Last sentence scratched |
| 8 | Press `Ctrl+Z` | Undo — sentence restored |
| 9 | "Stop listening" | Voice stop works after keyboard commands |

---

### Phase 9 — Config File

| Step | Action | Expected |
|------|--------|----------|
| 1 | Run with default config | Normal operation |
| 2 | Change `wake` to "hey bob" in config.yaml | "Hey bob" triggers instead |
| 3 | Change `transcribe_model` to "small" | Loads small model (check startup log) |
| 4 | Set `beeps_enabled: false` | No beeps on start/stop |
| 5 | Delete config.yaml, run again | Falls back to defaults, works normally |
| 6 | Restore config.yaml | Back to normal |

---

### Phase 10 — Session History

| Step | Action | Expected |
|------|--------|----------|
| 1 | "Okay Gladys" → **Passage A** → "Stop listening" | Session 1 |
| 2 | "Okay Gladys" → **Passage E** → "Stop listening" | Session 2 |
| 3 | "Okay Gladys" → **Passage F** → "Stop listening" | Session 3 |
| 4 | Check `history.txt` | All 3 entries with timestamps |
| 5 | Set `history_enabled: false` in config | |
| 6 | "Okay Gladys" → **Passage G** → "Stop listening" | Session 4 |
| 7 | Check `history.txt` | Still only 3 entries (4th not logged) |

---

### Phase 11 — Claude Code /stt

| Step | Action | Expected |
|------|--------|----------|
| 1 | "Okay Gladys" → **Passage E** → "Stop listening" | File has intent-prefixed text |
| 2 | Run `/stt` in Claude Code | Parses "Gladys write", writes the function |
| 3 | Check `transcription.txt` | Cleared after processing |
| 4 | "Okay Gladys" → **Passage F** → "Stop listening" | File has fix intent |
| 5 | Run `/stt` | Parses "Gladys fix", attempts the fix |
| 6 | "Okay Gladys" → **Passage G** → "Stop listening" | No prefix |
| 7 | Run `/stt` | Treats as general instruction |
| 8 | Run `/stt` with empty file | Friendly "nothing to process" message |

---

### Phase 12 — Polish & Edge Cases

| Step | Action | Expected |
|------|--------|----------|
| 1 | Run `/stt` with empty `transcription.txt` | Friendly message, no crash |
| 2 | Unplug mic → run `python t2s.py` | Clear error about missing mic |
| 3 | Run `python t2s.py --list-devices` | Lists audio devices |
| 4 | Run `python t2s.py --debug` | Verbose output (RMS, timing) |
| 5 | "Okay Gladys" → stay silent 30s → "Stop listening" | No hallucinated text in file |
| 6 | "Okay Gladys" → **Passage C** → "Stop listening" | Full 5 sentences, correct |
| 7 | Rapid: "Okay Gladys" → "Stop listening" immediately | Empty or near-empty file, no crash |

---

## Accuracy Checklist

After each transcription test, score these against the passage you read:

- [ ] All sentences present (nothing dropped)
- [ ] No extra hallucinated text
- [ ] Technical terms correct (Python, NumPy, Flask, pytest, Redis, regex)
- [ ] Numbers correct (thirty, three, five fifteen)
- [ ] No words from commands leaked into transcription
- [ ] Reasonable punctuation (periods, commas)
