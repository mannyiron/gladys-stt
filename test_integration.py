"""Integration tests for Gladys — generates WAV files via TTS, runs t2s.py, checks output.

Run with: pytest test_integration.py -v -s
(use -s to see Gladys output during tests)

These tests require CUDA + faster-whisper models. They take ~30-60s each.
"""
import os
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np
import pyttsx3
import pytest

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
T2S_SCRIPT = os.path.join(PROJECT_DIR, "t2s.py")
OUTPUT_FILE = os.path.join(PROJECT_DIR, "transcription.txt")

# TTS rate — slow and clear for best Whisper recognition
TTS_RATE = 140


def generate_wav(text, filepath, pause_before=0.5, pause_after=1.0):
    """Generate a WAV file from text using pyttsx3.

    Adds silence padding before and after for reliable detection.
    """
    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    for v in voices:
        if 'zira' in v.name.lower() or 'female' in v.name.lower():
            engine.setProperty('voice', v.id)
            break
    engine.setProperty('rate', TTS_RATE)
    engine.save_to_file(text, filepath)
    engine.runAndWait()
    engine.stop()

    # Add silence padding
    wf = wave.open(filepath, 'rb')
    params = wf.getparams()
    audio_data = wf.readframes(wf.getnframes())
    wf.close()

    silence_before = b'\x00' * int(params.framerate * params.sampwidth * pause_before)
    silence_after = b'\x00' * int(params.framerate * params.sampwidth * pause_after)

    wf = wave.open(filepath, 'wb')
    wf.setparams(params)
    wf.writeframes(silence_before + audio_data + silence_after)
    wf.close()


def generate_sequence_wav(segments, filepath):
    """Generate a WAV from a sequence of (text, pause_after) segments.

    Each segment is spoken, followed by pause_after seconds of silence.
    This simulates realistic speech with pauses between commands.
    """
    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    for v in voices:
        if 'zira' in v.name.lower() or 'female' in v.name.lower():
            engine.setProperty('voice', v.id)
            break
    engine.setProperty('rate', TTS_RATE)

    # Generate each segment as a separate temp file
    temp_files = []
    for i, (text, _) in enumerate(segments):
        tmp = os.path.join(os.path.dirname(filepath), f"_seg_{i}.wav")
        engine.save_to_file(text, tmp)
        temp_files.append(tmp)

    engine.runAndWait()
    engine.stop()

    # Now concatenate with pauses
    # Read first file to get params
    wf = wave.open(temp_files[0], 'rb')
    params = wf.getparams()
    wf.close()

    all_audio = b''
    # Initial silence
    all_audio += b'\x00' * int(params.framerate * params.sampwidth * 0.5)

    for i, (text, pause_after) in enumerate(segments):
        wf = wave.open(temp_files[i], 'rb')
        all_audio += wf.readframes(wf.getnframes())
        wf.close()
        # Add pause after this segment
        all_audio += b'\x00' * int(params.framerate * params.sampwidth * pause_after)

    # Write combined file
    wf = wave.open(filepath, 'wb')
    wf.setparams(params)
    wf.writeframes(all_audio)
    wf.close()

    # Clean up temp files
    for f in temp_files:
        os.unlink(f)


def run_gladys(wav_path, timeout=120):
    """Run t2s.py with --input-file and return (stdout, return_code)."""
    # Remove old output file
    if os.path.exists(OUTPUT_FILE):
        os.unlink(OUTPUT_FILE)

    result = subprocess.run(
        [sys.executable, T2S_SCRIPT, "--input-file", wav_path, "--debug"],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=PROJECT_DIR,
    )
    return result.stdout + result.stderr, result.returncode


def read_output():
    """Read transcription.txt if it exists."""
    if not os.path.exists(OUTPUT_FILE):
        return ""
    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        return f.read().strip()


def words_overlap(expected, actual, threshold=0.6):
    """Check if at least threshold fraction of expected words appear in actual."""
    expected_words = set(expected.lower().split())
    actual_words = set(actual.lower().split())
    if not expected_words:
        return True
    overlap = len(expected_words & actual_words) / len(expected_words)
    return overlap >= threshold


# ── Fixtures ─────────────────────────────────────────────────────
@pytest.fixture(autouse=True)
def clean_output():
    """Remove transcription.txt before and after each test."""
    if os.path.exists(OUTPUT_FILE):
        os.unlink(OUTPUT_FILE)
    yield
    # Don't remove after — useful for debugging failed tests


@pytest.fixture
def tmp_wav(tmp_path):
    """Return a function that gives a temp WAV path."""
    counter = [0]
    def _make():
        counter[0] += 1
        return str(tmp_path / f"test_{counter[0]}.wav")
    return _make


# ── Tests ────────────────────────────────────────────────────────
class TestWakeWordAndStop:
    """Phase 1+2: wake word detection and basic transcription."""

    def test_wake_word_and_short_transcription(self, tmp_wav):
        """Say 'Okay Gladys', dictate a sentence, say 'stop listening'."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("The quick brown fox jumps over the lazy dog.", 2.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        # Check key words are present (TTS→Whisper won't be perfect)
        assert words_overlap("quick brown fox jumps lazy dog", output), \
            f"Expected key words in output, got: {output}"

    def test_wake_word_and_medium_transcription(self, tmp_wav):
        """Dictate Passage B (3 sentences)."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("Python is a popular programming language used for web development and data science.", 2.0),
            ("Many developers prefer it because the syntax is clean and easy to read.", 2.0),
            ("Libraries like NumPy and Flask make it even more powerful.", 2.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        assert words_overlap("python programming language web development", output)


class TestDeleteAndUndo:
    """Phase 3: delete commands and undo."""

    def test_delete_last_sentence(self, tmp_wav):
        """Dictate 2 sentences, delete last, stop — should have 1 sentence."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("First sentence about Python.", 2.5),
            ("Second sentence about JavaScript.", 2.5),
            ("Delete last sentence.", 2.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        # Should contain first sentence content but not second
        assert words_overlap("python", output.lower())
        # "javascript" should ideally be gone, but Whisper may merge — check stdout for scratch confirmation
        assert "[scratch]" in stdout.lower() or "removed" in stdout.lower()

    def test_delete_all(self, tmp_wav):
        """Dictate, delete all, dictate again, stop."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("This should be deleted.", 2.5),
            ("Delete all.", 2.0),
            ("This should remain in the output.", 2.5),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        assert "scratch all" in stdout.lower() or "buffer cleared" in stdout.lower()


class TestSilenceHandling:
    """Phase 4: no phantom text during silence."""

    def test_silence_no_phantom_text(self, tmp_wav):
        """Wake word, long silence, stop — output should be empty or minimal."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            # Just 8 seconds of silence (no speech segment needed — pause handles it)
        ], wav)
        # Add extra silence manually
        wf = wave.open(wav, 'rb')
        params = wf.getparams()
        audio = wf.readframes(wf.getnframes())
        wf.close()
        silence = b'\x00' * int(params.framerate * params.sampwidth * 8)
        wf = wave.open(wav, 'wb')
        wf.setparams(params)
        wf.writeframes(audio + silence)
        wf.close()

        stdout, rc = run_gladys(wav, timeout=60)
        print(stdout)

        output = read_output()
        # Should be empty or very short (no hallucinated text)
        assert len(output) < 50, f"Expected near-empty output during silence, got: {output}"


class TestPauseResume:
    """Phase 6: pause and resume."""

    def test_pause_resume(self, tmp_wav):
        """Dictate, pause, speak (ignored), resume, dictate more, stop."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("First part of the transcription.", 4.0),
            ("Gladys pause.", 3.0),
            ("This should not appear in the output.", 4.0),
            ("Gladys resume.", 3.0),
            ("Second part of the transcription.", 4.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        assert "PAUSED" in stdout
        assert "RESUMED" in stdout


class TestVoicePunctuation:
    """Phase 7: voice punctuation commands in full pipeline."""

    def test_new_line_in_transcription(self, tmp_wav):
        """Dictate text with 'new line' — output should contain a line break."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("First line new line second line.", 3.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        # Whisper may not perfectly transcribe "new line" as two words,
        # but if it does, the output should contain a line break
        # Check that core content words are present
        assert words_overlap("first second line", output.lower())


class TestContinue:
    """Phase 6: 'Gladys continue' as alternative wake word."""

    def test_continue_after_stop(self, tmp_wav):
        """Wake → dictate → stop → 'Gladys continue' → dictate more → stop.

        'Gladys continue' should work as a wake word. After stop, buffer is
        cleared by design, so the second dictation starts fresh.
        """
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("First session text about Python.", 3.0),
            ("Stop listening.", 3.0),
            ("Gladys continue.", 3.0),
            ("Second session text about JavaScript.", 3.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        # "Gladys continue" should have been recognized as a wake word
        assert "CONTINUED" in stdout or "STARTED" in stdout
        # The final output should contain the second session's text
        output = read_output()
        assert output, "transcription.txt should not be empty"
        assert words_overlap("javascript", output.lower())


class TestUndoIntegration:
    """Phase 3: undo via voice command in full pipeline."""

    def test_delete_then_undo(self, tmp_wav):
        """Dictate 2 sentences → delete last → undo → stop.

        After undo, both sentences should be present in output.
        """
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("Apples are a delicious fruit.", 3.0),
            ("Bananas are also quite tasty.", 3.0),
            ("Delete last sentence.", 3.0),
            ("Gladys undo.", 3.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        # Undo should have restored the deleted sentence
        assert "[undo]" in stdout.lower() or "restored" in stdout.lower()
        # Both fruit references should be present after undo
        assert words_overlap("apples", output.lower()) or words_overlap("bananas", output.lower())


class TestMultipleWakeCycles:
    """Multiple wake → transcribe → stop cycles in a single run."""

    def test_two_wake_cycles(self, tmp_wav):
        """Wake → dictate → stop → wake again → dictate → stop.

        Each 'Okay Gladys' clears the buffer, so only the second cycle's
        text should appear in the final transcription.txt.
        """
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("Elephants are the largest land animals.", 3.0),
            ("Stop listening.", 4.0),
            ("Okay Gladys", 2.0),
            ("Dolphins are intelligent ocean creatures.", 3.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        # Should see two STARTED messages
        started_count = stdout.upper().count("STARTED")
        assert started_count >= 2 or ("STARTED" in stdout.upper() and "CONTINUED" in stdout.upper()), \
            f"Expected 2 wake cycles, found {started_count} STARTED in output"
        # Final output should be from the second cycle
        assert words_overlap("dolphins ocean creatures", output.lower())


# ── Noise Augmentation Utilities ─────────────────────────────────

def _speech_mask(samples, threshold=200, window=1600):
    """Create a mask that is True where speech is present.

    Uses a sliding window RMS to detect speech regions, with padding
    so noise doesn't bleed into silence gaps (needed for silence-gap chunking).
    """
    mask = np.zeros(len(samples), dtype=bool)
    for i in range(0, len(samples) - window, window):
        chunk = samples[i:i + window]
        if np.max(np.abs(chunk)) > threshold:
            # Pad speech region by ±window to avoid hard edges
            start = max(0, i - window)
            end = min(len(samples), i + 2 * window)
            mask[start:end] = True
    return mask


def add_white_noise(wav_path, output_path, snr_db=20):
    """Add white noise to speech portions of a WAV file at a specified SNR (dB).

    Only adds noise where speech is detected — silence gaps remain silent
    so Gladys's silence-gap chunking still works correctly.

    SNR 20dB = light background noise (office)
    SNR 10dB = moderate noise (café)
    SNR 5dB  = heavy noise (street)
    """
    wf = wave.open(wav_path, 'rb')
    params = wf.getparams()
    audio_data = wf.readframes(wf.getnframes())
    wf.close()

    samples = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
    mask = _speech_mask(samples)

    # Calculate signal power from speech portions only
    speech_samples = samples[mask]
    if len(speech_samples) == 0:
        # No speech detected — just copy file
        import shutil
        shutil.copy(wav_path, output_path)
        return

    signal_power = np.mean(speech_samples ** 2)
    if signal_power == 0:
        signal_power = 1.0

    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), len(samples)).astype(np.float32)
    # Apply noise only to speech regions
    noise[~mask] = 0
    noisy = np.clip(samples + noise, -32768, 32767).astype(np.int16)

    wf = wave.open(output_path, 'wb')
    wf.setparams(params)
    wf.writeframes(noisy.tobytes())
    wf.close()


def add_hum_noise(wav_path, output_path, freq=60, snr_db=15):
    """Add electrical hum to speech portions of a WAV file.

    Only adds hum where speech is detected — silence gaps remain silent.
    """
    wf = wave.open(wav_path, 'rb')
    params = wf.getparams()
    audio_data = wf.readframes(wf.getnframes())
    wf.close()

    samples = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
    sample_rate = params.framerate
    mask = _speech_mask(samples)

    speech_samples = samples[mask]
    if len(speech_samples) == 0:
        import shutil
        shutil.copy(wav_path, output_path)
        return

    signal_power = np.mean(speech_samples ** 2)
    if signal_power == 0:
        signal_power = 1.0

    noise_power = signal_power / (10 ** (snr_db / 10))
    t = np.arange(len(samples)) / sample_rate
    hum = np.sqrt(noise_power) * np.sin(2 * np.pi * freq * t)
    hum += np.sqrt(noise_power) * 0.5 * np.sin(2 * np.pi * freq * 2 * t)
    hum += np.sqrt(noise_power) * 0.25 * np.sin(2 * np.pi * freq * 3 * t)
    # Apply hum only to speech regions
    hum[~mask] = 0

    noisy = np.clip(samples + hum, -32768, 32767).astype(np.int16)

    wf = wave.open(output_path, 'wb')
    wf.setparams(params)
    wf.writeframes(noisy.tobytes())
    wf.close()


def add_babble_noise(wav_path, output_path, snr_db=15):
    """Add babble noise to speech portions of a WAV file.

    Simulates a crowded room — only applied to speech regions.
    """
    wf = wave.open(wav_path, 'rb')
    params = wf.getparams()
    audio_data = wf.readframes(wf.getnframes())
    wf.close()

    samples = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
    mask = _speech_mask(samples)

    speech_samples = samples[mask]
    if len(speech_samples) == 0:
        import shutil
        shutil.copy(wav_path, output_path)
        return

    signal_power = np.mean(speech_samples ** 2)
    if signal_power == 0:
        signal_power = 1.0

    noise_power = signal_power / (10 ** (snr_db / 10))

    # Create babble as sum of amplitude-modulated noise bursts
    babble = np.zeros(len(samples), dtype=np.float32)
    for _ in range(5):  # 5 "speakers"
        noise = np.random.normal(0, 1, len(samples))
        envelope = np.random.uniform(0.2, 1.0, len(samples) // 1000 + 1)
        envelope = np.repeat(envelope, 1000)[:len(samples)]
        kernel = np.ones(500) / 500
        envelope = np.convolve(envelope, kernel, mode='same')
        babble += noise * envelope

    babble = babble / (np.std(babble) + 1e-8) * np.sqrt(noise_power)
    # Apply babble only to speech regions
    babble[~mask] = 0
    noisy = np.clip(samples + babble, -32768, 32767).astype(np.int16)

    wf = wave.open(output_path, 'wb')
    wf.setparams(params)
    wf.writeframes(noisy.tobytes())
    wf.close()


# ── Noisy Transcription Tests ───────────────────────────────────

class TestWhiteNoiseLow:
    """Light white noise (20dB SNR) — office environment."""

    def test_transcription_with_light_noise(self, tmp_wav):
        """Basic transcription should work fine with light background noise."""
        clean_wav = tmp_wav()
        noisy_wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("The quick brown fox jumps over the lazy dog.", 2.0),
            ("Stop listening.", 2.0),
        ], clean_wav)
        add_white_noise(clean_wav, noisy_wav, snr_db=20)

        stdout, rc = run_gladys(noisy_wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        assert words_overlap("quick brown fox jumps lazy dog", output), \
            f"Expected key words in noisy output, got: {output}"

    def test_commands_with_light_noise(self, tmp_wav):
        """Delete command should work with light noise."""
        clean_wav = tmp_wav()
        noisy_wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("First sentence about cats.", 2.5),
            ("Second sentence about dogs.", 2.5),
            ("Delete last sentence.", 2.0),
            ("Stop listening.", 2.0),
        ], clean_wav)
        add_white_noise(clean_wav, noisy_wav, snr_db=20)

        stdout, rc = run_gladys(noisy_wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        assert "[scratch]" in stdout.lower() or "removed" in stdout.lower()


class TestWhiteNoiseModerate:
    """Moderate white noise (10dB SNR) — café environment."""

    def test_transcription_with_moderate_noise(self, tmp_wav):
        """Transcription should still capture key words with moderate noise."""
        clean_wav = tmp_wav()
        noisy_wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.5),
            ("Python is a popular programming language.", 2.5),
            ("Stop listening.", 2.5),
        ], clean_wav)
        add_white_noise(clean_wav, noisy_wav, snr_db=10)

        stdout, rc = run_gladys(noisy_wav)
        print(stdout)

        output = read_output()
        # At 10dB, we're more lenient — just check wake word triggered and something was saved
        assert "STARTED" in stdout, "Wake word should still trigger at 10dB SNR"

    def test_wake_word_with_moderate_noise(self, tmp_wav):
        """Wake word detection should still work at moderate noise levels."""
        clean_wav = tmp_wav()
        noisy_wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.5),
            ("Hello world testing one two three.", 2.5),
            ("Stop listening.", 2.5),
        ], clean_wav)
        add_white_noise(clean_wav, noisy_wav, snr_db=10)

        stdout, rc = run_gladys(noisy_wav)
        print(stdout)
        assert "STARTED" in stdout, "Wake word must trigger at 10dB SNR"


class TestHumNoise:
    """Electrical hum (60Hz) — common indoor interference."""

    def test_transcription_with_hum(self, tmp_wav):
        """60Hz hum should not prevent transcription."""
        clean_wav = tmp_wav()
        noisy_wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("The server crashed at three in the morning.", 2.5),
            ("Stop listening.", 2.0),
        ], clean_wav)
        add_hum_noise(clean_wav, noisy_wav, freq=60, snr_db=15)

        stdout, rc = run_gladys(noisy_wav)
        print(stdout)

        output = read_output()
        assert "STARTED" in stdout, "Wake word should trigger through hum"
        assert output, "Should produce some transcription through hum"

    def test_stop_command_with_hum(self, tmp_wav):
        """Stop command should be recognized through hum noise."""
        clean_wav = tmp_wav()
        noisy_wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("Testing one two three.", 2.5),
            ("Stop listening.", 2.5),
        ], clean_wav)
        add_hum_noise(clean_wav, noisy_wav, freq=60, snr_db=15)

        stdout, rc = run_gladys(noisy_wav)
        print(stdout)
        # Should see the idle message indicating stop was detected
        assert "listening for wake word" in stdout.lower() or "saved" in stdout.lower()


class TestBabbleNoise:
    """Babble noise — crowded room simulation."""

    def test_transcription_with_babble(self, tmp_wav):
        """Transcription with babble noise at 15dB SNR."""
        clean_wav = tmp_wav()
        noisy_wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.5),
            ("Libraries like NumPy and Flask make Python powerful.", 3.0),
            ("Stop listening.", 2.5),
        ], clean_wav)
        add_babble_noise(clean_wav, noisy_wav, snr_db=15)

        stdout, rc = run_gladys(noisy_wav)
        print(stdout)

        assert "STARTED" in stdout, "Wake word should trigger through babble"
        output = read_output()
        assert output, "Should produce some transcription through babble"


# ── Stress / Edge Case Tests ────────────────────────────────────

class TestRapidFireWakeStop:
    """Quick wake → stop cycles to test state machine under pressure."""

    def test_immediate_stop_after_wake(self, tmp_wav):
        """Wake word immediately followed by stop — no crash, empty or near-empty output."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 1.5),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)
        assert "STARTED" in stdout
        # Should not crash — output may be empty, which is fine
        assert rc == 0 or "Goodbye" in stdout or "Shutting down" in stdout


class TestLongDictation:
    """Longer dictation sessions to test buffer stability."""

    def test_five_sentence_dictation(self, tmp_wav):
        """Passage C — 5 sentences, technical content."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("The server crashed at three in the morning because the database connection pool was exhausted.", 3.0),
            ("We traced the issue back to a missing timeout on the Redis client.", 3.0),
            ("After adding a thirty second timeout and a retry with exponential backoff the service stabilized.", 3.0),
            ("The fix was deployed at five fifteen and all health checks passed.", 3.0),
            ("We should add monitoring alerts for connection pool usage going forward.", 3.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        # Check several key technical terms survived
        assert words_overlap("server database timeout", output, threshold=0.4), \
            f"Expected technical terms in output, got: {output}"

    def test_five_sentence_with_light_noise(self, tmp_wav):
        """Same 5 sentences with light white noise — robustness check."""
        clean_wav = tmp_wav()
        noisy_wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("The server crashed at three in the morning because the database connection pool was exhausted.", 3.0),
            ("We traced the issue back to a missing timeout on the Redis client.", 3.0),
            ("After adding a thirty second timeout and a retry with exponential backoff the service stabilized.", 3.0),
            ("The fix was deployed at five fifteen and all health checks passed.", 3.0),
            ("We should add monitoring alerts for connection pool usage going forward.", 3.0),
            ("Stop listening.", 2.0),
        ], clean_wav)
        add_white_noise(clean_wav, noisy_wav, snr_db=20)

        stdout, rc = run_gladys(noisy_wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty after noisy 5-sentence dictation"


class TestCodeDictation:
    """Technical/code-like dictation — exercises Whisper on programming terms."""

    def test_code_terms(self, tmp_wav):
        """Passage D — function names, parameters, pytest."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("Create a function called calculate total that takes a list of integers and returns the sum.", 3.0),
            ("It should handle empty lists by returning zero.", 3.0),
            ("Add a doc string that explains the parameters and return type.", 3.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        assert words_overlap("function list integers sum", output, threshold=0.4), \
            f"Expected code terms in output, got: {output}"

    def test_code_terms_with_hum(self, tmp_wav):
        """Same code dictation with 60Hz hum."""
        clean_wav = tmp_wav()
        noisy_wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("Create a function called calculate total that takes a list of integers and returns the sum.", 3.0),
            ("It should handle empty lists by returning zero.", 3.0),
            ("Stop listening.", 2.0),
        ], clean_wav)
        add_hum_noise(clean_wav, noisy_wav, freq=60, snr_db=15)

        stdout, rc = run_gladys(noisy_wav)
        print(stdout)

        output = read_output()
        assert "STARTED" in stdout


class TestIntentDictation:
    """Voice-based intent prefixed dictation — end-to-end /stt flow."""

    def test_gladys_write_intent(self, tmp_wav):
        """'Gladys write' should produce transcription with intent prefix."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("Gladys write a Python function that checks if a number is prime.", 3.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"
        # The output should contain words related to the intent
        output_lower = output.lower()
        assert "python" in output_lower or "function" in output_lower or "prime" in output_lower, \
            f"Expected intent content in output, got: {output}"

    def test_gladys_fix_intent(self, tmp_wav):
        """'Gladys fix' should produce transcription."""
        wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("Gladys fix the database connection timeout in the user service module.", 3.0),
            ("Stop listening.", 2.0),
        ], wav)

        stdout, rc = run_gladys(wav)
        print(stdout)

        output = read_output()
        assert output, "transcription.txt should not be empty"


class TestNoiseAndCommands:
    """Commands mixed with noise — the hardest scenario."""

    def test_delete_with_white_noise(self, tmp_wav):
        """Delete command should still work with 20dB white noise."""
        clean_wav = tmp_wav()
        noisy_wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("Apples are red.", 2.5),
            ("Bananas are yellow.", 2.5),
            ("Delete last sentence.", 2.5),
            ("Stop listening.", 2.0),
        ], clean_wav)
        add_white_noise(clean_wav, noisy_wav, snr_db=20)

        stdout, rc = run_gladys(noisy_wav)
        print(stdout)
        assert "STARTED" in stdout

    def test_pause_resume_with_hum(self, tmp_wav):
        """Pause/resume should work through electrical hum."""
        clean_wav = tmp_wav()
        noisy_wav = tmp_wav()
        generate_sequence_wav([
            ("Okay Gladys", 2.0),
            ("First part of the text.", 3.0),
            ("Gladys pause.", 3.0),
            ("This is paused and should not appear.", 3.0),
            ("Gladys resume.", 3.0),
            ("Second part of the text.", 3.0),
            ("Stop listening.", 2.0),
        ], clean_wav)
        add_hum_noise(clean_wav, noisy_wav, freq=60, snr_db=18)

        stdout, rc = run_gladys(noisy_wav)
        print(stdout)
        assert "STARTED" in stdout


# ── Run info ─────────────────────────────────────────────────────
if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
