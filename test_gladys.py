"""Unit tests for Gladys logic functions.

Run with: pytest test_gladys.py -v
"""
import pytest
import os
import re
import tempfile

# Import the functions under test
from t2s import (
    split_commands,
    process_commands,
    parse_scratch_count,
    apply_voice_punctuation,
    normalize_text,
    process_keyboard_event,
    drain_keyboard_queue,
    setup_logging,
    load_config,
    apply_config,
    append_history,
    parse_intent,
    clear_transcription_file,
    INTENT_KEYWORDS,
    _deep_merge,
    DEFAULTS,
    _fuzzy_command_recovery,
    _apply_deterministic_corrections,
    COMMAND_WORD_VARIANTS,
    PHRASE_VARIANTS,
    COMMAND_PHRASES,
)

# Initialize logging so the global `log` is set for all tests
setup_logging(False)


# ── Helpers ───────────────────────────────────────────────────────
def normalize(text):
    """Apply the same normalization the main loop does before split_commands."""
    text_clean = re.sub(r"[^\w\s]", "", text.lower())
    text_clean = normalize_text(text_clean)
    return text_clean


def make_buffer(*sentences):
    """Create a buffer + empty undo stack for testing."""
    return list(sentences), []


# ── parse_scratch_count ──────────────────────────────────────────
class TestParseScratchCount:
    def test_digit(self):
        assert parse_scratch_count("2 sentences") == 2

    def test_word_one(self):
        assert parse_scratch_count("one sentence") == 1

    def test_word_three(self):
        assert parse_scratch_count("three sentences") == 3

    def test_word_five(self):
        assert parse_scratch_count("five sentences") == 5

    def test_no_number_defaults_to_one(self):
        assert parse_scratch_count("sentence") == 1

    def test_empty_string(self):
        assert parse_scratch_count("") == 1

    def test_large_number(self):
        assert parse_scratch_count("10 sentences") == 10


# ── apply_voice_punctuation ──────────────────────────────────────
class TestApplyVoicePunctuation:
    def test_new_line(self):
        assert apply_voice_punctuation("hello new line world") == "hello \n world"

    def test_new_paragraph(self):
        assert apply_voice_punctuation("intro new paragraph body") == "intro \n\n body"

    def test_newline_oneword(self):
        """Whisper sometimes outputs 'newline' as one word."""
        assert apply_voice_punctuation("hello newline world") == "hello \n world"

    def test_newparagraph_oneword(self):
        assert apply_voice_punctuation("intro newparagraph body") == "intro \n\n body"

    def test_multiple_new_lines(self):
        result = apply_voice_punctuation("a new line b new line c")
        assert result == "a \n b \n c"

    def test_no_punctuation_passthrough(self):
        text = "just normal text here"
        assert apply_voice_punctuation(text) == text

    def test_new_paragraph_before_new_line(self):
        """new paragraph should not partially match as new line."""
        result = apply_voice_punctuation("a new paragraph b")
        assert result == "a \n\n b"
        assert "\n\n" in result

    def test_period(self):
        assert apply_voice_punctuation("end of sentence period") == "end of sentence ."

    def test_comma(self):
        assert apply_voice_punctuation("first comma second") == "first , second"

    def test_question_mark(self):
        assert apply_voice_punctuation("is it question mark") == "is it ?"

    def test_question_mark_one_word(self):
        assert apply_voice_punctuation("is it questionmark") == "is it ?"

    def test_exclamation_point(self):
        assert apply_voice_punctuation("wow exclamation point") == "wow !"

    def test_exclamation_mark(self):
        assert apply_voice_punctuation("wow exclamation mark") == "wow !"

    def test_colon(self):
        assert apply_voice_punctuation("note colon details") == "note : details"

    def test_semicolon(self):
        assert apply_voice_punctuation("first semicolon second") == "first ; second"

    def test_dash(self):
        assert apply_voice_punctuation("long dash pause") == "long - pause"

    def test_hyphen(self):
        assert apply_voice_punctuation("well hyphen known") == "well - known"

    def test_ellipsis(self):
        assert apply_voice_punctuation("and then ellipsis") == "and then ..."

    def test_open_paren(self):
        assert apply_voice_punctuation("see open paren note") == "see ( note"

    def test_close_paren(self):
        assert apply_voice_punctuation("note close paren done") == "note ) done"

    def test_open_parenthesis(self):
        assert apply_voice_punctuation("see open parenthesis note") == "see ( note"

    def test_close_parenthesis(self):
        assert apply_voice_punctuation("note close parenthesis done") == "note ) done"

    def test_open_bracket(self):
        assert apply_voice_punctuation("index open bracket zero") == "index [ zero"

    def test_close_bracket(self):
        assert apply_voice_punctuation("zero close bracket end") == "zero ] end"

    def test_open_quote(self):
        assert apply_voice_punctuation('say open quote hello') == 'say " hello'

    def test_close_quote(self):
        assert apply_voice_punctuation('hello close quote done') == 'hello " done'

    def test_end_quote(self):
        assert apply_voice_punctuation('hello end quote done') == 'hello " done'

    def test_multiple_punctuation(self):
        result = apply_voice_punctuation("hello comma world period")
        assert result == "hello , world ."

    def test_mixed_formatting_and_punctuation(self):
        result = apply_voice_punctuation("first line period new line second line")
        assert result == "first line . \n second line"


# ── split_commands ───────────────────────────────────────────────
class TestSplitCommands:
    def test_plain_text(self):
        segs = split_commands("hello world")
        assert segs == [("text", "hello world")]

    def test_stop_only(self):
        segs = split_commands("stop listening")
        assert segs == [("stop", "")]

    def test_text_then_stop(self):
        segs = split_commands("some text stop listening")
        assert segs == [("text", "some text"), ("stop", "")]

    def test_delete_last_with_number(self):
        segs = split_commands("delete last two sentences")
        assert len(segs) == 1
        assert segs[0][0] == "scratch_last"
        assert "two sentences" in segs[0][1]

    def test_delete_last_one_sentence(self):
        segs = split_commands("delete last sentence")
        assert len(segs) == 1
        assert segs[0][0] == "scratch_last"

    def test_delete_all(self):
        segs = split_commands("delete all")
        assert segs == [("scratch_all", "")]

    def test_undo(self):
        segs = split_commands("gladys undo")
        assert segs == [("undo", "")]

    def test_pause(self):
        segs = split_commands("gladys pause")
        assert segs == [("pause", "")]

    def test_resume(self):
        segs = split_commands("gladys resume")
        assert segs == [("resume", "")]

    def test_readback(self):
        segs = split_commands("gladys read back")
        assert segs == [("readback", "")]

    def test_text_command_text(self):
        """Interleaved text and command."""
        segs = split_commands("hello world delete last one sentence more text here")
        assert segs[0] == ("text", "hello world")
        assert segs[1][0] == "scratch_last"
        assert segs[2] == ("text", "more text here")

    def test_multiple_commands(self):
        segs = split_commands("delete all gladys undo")
        assert segs == [("scratch_all", ""), ("undo", "")]

    def test_empty_string(self):
        segs = split_commands("")
        assert segs == []


# ── process_commands ─────────────────────────────────────────────
class TestProcessCommands:
    def test_text_adds_to_buffer(self):
        buf, undo = make_buffer()
        signal = process_commands([("text", "hello world")], buf, undo)
        assert signal is None
        assert buf == ["hello world"]

    def test_text_splits_on_double_space(self):
        buf, undo = make_buffer()
        process_commands([("text", "sentence one  sentence two  sentence three")], buf, undo)
        assert buf == ["sentence one", "sentence two", "sentence three"]

    def test_stop_returns_signal(self):
        buf, undo = make_buffer("a", "b")
        signal = process_commands([("stop", "")], buf, undo)
        assert signal == "stop"

    def test_pause_returns_signal(self):
        buf, undo = make_buffer("a")
        signal = process_commands([("pause", "")], buf, undo)
        assert signal == "pause"

    def test_readback_returns_signal(self):
        buf, undo = make_buffer("a")
        signal = process_commands([("readback", "")], buf, undo)
        assert signal == "readback"

    def test_scratch_last_one(self):
        buf, undo = make_buffer("a", "b", "c")
        process_commands([("scratch_last", "one sentence")], buf, undo)
        assert buf == ["a", "b"]
        assert len(undo) == 1

    def test_scratch_last_two(self):
        buf, undo = make_buffer("a", "b", "c")
        process_commands([("scratch_last", "two sentences")], buf, undo)
        assert buf == ["a"]

    def test_scratch_last_more_than_buffer(self):
        buf, undo = make_buffer("a", "b")
        process_commands([("scratch_last", "five sentences")], buf, undo)
        assert buf == []

    def test_scratch_all(self):
        buf, undo = make_buffer("a", "b", "c")
        process_commands([("scratch_all", "")], buf, undo)
        assert buf == []
        assert len(undo) == 1

    def test_undo_after_scratch_last(self):
        buf, undo = make_buffer("a", "b", "c")
        process_commands([("scratch_last", "one sentence")], buf, undo)
        assert buf == ["a", "b"]
        process_commands([("undo", "")], buf, undo)
        assert buf == ["a", "b", "c"]

    def test_undo_after_scratch_all(self):
        buf, undo = make_buffer("a", "b", "c")
        process_commands([("scratch_all", "")], buf, undo)
        assert buf == []
        process_commands([("undo", "")], buf, undo)
        assert buf == ["a", "b", "c"]

    def test_undo_empty_stack(self):
        buf, undo = make_buffer("a")
        process_commands([("undo", "")], buf, undo)
        assert buf == ["a"]  # unchanged

    def test_scratch_empty_buffer(self):
        buf, undo = make_buffer()
        process_commands([("scratch_last", "one sentence")], buf, undo)
        assert buf == []
        assert len(undo) == 0  # nothing was removed, so nothing pushed

    def test_text_then_scratch(self):
        """Interleaved: add text then scratch it."""
        buf, undo = make_buffer()
        segments = [
            ("text", "sentence one  sentence two  sentence three"),
            ("scratch_last", "one sentence"),
        ]
        process_commands(segments, buf, undo)
        assert buf == ["sentence one", "sentence two"]

    def test_multiple_undo_pops(self):
        """Multiple scratch + undo operations."""
        buf, undo = make_buffer("a", "b", "c", "d")
        process_commands([("scratch_last", "one sentence")], buf, undo)
        assert buf == ["a", "b", "c"]
        process_commands([("scratch_last", "two sentences")], buf, undo)
        assert buf == ["a"]
        # Undo the last scratch (2 sentences)
        process_commands([("undo", "")], buf, undo)
        assert buf == ["a", "b", "c"]
        # Undo the first scratch (1 sentence)
        process_commands([("undo", "")], buf, undo)
        assert buf == ["a", "b", "c", "d"]

    def test_stop_stops_processing_remaining(self):
        """After stop signal, remaining segments are not processed."""
        buf, undo = make_buffer("a", "b")
        signal = process_commands([("stop", ""), ("text", "should not appear")], buf, undo)
        assert signal == "stop"
        assert "should not appear" not in buf

    def test_voice_punctuation_applied(self):
        """Voice punctuation is applied to text before buffering."""
        buf, undo = make_buffer()
        process_commands([("text", "hello new line world")], buf, undo)
        # "hello \n world" should be in the buffer as a single entry
        assert any("\n" in s for s in buf)


# ── Normalization regex ──────────────────────────────────────────
class TestNormalization:
    def test_glad_is(self):
        assert "gladys" in normalize("Glad is, pause.")

    def test_glad_i(self):
        assert "gladys" in normalize("Glad I pause")

    def test_glad_this(self):
        assert "gladys" in normalize("Glad this, read back.")

    def test_glad_it_was(self):
        assert "gladys" in normalize("Glad it was, undo.")

    def test_glad_its(self):
        assert "gladys" in normalize("Glad its pause")

    def test_haas_to_pause(self):
        """Whisper sometimes outputs 'haas' for 'pause'."""
        result = normalize("Gladys haas")
        assert "pause" in result

    def test_okay_gladys_passthrough(self):
        result = normalize("Okay Gladys")
        assert "okay gladys" in result

    def test_rain_back_to_read_back(self):
        """Whisper sometimes outputs 'rain back' for 'read back'."""
        result = normalize("Gladys rain back")
        assert "read back" in result

    def test_punctuation_stripped(self):
        result = normalize("Hello, world! Okay Gladys.")
        assert result == "hello world okay gladys"


# ── normalize_text (expanded heuristics) ────────────────────────
class TestNormalizeText:
    """Tests for the normalize_text() function with expanded misrecognition heuristics."""

    def test_glad_is_to_gladys(self):
        assert "gladys" in normalize_text("glad is undo")

    def test_glad_i_to_gladys(self):
        assert "gladys" in normalize_text("glad i pause")

    def test_paws_to_pause(self):
        assert "pause" in normalize_text("gladys paws")

    def test_haas_to_pause(self):
        assert "pause" in normalize_text("gladys haas")

    def test_poss_to_pause(self):
        assert "pause" in normalize_text("gladys poss")

    def test_rain_back_to_read_back(self):
        assert "read back" in normalize_text("gladys rain back")

    def test_re_zoom_to_resume(self):
        assert "resume" in normalize_text("gladys re zoom")

    def test_un_do_to_undo(self):
        assert "gladys undo" in normalize_text("gladys un do")

    def test_the_lead_to_delete(self):
        assert "delete" in normalize_text("the lead last sentence")

    def test_de_leet_to_delete(self):
        assert "delete" in normalize_text("de leet all")

    def test_the_leet_to_delete(self):
        assert "delete" in normalize_text("the leet last two sentences")

    def test_stop_lessening_to_stop_listening(self):
        assert "stop listening" in normalize_text("stop lessening")

    def test_stop_listing_to_stop_listening(self):
        assert "stop listening" in normalize_text("stop listing")

    def test_ok_gladys_to_okay_gladys(self):
        assert "okay gladys" in normalize_text("ok gladys")

    def test_gladys_can_continue_to_gladys_continue(self):
        assert "gladys continue" in normalize_text("gladys can continue")

    def test_phantom_thank_you_stripped(self):
        """Whisper hallucinates 'thank you' during silence — should be stripped."""
        result = normalize_text("hello thank you thank you")
        assert "thank" not in result
        assert "hello" in result

    def test_phantom_thanks_stripped(self):
        result = normalize_text("hello world thanks thanks thanks")
        assert "thanks" not in result
        assert "hello world" in result

    def test_trailing_bye_stripped(self):
        result = normalize_text("some real text bye")
        assert "bye" not in result
        assert "some real text" in result

    def test_normal_text_unchanged(self):
        """Text with no misrecognitions should pass through unchanged."""
        text = "python is a popular programming language"
        assert normalize_text(text) == text

    def test_multiple_corrections_combined(self):
        """Multiple misrecognitions in one utterance."""
        result = normalize_text("glad is un do")
        assert "gladys" in result
        assert "undo" in result

    def test_ok_gladys_can_continue(self):
        """Chain: ok→okay + can continue→continue."""
        result = normalize_text("gladys can continue")
        assert "gladys continue" in result

    def test_empty_string(self):
        assert normalize_text("") == ""

    def test_whitespace_only(self):
        assert normalize_text("   ") == ""


# ── Table-driven variant coverage ────────────────────────────────
class TestDeterministicVariantTable:
    """Every entry in COMMAND_WORD_VARIANTS and PHRASE_VARIANTS produces the target."""

    def test_all_word_variants_produce_target(self):
        """Each listed word variant should be replaced by its target."""
        for target, variants in COMMAND_WORD_VARIANTS.items():
            for variant in variants:
                result = _apply_deterministic_corrections(variant)
                assert target in result, \
                    f"Variant {variant!r} should produce {target!r}, got {result!r}"

    def test_all_phrase_variants_produce_target(self):
        """Each listed phrase variant should be replaced by its target."""
        for target, variants in PHRASE_VARIANTS.items():
            for variant in variants:
                result = _apply_deterministic_corrections(variant)
                assert target in result, \
                    f"Variant {variant!r} should produce {target!r}, got {result!r}"

    def test_word_variants_in_context(self):
        """Word variants should be corrected even with surrounding text."""
        result = _apply_deterministic_corrections("some text glad is more text")
        assert "gladys" in result
        result2 = _apply_deterministic_corrections("hello paws world")
        assert "pause" in result2

    def test_phrase_variants_in_context(self):
        """Phrase variants should be corrected within longer text."""
        result = _apply_deterministic_corrections("text before stop lessening text after")
        assert "stop listening" in result


# ── Fuzzy command recovery ───────────────────────────────────────
class TestFuzzyCommandRecovery:
    """Tests for _fuzzy_command_recovery() catching novel misrecognitions."""

    # -- Novel misrecognitions the fuzzy matcher should catch --

    def test_glad_iss_pause(self):
        """Extra 's' in 'gladys'."""
        assert "gladys pause" in _fuzzy_command_recovery("glad iss pause")

    def test_gladis_undo(self):
        """Missing space in 'glad is' → fused as 'gladis'."""
        assert "gladys undo" in _fuzzy_command_recovery("gladis undo")

    def test_gledys_resume(self):
        """Vowel substitution in 'gladys'."""
        assert "gladys resume" in _fuzzy_command_recovery("gledys resume")

    def test_delet_all(self):
        """Truncated 'delete'."""
        assert "delete all" in _fuzzy_command_recovery("delet all")

    def test_gladys_pawse(self):
        """Extra letter in 'pause'."""
        assert "gladys pause" in _fuzzy_command_recovery("gladys pawse")

    def test_gladys_re_zume(self):
        """Garbled 'resume'."""
        assert "gladys resume" in _fuzzy_command_recovery("gladys re zume")

    def test_gladys_reed_back(self):
        """'read' misheard as 'reed'."""
        assert "gladys read back" in _fuzzy_command_recovery("gladys reed back")

    def test_okey_gladys(self):
        """Misspelled 'okay'."""
        assert "okay gladys" in _fuzzy_command_recovery("okey gladys")

    def test_gladys_undoo(self):
        """Extra letter in 'undo'."""
        assert "gladys undo" in _fuzzy_command_recovery("gladys undoo")

    def test_stopp_listening(self):
        """Doubled consonant in 'stop'."""
        assert "stop listening" in _fuzzy_command_recovery("stopp listening")

    def test_gladys_pauze(self):
        """'s' → 'z' in 'pause'."""
        assert "gladys pause" in _fuzzy_command_recovery("gladys pauze")

    def test_deleet_last(self):
        """Doubled vowel in 'delete'."""
        assert "delete last" in _fuzzy_command_recovery("deleet last")

    def test_gladys_continu(self):
        """Truncated 'continue'."""
        assert "gladys continue" in _fuzzy_command_recovery("gladys continu")

    def test_okei_gladys(self):
        """Alternate vowel in 'okay'."""
        assert "okay gladys" in _fuzzy_command_recovery("okei gladys")

    def test_stap_listening(self):
        """Vowel substitution in 'stop'."""
        assert "stop listening" in _fuzzy_command_recovery("stap listening")

    # -- Fuzzy with surrounding text --

    def test_fuzzy_with_text_before(self):
        """Fuzzy match with dictation text before the command."""
        result = _fuzzy_command_recovery("some dictated text gladys pawse")
        assert "gladys pause" in result
        assert "some dictated text" in result

    def test_fuzzy_with_text_after(self):
        """Fuzzy match with dictation text after the command."""
        result = _fuzzy_command_recovery("gladys pawse more text here")
        assert "gladys pause" in result

    def test_fuzzy_with_text_both_sides(self):
        """Fuzzy match with text on both sides."""
        result = _fuzzy_command_recovery("before gladis pause after")
        assert "gladys pause" in result
        assert "before" in result
        assert "after" in result

    # -- Quick exit: already-correct commands skip fuzzy --

    def test_exact_command_skips_fuzzy(self):
        """Text with an exact command phrase should pass through unchanged."""
        text = "some text gladys pause more text"
        assert _fuzzy_command_recovery(text) == text

    def test_exact_stop_listening_unchanged(self):
        text = "stop listening"
        assert _fuzzy_command_recovery(text) == text

    # -- Edge cases --

    def test_empty_string(self):
        assert _fuzzy_command_recovery("") == ""

    def test_no_command_unchanged(self):
        """Normal text with no resemblance to commands passes through."""
        text = "python is a popular programming language"
        assert _fuzzy_command_recovery(text) == text

    def test_short_text_unchanged(self):
        """Very short non-command text passes through."""
        assert _fuzzy_command_recovery("hi") == "hi"


# ── False positive prevention ────────────────────────────────────
class TestFalsePositivePrevention:
    """Fuzzy matching must NOT introduce false commands into normal text."""

    def test_glad_its_working_no_fuzzy_match(self):
        """'glad its' in normal context should not fuzzy-match a command."""
        # Note: deterministic correction converts 'glad its' → 'gladys' (pre-existing)
        # but fuzzy phase alone should not match
        result = _fuzzy_command_recovery("im glad its working")
        assert result == "im glad its working"

    def test_the_lead_singer_no_fuzzy_match(self):
        """'the lead' in normal context should not fuzzy-match 'delete'."""
        result = _fuzzy_command_recovery("the lead singer was great")
        assert result == "the lead singer was great"

    def test_can_continue_no_fuzzy_match(self):
        """'can continue' without 'gladys' should not match."""
        result = _fuzzy_command_recovery("he can continue working on it")
        assert result == "he can continue working on it"

    def test_pause_standalone_no_fuzzy_match(self):
        """'pause' in normal context should not match 'gladys pause'."""
        result = _fuzzy_command_recovery("we need to pause and think")
        assert result == "we need to pause and think"

    def test_long_normal_text_unchanged(self):
        """Long dictation text should pass through without any fuzzy matches."""
        text = "the server crashed at three in the morning because the database connection pool was exhausted"
        result = _fuzzy_command_recovery(text)
        assert result == text

    def test_similar_words_no_false_match(self):
        """Words phonetically near command words in normal prose stay unchanged."""
        text = "the gladiator deleted the listing from the ledger"
        result = _fuzzy_command_recovery(text)
        assert result == text

    def test_walked_the_dog_unchanged(self):
        result = _fuzzy_command_recovery("i walked the dog today")
        assert result == "i walked the dog today"

    def test_resume_in_job_context(self):
        """'resume' as a noun (CV) should not match 'gladys resume'."""
        result = _fuzzy_command_recovery("please send me your resume")
        assert result == "please send me your resume"

    def test_undo_in_normal_context(self):
        """'undo' as a normal word should not match 'gladys undo'."""
        result = _fuzzy_command_recovery("you cannot undo the changes")
        assert result == "you cannot undo the changes"

    def test_delete_in_normal_context(self):
        """'delete' as a normal word should not match 'delete all/last'."""
        result = _fuzzy_command_recovery("please delete the file")
        assert result == "please delete the file"


# ── Full normalize_text pipeline with fuzzy ──────────────────────
class TestNormalizeTextFuzzy:
    """Test normalize_text() end-to-end with novel misrecognitions (Phase A + B)."""

    def test_novel_gladys_through_full_pipeline(self):
        """Novel 'gladys' variant caught by fuzzy after deterministic misses."""
        assert "gladys pause" in normalize_text("gledys pause")

    def test_novel_delete_through_full_pipeline(self):
        assert "delete all" in normalize_text("delet all")

    def test_novel_stop_through_full_pipeline(self):
        assert "stop listening" in normalize_text("stopp listening")

    def test_deterministic_still_works(self):
        """Known variants still handled by deterministic fast path."""
        assert "gladys" in normalize_text("glad is undo")
        assert "pause" in normalize_text("gladys haas")
        assert "stop listening" in normalize_text("stop lessening")

    def test_novel_variant_with_phantom_cleanup(self):
        """Fuzzy correction + phantom stripping in same text."""
        result = normalize_text("gledys pause thank you thank you")
        assert "gladys pause" in result
        assert "thank" not in result

    def test_normal_text_survives_full_pipeline(self):
        text = "python is a popular programming language"
        assert normalize_text(text) == text

    def test_multiple_novel_variants_best_match_wins(self):
        """When text could match multiple commands, best score wins."""
        result = normalize_text("gladys pawse")
        assert "gladys pause" in result


# ── End-to-end command flow ──────────────────────────────────────
class TestCommandFlows:
    """Test realistic sequences mimicking actual voice input."""

    def test_dictate_three_sentences_delete_last_undo(self):
        """Phase 3 smoke test sequence."""
        buf, undo = make_buffer()

        # Dictate 3 sentences (Whisper double-space separated)
        text = normalize("Python is popular.  Many developers prefer it.  Libraries make it powerful.")
        segs = split_commands(text)
        process_commands(segs, buf, undo)
        assert len(buf) == 3

        # Delete last one
        segs = split_commands(normalize("Gladys delete last one sentence"))
        # After normalization "Gladys" stays, but we need "gladys delete last..."
        # Actually split_commands doesn't look for "gladys" prefix on delete
        segs = split_commands("delete last one sentence")
        process_commands(segs, buf, undo)
        assert len(buf) == 2

        # Undo
        segs = split_commands("gladys undo")
        process_commands(segs, buf, undo)
        assert len(buf) == 3

    def test_dictate_delete_all_undo(self):
        buf, undo = make_buffer()

        text = "sentence one  sentence two  sentence three"
        process_commands(split_commands(text), buf, undo)
        assert len(buf) == 3

        process_commands(split_commands("delete all"), buf, undo)
        assert len(buf) == 0

        process_commands(split_commands("gladys undo"), buf, undo)
        assert len(buf) == 3

    def test_embedded_command_in_speech(self):
        """User says text with a command embedded mid-sentence."""
        buf, undo = make_buffer()
        text = "first sentence  second sentence delete last one sentence third sentence"
        process_commands(split_commands(text), buf, undo)
        # first + second added, last deleted (second), then third added
        assert buf == ["first sentence", "third sentence"]


# ── process_keyboard_event ──────────────────────────────────────
class TestProcessKeyboardEvent:
    """Phase 8: keyboard shortcut event processing."""

    # -- toggle (Ctrl+Space) --
    def test_toggle_idle_starts(self):
        buf, undo = make_buffer()
        signal, msg = process_keyboard_event("toggle", "idle", buf, undo)
        assert signal == "start"
        assert msg is not None

    def test_toggle_transcribing_stops(self):
        buf, undo = make_buffer("a", "b")
        signal, msg = process_keyboard_event("toggle", "transcribing", buf, undo)
        assert signal == "stop"

    def test_toggle_paused_stops(self):
        buf, undo = make_buffer("a")
        signal, msg = process_keyboard_event("toggle", "paused", buf, undo)
        assert signal == "stop"

    # -- undo (Ctrl+Z) --
    def test_undo_transcribing_restores(self):
        buf, undo = make_buffer("a", "b")
        process_commands([("scratch_last", "one sentence")], buf, undo)
        assert buf == ["a"]
        signal, msg = process_keyboard_event("undo", "transcribing", buf, undo)
        assert signal == "undo_done"
        assert buf == ["a", "b"]

    def test_undo_paused_restores(self):
        buf, undo = make_buffer("a", "b", "c")
        process_commands([("scratch_last", "two sentences")], buf, undo)
        assert buf == ["a"]
        signal, msg = process_keyboard_event("undo", "paused", buf, undo)
        assert signal == "undo_done"
        assert buf == ["a", "b", "c"]

    def test_undo_empty_stack(self):
        buf, undo = make_buffer("a")
        signal, msg = process_keyboard_event("undo", "transcribing", buf, undo)
        assert signal is None
        assert "nothing to undo" in msg.lower()

    def test_undo_idle_ignored(self):
        buf, undo = make_buffer("a")
        signal, msg = process_keyboard_event("undo", "idle", buf, undo)
        assert signal is None
        assert msg is None

    # -- scratch_one (Ctrl+Backspace) --
    def test_scratch_one_transcribing(self):
        buf, undo = make_buffer("a", "b", "c")
        signal, msg = process_keyboard_event("scratch_one", "transcribing", buf, undo)
        assert signal == "scratch_done"
        assert buf == ["a", "b"]
        assert len(undo) == 1

    def test_scratch_one_paused(self):
        buf, undo = make_buffer("x", "y")
        signal, msg = process_keyboard_event("scratch_one", "paused", buf, undo)
        assert signal == "scratch_done"
        assert buf == ["x"]

    def test_scratch_one_empty_buffer(self):
        buf, undo = make_buffer()
        signal, msg = process_keyboard_event("scratch_one", "transcribing", buf, undo)
        assert signal is None
        assert "empty" in msg.lower()

    def test_scratch_one_idle_ignored(self):
        buf, undo = make_buffer("a")
        signal, msg = process_keyboard_event("scratch_one", "idle", buf, undo)
        assert signal is None
        assert msg is None

    # -- keyboard scratch + undo combos --
    def test_scratch_one_then_undo(self):
        buf, undo = make_buffer("a", "b", "c")
        process_keyboard_event("scratch_one", "transcribing", buf, undo)
        assert buf == ["a", "b"]
        process_keyboard_event("undo", "transcribing", buf, undo)
        assert buf == ["a", "b", "c"]

    def test_multiple_scratch_then_undo_all(self):
        buf, undo = make_buffer("a", "b", "c")
        process_keyboard_event("scratch_one", "transcribing", buf, undo)
        process_keyboard_event("scratch_one", "transcribing", buf, undo)
        assert buf == ["a"]
        process_keyboard_event("undo", "transcribing", buf, undo)
        assert buf == ["a", "b"]
        process_keyboard_event("undo", "transcribing", buf, undo)
        assert buf == ["a", "b", "c"]

    def test_voice_scratch_then_keyboard_undo(self):
        """Voice delete + keyboard Ctrl+Z undo — cross-mode undo stack."""
        buf, undo = make_buffer("a", "b", "c")
        process_commands([("scratch_last", "one sentence")], buf, undo)
        assert buf == ["a", "b"]
        signal, msg = process_keyboard_event("undo", "transcribing", buf, undo)
        assert signal == "undo_done"
        assert buf == ["a", "b", "c"]

    def test_keyboard_scratch_then_voice_undo(self):
        """Keyboard Ctrl+Backspace + voice undo — cross-mode undo stack."""
        buf, undo = make_buffer("a", "b", "c")
        process_keyboard_event("scratch_one", "transcribing", buf, undo)
        assert buf == ["a", "b"]
        process_commands([("undo", "")], buf, undo)
        assert buf == ["a", "b", "c"]

    # -- unknown / edge cases --
    def test_unknown_event_ignored(self):
        buf, undo = make_buffer()
        signal, msg = process_keyboard_event("unknown", "transcribing", buf, undo)
        assert signal is None

    def test_scratch_single_item_buffer(self):
        buf, undo = make_buffer("only")
        process_keyboard_event("scratch_one", "transcribing", buf, undo)
        assert buf == []
        assert undo == [(["only"], 0)]


# ── drain_keyboard_queue ────────────────────────────────────────
class TestDrainKeyboardQueue:
    """Phase 8: keyboard queue draining."""

    def test_empty_queue(self):
        import queue
        q = queue.Queue()
        assert drain_keyboard_queue(q) == []

    def test_single_event(self):
        import queue
        q = queue.Queue()
        q.put("toggle")
        assert drain_keyboard_queue(q) == ["toggle"]
        assert q.empty()

    def test_multiple_events(self):
        import queue
        q = queue.Queue()
        q.put("toggle")
        q.put("undo")
        q.put("scratch_one")
        events = drain_keyboard_queue(q)
        assert events == ["toggle", "undo", "scratch_one"]
        assert q.empty()

    def test_drain_then_drain_again(self):
        import queue
        q = queue.Queue()
        q.put("toggle")
        drain_keyboard_queue(q)
        assert drain_keyboard_queue(q) == []


# ── _deep_merge ────────────────────────────────────────────────
class TestDeepMerge:
    def test_flat_merge(self):
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        result = _deep_merge(base, override)
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self):
        base = {"x": {"a": 1, "b": 2}, "y": 10}
        override = {"x": {"b": 99}}
        result = _deep_merge(base, override)
        assert result == {"x": {"a": 1, "b": 99}, "y": 10}

    def test_override_replaces_non_dict(self):
        base = {"x": {"a": 1}}
        override = {"x": "flat_value"}
        result = _deep_merge(base, override)
        assert result == {"x": "flat_value"}

    def test_base_unchanged(self):
        base = {"a": {"b": 1}}
        override = {"a": {"b": 2}}
        _deep_merge(base, override)
        assert base == {"a": {"b": 1}}

    def test_empty_override(self):
        base = {"a": 1}
        assert _deep_merge(base, {}) == {"a": 1}

    def test_empty_base(self):
        assert _deep_merge({}, {"a": 1}) == {"a": 1}


# ── load_config ────────────────────────────────────────────────
class TestLoadConfig:
    def test_missing_file_returns_defaults(self):
        cfg = load_config("/nonexistent/path/config.yaml")
        assert cfg == DEFAULTS

    def test_empty_file_returns_defaults(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("")
            path = f.name
        try:
            cfg = load_config(path)
            assert cfg == DEFAULTS
        finally:
            os.unlink(path)

    def test_partial_override(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("whisper:\n  hotword_model: base\n")
            path = f.name
        try:
            cfg = load_config(path)
            assert cfg["whisper"]["hotword_model"] == "base"
            # Other whisper defaults preserved
            assert cfg["whisper"]["transcribe_model"] == "small"
            assert cfg["whisper"]["language"] == "en"
            # Other sections preserved
            assert cfg["audio"]["sample_rate"] == 16000
        finally:
            os.unlink(path)

    def test_custom_hotwords(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write('hotwords:\n  wake: "hey bob"\n')
            path = f.name
        try:
            cfg = load_config(path)
            assert cfg["hotwords"]["wake"] == "hey bob"
            # Other hotwords preserved
            assert cfg["hotwords"]["stop"] == "stop listening"
        finally:
            os.unlink(path)

    def test_full_config_file(self):
        """Load the actual config.yaml from the project."""
        cfg = load_config("config.yaml")
        assert cfg["whisper"]["hotword_model"] == "tiny"
        assert cfg["hotwords"]["wake"] == "okay gladys"
        assert cfg["output"]["file"] == "transcription.txt"
        assert cfg["keyboard"]["toggle"] == "ctrl+space"

    def test_beeps_disabled(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("audio:\n  beeps_enabled: false\n")
            path = f.name
        try:
            cfg = load_config(path)
            assert cfg["audio"]["beeps_enabled"] is False
        finally:
            os.unlink(path)

    def test_custom_keyboard_bindings(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("keyboard:\n  toggle: ctrl+shift+space\n")
            path = f.name
        try:
            cfg = load_config(path)
            assert cfg["keyboard"]["toggle"] == "ctrl+shift+space"
            assert cfg["keyboard"]["undo"] == "ctrl+z"  # default preserved
        finally:
            os.unlink(path)


# ── apply_config ───────────────────────────────────────────────
class TestApplyConfig:
    def test_apply_defaults(self):
        import t2s
        apply_config(DEFAULTS)
        assert t2s.HOT_START == "okay gladys"
        assert t2s.WHISPER_MODEL_HOTWORD == "tiny"
        assert t2s.SILENCE_THRESHOLD == 0.005
        assert t2s.OUTPUT_FILE == "transcription.txt"
        assert t2s.KB_TOGGLE == "ctrl+space"
        assert t2s.BEEPS_ENABLED is True

    def test_apply_custom_config(self):
        import t2s
        cfg = _deep_merge(DEFAULTS, {
            "hotwords": {"wake": "hey bob"},
            "whisper": {"transcribe_model": "medium"},
            "audio": {"silence_threshold": 0.01, "beeps_enabled": False},
            "output": {"file": "output.txt"},
            "keyboard": {"toggle": "ctrl+shift+space"},
        })
        apply_config(cfg)
        assert t2s.HOT_START == "hey bob"
        assert t2s.WHISPER_MODEL_TRANSCRIBE == "medium"
        assert t2s.SILENCE_THRESHOLD == 0.01
        assert t2s.BEEPS_ENABLED is False
        assert t2s.OUTPUT_FILE == "output.txt"
        assert t2s.KB_TOGGLE == "ctrl+shift+space"
        # Restore defaults
        apply_config(DEFAULTS)

    def test_derived_constants_updated(self):
        import t2s
        cfg = _deep_merge(DEFAULTS, {
            "audio": {"sample_rate": 8000, "chunk_duration": 2.0, "frame_duration": 0.05},
        })
        apply_config(cfg)
        assert t2s.SAMPLE_RATE == 8000
        assert t2s.CHUNK_SAMPLES == int(8000 * 2.0)
        assert t2s.FRAME_SAMPLES == int(8000 * 0.05)
        # Restore defaults
        apply_config(DEFAULTS)


# ── append_history (Phase 10) ─────────────────────────────────
class TestAppendHistory:
    """Phase 10: session history — append timestamped entries to history file."""

    def test_appends_entry_with_timestamp(self):
        """Basic: append_history writes a timestamped line."""
        import t2s
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            path = f.name
        try:
            t2s.HISTORY_FILE = path
            t2s.HISTORY_ENABLED = True
            append_history("hello world")
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "[" in content
            assert "]" in content
            assert "hello world" in content
            # Timestamp format: [YYYY-MM-DD HH:MM:SS]
            assert re.search(r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\]", content)
        finally:
            os.unlink(path)
            apply_config(DEFAULTS)

    def test_appends_multiple_entries(self):
        """Multiple calls append multiple lines (not overwrite)."""
        import t2s
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            path = f.name
        try:
            t2s.HISTORY_FILE = path
            t2s.HISTORY_ENABLED = True
            append_history("first session")
            append_history("second session")
            append_history("third session")
            with open(path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            assert len(lines) == 3
            assert "first session" in lines[0]
            assert "second session" in lines[1]
            assert "third session" in lines[2]
        finally:
            os.unlink(path)
            apply_config(DEFAULTS)

    def test_skips_when_disabled(self):
        """No entry written when history_enabled is False."""
        import t2s
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            path = f.name
        try:
            t2s.HISTORY_FILE = path
            t2s.HISTORY_ENABLED = False
            append_history("should not appear")
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            assert content == ""
        finally:
            os.unlink(path)
            apply_config(DEFAULTS)

    def test_skips_empty_text(self):
        """No entry written for empty text."""
        import t2s
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            path = f.name
        try:
            t2s.HISTORY_FILE = path
            t2s.HISTORY_ENABLED = True
            append_history("")
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            assert content == ""
        finally:
            os.unlink(path)
            apply_config(DEFAULTS)

    def test_truncates_long_text(self):
        """Entries longer than 200 chars are truncated with '...'."""
        import t2s
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            path = f.name
        try:
            t2s.HISTORY_FILE = path
            t2s.HISTORY_ENABLED = True
            long_text = "x" * 300
            append_history(long_text)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "..." in content
            # Full 300-char text should NOT appear
            assert long_text not in content
        finally:
            os.unlink(path)
            apply_config(DEFAULTS)

    def test_short_text_no_truncation(self):
        """Entries under 200 chars are not truncated."""
        import t2s
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            path = f.name
        try:
            t2s.HISTORY_FILE = path
            t2s.HISTORY_ENABLED = True
            append_history("short text")
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "short text" in content
            assert "..." not in content
        finally:
            os.unlink(path)
            apply_config(DEFAULTS)

    def test_creates_file_if_missing(self):
        """History file is created on first append if it doesn't exist."""
        import t2s
        path = os.path.join(tempfile.gettempdir(), "gladys_test_history_new.txt")
        if os.path.exists(path):
            os.unlink(path)
        try:
            t2s.HISTORY_FILE = path
            t2s.HISTORY_ENABLED = True
            append_history("first entry")
            assert os.path.exists(path)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "first entry" in content
        finally:
            if os.path.exists(path):
                os.unlink(path)
            apply_config(DEFAULTS)

    def test_config_defaults_include_history(self):
        """DEFAULTS dict includes history settings."""
        assert "history_file" in DEFAULTS["output"]
        assert "history_enabled" in DEFAULTS["output"]
        assert DEFAULTS["output"]["history_file"] == "history.txt"
        assert DEFAULTS["output"]["history_enabled"] is True

    def test_apply_config_sets_history_vars(self):
        """apply_config sets HISTORY_FILE and HISTORY_ENABLED."""
        import t2s
        cfg = _deep_merge(DEFAULTS, {
            "output": {"history_file": "custom_history.txt", "history_enabled": False},
        })
        apply_config(cfg)
        assert t2s.HISTORY_FILE == "custom_history.txt"
        assert t2s.HISTORY_ENABLED is False
        apply_config(DEFAULTS)

    def test_load_config_history_disabled(self):
        """Config file can disable history."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("output:\n  history_enabled: false\n")
            path = f.name
        try:
            cfg = load_config(path)
            assert cfg["output"]["history_enabled"] is False
            # Other output defaults preserved
            assert cfg["output"]["file"] == "transcription.txt"
            assert cfg["output"]["history_file"] == "history.txt"
        finally:
            os.unlink(path)

    def test_load_config_custom_history_file(self):
        """Config file can change history file path."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("output:\n  history_file: my_log.txt\n")
            path = f.name
        try:
            cfg = load_config(path)
            assert cfg["output"]["history_file"] == "my_log.txt"
            assert cfg["output"]["history_enabled"] is True  # default preserved
        finally:
            os.unlink(path)


# ── parse_intent ────────────────────────────────────────────────
class TestParseIntent:
    def test_write_intent(self):
        intent, body = parse_intent("Gladys write a hello world script in Python")
        assert intent == "write"
        assert body == "a hello world script in Python"

    def test_fix_intent(self):
        intent, body = parse_intent("Gladys fix the database connection timeout")
        assert intent == "fix"
        assert "database connection timeout" in body

    def test_refactor_intent(self):
        intent, body = parse_intent("gladys refactor the auth module")
        assert intent == "refactor"
        assert "auth module" in body

    def test_add_intent(self):
        intent, body = parse_intent("Gladys add dark mode support")
        assert intent == "add"
        assert body == "dark mode support"

    def test_remove_intent(self):
        intent, body = parse_intent("Gladys remove the deprecated API endpoint")
        assert intent == "remove"

    def test_update_intent(self):
        intent, body = parse_intent("gladys update the README with new instructions")
        assert intent == "update"

    def test_explain_intent(self):
        intent, body = parse_intent("Gladys explain how the auth middleware works")
        assert intent == "explain"

    def test_find_intent(self):
        intent, body = parse_intent("Gladys find all TODO comments")
        assert intent == "find"

    def test_review_intent(self):
        intent, body = parse_intent("Gladys review this function for bugs")
        assert intent == "review"

    def test_test_intent(self):
        intent, body = parse_intent("Gladys test the login flow")
        assert intent == "test"

    def test_note_intent(self):
        intent, body = parse_intent("Gladys note just some random thoughts here")
        assert intent == "note"
        assert body == "just some random thoughts here"

    def test_remember_intent(self):
        intent, body = parse_intent("Gladys remember the API key is stored in vault")
        assert intent == "remember"

    def test_summarize_intent(self):
        intent, body = parse_intent("Gladys summarize the t2s module")
        assert intent == "summarize"

    def test_commit_intent(self):
        intent, body = parse_intent("Gladys commit add voice punctuation support")
        assert intent == "commit"
        assert body == "add voice punctuation support"

    def test_plan_intent(self):
        intent, body = parse_intent("Gladys plan the migration to async")
        assert intent == "plan"

    def test_general_no_prefix(self):
        """No 'Gladys' prefix → general intent."""
        intent, body = parse_intent("just do the thing already")
        assert intent == "general"
        assert body == "just do the thing already"

    def test_general_unknown_keyword(self):
        """'Gladys' followed by unrecognized keyword → general."""
        intent, body = parse_intent("Gladys dance around the room")
        assert intent == "general"
        assert body == "Gladys dance around the room"

    def test_empty_string(self):
        intent, body = parse_intent("")
        assert intent is None
        assert body == ""

    def test_none_input(self):
        intent, body = parse_intent(None)
        assert intent is None
        assert body == ""

    def test_whitespace_only(self):
        intent, body = parse_intent("   ")
        assert intent is None
        assert body == ""

    def test_case_insensitive_keyword(self):
        """Intent keywords are case-insensitive."""
        intent, body = parse_intent("GLADYS WRITE some code")
        assert intent == "write"

    def test_gladys_alone(self):
        """'Gladys' with no keyword → general."""
        intent, body = parse_intent("Gladys")
        assert intent == "general"
        assert body == "Gladys"

    def test_body_preserves_original_casing(self):
        """The body text should preserve original casing."""
        intent, body = parse_intent("Gladys write a FibonacciCalculator class")
        assert intent == "write"
        assert "FibonacciCalculator" in body

    def test_all_keywords_recognized(self):
        """Every keyword in INTENT_KEYWORDS should be recognized."""
        for kw in INTENT_KEYWORDS:
            intent, body = parse_intent(f"Gladys {kw} something")
            assert intent == kw, f"Keyword '{kw}' not recognized"


# ── clear_transcription_file ─────────────────────────────────────
class TestClearTranscriptionFile:
    def test_clears_existing_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("some transcription text\n")
            path = f.name
        try:
            clear_transcription_file(path)
            with open(path, "r") as f:
                assert f.read() == ""
        finally:
            os.unlink(path)

    def test_clears_file_with_content(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Gladys write a fibonacci function\n")
            path = f.name
        try:
            clear_transcription_file(path)
            with open(path, "r") as f:
                assert f.read() == ""
        finally:
            os.unlink(path)

    def test_nonexistent_file_no_error(self):
        """Clearing a nonexistent file should not raise."""
        clear_transcription_file("/tmp/nonexistent_gladys_test_12345.txt")

    def test_creates_empty_file(self):
        """If file doesn't exist at a valid path, it gets created empty."""
        path = tempfile.mktemp(suffix=".txt")
        try:
            clear_transcription_file(path)
            assert os.path.exists(path)
            with open(path, "r") as f:
                assert f.read() == ""
        finally:
            if os.path.exists(path):
                os.unlink(path)
