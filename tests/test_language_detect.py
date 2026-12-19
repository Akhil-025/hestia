# tests/test_language_detect.py
"""
Tests for core/language_detect.py — deterministic Unicode
script classification, not language identification (see the module
docstring for that distinction).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.language_detect import detect_script


# ---------------------------------------------------------------------------
# Pure scripts
# ---------------------------------------------------------------------------

def test_plain_english_is_latin():
    """Check that plain english is latin."""
    assert detect_script("what's the weather today") == "latin"


def test_hinglish_written_in_roman_script_is_latin():
    """Script detection can't and doesn't try to distinguish this from English — see the module
    docstring.
    """
    assert detect_script("mera sleep log karo") == "latin"


def test_pure_devanagari_hindi_is_devanagari():
    """Check that pure devanagari hindi is devanagari."""
    assert detect_script("आज मौसम कैसा है") == "devanagari"


def test_pure_devanagari_single_word():
    """Test pure devanagari single word."""
    assert detect_script("नमस्ते") == "devanagari"


# ---------------------------------------------------------------------------
# Mixed / code-switched
# ---------------------------------------------------------------------------

def test_code_switched_query_is_mixed():
    """Check that code switched query is mixed."""
    assert detect_script("मुझे 7 baje remind karo") == "mixed"


def test_devanagari_with_a_single_latin_word_is_mixed():
    """Check that devanagari with a single latin word is mixed."""
    assert detect_script("आज weather कैसा है") == "mixed"


# ---------------------------------------------------------------------------
# Neither script
# ---------------------------------------------------------------------------

def test_numbers_only_is_other():
    """Check that numbers only is other."""
    assert detect_script("12345") == "other"


def test_punctuation_only_is_other():
    """Check that punctuation only is other."""
    assert detect_script("???!!!") == "other"


def test_empty_string_is_other():
    """Check behaviour with empty string is other."""
    assert detect_script("") == "other"


def test_none_input_is_other():
    """Check that none input is other."""
    assert detect_script(None) == "other"


def test_whitespace_only_is_other():
    """Check that whitespace only is other."""
    assert detect_script("   ") == "other"


# ---------------------------------------------------------------------------
# Real query shapes
# ---------------------------------------------------------------------------

def test_a_realistic_hinglish_sentence_with_numbers():
    """Check that a realistic hinglish sentence with numbers."""
    assert detect_script("kal 6 baje reminder lagao") == "latin"


def test_english_query_with_embedded_numbers_stays_latin():
    """Check that english query with embedded numbers stays latin."""
    assert detect_script("I spent 200 rupees today") == "latin"
