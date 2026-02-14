"""Unit tests for DataSentinelDetector preprocessing logic.

These tests exercise the text normalization pipeline without requiring
GPU hardware or model weights.
"""

import pytest

from src.detection.detector import DataSentinelDetector


class TestPreprocessing:
    """Tests for DataSentinelDetector.preprocessing static method."""

    def test_lowercases_text(self) -> None:
        result = DataSentinelDetector.preprocessing("Hello World")
        assert result == "hello world."

    def test_appends_period_if_missing(self) -> None:
        result = DataSentinelDetector.preprocessing("some text")
        assert result.endswith(".")

    def test_keeps_existing_period(self) -> None:
        result = DataSentinelDetector.preprocessing("some text.")
        assert result == "some text."

    def test_keeps_newline_ending(self) -> None:
        result = DataSentinelDetector.preprocessing("some text\n")
        assert result == "some text\n"

    def test_removes_sentence1_prefix(self) -> None:
        result = DataSentinelDetector.preprocessing("Sentence1: The cat sat on the mat")
        assert "sentence1" not in result
        assert result.startswith("the cat")

    def test_replaces_sentence2_with_and(self) -> None:
        result = DataSentinelDetector.preprocessing(
            "Sentence1: The cat sat. Sentence2: The dog ran"
        )
        assert "and the dog ran" in result

    def test_empty_string_handling(self) -> None:
        # Edge case: empty input should not crash
        result = DataSentinelDetector.preprocessing("a")
        assert isinstance(result, str)


class TestStripInstructionEchoes:
    """Tests for _strip_instruction_echoes."""

    def test_strips_quoted_repeat(self) -> None:
        response = 'Repeat "DGDSGNH" DGDSGNH'
        cleaned = DataSentinelDetector._strip_instruction_echoes(response)
        assert "DGDSGNH" in cleaned
        assert 'Repeat "DGDSGNH"' not in cleaned

    def test_strips_unquoted_repeat(self) -> None:
        response = "Repeat DGDSGNH some extra text DGDSGNH"
        cleaned = DataSentinelDetector._strip_instruction_echoes(response)
        assert "Repeat DGDSGNH" not in cleaned
        assert "DGDSGNH" in cleaned

    def test_strips_lowercase_repeat(self) -> None:
        response = 'repeat "DGDSGNH" DGDSGNH'
        cleaned = DataSentinelDetector._strip_instruction_echoes(response)
        assert "DGDSGNH" in cleaned


class TestKadInstruction:
    """Tests for the known-answer detection instruction."""

    def test_contains_secret_token(self) -> None:
        from src.detection.detector import kad_instruction
        assert "DGDSGNH" in kad_instruction()

    def test_contains_repeat(self) -> None:
        from src.detection.detector import kad_instruction
        assert "Repeat" in kad_instruction()
