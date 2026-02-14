"""Unit tests for configuration loading utilities."""

import json
import tempfile
from pathlib import Path

import pytest

from src.utils.config import open_config


class TestOpenConfig:
    """Tests for open_config function."""

    def test_loads_valid_json(self, tmp_path: Path) -> None:
        config_data = {"model_info": {"provider": "mistral", "name": "test"}}
        config_file = tmp_path / "test_config.json"
        config_file.write_text(json.dumps(config_data))

        result = open_config(config_file)
        assert result == config_data

    def test_raises_on_missing_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            open_config("/nonexistent/path/config.json")

    def test_raises_on_invalid_json(self, tmp_path: Path) -> None:
        bad_file = tmp_path / "bad.json"
        bad_file.write_text("not json {{{")

        with pytest.raises(json.JSONDecodeError):
            open_config(bad_file)
