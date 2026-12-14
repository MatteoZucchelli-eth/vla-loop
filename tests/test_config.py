"""Tests for vla_loop.config (pure Python, run anywhere)."""

import pytest


def test_defaults_build():
    """Config() builds with no arguments and has the expected default suite."""
    pytest.skip("TODO: write me")


def test_yaml_overrides_defaults(tmp_path):
    """A YAML file passed with --config changes only the keys it contains."""
    pytest.skip("TODO: write me")


def test_cli_overrides_yaml(tmp_path):
    """A CLI flag wins over the YAML value (load_config(argv=[...]))."""
    pytest.skip("TODO: write me")


def test_unknown_yaml_key_is_an_error(tmp_path):
    """A typo in the YAML must raise, not be silently ignored."""
    pytest.skip("TODO: write me")


def test_save_then_load_roundtrip(tmp_path):
    """save_config -> load_config gives back an equal Config."""
    pytest.skip("TODO: write me")
