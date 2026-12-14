"""Tests for vla_loop.protocol (pure Python)."""

import pytest


def test_roundtrip_nested_dict_with_arrays():
    """pack -> unpack keeps keys, dtypes, shapes and values of numpy arrays."""
    pytest.skip("TODO: write me")


def test_uint8_image_is_not_converted():
    """A (256, 256, 3) uint8 image stays uint8 (no silent float conversion)."""
    pytest.skip("TODO: write me")
