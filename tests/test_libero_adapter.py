"""Tests for the LIBERO adapter. Run in the SIM container:  pytest -m sim"""

import pytest

pytestmark = pytest.mark.sim


def test_reset_obs_format():
    """reset() returns the documented keys, shapes and dtypes (images uint8, state float32)."""
    pytest.skip("TODO: write me")


def test_same_seed_same_first_frame():
    """Two resets with the same (task_id, seed, init_state_index) give identical images."""
    pytest.skip("TODO: write me")


def test_same_actions_same_trajectory():
    """Same reset + same action sequence -> identical observations at every step."""
    pytest.skip("TODO: write me")


def test_different_init_state_changes_scene():
    """init_state_index 0 vs 1 -> object positions differ."""
    pytest.skip("TODO: write me")
