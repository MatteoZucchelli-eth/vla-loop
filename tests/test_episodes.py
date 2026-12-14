"""Tests for the episode plan (pure Python). These pin down the replay rules."""

import pytest


def test_standard_protocol_size():
    """10 tasks x 50 episodes -> 500 episodes, ids 0..499 without gaps."""
    pytest.skip("TODO: write me")


def test_init_state_index_follows_episode_number():
    """Episode k of each task uses LIBERO initial state k."""
    pytest.skip("TODO: write me")


def test_plan_is_deterministic():
    """Same RolloutConfig -> identical plan (same seeds, same order)."""
    pytest.skip("TODO: write me")


def test_different_base_seed_changes_seeds():
    """Changing cfg.seed changes episode seeds but not tasks / init states."""
    pytest.skip("TODO: write me")


def test_task_ids_filter():
    """task_ids=[2, 5] -> only those tasks appear."""
    pytest.skip("TODO: write me")
