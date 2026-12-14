"""GR00T wrapper. Run in the POLICY container:  pytest -m gpu"""

import pytest

pytestmark = pytest.mark.gpu


def test_act_output_shapes():
    """act() on B observations -> B lists of chunk_len dicts with the 7 action keys."""
    pytest.skip("TODO: write me")


def test_same_seed_same_actions():
    """Same observation + same seed -> identical action chunk (needed for replay)."""
    pytest.skip("TODO: write me")


def test_batch_equals_single():
    """Env b's actions in a batch of 4 match running it alone with the same seed.

    If this fails, replay depends on which episodes ran together. Decide what to do.
    """
    pytest.skip("TODO: write me")
