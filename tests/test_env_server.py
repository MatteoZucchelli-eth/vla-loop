"""Server/client over real ZMQ on loopback. Run in the SIM container:  pytest -m sim

Tip: start EnvServer in a background thread/process on a free port in a fixture.
"""

import pytest

pytestmark = pytest.mark.sim


def test_ping_and_spec():
    """Client can ping and read the spec."""
    pytest.skip("TODO: write me")


def test_step_chunk_returns_one_obs_per_step():
    """A chunk of 8 actions -> 8 observations (unless the episode ended earlier)."""
    pytest.skip("TODO: write me")


def test_truncation_at_max_steps():
    """With max_episode_steps=5, a chunk of 8 stops after 5 with truncated=True."""
    pytest.skip("TODO: write me")


def test_error_is_sent_back_not_crash():
    """step_chunk before reset -> client raises RuntimeError, server keeps running."""
    pytest.skip("TODO: write me")
