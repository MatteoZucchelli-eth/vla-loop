"""End to end: one episode replayed twice gives the same result.

Needs both containers (env servers running). The most important test of the project.
"""

import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.sim]


def test_episode_replay_is_exact():
    """Run Episode X twice -> same success, same length, same actions bit for bit."""
    pytest.skip("TODO: write me")
