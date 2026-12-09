"""Deleting the last queued item ends a pause that has nothing left to wait for.

Wishlist (2026-12-09): after ESC the agent sits in pause mode; `/delete q 1`
removes the item that was on the queue - the queue empties, but the model
STAYS paused (and the status bar keeps its stale count) until the user types
`/resume`.

Mechanism: the run loop is parked on `_pause_event.wait()`, so nothing else
would ever wake it. Emptying the queue from a command has to release that
pause; the loop's own "nothing to continue" branch then ends the task and
reports IDLE.

An item IN FLIGHT is a deliberate mid-turn pause - the pause is protecting
work already under way - and must be left alone.
"""

from unittest.mock import MagicMock

from agent13 import Agent
from agent13.commands import run_command
from agent13.core import PauseState


def make_agent() -> Agent:
    return Agent(MagicMock(), model="test-model")


def park_paused(agent, *, pending: int = 0, in_flight: bool = False) -> None:
    """Put the agent where the run loop actually sits while paused.

    PAUSED with the pause event CLEARED is the parked state: the loop has
    already transitioned and is blocked on the wait.
    """
    agent._running = True
    agent._pause_state = PauseState.PAUSED
    agent._pause_event.clear()
    if in_flight:
        # Pull one item out of the queue: this is the item a mid-turn pause
        # is protecting, and it is NOT pending.
        agent.queue.add("in flight")
        agent.queue.get_next()
    for i in range(pending):
        agent.queue.add(f"queued {i}")


class TestReleasePauseIfQueueEmpty:
    def test_paused_with_nothing_left_is_released(self):
        agent = make_agent()
        park_paused(agent)

        assert agent.release_pause_if_queue_empty() is True

        assert agent._pause_state == PauseState.RUNNING
        assert agent._pause_event.is_set()  # the parked loop can wake

    def test_a_pending_item_keeps_the_pause(self):
        agent = make_agent()
        park_paused(agent, pending=1)

        assert agent.release_pause_if_queue_empty() is False

        assert agent._pause_state == PauseState.PAUSED
        assert not agent._pause_event.is_set()

    def test_an_item_in_flight_keeps_the_pause(self):
        """A mid-turn pause is protecting work under way, not a queue."""
        agent = make_agent()
        park_paused(agent, in_flight=True)
        assert agent.queue.current is not None

        assert agent.release_pause_if_queue_empty() is False

        assert agent._pause_state == PauseState.PAUSED

    def test_a_running_agent_is_untouched(self):
        agent = make_agent()
        agent._pause_state = PauseState.RUNNING

        assert agent.release_pause_if_queue_empty() is False

        assert agent._pause_state == PauseState.RUNNING

    def test_a_pausing_agent_is_left_alone(self):
        """PAUSING has not parked yet: cancelling that pause is not this fix's job."""
        agent = make_agent()
        agent._pause_state = PauseState.PAUSING

        assert agent.release_pause_if_queue_empty() is False

        assert agent._pause_state == PauseState.PAUSING


class TestDeleteQueueEndsThePause:
    """The command path: /delete q N is what the user actually types."""

    def test_deleting_the_last_item_releases_the_pause(self):
        agent = make_agent()
        park_paused(agent, pending=1)

        result = run_command("delete", agent, "q 1")

        assert result.success
        assert agent.queue.pending_count == 0
        assert agent._pause_state == PauseState.RUNNING

    def test_deleting_one_of_two_keeps_the_pause(self):
        agent = make_agent()
        park_paused(agent, pending=2)

        result = run_command("delete", agent, "q 1")

        assert result.success
        assert agent.queue.pending_count == 1
        assert agent._pause_state == PauseState.PAUSED

    def test_the_result_asks_the_front_end_to_repaint(self):
        """The status bar reads the live count, but only repaints on a hint."""
        agent = make_agent()
        park_paused(agent, pending=2)

        result = run_command("delete", agent, "q 1")

        assert result.refresh_status is True

    def test_a_failed_delete_does_not_release_the_pause(self):
        """Nothing was removed, so nothing changed - the pause stands."""
        agent = make_agent()
        park_paused(agent)

        result = run_command("delete", agent, "q 1")

        assert result.success is False
        assert agent._pause_state == PauseState.PAUSED
