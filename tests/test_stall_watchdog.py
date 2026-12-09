"""Tests for agent13.stall_watchdog.

The watchdog exists to turn an unreachable hang into evidence: on 2026-11-19 a
synchronous loop inside a coroutine held the event loop at 100% CPU for 80
minutes, and nothing could report it - SIGINT, input and /save all queue
behind the loop.
"""

import json
import time

import pytest

from agent13 import debug_log
from agent13.stall_watchdog import StallWatchdog, _stack_key


def _watchdog(stall_seconds, reports):
    return StallWatchdog(
        stall_seconds=stall_seconds,
        poll_seconds=0.05,
        report=lambda text, held: reports.append((text, held)),
    )


class TestStallWatchdog:
    def test_reports_a_spinning_loop(self):
        """A tight CPU loop in one call path is the case that matters."""
        reports = []
        wd = _watchdog(0.3, reports)
        wd.start()
        try:
            end = time.monotonic() + 2.0
            spin = 0
            while not reports and time.monotonic() < end:
                spin += 1
        finally:
            wd.stop()

        assert reports, "a 100%-CPU loop was never reported"
        text, held = reports[0]
        assert "test_reports_a_spinning_loop" in text
        assert held >= 0.3

    def test_ignores_an_idle_wait(self):
        """An idle await holds one stack shape for minutes - not a stall.

        Reporting those would bury the real one, which is why the trigger is
        CPU time rather than wall time.
        """
        reports = []
        wd = _watchdog(0.2, reports)
        wd.start()
        try:
            time.sleep(1.0)
        finally:
            wd.stop()

        assert reports == []

    def test_reports_once_per_stall(self):
        """One episode, one report - not one per poll."""
        reports = []
        wd = _watchdog(0.2, reports)
        wd.start()
        try:
            end = time.monotonic() + 1.2
            spin = 0
            while time.monotonic() < end:
                spin += 1
        finally:
            wd.stop()

        assert len(reports) == 1

    def test_start_and_stop_are_idempotent(self):
        wd = _watchdog(0.2, [])
        wd.start()
        wd.start()
        wd.stop()
        wd.stop()

    def test_a_failing_reporter_does_not_raise(self):
        """A diagnostic must never take the app down."""

        def boom(text, held):
            raise RuntimeError("reporter exploded")

        wd = StallWatchdog(stall_seconds=0.2, poll_seconds=0.05, report=boom)
        wd.start()
        try:
            end = time.monotonic() + 1.0
            spin = 0
            while time.monotonic() < end:
                spin += 1
        finally:
            wd.stop()


class TestReportChannel:
    """The default reporter must land on disk without --debug.

    log_event no-ops unless init_debug() ran, so from 2026-11-19 (when the
    watchdog shipped) to 2026-11-26 the sentinel could detect a stall and
    silently drop the report in every ordinary session.
    """

    @pytest.fixture(autouse=True)
    def _restore_debug_state(self):
        saved = (debug_log._debug_enabled, debug_log._log_file)
        yield
        debug_log._debug_enabled, debug_log._log_file = saved

    def _spin_under_default_watchdog(self, stall_seconds=0.3, duration=1.5):
        """Run the real watchdog with its real reporter while this spins."""
        wd = StallWatchdog(stall_seconds=stall_seconds, poll_seconds=0.05)
        wd.start()
        try:
            end = time.monotonic() + duration
            spin = 0
            while time.monotonic() < end:
                spin += 1
        finally:
            wd.stop()

    def _stall_events(self, log_file):
        lines = log_file.read_text(encoding="utf-8").splitlines()
        return [
            json.loads(line)
            for line in lines
            if line and json.loads(line)["event"] == "stall_watchdog"
        ]

    def test_report_lands_without_debug_flag(self, tmp_path, monkeypatch):
        """The ordinary-session shape: init_debug never ran, no path set."""
        log_file = tmp_path / "debug.log"
        monkeypatch.setattr(debug_log, "_default_log_path", lambda: log_file)
        debug_log._debug_enabled = False
        debug_log._log_file = None

        self._spin_under_default_watchdog()

        assert log_file.exists(), "no report landed without --debug"
        stalls = self._stall_events(log_file)
        assert stalls, "the spin never produced a stall_watchdog event"
        assert stalls[0]["level"] == "ERROR"
        assert "test_report_lands_without_debug_flag" in stalls[0]["data"]["stack"]
        assert stalls[0]["data"]["held_seconds"] >= 0.3

    def test_single_write_when_debug_enabled(self, tmp_path):
        """With --debug on, the report goes through log_event exactly once."""
        debug_log.init_debug(tmp_path)
        log_file = tmp_path / "debug.log"

        self._spin_under_default_watchdog()

        stalls = self._stall_events(log_file)
        assert len(stalls) == 1, f"expected one report, got {len(stalls)}"

    def test_fallback_prefers_the_initialised_path(self, tmp_path):
        """A set _log_file wins over the home default even when gated off."""
        debug_log._log_file = tmp_path / "debug.log"
        debug_log._debug_enabled = False

        debug_log.log_event_always("stall_watchdog", {"stack": "x"}, level="ERROR")

        stalls = self._stall_events(tmp_path / "debug.log")
        assert [e["event"] for e in stalls] == ["stall_watchdog"]


class TestStackKey:
    def test_key_ignores_line_numbers(self):
        """A loop moves between lines; the call path is what identifies it."""

        def sample():
            return _stack_key(__import__("sys")._getframe())

        a = sample()
        b = sample()
        assert a == b
        assert any(name == "sample" for _, name in a)
