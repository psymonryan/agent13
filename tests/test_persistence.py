"""Tests for agent13.persistence — save/load context, auto-save locations, listing."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from agent13.config import Config
from agent13.config_paths import get_records_dir
from agent13.durable_records import DurableRecords
from agent13.timing import TaskClock
from agent13.persistence import (
    _ensure_ctx_stem,
    _is_incomplete_turn,
    _sanitize_save_stem,
    count_saves,
    find_latest_auto_save,
    get_auto_save_dir,
    get_auto_save_path,
    get_saves_dir,
    list_all_saves,
    list_saves,
    load_context,
    resolve_save_path,
    save_context,
)


def _mem(filename: str) -> str:
    """The absolute path of a record file in the project's records directory."""
    return str((get_records_dir() / filename).resolve())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(saves_location="central"):
    """Create a Config with the given saves_location."""
    return Config(saves_location=saves_location)


def _touch(path: Path, mtime: float | None = None):
    """Create an empty .ctx file and optionally set its mtime."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
    if mtime is not None:
        import os

        os.utime(path, (mtime, mtime))
    return path


def _make_agent_stub(messages=None, model="test-model", system_prompt=""):
    """Minimal Agent-like object for save/load tests."""

    class _Stub:
        def __init__(self):
            self.messages = messages or []
            self.model = model
            self.system_prompt = system_prompt
            self.session_date = None
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self._incomplete = False
            # The REAL record object, not a hand-mirror of its behaviour:
            # save/load_context read and write focus state through it, so a
            # mirror here would drift from the code under test in silence.
            self.durable_records = DurableRecords()
            self._chain_count = 0
            self._session_started_at = ""
            # load_context resets the task clock (a loaded context is a new
            # conversation); the real object, not a mirror.
            self.task_clock = TaskClock()

        def mark_incomplete_turn(self, val):
            self._incomplete = val

        def set_focus_name(self, name):
            self.durable_records.set_focus_name(name)
    return _Stub()


def _patch_save_dirs(
    monkeypatch, tmp_path, saves_location="local", global_dir=None
):
    """Make bare-name resolution hermetic.

    resolve_save_path touches both the local saves dir and the central dir
    (dual-location lookup), so tests must pin the config and the central
    dir to temp locations instead of the real home.
    """
    monkeypatch.setattr(
        "agent13.config.get_config", lambda: _make_config(saves_location)
    )
    if global_dir is None:
        global_dir = tmp_path / "global_saves"
    monkeypatch.setattr(
        "agent13.persistence.get_global_saves_dir",
        lambda: global_dir,
    )


# ---------------------------------------------------------------------------
# get_saves_dir
# ---------------------------------------------------------------------------


class TestGetSavesDir:
    def test_returns_project_local_dir(self, monkeypatch, tmp_path):
        """get_saves_dir returns ./.agent13/saves/ relative to cwd."""
        monkeypatch.chdir(tmp_path)
        result = get_saves_dir()
        assert result == tmp_path / ".agent13" / "saves"
        assert result.is_dir()

    def test_creates_dir_if_missing(self, monkeypatch, tmp_path):
        """Directory is created on first call."""
        monkeypatch.chdir(tmp_path)
        result = get_saves_dir()
        assert result.exists()


# ---------------------------------------------------------------------------
# get_auto_save_dir
# ---------------------------------------------------------------------------


class TestGetAutoSaveDir:
    def test_central_mode(self, monkeypatch, tmp_path):
        """Central config returns global saves dir."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir",
            lambda: tmp_path / "global_saves",
        )
        result = get_auto_save_dir()
        assert result == tmp_path / "global_saves"

    def test_local_mode(self, monkeypatch, tmp_path):
        """Local config returns project-local saves dir."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("local")
        )
        result = get_auto_save_dir()
        assert result == tmp_path / ".agent13" / "saves"


# ---------------------------------------------------------------------------
# get_auto_save_path
# ---------------------------------------------------------------------------


class TestGetAutoSavePath:
    def test_uses_project_name_and_date(self, monkeypatch, tmp_path):
        """Path includes project name and today's date."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir",
            lambda: tmp_path / "global_saves",
        )
        today = datetime.now().strftime("%Y-%m-%d")
        result = get_auto_save_path("myproject")
        assert result.name == f"myproject-{today}.ctx"
        assert "global_saves" in str(result)

    def test_uses_cwd_name_when_no_project(self, monkeypatch, tmp_path):
        """Falls back to cwd name when no project_name given."""
        project_dir = tmp_path / "cool_project"
        project_dir.mkdir()
        monkeypatch.chdir(project_dir)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir",
            lambda: tmp_path / "global_saves",
        )
        today = datetime.now().strftime("%Y-%m-%d")
        result = get_auto_save_path()
        assert result.name == f"cool_project-{today}.ctx"

    def test_local_mode_uses_project_dir(self, monkeypatch, tmp_path):
        """Local mode puts auto-save in ./.agent13/saves/ without project prefix."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("local")
        )
        today = datetime.now().strftime("%Y-%m-%d")
        result = get_auto_save_path("myproject")
        # Local mode: no project prefix (directory is project-specific)
        assert result == tmp_path / ".agent13" / "saves" / f"{today}.ctx"

    def test_dashed_date_format(self, monkeypatch, tmp_path):
        """Date format is YYYY-MM-DD (dashed), not YYYYMMDD."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir",
            lambda: tmp_path / "global_saves",
        )
        result = get_auto_save_path("p")
        # Should contain dashes in the date portion
        stem = result.stem  # e.g. "p-2026-05-25"
        parts = stem.split("-")
        assert len(parts) == 4  # ["p", "2026", "05", "25"]

    def test_uses_session_date_when_provided(self, monkeypatch, tmp_path):
        """Session date overrides today in the filename."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir",
            lambda: tmp_path / "global_saves",
        )
        result = get_auto_save_path("myproject", session_date="2026-01-15")
        assert result.name == "myproject-2026-01-15.ctx"

    def test_local_mode_uses_session_date(self, monkeypatch, tmp_path):
        """Local mode also respects session_date."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("local")
        )
        result = get_auto_save_path(session_date="2026-01-15")
        assert result == tmp_path / ".agent13" / "saves" / "2026-01-15.ctx"


# ---------------------------------------------------------------------------
# find_latest_auto_save
# ---------------------------------------------------------------------------


class TestFindLatestAutoSave:
    def test_returns_none_when_empty(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        auto_dir = tmp_path / "global_saves"
        auto_dir.mkdir()
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: auto_dir
        )
        assert find_latest_auto_save("proj") is None

    def test_returns_most_recent_by_mtime(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        auto_dir = tmp_path / "global_saves"
        auto_dir.mkdir()
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: auto_dir
        )
        _touch(auto_dir / "proj-2026-05-01.ctx", mtime=1000)
        _touch(auto_dir / "proj-2026-05-10.ctx", mtime=2000)
        _touch(auto_dir / "proj-2026-05-20.ctx", mtime=3000)
        result = find_latest_auto_save("proj")
        assert result.name == "proj-2026-05-20.ctx"

    def test_filters_by_project_name(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        auto_dir = tmp_path / "global_saves"
        auto_dir.mkdir()
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: auto_dir
        )
        _touch(auto_dir / "other-2026-05-25.ctx", mtime=5000)
        _touch(auto_dir / "proj-2026-05-10.ctx", mtime=3000)
        result = find_latest_auto_save("proj")
        assert result.name == "proj-2026-05-10.ctx"

    def test_local_mode_searches_local_dir(self, monkeypatch, tmp_path):
        """Local mode: auto-saves use date-only naming."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("local")
        )
        local_dir = tmp_path / ".agent13" / "saves"
        # Local mode: date-only filename (no project prefix)
        _touch(local_dir / "2026-05-25.ctx", mtime=9000)
        result = find_latest_auto_save("proj")
        assert result is not None
        assert result.name == "2026-05-25.ctx"

    def test_fallback_from_central_to_local(self, monkeypatch, tmp_path):
        """Configured for central but save is in local dir — should find it."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        # Central dir is empty
        global_dir = tmp_path / "global_saves"
        global_dir.mkdir()
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: global_dir
        )
        # Local dir has the save (date-only format for local mode)
        local_dir = tmp_path / ".agent13" / "saves"
        _touch(local_dir / "2026-05-25.ctx", mtime=9000)

        result = find_latest_auto_save("proj")
        assert result is not None
        assert result.name == "2026-05-25.ctx"

    def test_fallback_from_local_to_central(self, monkeypatch, tmp_path):
        """Configured for local but save is in central dir — should find it."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("local")
        )
        # Local dir is empty (just the dir, no matching files)
        # (get_saves_dir creates it automatically)
        # Central dir has the save
        global_dir = tmp_path / "global_saves"
        global_dir.mkdir()
        _touch(global_dir / "proj-2026-06-01.ctx", mtime=9000)
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: global_dir
        )

        result = find_latest_auto_save("proj")
        assert result is not None
        assert result.name == "proj-2026-06-01.ctx"

    def test_no_fallback_when_primary_has_match(self, monkeypatch, tmp_path):
        """Primary location match should be returned, not fallback."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        global_dir = tmp_path / "global_saves"
        global_dir.mkdir()
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: global_dir
        )
        # Both locations have saves; primary (central) should win
        _touch(global_dir / "proj-2026-05-20.ctx", mtime=3000)
        local_dir = tmp_path / ".agent13" / "saves"
        _touch(local_dir / "proj-2026-05-25.ctx", mtime=9000)

        result = find_latest_auto_save("proj")
        assert result is not None
        assert result.name == "proj-2026-05-20.ctx"  # central, not local

    def test_returns_none_when_both_locations_empty(self, monkeypatch, tmp_path):
        """No saves in either location — return None."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        global_dir = tmp_path / "global_saves"
        global_dir.mkdir()
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: global_dir
        )
        # Local dir exists but is empty too
        (tmp_path / ".agent13" / "saves").mkdir(parents=True, exist_ok=True)

        result = find_latest_auto_save("proj")
        assert result is None


# ---------------------------------------------------------------------------
# list_saves
# ---------------------------------------------------------------------------


class TestListSaves:
    def test_empty_dir(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        assert list_saves() == []

    def test_returns_only_ctx_files(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        saves_dir = get_saves_dir()
        _touch(saves_dir / "one.ctx")
        _touch(saves_dir / "two.txt")
        _touch(saves_dir / "three.ctx")
        result = list_saves()
        names = [p.name for p in result]
        assert "one.ctx" in names
        assert "three.ctx" in names
        assert "two.txt" not in names


# ---------------------------------------------------------------------------
# list_all_saves
# ---------------------------------------------------------------------------


class TestListAllSaves:
    def test_manual_then_auto_central(self, monkeypatch, tmp_path):
        """Central mode: manual saves first, then auto-saves from global dir."""
        # Create a fake project directory so Path.cwd().name returns "proj"
        proj_dir = tmp_path / "proj"
        proj_dir.mkdir()
        monkeypatch.chdir(proj_dir)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        global_dir = tmp_path / "global_saves"
        global_dir.mkdir()
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: global_dir
        )

        saves_dir = get_saves_dir()
        _touch(saves_dir / "manual-a.ctx", mtime=100)
        _touch(saves_dir / "manual-b.ctx", mtime=200)
        _touch(global_dir / "proj-2026-05-01.ctx", mtime=300)
        _touch(global_dir / "proj-2026-05-20.ctx", mtime=400)

        result = list_all_saves()
        names = [p.name for p in result]
        # Manual saves first (mtime desc), then auto (mtime desc)
        assert names == [
            "manual-b.ctx",
            "manual-a.ctx",
            "proj-2026-05-20.ctx",
            "proj-2026-05-01.ctx",
        ]

    def test_manual_save_in_central_dir_is_listed(self, monkeypatch, tmp_path):
        """Central mode: /save writes to the central dir — it must be listed.

        Regression: a manual save written under a central saves_location
        fell through both groups of list_all_saves (not in the local dir,
        not matching the project-date auto pattern), so /load completion
        and the REPL no-name listing never showed it.
        """
        proj_dir = tmp_path / "proj"
        proj_dir.mkdir()
        monkeypatch.chdir(proj_dir)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        global_dir = tmp_path / "global_saves"
        global_dir.mkdir()
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: global_dir
        )

        get_saves_dir()  # ensure local dir exists (empty)
        _touch(global_dir / "mylist.ctx", mtime=100)
        _touch(global_dir / "proj-2026-05-20.ctx", mtime=200)

        result = list_all_saves()
        names = [p.name for p in result]
        # mylist is manual (no project-date prefix) → manual group first
        assert names == ["mylist.ctx", "proj-2026-05-20.ctx"]

    def test_manual_then_auto_local(self, monkeypatch, tmp_path):
        """Local mode: all .ctx in same dir, sorted by mtime desc.

        In local mode list_saves() returns ALL .ctx files (auto-saves included).
        The auto_saves list is deduped away, so everything ends up in the
        manual group sorted by mtime.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("local")
        )

        saves_dir = get_saves_dir()
        _touch(saves_dir / "named-save.ctx", mtime=500)
        _touch(saves_dir / "older-save.ctx", mtime=100)
        _touch(saves_dir / "proj-2026-05-25.ctx", mtime=300)

        result = list_all_saves()
        names = [p.name for p in result]
        # All in same dir → all sorted by mtime descending
        assert names == [
            "named-save.ctx",
            "proj-2026-05-25.ctx",
            "older-save.ctx",
        ]

    def test_only_auto_saves(self, monkeypatch, tmp_path):
        """No manual saves, only auto-saves."""
        # Create a fake project directory so Path.cwd().name returns "proj"
        proj_dir = tmp_path / "proj"
        proj_dir.mkdir()
        monkeypatch.chdir(proj_dir)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        global_dir = tmp_path / "global_saves"
        global_dir.mkdir()
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: global_dir
        )
        get_saves_dir()  # ensure dir exists

        _touch(global_dir / "proj-2026-05-10.ctx", mtime=100)
        _touch(global_dir / "proj-2026-05-20.ctx", mtime=200)

        result = list_all_saves()
        names = [p.name for p in result]
        assert names == ["proj-2026-05-20.ctx", "proj-2026-05-10.ctx"]

    def test_only_manual_saves(self, monkeypatch, tmp_path):
        """No auto-saves, only manual."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        global_dir = tmp_path / "global_saves"
        global_dir.mkdir()
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: global_dir
        )

        saves_dir = get_saves_dir()
        _touch(saves_dir / "a.ctx", mtime=50)
        _touch(saves_dir / "b.ctx", mtime=150)

        result = list_all_saves()
        names = [p.name for p in result]
        assert names == ["b.ctx", "a.ctx"]

    def test_empty(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "agent13.config.get_config", lambda: _make_config("central")
        )
        global_dir = tmp_path / "global_saves"
        global_dir.mkdir()
        monkeypatch.setattr(
            "agent13.persistence.get_global_saves_dir", lambda: global_dir
        )
        get_saves_dir()
        assert list_all_saves() == []


# ---------------------------------------------------------------------------
# save_context / load_context round-trip
# ---------------------------------------------------------------------------


class TestSaveLoadContext:
    def test_round_trip(self, monkeypatch, tmp_path):
        """Save then load restores messages."""
        path = tmp_path / "test.ctx"
        agent = _make_agent_stub(
            messages=[
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi there"},
            ],
            model="gpt-4",
            system_prompt="be nice",
        )
        save_context(agent, path)
        assert path.exists()

        agent2 = _make_agent_stub()
        ok, msg, incomplete = load_context(agent2, path)
        assert ok is True
        assert incomplete is False
        assert agent2.messages == agent.messages
        assert agent2.system_prompt == "be nice"

    def test_session_date_round_trip(self, tmp_path):
        """Save then load restores session_date."""
        path = tmp_path / "test.ctx"
        agent = _make_agent_stub(
            messages=[{"role": "user", "content": "hello"}],
        )
        agent.session_date = "2026-01-15"
        save_context(agent, path)

        agent2 = _make_agent_stub()
        ok, msg, _ = load_context(agent2, path)
        assert ok is True
        assert agent2.session_date == "2026-01-15"

    def test_session_date_missing_in_old_save(self, tmp_path):
        """Old save files without session_date don't break load."""
        import json

        path = tmp_path / "old.ctx"
        path.write_text(json.dumps({
            "version": 1,
            "model": "test",
            "system_prompt": "",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        agent = _make_agent_stub()
        agent.session_date = "2026-07-29"
        ok, msg, _ = load_context(agent, path)
        assert ok is True
        # session_date should remain unchanged (not overwritten with None)
        assert agent.session_date == "2026-07-29"

    def test_alltime_processing_round_trip(self, tmp_path):
        """The all-time history lives in the save: save writes it, load
        restores it - and CLOBBERS the pre-load value (the save IS the
        session's history; loading a different save switches it)."""
        path = tmp_path / "test.ctx"
        agent = _make_agent_stub(
            messages=[{"role": "user", "content": "hi"}],
        )
        agent.alltime_processing_seconds = 3725.5
        save_context(agent, path)

        agent2 = _make_agent_stub()
        agent2.alltime_processing_seconds = 99.0
        ok, msg, _ = load_context(agent2, path)
        assert ok is True
        assert agent2.alltime_processing_seconds == 3725.5

    def test_alltime_missing_in_old_save_starts_at_zero(self, tmp_path):
        """Old saves predate the field: the history starts at 0, and a
        pre-load value is still clobbered."""
        import json

        path = tmp_path / "old.ctx"
        path.write_text(json.dumps({
            "version": 1,
            "model": "test",
            "system_prompt": "",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        agent = _make_agent_stub()
        agent.alltime_processing_seconds = 55.0
        ok, msg, _ = load_context(agent, path)
        assert ok is True
        assert agent.alltime_processing_seconds == 0.0

    def test_load_missing_file(self, tmp_path):
        agent = _make_agent_stub()
        ok, msg, incomplete = load_context(agent, tmp_path / "nope.ctx")
        assert ok is False
        assert "not found" in msg

    def test_load_invalid_json(self, tmp_path):
        path = tmp_path / "bad.ctx"
        path.write_text("not json{{{")
        agent = _make_agent_stub()
        ok, msg, _ = load_context(agent, path)
        assert ok is False
        assert "Invalid JSON" in msg

    def test_load_future_version(self, tmp_path):
        path = tmp_path / "future.ctx"
        path.write_text(json.dumps({"version": 999, "messages": []}))
        agent = _make_agent_stub()
        ok, msg, _ = load_context(agent, path)
        assert ok is False
        assert "newer than supported" in msg

    def test_load_missing_messages_field(self, tmp_path):
        path = tmp_path / "nomsg.ctx"
        path.write_text(json.dumps({"version": 1}))
        agent = _make_agent_stub()
        ok, msg, _ = load_context(agent, path)
        assert ok is False
        assert "missing" in msg

    def test_incomplete_turn_flag(self, tmp_path):
        path = tmp_path / "inc.ctx"
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "messages": [{"role": "user", "content": "hi"}],
                    "incomplete_turn": True,
                }
            )
        )
        agent = _make_agent_stub()
        ok, _, incomplete = load_context(agent, path)
        assert ok is True
        assert incomplete is True
        assert agent._incomplete is True

    def test_save_creates_parent_dirs(self, tmp_path):
        path = tmp_path / "deep" / "nested" / "dir" / "test.ctx"
        agent = _make_agent_stub(messages=[{"role": "user", "content": "test"}])
        save_context(agent, path)
        assert path.exists()

    def test_token_usage_round_trip(self, tmp_path):
        path = tmp_path / "tokens.ctx"
        agent = _make_agent_stub()
        agent.prompt_tokens = 1234
        agent.completion_tokens = 5678
        save_context(agent, path)

        agent2 = _make_agent_stub()
        ok, _, _ = load_context(agent2, path)
        assert ok is True
        assert agent2.prompt_tokens == 1234
        assert agent2.completion_tokens == 5678

    def test_focus_name_round_trip(self, tmp_path, monkeypatch):
        """Save then load restores the explicit focus name + derived paths."""
        monkeypatch.chdir(tmp_path)
        path = tmp_path / "focus.ctx"
        agent = _make_agent_stub(
            messages=[{"role": "user", "content": "hello"}],
        )
        agent.set_focus_name("auto_context")
        save_context(agent, path)

        agent2 = _make_agent_stub()
        ok, _, _ = load_context(agent2, path)
        assert ok is True
        assert agent2.durable_records.focus_name == "auto_context"
        assert agent2.durable_records.truth_path == _mem("auto_context_current_truth.md")
        assert agent2.durable_records.journal_path == _mem("auto_context_journal.md")

    def test_focus_name_missing_in_old_save(self, tmp_path):
        """Old save files without focus_name don't break load."""
        path = tmp_path / "old_focus.ctx"
        path.write_text(json.dumps({
            "version": 1,
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        agent = _make_agent_stub()
        ok, _, _ = load_context(agent, path)
        assert ok is True
        assert agent.durable_records.focus_name == ""

    def test_chain_count_round_trip(self, tmp_path):
        """Save then load restores the lifetime compaction total + start."""
        path = tmp_path / "chains.ctx"
        agent = _make_agent_stub(
            messages=[{"role": "user", "content": "hello"}],
        )
        agent._chain_count = 20
        agent._session_started_at = "2026-09-21T14:32:00"
        save_context(agent, path)

        agent2 = _make_agent_stub()
        ok, _, _ = load_context(agent2, path)
        assert ok is True
        assert agent2._chain_count == 20
        assert agent2._session_started_at == "2026-09-21T14:32:00"

    def test_chain_count_missing_in_old_save(self, tmp_path):
        """Old saves without the new fields load cleanly with defaults."""
        path = tmp_path / "old_chains.ctx"
        path.write_text(json.dumps({
            "version": 1,
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        agent = _make_agent_stub()
        agent._session_started_at = "2026-10-07T09:00:00"  # fresh-process value
        ok, _, _ = load_context(agent, path)
        assert ok is True
        assert agent._chain_count == 0
        # No saved start -> the agent keeps its own (fresh) value
        assert agent._session_started_at == "2026-10-07T09:00:00"

    def test_saved_focus_loses_to_explicit_focus(self, tmp_path, monkeypatch):
        """A focus already on the agent (e.g. --focus CLI flag) wins over the
        saved value - explicit user input is authoritative."""
        monkeypatch.chdir(tmp_path)
        path = tmp_path / "saved_focus.ctx"
        agent = _make_agent_stub(
            messages=[{"role": "user", "content": "hello"}],
        )
        agent.set_focus_name("saved_focus")
        save_context(agent, path)

        agent2 = _make_agent_stub()
        agent2.set_focus_name("cli_focus")
        ok, _, _ = load_context(agent2, path)
        assert ok is True
        assert agent2.durable_records.focus_name == "cli_focus"
        assert agent2.durable_records.truth_path == _mem("cli_focus_current_truth.md")

    def test_no_saved_focus_keeps_agent_focus(self, tmp_path):
        """Loading a save without a focus name leaves an existing agent focus
        untouched."""
        path = tmp_path / "nofocus.ctx"
        path.write_text(json.dumps({
            "version": 1,
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        agent = _make_agent_stub()
        agent.set_focus_name("kept")
        ok, _, _ = load_context(agent, path)
        assert ok is True
        assert agent.durable_records.focus_name == "kept"


# ---------------------------------------------------------------------------
# Config: saves_location
# ---------------------------------------------------------------------------


class TestIsIncompleteTurn:
    """_is_incomplete_turn — all four incomplete shapes plus the negative.

    Case 4 (the [Interrupted] marker) is the 09-28 fix: an ESC-cut turn
    saves with a trailing marker assistant message; without the case the
    session looks complete and its pending work is unreachable after
    --continue (the marker is exactly what repair_interrupted() enforces
    as the last message).
    """

    def test_empty_is_complete(self):
        assert _is_incomplete_turn([]) is False

    def test_case1_assistant_with_tool_calls(self):
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        ]
        assert _is_incomplete_turn(msgs) is True

    def test_case2_trailing_tool(self):
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        assert _is_incomplete_turn(msgs) is True

    def test_case3_trailing_user(self):
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "and more"},
        ]
        assert _is_incomplete_turn(msgs) is True

    def test_case4_interrupt_marker(self):
        """Trailing [Interrupted] marker (assistant, interrupt: True)."""
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "working..."},
            {"role": "assistant", "content": "[Interrupted]", "interrupt": True},
        ]
        assert _is_incomplete_turn(msgs) is True

    def test_plain_assistant_tail_is_complete(self):
        """A completed session always ends on a plain assistant message."""
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello!"},
        ]
        assert _is_incomplete_turn(msgs) is False

    def test_save_context_stores_marker_case(self, tmp_path):
        """save_context computes incomplete_turn=True for a marker tail."""
        agent = _make_agent_stub(
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "[Interrupted]",
                    "interrupt": True,
                },
            ]
        )
        path = tmp_path / "marker.ctx"
        save_context(agent, path)
        data = json.loads(path.read_text())
        assert data["incomplete_turn"] is True


class TestMessageHistoryHasIncompleteTurn:
    """MessageHistory.has_incomplete_turn — mirrors persistence case 4.

    Both detectors must agree: the save flag (persistence) and the in-process
    check (MessageHistory, drives /resume and continue_incomplete_turn's
    case-2 dispatch) are documented mirrors.
    """

    def test_case4_interrupt_marker(self):
        from agent13.message_history import MessageHistory

        h = MessageHistory(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "working..."},
                {"role": "assistant", "content": "[Interrupted]", "interrupt": True},
            ]
        )
        assert h.has_incomplete_turn() is True

    def test_plain_assistant_tail_is_complete(self):
        from agent13.message_history import MessageHistory

        h = MessageHistory(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello!"},
            ]
        )
        assert h.has_incomplete_turn() is False

    def test_agrees_with_persistence_detector(self):
        """The two mirrors agree on every shape (incl. the marker)."""
        from agent13.message_history import MessageHistory

        shapes = [
            [],
            [{"role": "user", "content": "hi"}],
            [{"role": "assistant", "content": "done"}],
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            ],
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            ],
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "working..."},
                {"role": "assistant", "content": "[Interrupted]", "interrupt": True},
            ],
        ]
        for msgs in shapes:
            assert MessageHistory(msgs).has_incomplete_turn() == _is_incomplete_turn(
                msgs
            ), f"detectors disagree on: {msgs!r}"


class TestSavesLocationConfig:
    def test_default_is_local(self):
        config = Config()
        assert config.saves_location == "local"

    def test_from_file_local(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            '[[providers]]\nname = "test"\napi_base = "http://localhost:8012/v1"\n\n'
            '[saves]\nlocation = "local"\n'
        )
        config = Config.from_file(config_file)
        assert config.saves_location == "local"

    def test_from_file_central(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            '[[providers]]\nname = "test"\napi_base = "http://localhost:8012/v1"\n\n'
            '[saves]\nlocation = "central"\n'
        )
        config = Config.from_file(config_file)
        assert config.saves_location == "central"

    def test_no_section_uses_default(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            '[[providers]]\nname = "test"\napi_base = "http://localhost:8012/v1"\n'
        )
        config = Config.from_file(config_file)
        assert config.saves_location == "local"

    def test_invalid_value_keeps_default(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text(
            '[[providers]]\nname = "test"\napi_base = "http://localhost:8012/v1"\n\n'
            '[saves]\nlocation = "invalid"\n'
        )
        config = Config.from_file(config_file)
        assert config.saves_location == "local"


# ---------------------------------------------------------------------------
# _ensure_ctx_stem
# ---------------------------------------------------------------------------


class TestEnsureCtxStem:
    """Tests for _ensure_ctx_stem — prevents double .ctx extension."""

    def test_strips_ctx_suffix(self):
        assert _ensure_ctx_stem("mywork.ctx") == "mywork"

    def test_passes_through_without_suffix(self):
        assert _ensure_ctx_stem("mywork") == "mywork"

    def test_only_strips_trailing_ctx(self):
        assert _ensure_ctx_stem("ctx") == "ctx"

    def test_empty_string(self):
        assert _ensure_ctx_stem("") == ""

    def test_double_ctx_gets_one_stripped(self):
        """If somehow passed 'foo.ctx.ctx', strips one layer."""
        assert _ensure_ctx_stem("foo.ctx.ctx") == "foo.ctx"


# ---------------------------------------------------------------------------
# resolve_save_path
# ---------------------------------------------------------------------------


class TestResolveSavePath:
    """Tests for resolve_save_path — spaces, tildes, absolute paths."""

    def test_bare_name(self, monkeypatch, tmp_path):
        """Bare name joins with saves dir and adds .ctx."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        _patch_save_dirs(monkeypatch, tmp_path)
        path = resolve_save_path("mycontext")
        assert path == tmp_path / "saves" / "mycontext.ctx"

    def test_name_with_spaces(self, monkeypatch, tmp_path):
        """Names with spaces are preserved, not split."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        _patch_save_dirs(monkeypatch, tmp_path)
        path = resolve_save_path("my context name")
        assert path == tmp_path / "saves" / "my context name.ctx"

    def test_strips_ctx_suffix(self, monkeypatch, tmp_path):
        """Existing .ctx suffix is not doubled."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        _patch_save_dirs(monkeypatch, tmp_path)
        path = resolve_save_path("mycontext.ctx")
        assert path.name == "mycontext.ctx"
        assert path.name != "mycontext.ctx.ctx"

    def test_absolute_path(self, monkeypatch, tmp_path):
        """Absolute paths are used directly, not joined to saves dir."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        path = resolve_save_path("/tmp/foo/bar")
        assert path == Path("/tmp/foo/bar.ctx")

    def test_absolute_path_preserves_existing_extension(self, monkeypatch, tmp_path):
        """Absolute path with a non-.ctx extension keeps it and appends .ctx.

        Regression: with_suffix() replaced the extension, so
        /tmp/session.backup silently became /tmp/session.ctx.
        Bare names preserve the extension via _ensure_ctx_stem; absolute
        paths must behave the same way.
        """
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        path = resolve_save_path("/tmp/session.backup")
        assert path == Path("/tmp/session.backup.ctx")
        assert path.name == "session.backup.ctx"

    def test_absolute_path_with_ctx(self, monkeypatch, tmp_path):
        """Absolute path with .ctx suffix is preserved."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        path = resolve_save_path("/tmp/foo/bar.ctx")
        assert path == Path("/tmp/foo/bar.ctx")

    def test_tilde_expanded(self, monkeypatch, tmp_path):
        """Tilde paths are expanded."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        home = str(tmp_path / "home")
        # On Windows, Path.expanduser() prefers USERPROFILE over HOME, so set
        # both to keep the test deterministic across platforms.
        monkeypatch.setenv("HOME", home)
        monkeypatch.setenv("USERPROFILE", home)
        path = resolve_save_path("~/sessions/foo")
        assert str(path).startswith(home)
        assert path.name == "foo.ctx"

    def test_empty_raises(self):
        """Empty name raises ValueError."""
        with pytest.raises(ValueError):
            resolve_save_path("")


# ---------------------------------------------------------------------------
# _sanitize_save_stem
# ---------------------------------------------------------------------------


class TestSanitizeSaveStem:
    """Tests for _sanitize_save_stem — flat, Windows-safe filenames.

    Regression: /save "foo / bar" created a "foo /" subdirectory (trailing
    space) that Windows cannot delete — Explorer and Remove-Item re-resolve
    the name, Win32 strips the trailing space, and the delete fails with a
    misleading "open in another program" error.
    """

    def test_slash_flattened_to_space(self):
        assert _sanitize_save_stem("glm5.3 flash fixes for pause / resume") == (
            "glm5.3 flash fixes for pause resume"
        )

    def test_backslash_flattened_to_space(self):
        assert _sanitize_save_stem("a\\b") == "a b"

    def test_windows_illegal_chars_replaced(self):
        assert _sanitize_save_stem('foo:bar|baz?qux*quux') == "foo bar baz qux quux"

    def test_whitespace_collapsed_and_trimmed(self):
        assert _sanitize_save_stem("  a   b  ") == "a b"

    def test_trailing_dot_stripped(self):
        # Win32 silently drops trailing dots — "a." and "a" would collide
        assert _sanitize_save_stem("a.") == "a"
        assert _sanitize_save_stem("a..b.") == "a..b"

    def test_reserved_device_names_suffixed(self):
        # Windows rejects these even with an extension (NUL.txt is unusable)
        assert _sanitize_save_stem("CON") == "CON_"
        assert _sanitize_save_stem("com1") == "com1_"
        assert _sanitize_save_stem("NUL.txt") == "NUL.txt_"

    def test_plain_name_unchanged(self):
        assert _sanitize_save_stem("my context name") == "my context name"
        assert _sanitize_save_stem("v1.2-rc3") == "v1.2-rc3"

    def test_all_invalid_returns_empty(self):
        assert _sanitize_save_stem("/:*<>?|") == ""


class TestResolveSavePathSanitization:
    """resolve_save_path must never create subdirectories from bare names."""

    def test_bare_name_with_slash_stays_flat(self, monkeypatch, tmp_path):
        """The slash landmine: slash in name → single flat file, no subdir."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        _patch_save_dirs(monkeypatch, tmp_path)
        path = resolve_save_path("glm5.3 flash fixes for pause / resume")
        assert path == tmp_path / "saves" / "glm5.3 flash fixes for pause resume.ctx"
        # File sits directly in saves — no subdirectory was created
        assert path.parent == tmp_path / "saves"

    def test_bare_name_with_slash_and_ctx_suffix(self, monkeypatch, tmp_path):
        """The .ctx strip happens before sanitization, so no doubling."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        _patch_save_dirs(monkeypatch, tmp_path)
        path = resolve_save_path("foo / bar.ctx")
        assert path == tmp_path / "saves" / "foo bar.ctx"

    def test_name_empty_after_sanitization_raises(self, monkeypatch, tmp_path):
        """A name of only invalid chars fails loudly, not silently."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        with pytest.raises(ValueError, match="empty after removing"):
            resolve_save_path(": * | ?")

    def test_save_and_load_agree_on_sanitized_name(self, monkeypatch, tmp_path):
        """/save and /load must resolve the same raw string to the same file."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        _patch_save_dirs(monkeypatch, tmp_path)
        raw = "glm5.3 flash fixes for pause / resume"
        save_path = resolve_save_path(raw)
        load_path = resolve_save_path(raw)
        assert save_path == load_path
        assert save_path == load_path == resolve_save_path(
            "glm5.3 flash fixes for pause resume"
        )


# ---------------------------------------------------------------------------
# resolve_save_path dual-location lookup
# ---------------------------------------------------------------------------


class TestResolveSavePathDualLocation:
    """Bare names search local then central; writes go to the configured dir.

    Regression: /load could not find central auto-saves (resolve_save_path
    only looked in the project-local dir), so a save that appeared in
    completion failed to load by name.
    """

    def test_found_in_local_dir(self, monkeypatch, tmp_path):
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        _patch_save_dirs(monkeypatch, tmp_path, "local")
        _touch(tmp_path / "saves" / "foo.ctx")
        assert resolve_save_path("foo") == tmp_path / "saves" / "foo.ctx"

    def test_found_in_central_only(self, monkeypatch, tmp_path):
        """A save that exists only in the central dir is found there."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        _patch_save_dirs(monkeypatch, tmp_path, "local", tmp_path / "global")
        _touch(tmp_path / "global" / "foo.ctx")
        assert resolve_save_path("foo") == tmp_path / "global" / "foo.ctx"

    def test_local_wins_on_collision(self, monkeypatch, tmp_path):
        """Same name in both dirs → project-local is preferred."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        _patch_save_dirs(monkeypatch, tmp_path, "local", tmp_path / "global")
        _touch(tmp_path / "saves" / "foo.ctx")
        _touch(tmp_path / "global" / "foo.ctx")
        assert resolve_save_path("foo") == tmp_path / "saves" / "foo.ctx"

    def test_not_found_local_mode_writes_local(self, monkeypatch, tmp_path):
        """No file anywhere + local config → path in the local dir."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        _patch_save_dirs(monkeypatch, tmp_path, "local")
        assert resolve_save_path("foo") == tmp_path / "saves" / "foo.ctx"

    def test_not_found_central_mode_writes_central(self, monkeypatch, tmp_path):
        """No file anywhere + central config → path in the central dir."""
        monkeypatch.setenv("AGENT13_SAVES_DIR", str(tmp_path / "saves"))
        _patch_save_dirs(monkeypatch, tmp_path, "central", tmp_path / "global")
        assert resolve_save_path("foo") == tmp_path / "global" / "foo.ctx"


# ---------------------------------------------------------------------------
# count_saves
# ---------------------------------------------------------------------------


class TestCountSaves:
    """count_saves classifies with the same rules as /load completion.

    Regression: /status used the central name pattern in local mode, so the
    auto count was always 0 and the manual count included auto-saves.
    """

    def test_local_mode_splits_by_pattern(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _patch_save_dirs(monkeypatch, tmp_path, "local")
        saves = tmp_path / ".agent13" / "saves"
        _touch(saves / "2026-09-22.ctx")  # date-only → auto
        _touch(saves / "manual-a.ctx")
        _touch(saves / "manual-b.ctx")
        assert count_saves() == (1, 2)

    def test_local_mode_empty(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _patch_save_dirs(monkeypatch, tmp_path, "local")
        assert count_saves() == (0, 0)

    def test_central_mode_counts_dirs_separately(self, monkeypatch, tmp_path):
        proj = tmp_path / "proj"
        proj.mkdir()
        monkeypatch.chdir(proj)
        _patch_save_dirs(monkeypatch, tmp_path, "central", tmp_path / "global")
        _touch(proj / ".agent13" / "saves" / "manual.ctx")
        # This project's auto-save in the central dir
        _touch(tmp_path / "global" / "proj-2026-09-22.ctx")
        # Another project's auto-save — must not be counted
        _touch(tmp_path / "global" / "otherproj-2026-09-22.ctx")
        assert count_saves() == (1, 1)

    def test_same_dir_home_case(self, monkeypatch, tmp_path):
        """Running from the home dir: auto and manual dirs are the same.

        Classification falls back to the name pattern; a central-era
        project-prefixed file is manual, a date-only file is auto.
        """
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.chdir(home)
        _patch_save_dirs(monkeypatch, tmp_path, "local")
        saves = home / ".agent13" / "saves"
        _touch(saves / "2026-09-22.ctx")
        _touch(saves / "simon-2026-06-15.ctx")
        assert count_saves() == (1, 1)
