"""The per-project pins store: the project's own file.

Pins live at ``<project>/.agent13/pins.toml`` since 2026-12-12 - the file IS
the project, so a folder rename no longer orphans its pins. These tests pin
the storage contract the typed helpers rely on:

  * a write lands in the project's OWN file - there is no other store;
  * a scalar section stores its value under a semantic key (``mode``,
    ``enabled``, ``collapsed``, ``level``) and a map section (``[mcp]``,
    ``[tools]``) stores one ``name = "on"|"off"`` line per pin;
  * a failed local write RAISES rather than silently writing elsewhere;
  * a section this version does not know survives a rewrite.
"""

import tomllib

import pytest

from agent13 import pins
from agent13.config_paths import get_config_dir


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Temp config dir + temp project dir as cwd."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(cfg_dir))
    proj = tmp_path / "project"
    proj.mkdir()
    monkeypatch.chdir(proj)
    return proj


def _read_local(proj):
    return tomllib.loads(pins.local_pins_file(proj).read_text(encoding="utf-8"))


class TestLocalStore:
    """Where a write goes, and the file's shape."""

    def test_a_write_lands_in_the_project_file(self, env):
        pins.pin_devel(True, env)
        assert pins.local_pins_file(env).exists()
        assert pins.get_pinned_devel(env) is True

    def test_no_central_file_is_written(self, env):
        pins.pin_devel(True, env)
        pins.set_mcp_pin("windows", "off", env)
        assert not (get_config_dir() / "pins.toml").exists()

    def test_no_path_key_the_file_is_the_project(self, env):
        pins.pin_devel(True, env)
        assert _read_local(env) == {"devel": {"enabled": True}}

    def test_scalar_sections_use_their_semantic_keys(self, env):
        pins.pin_devel(False, env)
        pins.pin_reasoning(True, env)
        pins.pin_toolview(False, env)
        pins.pin_reasoning_effort("high", env)
        pins.pin_reasoning_quick(":nothink", env)
        pins.pin_remove_api_reasoning(True, env)
        pins.pin_tool_calls_in_reasoning("execute", env)
        from agent13.sandbox import SandboxMode, pin_sandbox_mode

        pin_sandbox_mode(SandboxMode.PERMISSIVE_CLOSED, env)

        data = _read_local(env)
        assert data["devel"] == {"enabled": False}
        assert data["reasoning"] == {"collapsed": True}
        assert data["toolview"] == {"collapsed": False}
        assert data["reasoning_effort"] == {"level": "high"}
        assert data["reasoning_quick"] == {"level": ":nothink"}
        assert data["remove_api_reasoning"] == {"enabled": True}
        assert data["tool_calls_in_reasoning"] == {"mode": "execute"}
        assert data["sandbox"] == {"mode": "permissive-closed"}

    def test_every_section_round_trips(self, env):
        """Read back through the typed helpers, one per pin type."""
        from agent13.sandbox import SandboxMode, get_pinned_sandbox_mode
        from agent13.sandbox import pin_sandbox_mode

        pin_sandbox_mode(SandboxMode.RESTRICTIVE_OPEN, env)
        pins.pin_devel(True, env)
        pins.pin_reasoning(True, env)
        pins.pin_toolview(False, env)
        pins.pin_reasoning_effort("medium", env)
        pins.pin_reasoning_quick("low", env)
        pins.pin_remove_api_reasoning(False, env)
        pins.pin_tool_calls_in_reasoning("notify", env)
        pins.set_mcp_pin("windows", "off", env)
        pins.set_tool_pin("command", "off", env)

        assert get_pinned_sandbox_mode(env) is SandboxMode.RESTRICTIVE_OPEN
        assert pins.get_pinned_devel(env) is True
        assert pins.get_pinned_reasoning(env) is True
        assert pins.get_pinned_toolview(env) is False
        assert pins.get_pinned_reasoning_effort(env) == "medium"
        assert pins.get_pinned_reasoning_quick(env) == "low"
        assert pins.get_pinned_remove_api_reasoning(env) is False
        assert pins.get_pinned_tool_calls_in_reasoning(env) == "notify"
        assert pins.get_mcp_pins(env) == {"windows": "off"}
        assert pins.get_tool_pins(env) == {"command": "off"}

    def test_map_sections_are_flat_tables(self, env):
        pins.set_mcp_pin("windows", "off", env)
        pins.set_tool_pin("square_number", "off", env)
        text = pins.local_pins_file(env).read_text(encoding="utf-8")
        assert "[mcp]\nwindows = \"off\"" in text
        assert "[tools]\nsquare_number = \"off\"" in text

    def test_removing_one_pin_keeps_the_others(self, env):
        pins.pin_devel(True, env)
        pins.pin_reasoning(True, env)
        assert pins.unpin_devel(env) is True
        assert pins.get_pinned_devel(env) is None
        assert pins.get_pinned_reasoning(env) is True
        assert "devel" not in _read_local(env)

    def test_an_unknown_section_survives_a_rewrite(self, env):
        """A hand-edited (or newer-version) section must not be dropped."""
        pins.pin_devel(True, env)
        path = pins.local_pins_file(env)
        path.write_text(
            path.read_text(encoding="utf-8") + '\n[future_pin]\nthing = "x"\n',
            encoding="utf-8",
        )
        assert pins.load_local_pins(env)["future_pin"] == {"thing": "x"}

        pins.pin_devel(False, env)  # any later write rewrites the file
        assert _read_local(env)["future_pin"] == {"thing": "x"}

    def test_a_folder_rename_keeps_the_pins(self, env, monkeypatch):
        """THE acceptance proof for storing pins in the project.

        The central store was keyed by the resolved absolute path, so renaming
        the project folder silently orphaned every pin. The file IS the
        project now, so the pins come along.
        """
        pins.pin_devel(True, env)
        pins.set_mcp_pin("windows", "off", env)

        # Step out of the folder first: Windows refuses to rename a
        # directory that is the process's current directory.
        monkeypatch.chdir(env.parent)
        renamed = env.parent / "renamed-project"
        env.rename(renamed)

        assert pins.get_pinned_devel(renamed) is True
        assert pins.get_mcp_pins(renamed) == {"windows": "off"}

    def test_two_projects_do_not_see_each_other(self, env, tmp_path):
        other = tmp_path / "other"
        other.mkdir()
        pins.pin_devel(True, env)
        assert pins.get_pinned_devel(env) is True
        assert pins.get_pinned_devel(other) is None
        assert not pins.local_pins_file(other).exists()


class TestWriteFailure:
    """A failed local write must surface, not silently write elsewhere.

    The failure is forced portably: a FILE where the ``.agent13/`` directory
    has to go. ``os.chmod`` cannot do it - on Windows the read-only attribute
    does not stop a directory being written to.
    """

    def test_a_failed_local_write_raises(self, env):
        (env / ".agent13").write_text("not a directory")
        with pytest.raises(OSError):
            pins.pin_devel(True, env)
        assert not (get_config_dir() / "pins.toml").exists(), (
            "a failed local write must not write anywhere else"
        )
