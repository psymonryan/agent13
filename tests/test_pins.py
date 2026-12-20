"""The per-project pins store: the project's own file, and the migration.

Pins live at ``<project>/.agent13/pins.toml`` since 2026-12-12 - the file IS
the project, so a folder rename no longer orphans its pins. These tests pin
the storage contract the typed helpers rely on:

  * a write lands in the project's OWN file, never the central one;
  * a scalar section stores its value under a semantic key (``mode``,
    ``enabled``, ``collapsed``, ``level``) and a map section (``[mcp]``,
    ``[tools]``) stores one ``name = "on"|"off"`` line per pin;
  * a project with no local file is still READ from the legacy central store;
  * ``migrate_project_pins`` writes the local file FIRST and only then prunes
    that project's central entries, and is a no-op once a local file exists;
  * a failed local write RAISES rather than falling back to the central store,
    so the two stores cannot diverge;
  * a section this version does not know survives a rewrite.
"""

import tomllib

import pytest

from agent13 import pins


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Temp config dir (the central store) + temp project dir as cwd."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(cfg_dir))
    proj = tmp_path / "project"
    proj.mkdir()
    monkeypatch.chdir(proj)
    return proj


def _read_local(proj):
    return tomllib.loads(pins.local_pins_file(proj).read_text(encoding="utf-8"))


def _read_central():
    return tomllib.loads(pins._get_pins_file().read_text(encoding="utf-8"))


class TestLocalStore:
    """Where a write goes, and the file's shape."""

    def test_a_write_lands_in_the_project_file(self, env):
        pins.pin_devel(True, env)
        assert pins.local_pins_file(env).exists()
        assert pins.get_pinned_devel(env) is True

    def test_the_central_file_is_never_written(self, env):
        pins.pin_devel(True, env)
        pins.set_mcp_pin("windows", "off", env)
        assert not pins._get_pins_file().exists()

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


class TestCentralFallback:
    """A project not yet migrated keeps working, read from the old store."""

    def test_an_unmigrated_project_reads_from_central(self, env):
        key = str(env.resolve())
        pins.save_pins(
            {
                pins.SECTION_DEVEL: {key: True},
                pins.SECTION_MCP: {key: {"windows": "off"}},
            }
        )
        assert not pins.local_pins_file(env).exists()
        assert pins.get_pinned_devel(env) is True
        assert pins.get_mcp_pins(env) == {"windows": "off"}

    def test_a_write_carries_the_central_pins_across(self, env):
        """The first write migrates by construction: it persists the whole set."""
        key = str(env.resolve())
        pins.save_pins({pins.SECTION_DEVEL: {key: True}})
        pins.set_mcp_pin("windows", "off", env)
        assert pins.get_pinned_devel(env) is True
        assert pins.get_mcp_pins(env) == {"windows": "off"}

    def test_the_local_file_wins_once_it_exists(self, env):
        key = str(env.resolve())
        pins.save_pins({pins.SECTION_DEVEL: {key: True}})
        pins.save_local_pins({pins.SECTION_DEVEL: False}, env)
        assert pins.get_pinned_devel(env) is False


class TestMigration:
    """``migrate_project_pins``: local first, then prune, never wholesale."""

    def test_entries_move_to_the_project_file(self, env):
        key = str(env.resolve())
        pins.save_pins(
            {
                pins.SECTION_DEVEL: {key: True},
                pins.SECTION_SANDBOX: {key: "off"},
                pins.SECTION_MCP: {key: {"windows": "off"}},
                pins.SECTION_TOOLS: {key: {"command": "off"}},
            }
        )
        assert pins.migrate_project_pins(env) is True

        assert _read_local(env) == {
            "devel": {"enabled": True},
            "sandbox": {"mode": "off"},
            "mcp": {"windows": "off"},
            "tools": {"command": "off"},
        }
        assert pins.get_pinned_devel(env) is True
        assert pins.get_mcp_pins(env) == {"windows": "off"}
        assert pins.get_tool_pins(env) == {"command": "off"}

    def test_the_projects_central_entries_are_removed(self, env):
        key = str(env.resolve())
        pins.save_pins({pins.SECTION_DEVEL: {key: True}})
        pins.migrate_project_pins(env)
        assert pins.SECTION_DEVEL not in _read_central()

    def test_other_projects_are_left_alone(self, env):
        key = str(env.resolve())
        pins.save_pins(
            {
                pins.SECTION_DEVEL: {key: True, "/elsewhere": False},
                pins.SECTION_SANDBOX: {"/elsewhere": "off"},
            }
        )
        pins.migrate_project_pins(env)
        central = _read_central()
        assert central[pins.SECTION_DEVEL] == {"/elsewhere": False}
        assert central[pins.SECTION_SANDBOX] == {"/elsewhere": "off"}

    def test_it_is_idempotent(self, env):
        key = str(env.resolve())
        pins.save_pins({pins.SECTION_DEVEL: {key: True}})
        assert pins.migrate_project_pins(env) is True
        assert pins.migrate_project_pins(env) is False
        assert pins.get_pinned_devel(env) is True

    def test_nothing_to_move_is_a_no_op(self, env):
        assert pins.migrate_project_pins(env) is False
        assert not pins.local_pins_file(env).exists()

    def test_an_unrelated_project_gets_no_file(self, env, tmp_path):
        pins.save_pins({pins.SECTION_DEVEL: {"/somewhere/else": True}})
        other = tmp_path / "other"
        other.mkdir()
        assert pins.migrate_project_pins(other) is False
        assert not pins.local_pins_file(other).exists()

    def test_a_local_file_short_circuits_it(self, env):
        """Local wins; the central entry is left as a harmless orphan."""
        key = str(env.resolve())
        pins.save_pins({pins.SECTION_DEVEL: {key: True}})
        pins.save_local_pins({pins.SECTION_DEVEL: False}, env)
        assert pins.migrate_project_pins(env) is False
        assert pins.get_pinned_devel(env) is False
        assert _read_central()[pins.SECTION_DEVEL] == {key: True}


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
        assert not pins._get_pins_file().exists(), (
            "a failed local write must not fall back to the central store"
        )

    def test_a_failed_migration_is_non_fatal(self, env):
        key = str(env.resolve())
        pins.save_pins({pins.SECTION_DEVEL: {key: True}})
        (env / ".agent13").write_text("not a directory")
        assert pins.migrate_project_pins(env) is False
        # The central entry is untouched, so the pin still reads.
        assert pins.get_pinned_devel(env) is True
