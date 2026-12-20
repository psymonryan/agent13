#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "pytest>=7.0.0",
#     "pytest-asyncio>=0.21.0",
# ]
# ///
"""Per-project MCP pins - wiring tests.

The feature, in one line: a server can be switched on/off FOR THIS PROJECT
without editing the global config, and the change applies at the next user
turn. Three layers, tested here:

  * ``agent13/pins.py`` - the ``[mcp]`` section (a per-project MAP, so it is
    the first pin type that is not a scalar);
  * ``agent13/config.py`` - the global ``enabled`` default, and the ONE
    resolution rule (global first, then the pin overrides it both ways);
  * ``agent13/core.py`` + ``agent13/commands.py`` - the deferred apply cycle
    and the ``/mcp on|off|reset|configure`` verbs.
"""

import textwrap
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent13 import pins
from agent13.commands import execute_mcp
from agent13.config import (
    Config,
    MCPServerConfig,
    effective_mcp_servers,
    mcp_server_state,
)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Temp config dir (pins file) + temp project dir (cwd)."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(cfg_dir))
    proj = tmp_path / "project"
    proj.mkdir()
    monkeypatch.chdir(proj)
    return proj


def _write_config(cfg_dir: Path, body: str) -> Config:
    (cfg_dir / "config.toml").write_text(textwrap.dedent(body))
    return Config.from_file_or_empty()


def _server(name, enabled=True):
    return MCPServerConfig(
        name=name, transport="stdio", command="npx", enabled=enabled
    )


class TestPinsStorage:
    def test_round_trip(self, isolated):
        assert pins.get_mcp_pins(isolated) == {}
        pins.set_mcp_pin("windows", "off", isolated)
        pins.set_mcp_pin("filesystem", "on", isolated)
        assert pins.get_mcp_pins(isolated) == {"windows": "off", "filesystem": "on"}

    def test_written_as_a_flat_table(self, isolated):
        """Hand-editable: one ``name = "state"`` line per pinned server.

        The project's own file has no path key, so ``[mcp]`` is a flat table
        rather than the central store's ``[mcp."/abs/path"]`` nesting.
        """
        pins.set_mcp_pin("windows", "off", isolated)
        text = pins.local_pins_file(isolated).read_text()
        assert "[mcp]" in text
        assert 'windows = "off"' in text

    def test_coexists_with_scalar_sections(self, isolated):
        pins.set_pinned(pins.SECTION_DEVEL, True, isolated)
        pins.set_mcp_pin("windows", "off", isolated)
        assert pins.get_pinned_devel(isolated) is True
        assert pins.get_mcp_pins(isolated) == {"windows": "off"}

    def test_remove_one_server_keeps_the_others(self, isolated):
        pins.set_mcp_pin("windows", "off", isolated)
        pins.set_mcp_pin("filesystem", "on", isolated)
        assert pins.remove_mcp_pin("windows", isolated) is True
        assert pins.get_mcp_pins(isolated) == {"filesystem": "on"}

    def test_removing_the_last_server_drops_the_section(self, isolated):
        pins.set_mcp_pin("windows", "off", isolated)
        pins.remove_mcp_pin("windows", isolated)
        assert pins.get_mcp_pins(isolated) == {}
        # The TABLE is gone, not merely empty. Match the table header, not the
        # bare word: the file's own comment names /mcp.
        assert "[mcp]" not in pins.local_pins_file(isolated).read_text()

    def test_remove_returns_false_when_there_is_no_pin(self, isolated):
        assert pins.remove_mcp_pin("windows", isolated) is False

    def test_state_is_validated(self, isolated):
        with pytest.raises(ValueError):
            pins.set_mcp_pin("windows", "maybe", isolated)

    def test_a_windows_style_path_round_trips(self, isolated):
        """The MAP's table header escapes backslashes - a Windows-only risk.

        On macOS a project path has no backslashes, so this escaping is never
        exercised locally: ``[mcp."C:\\\\Users\\\\Admin\\\\proj"]`` has to decode
        back to the exact key the lookup uses. Written through save_pins with a
        literal Windows key so the test proves the same thing on every OS.
        """
        key = "C:\\Users\\Admin\\proj"
        pins.save_pins({pins.SECTION_MCP: {key: {"windows": "off"}}})
        text = Path(pins._get_pins_file()).read_text()
        assert r'[mcp."C:\\Users\\Admin\\proj"]' in text, text
        assert pins.load_pins()[pins.SECTION_MCP][key] == {"windows": "off"}

    def test_a_hand_edited_scalar_does_not_crash_a_write(self, isolated):
        """The value slot is a MAP; a stray scalar must not raise on write."""
        pins.set_pinned(pins.SECTION_MCP, "oops", isolated)
        pins.set_mcp_pin("windows", "off", isolated)
        assert pins.get_mcp_pins(isolated) == {"windows": "off"}


class TestConfigEnabled:
    def test_default_is_enabled(self):
        assert MCPServerConfig(name="x", transport="stdio").enabled is True

    def test_parsed_from_the_file(self, isolated):
        cfg = _write_config(
            Path(pins._get_pins_file()).parent,
            """
            [[mcp_servers]]
            name = "windows"
            transport = "stdio"
            command = "npx"

            [[mcp_servers]]
            name = "legacy"
            transport = "stdio"
            command = "npx"
            enabled = false
            """,
        )
        assert [(s.name, s.enabled) for s in cfg.mcp_servers] == [
            ("windows", True),
            ("legacy", False),
        ]

    def test_non_bool_is_rejected(self):
        errors = MCPServerConfig(
            name="x", transport="stdio", command="npx", enabled="no"
        ).validate()
        assert any("enabled" in e for e in errors)


class TestResolution:
    def test_absent_pin_inherits_the_global_default(self):
        cfg = Config(mcp_servers=[_server("a"), _server("b", enabled=False)])
        assert [s.name for s in effective_mcp_servers(cfg, {})] == ["a"]
        assert mcp_server_state(cfg.mcp_servers[0], {}) == (True, "default")
        assert mcp_server_state(cfg.mcp_servers[1], {}) == (False, "global")

    def test_a_pin_turns_a_server_off_for_this_project(self):
        cfg = Config(mcp_servers=[_server("a")])
        assert effective_mcp_servers(cfg, {"a": "off"}) == []
        assert mcp_server_state(cfg.mcp_servers[0], {"a": "off"}) == (False, "pinned")

    def test_a_pin_turns_a_globally_disabled_server_back_on(self):
        """Half the point of the feature: the override works BOTH ways."""
        cfg = Config(mcp_servers=[_server("a", enabled=False)])
        assert [s.name for s in effective_mcp_servers(cfg, {"a": "on"})] == ["a"]
        assert mcp_server_state(cfg.mcp_servers[0], {"a": "on"}) == (True, "pinned")

    def test_connection_order_is_preserved(self):
        cfg = Config(mcp_servers=[_server("a"), _server("b"), _server("c")])
        assert [s.name for s in effective_mcp_servers(cfg, {"b": "off"})] == ["a", "c"]


class TestApplyCycle:
    """`mark_tool_config_dirty` is INERT; the work happens at a turn boundary."""

    def _agent(self, monkeypatch, effective=None):
        from agent13.core import Agent

        agent = Agent(MagicMock(), model="test-model")
        agent._mcp_server_configs = [_server("windows"), _server("legacy")]
        if effective is None:
            effective = [_server("windows")]
        monkeypatch.setattr(
            Agent,
            "effective_mcp_server_configs",
            lambda self: list(effective),
        )
        return agent

    def test_marking_is_inert(self, monkeypatch):
        agent = self._agent(monkeypatch)
        agent.disconnect_mcp = AsyncMock()
        agent.mark_tool_config_dirty()
        assert agent._tool_config_dirty is True
        assert not agent.disconnect_mcp.called, "a pin write must not reconnect"

    @pytest.mark.asyncio
    async def test_apply_disconnects_reconnects_and_rebuilds(self, monkeypatch):
        from agent13 import core

        agent = self._agent(monkeypatch)
        built = []

        class FakeManager:
            def __init__(self, servers):
                built.append([s.name for s in servers])

            def set_event_callback(self, cb):
                self.cb = cb

            async def connect_all(self):
                built.append("connected")

        monkeypatch.setattr(core, "_get_mcp_manager_class", lambda: FakeManager)
        rebuilt = []
        monkeypatch.setattr(agent, "_rebuild_tools", lambda: rebuilt.append(True))

        agent.mark_tool_config_dirty()
        await agent._apply_tool_config_changes()

        assert built == [["windows"], "connected"], (
            "the manager must be rebuilt from the EFFECTIVE set, then connected"
        )
        assert rebuilt == [True], "the built-in tool list is rebuilt too"
        assert agent._tool_config_dirty is False, "the flag is cleared"

    @pytest.mark.asyncio
    async def test_nothing_effective_still_clears_the_flag(self, monkeypatch):
        """Pinning every server off must not leave the change pending."""
        from agent13 import core

        agent = self._agent(monkeypatch, effective=[])
        monkeypatch.setattr(core, "_get_mcp_manager_class", lambda: MagicMock())
        monkeypatch.setattr(agent, "_rebuild_tools", lambda: None)
        agent.disconnect_mcp = AsyncMock()

        agent.mark_tool_config_dirty()
        await agent._apply_tool_config_changes()

        assert agent.mcp is None
        assert agent._tool_config_dirty is False


class TestCompletion:
    """`/mcp <tab>` - the verbs, then the server names from the config.

    Span-based, like /reasoning: the partial is EVERYTHING after "/mcp " and
    the chosen match replaces that whole span. So the second level must
    return "on windows", never a bare "windows" - the latter would silently
    wipe the verb the user had already typed.
    """

    @pytest.fixture
    def agent(self, isolated, monkeypatch):
        cfg = _write_config(
            Path(pins._get_pins_file()).parent,
            """
            [[mcp_servers]]
            name = "windows"
            transport = "stdio"
            command = "npx"

            [[mcp_servers]]
            name = "legacy"
            transport = "stdio"
            command = "npx"
            enabled = false
            """,
        )
        monkeypatch.setattr("agent13.config.get_config", lambda: cfg)
        return MagicMock()

    def test_the_verbs_are_offered(self, agent):
        from agent13.commands import complete_param

        options = complete_param("mcp", agent, "", "/mcp")
        for verb in ("configure", "on", "off", "reset", "connect", "disconnect"):
            assert verb in options

    def test_a_partial_verb_filters(self, agent):
        from agent13.commands import complete_param

        assert complete_param("mcp", agent, "co", "/mcp co") == [
            "configure",
            "connect",
        ]

    def test_server_names_follow_on_off_and_reset(self, agent):
        from agent13.commands import complete_param

        for verb in ("on", "off", "reset"):
            assert complete_param("mcp", agent, verb, f"/mcp {verb}") == [
                f"{verb} legacy",
                f"{verb} windows",
            ]

    def test_a_partial_name_filters(self, agent):
        from agent13.commands import complete_param

        assert complete_param("mcp", agent, "on wi", "/mcp on wi") == ["on windows"]

    def test_the_verb_is_never_wiped(self, agent):
        """The trap: the match REPLACES the whole span after '/mcp '."""
        from agent13.commands import complete_param

        for option in complete_param("mcp", agent, "off", "/mcp off"):
            assert option.startswith("off "), option

    def test_configure_takes_no_argument(self, agent):
        from agent13.commands import complete_param

        assert complete_param("mcp", agent, "configure ", "/mcp configure ") == []

    def test_no_servers_configured_offers_nothing(self, monkeypatch, isolated):
        from agent13.commands import complete_param
        from agent13.config import Config

        monkeypatch.setattr("agent13.config.get_config", lambda: Config())
        assert complete_param("mcp", MagicMock(), "on ", "/mcp on ") == []


class TestCommands:
    @pytest.fixture
    def cfg(self, isolated, monkeypatch):
        cfg = _write_config(
            Path(pins._get_pins_file()).parent,
            """
            [[mcp_servers]]
            name = "windows"
            transport = "stdio"
            command = "npx"

            [[mcp_servers]]
            name = "legacy"
            transport = "stdio"
            command = "npx"
            enabled = false
            """,
        )
        monkeypatch.setattr("agent13.config.get_config", lambda: cfg)
        agent = MagicMock()
        agent._mcp_server_configs = cfg.mcp_servers
        agent.mcp = None
        return cfg, agent

    def test_pin_off_names_the_source_and_the_timing(self, cfg, isolated):
        _cfg, agent = cfg
        result = execute_mcp(agent, "off windows")
        assert result.success
        assert "off for this project" in result.message
        assert "was on (default)" in result.message
        assert "next message" in result.message
        assert pins.get_mcp_pins() == {"windows": "off"}
        agent.mark_tool_config_dirty.assert_called_once()

    def test_pin_on_revives_a_globally_disabled_server(self, cfg):
        _cfg, agent = cfg
        result = execute_mcp(agent, "on legacy")
        assert result.success
        assert "on for this project" in result.message
        assert "was off (global)" in result.message
        assert pins.get_mcp_pins() == {"legacy": "on"}

    def test_unknown_server_lists_the_names(self, cfg):
        _cfg, agent = cfg
        result = execute_mcp(agent, "off nope")
        assert not result.success
        assert "nope" in result.message
        assert "legacy" in result.message and "windows" in result.message
        assert pins.get_mcp_pins() == {}, "nothing is written for an unknown name"
        agent.mark_tool_config_dirty.assert_not_called()

    def test_missing_server_is_a_usage_error(self, cfg):
        _cfg, agent = cfg
        result = execute_mcp(agent, "off")
        assert not result.success
        assert "Usage: /mcp off <server>" in result.message

    def test_reset_clears_the_pin(self, cfg):
        _cfg, agent = cfg
        execute_mcp(agent, "off windows")
        result = execute_mcp(agent, "reset windows")
        assert result.success
        assert "pin cleared" in result.message
        assert "now on (default)" in result.message
        assert pins.get_mcp_pins() == {}

    def test_reset_without_a_pin_says_so(self, cfg):
        _cfg, agent = cfg
        result = execute_mcp(agent, "reset windows")
        assert result.success
        assert "no project pin to clear" in result.message

    def test_listing_is_source_aware(self, cfg):
        _cfg, agent = cfg
        execute_mcp(agent, "off windows")
        message = execute_mcp(agent, "").message
        assert "windows: off (pinned)" in message
        assert "legacy: off (global)" in message

    def test_configure_asks_the_front_end_for_the_panel(self, cfg):
        _cfg, agent = cfg
        result = execute_mcp(agent, "configure")
        assert result.success
        assert result.data.get("mcp_configure") is True
        assert "MCP servers for this project" in result.message, (
            "front-ends without a panel render this text"
        )

    def test_usage_lists_the_new_verbs(self, cfg):
        _cfg, agent = cfg
        message = execute_mcp(agent, "bogus").message
        for verb in ("configure", "on|off", "reset"):
            assert verb in message
