#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "pytest>=7.0.0",
#     "pytest-asyncio>=0.21.0",
# ]
# ///
"""Per-project TOOL pins - wiring tests.

The feature, in one line: a built-in tool can be switched on/off FOR THIS
PROJECT without editing the global config, and the change applies at the next
user turn. Four layers, tested here:

  * ``agent13/pins.py`` - the ``[tools]`` section, the same per-project MAP
    shape as ``[mcp]`` (``{tool_name: "on"|"off"}``, exact names, no globs);
  * ``tools/__init__.py`` - the pin is a POST-filter on the exact name,
    evaluated after the config whitelist/blacklist rule and deliberately NOT
    merged into its lists: a non-empty ``enabled_tools`` means whitelist mode,
    so merging a pinned name into it would hide every tool it does not name;
  * ``agent13/config.py`` - ``tool_state``: is the tool available, and WHO
    decided (``pinned`` / ``global`` / ``default``);
  * ``agent13/commands.py`` + ``agent13/core.py`` - ``/tools
    on|off|reset|configure`` and the deferred apply.
"""

import textwrap
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agent13 import pins
from agent13.commands import execute_tools, tool_rows
from agent13.config_paths import get_config_dir
from agent13.config import Config, tool_state
from tools import apply_tool_filter, get_filtered_tools

REPO_ROOT = Path(__file__).resolve().parents[1]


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


@pytest.fixture
def with_config(isolated, monkeypatch):
    """Write a config.toml and make ``get_config()`` return it.

    ``get_config()`` memoises, so a test that writes a config FILE must also
    patch the reader - otherwise it gets whatever an earlier test cached.
    """

    def _apply(body: str) -> Config:
        cfg = _write_config(get_config_dir(), body)
        monkeypatch.setattr("agent13.config.get_config", lambda: cfg)
        return cfg

    return _apply


def _agent(offered=("read_file", "write_file", "run_command")):
    """A stub agent carrying the one thing /tools reads: the live tool list.

    ``MagicMock`` supplies ``mark_tool_config_dirty``, which the command calls
    and the tests assert on.
    """
    agent = MagicMock()
    agent.tools = [{"function": {"name": n}} for n in offered]
    return agent


class _FakeMCP:
    """The one thing /tools reads from the MCP manager: the connected names."""

    def __init__(self, connected=None):
        self._connected = connected or {}

    def get_connected_tool_names(self):
        return {k: list(v) for k, v in self._connected.items()}


def _mcp_agent(connected=None, offered=("read_file", "run_command")):
    """A stub agent with a connected MCP manager behind it."""
    agent = _agent(offered)
    agent.mcp = _FakeMCP(connected)
    return agent


# ── Storage ──────────────────────────────────────────────────────────────────


class TestPinsStorage:
    def test_round_trip(self, isolated):
        assert pins.get_tool_pins(isolated) == {}
        pins.set_tool_pin("run_command", "off", isolated)
        pins.set_tool_pin("tui_launch", "on", isolated)
        assert pins.get_tool_pins(isolated) == {
            "run_command": "off",
            "tui_launch": "on",
        }

    def test_written_as_a_flat_table(self, isolated):
        """Hand-editable: one ``name = "state"`` line per pinned tool.

        The project's own file has no path key, so ``[tools]`` is a flat table
        rather than the central store's ``[tools."/abs/path"]`` nesting.
        """
        pins.set_tool_pin("run_command", "off", isolated)
        text = pins.local_pins_file(isolated).read_text()
        assert "[tools]" in text
        assert 'run_command = "off"' in text

    def test_the_mcp_and_tools_sections_coexist(self, isolated):
        pins.set_mcp_pin("windows", "off", isolated)
        pins.set_tool_pin("run_command", "off", isolated)
        assert pins.get_mcp_pins(isolated) == {"windows": "off"}
        assert pins.get_tool_pins(isolated) == {"run_command": "off"}

    def test_remove_one_tool_keeps_the_others(self, isolated):
        pins.set_tool_pin("run_command", "off", isolated)
        pins.set_tool_pin("edit_file", "on", isolated)
        assert pins.remove_tool_pin("run_command", isolated) is True
        assert pins.get_tool_pins(isolated) == {"edit_file": "on"}

    def test_removing_the_last_tool_drops_the_table(self, isolated):
        pins.set_tool_pin("run_command", "off", isolated)
        pins.remove_tool_pin("run_command", isolated)
        assert pins.get_tool_pins(isolated) == {}
        assert "[tools]" not in pins.local_pins_file(isolated).read_text()

    def test_remove_returns_false_when_there_is_no_pin(self, isolated):
        assert pins.remove_tool_pin("run_command", isolated) is False

    def test_state_is_validated(self, isolated):
        with pytest.raises(ValueError):
            pins.set_tool_pin("run_command", "maybe", isolated)

    def test_the_store_does_not_validate_names(self, isolated):
        """A name the registry never heard of is still storable.

        Validation belongs to the COMMAND (a typo must be an error). The store
        staying dumb is what lets a pin survive a tool being renamed: the row
        stays listed as "(not available)" so it can be cleared.
        """
        pins.set_tool_pin("no_such_tool", "off", isolated)
        assert pins.get_tool_pins(isolated) == {"no_such_tool": "off"}


# ── The filter ───────────────────────────────────────────────────────────────


class TestFilter:
    def test_a_pin_off_excludes_a_tool_the_config_allows(self):
        assert apply_tool_filter("run_command", None, None) is True
        assert apply_tool_filter("run_command", None, None, {"run_command": "off"}) is False

    def test_a_pin_on_revives_a_blacklisted_tool(self):
        assert apply_tool_filter("run_command", None, ["run_command"]) is False
        assert (
            apply_tool_filter("run_command", None, ["run_command"], {"run_command": "on"}) is True
        )

    def test_a_pin_on_beats_the_whitelist_without_flipping_it(self):
        """The design point, in one test.

        A naive MERGE would add the pinned name to ``enabled_tools`` - which is
        already non-empty here, so nothing changes by luck; the trap is the
        other direction: adding a name to an EMPTY whitelist turns the whole
        filter into whitelist mode and hides every other tool. A post-filter
        can add one tool without touching the rest.
        """
        # A whitelist of one, plus a pin: the pin adds a tool, the whitelist
        # still hides everything else.
        assert apply_tool_filter("read_file", ["read_file"], None) is True
        assert apply_tool_filter("write_file", ["read_file"], None) is False
        assert (
            apply_tool_filter("write_file", ["read_file"], None, {"write_file": "on"})
            is True
        )
        assert (
            apply_tool_filter("run_command", ["read_file"], None, {"write_file": "on"})
            is False
        )

    def test_no_pin_leaves_the_config_rule_alone(self):
        for name in ("read_file", "write_file"):
            assert apply_tool_filter(name, None, None, {}) is True
            assert apply_tool_filter(name, ["read_file"], None, {}) == (
                name == "read_file"
            )
            assert apply_tool_filter(name, None, ["write_file"], {}) == (
                name != "write_file"
            )

    def test_a_pin_is_an_exact_name_not_a_pattern(self):
        """Globs were rejected: a pin decides ONE tool."""
        assert apply_tool_filter("read_file", None, None, {"read": "off"}) is True
        assert apply_tool_filter("read_file", None, None, {"read_file": "off"}) is False

    def test_a_pin_reaches_get_filtered_tools(self):
        names = lambda **kw: {  # noqa: E731
            s["function"]["name"] for s in get_filtered_tools(**kw)
        }
        assert "run_command" in names()
        assert "run_command" not in names(tool_pins={"run_command": "off"})
        assert "tui_launch" not in names()  # devel group, out of mode
        assert "tui_launch" in names(tool_pins={"tui_launch": "on"}, devel=True)

    def test_a_pin_is_honoured_for_mcp_tool_names_too(self):
        """One filter, one meaning - MCP schemas go through the same call.

        MCP tool names are not pinnable from the command yet (that is stage
        two), but the filter must not treat them differently.
        """
        assert apply_tool_filter("mcp__windows__read", None, None) is True
        assert (
            apply_tool_filter(
                "mcp__windows__read", None, None, {"mcp__windows__read": "off"}
            )
            is False
        )


class TestToolState:
    def test_absent_pin_is_default_or_global(self):
        assert tool_state("run_command", [], []) == (True, "default")
        assert tool_state("run_command", [], ["run_command"]) == (False, "global")
        assert tool_state("run_command", ["read_file"], []) == (False, "global")

    def test_a_pin_is_pinned_both_ways(self):
        assert tool_state("run_command", [], [], {"run_command": "off"}) == (False, "pinned")
        assert tool_state("run_command", [], ["run_command"], {"run_command": "on"}) == (
            True,
            "pinned",
        )

    def test_the_state_agrees_with_the_filter(self):
        cases = [
            (None, None),
            (["read_file"], None),
            (None, ["run_command"]),
            (None, None, {"run_command": "off"}),
            (None, ["run_command"], {"run_command": "on"}),
        ]
        for case in cases:
            enabled, disabled = case[0], case[1]
            pins_ = case[2] if len(case) > 2 else None
            on, _source = tool_state("run_command", enabled, disabled, pins_)
            assert on == apply_tool_filter("run_command", enabled, disabled, pins_)


# ── The row shape (shared by the listing and the panel) ──────────────────────


class TestRows:
    def test_a_row_carries_its_state_and_source(self, isolated):
        pins.set_tool_pin("run_command", "off", isolated)
        rows = dict((name, label) for name, label, _on in tool_rows(_agent()))
        assert rows["run_command"] == "off (pinned)"
        assert rows["read_file"] == "on (default)"

    def test_the_third_element_is_the_tick_state(self, isolated):
        pins.set_tool_pin("run_command", "off", isolated)
        ticks = {name: on for name, _label, on in tool_rows(_agent())}
        assert ticks["run_command"] is False
        assert ticks["read_file"] is True

    def test_a_tool_out_of_mode_is_marked_not_available(self, isolated):
        """A devel tool is ON by config but not offered - the label must not lie."""
        rows = dict((name, label) for name, label, _on in tool_rows(_agent()))
        assert rows["tui_launch"] == "on (default) - not available"
        assert "not available" not in rows["run_command"]

    def test_an_off_tool_is_not_marked(self, with_config):
        """The label already explains the absence - no marker on top."""
        with_config(
            """
            disabled_tools = ["run_command"]
            """
        )
        rows = dict((name, label) for name, label, _on in tool_rows(_agent()))
        assert rows["run_command"] == "off (global)"

    def test_a_stale_pinned_name_is_still_listed(self, isolated):
        """A pin on a tool that no longer exists must be clearable."""
        pins.set_tool_pin("no_such_tool", "off", isolated)
        rows = dict((name, label) for name, label, _on in tool_rows(_agent()))
        assert rows["no_such_tool"] == "off (pinned)"

    def test_rows_are_sorted_by_name(self, isolated):
        names = [name for name, _label, _on in tool_rows(_agent())]
        assert names == sorted(names)


# ── The command ──────────────────────────────────────────────────────────────


class TestMcpToolPins:
    """A CONNECTED MCP server's tools are rows, and their URI is the pin key.

    An MCP tool's real name is ``mcp://<server>/<tool>`` - the string the
    schema carries and the string ``apply_tool_filter`` is handed - so the pin
    key IS the tool name and nothing translates between the two. The server
    needs no separate column: it is inside the name, and sorting groups each
    server's tools together.
    """

    CONNECTED = {
        "web_research": [
            "mcp://web_research/web_search",
            "mcp://web_research/crawl_url",
        ],
        "windows": ["mcp://windows/read_file"],
    }

    def _rows(self, agent):
        return {name: label for name, label, _on in tool_rows(agent)}

    def test_a_connected_servers_tools_are_rows(self, isolated):
        rows = self._rows(_mcp_agent(self.CONNECTED))
        assert rows["mcp://web_research/web_search"] == "on (default)"
        assert rows["mcp://windows/read_file"] == "on (default)"

    def test_the_row_name_is_the_pin_key(self, isolated):
        """What the panel shows is what the command takes: one identity."""
        name = "mcp://windows/read_file"
        assert name in self._rows(_mcp_agent(self.CONNECTED))
        result = execute_tools(_mcp_agent(self.CONNECTED), f"off {name}")
        assert result.success
        assert pins.get_tool_pins() == {name: "off"}

    def test_a_connected_tool_is_not_marked_missing(self, isolated):
        """``agent.tools`` holds built-ins only, so the marker needs the manager.

        Getting this wrong marks EVERY MCP row "not available" - the opposite
        of the truth, since the server is connected and the model is being
        offered its tools.
        """
        rows = self._rows(_mcp_agent(self.CONNECTED))
        assert "not available" not in rows["mcp://web_research/web_search"]

    def test_a_disconnected_servers_tools_are_not_rows(self, isolated):
        """Its tool names are learned on connect, so there is nothing to list."""
        rows = self._rows(_mcp_agent({}))
        assert not [name for name in rows if name.startswith("mcp://")]

    def test_an_mcp_tool_off_is_honoured_by_the_filter(self, isolated):
        """The end of the chain: the key the command wrote is the name filtered."""
        execute_tools(_mcp_agent(self.CONNECTED), "off mcp://web_research/web_search")
        stored = pins.get_tool_pins()
        assert (
            apply_tool_filter("mcp://web_research/web_search", [], [], stored) is False
        )
        assert apply_tool_filter("mcp://web_research/crawl_url", [], [], stored) is True

    def test_an_unknown_mcp_name_is_refused(self, isolated):
        result = execute_tools(
            _mcp_agent(self.CONNECTED), "off mcp://web_research/nope"
        )
        assert not result.success
        assert "Unknown tool" in result.message
        assert pins.get_tool_pins() == {}

    def test_a_pin_whose_server_is_gone_is_still_a_row(self, isolated):
        """Still shown, so it can be seen and deselected."""
        pins.set_tool_pin("mcp://old_server/gone", "off", isolated)
        rows = self._rows(_mcp_agent(self.CONNECTED))
        assert rows["mcp://old_server/gone"] == "off (pinned)"

    def test_a_pin_on_while_its_server_is_down_is_marked_missing(self, isolated):
        pins.set_tool_pin("mcp://old_server/gone", "on", isolated)
        rows = self._rows(_mcp_agent({}))
        assert rows["mcp://old_server/gone"] == "on (pinned) - not available"

    def test_a_pin_whose_server_is_gone_can_still_be_cleared(self, isolated):
        """A pin nobody can clear is a trap, so reset accepts the name."""
        pins.set_tool_pin("mcp://old_server/gone", "off", isolated)
        result = execute_tools(_mcp_agent({}), "reset mcp://old_server/gone")
        assert result.success
        assert "pin cleared" in result.message
        assert pins.get_tool_pins() == {}

    def test_the_error_lists_the_mcp_tools_by_server(self, isolated):
        result = execute_tools(_mcp_agent(self.CONNECTED), "off nope")
        assert "Unknown tool: nope" in result.message
        assert "web_research: mcp://web_research/web_search" in result.message
        assert "windows: mcp://windows/read_file" in result.message

    def test_an_agent_without_mcp_is_unchanged(self, isolated):
        agent = _agent()
        agent.mcp = None
        rows = self._rows(agent)
        assert "read_file" in rows
        assert not [name for name in rows if name.startswith("mcp://")]

    def test_a_manager_that_raises_does_not_break_the_listing(self, isolated):
        agent = _agent()
        agent.mcp = MagicMock()
        agent.mcp.get_connected_tool_names.side_effect = RuntimeError("boom")
        assert "read_file" in self._rows(agent)


class TestCommands:
    def test_bare_tools_is_still_the_stats_listing(self, isolated):
        """The pins must not have taken the old /tools over."""
        from agent13.core import ToolStats

        agent = _agent()
        agent.tool_stats = ToolStats()
        result = execute_tools(agent, "")
        assert result.success
        assert "No tool calls yet this session" in result.message
        assert result.pane == "tools"

    def test_pin_off_names_the_source_and_the_timing(self, isolated):
        agent = _agent()
        result = execute_tools(agent, "off run_command")
        assert result.success
        assert "off for this project" in result.message
        assert "was on (default)" in result.message
        assert "next message" in result.message
        assert pins.get_tool_pins() == {"run_command": "off"}
        agent.mark_tool_config_dirty.assert_called_once()

    def test_pin_on_revives_a_blacklisted_tool(self, with_config):
        with_config(
            """
            disabled_tools = ["run_command"]
            """
        )
        agent = _agent()
        result = execute_tools(agent, "on run_command")
        assert result.success
        assert "on for this project" in result.message
        assert "was off (global)" in result.message
        assert pins.get_tool_pins() == {"run_command": "on"}

    def test_unknown_tool_lists_the_names(self, isolated):
        agent = _agent()
        result = execute_tools(agent, "off comamnd")
        assert not result.success
        assert "comamnd" in result.message
        assert "read_file" in result.message and "write_file" in result.message
        assert pins.get_tool_pins() == {}, "nothing is written for an unknown name"
        agent.mark_tool_config_dirty.assert_not_called()

    def test_missing_name_is_a_usage_error(self, isolated):
        result = execute_tools(_agent(), "off")
        assert not result.success
        assert "Usage: /tools off <name>" in result.message
        assert "read_file" in result.message, "the usage lists the valid names"

    def test_an_unknown_verb_is_a_usage_error(self, isolated):
        result = execute_tools(_agent(), "frobnicate")
        assert not result.success
        assert "Usage: /tools" in result.message
        for verb in ("configure", "on|off", "reset"):
            assert verb in result.message

    def test_reset_clears_the_pin(self, isolated):
        agent = _agent()
        execute_tools(agent, "off run_command")
        result = execute_tools(agent, "reset run_command")
        assert result.success
        assert "pin cleared" in result.message
        assert "now on (default)" in result.message
        assert pins.get_tool_pins() == {}

    def test_reset_without_a_pin_says_so(self, isolated):
        result = execute_tools(_agent(), "reset run_command")
        assert result.success
        assert "no project pin to clear" in result.message

    def test_configure_asks_the_front_end_for_the_panel(self, isolated):
        pins.set_tool_pin("run_command", "off", isolated)
        result = execute_tools(_agent(), "configure")
        assert result.success
        assert result.data.get("tools_configure") is True
        assert "Tools for this project" in result.message, (
            "front-ends without a panel render this text"
        )
        assert "run_command: off (pinned)" in result.message

    def test_the_listing_shows_what_the_pin_did(self, isolated):
        pins.set_tool_pin("run_command", "off", isolated)
        message = execute_tools(_agent(), "configure").message
        assert "read_file: on (default)" in message
        assert "tui_launch: on (default) - not available" in message


# ── Completion ───────────────────────────────────────────────────────────────


class TestCompletion:
    """`/tools <tab>` - the verbs, then the tool names.

    Span-based, like /mcp: the partial is EVERYTHING after "/tools " and the
    chosen match replaces that whole span, so the second level must return
    "off run_command", never a bare "run_command" - the latter would silently wipe the
    verb the user had already typed.
    """

    def test_the_verbs_are_offered(self):
        from agent13.commands import complete_param

        options = complete_param("tools", _agent(), "", "/tools")
        for verb in ("configure", "on", "off", "reset"):
            assert verb in options

    def test_a_partial_verb_filters(self):
        from agent13.commands import complete_param

        assert complete_param("tools", _agent(), "co", "/tools co") == ["configure"]

    def test_names_follow_on_off_and_reset(self):
        from agent13.commands import complete_param

        for verb in ("on", "off", "reset"):
            options = complete_param("tools", _agent(), verb, f"/tools {verb}")
            assert "read_file" not in options, "the bare name would wipe the verb"
            assert f"{verb} read_file" in options
            assert f"{verb} tui_launch" in options, "every built-in is offered"

    def test_a_partial_name_filters(self):
        from agent13.commands import complete_param

        assert complete_param("tools", _agent(), "on re", "/tools on re") == [
            "on read_file",
            "on read_map",
            "on remote_get",
            "on remote_put",
        ]

    def test_the_verb_is_never_wiped(self):
        from agent13.commands import complete_param

        for option in complete_param("tools", _agent(), "off", "/tools off"):
            assert option.startswith("off "), option

    def test_mcp_names_are_offered(self):
        from agent13.commands import complete_param

        agent = _mcp_agent({"windows": ["mcp://windows/read_file"]})
        assert "off mcp://windows/read_file" in complete_param(
            "tools", agent, "off ", "/tools off "
        )

    def test_a_name_matches_after_the_scheme_too(self):
        """``web`` must find the web_research tool: nobody thinks to type mcp://."""
        from agent13.commands import complete_param

        agent = _mcp_agent({"web_research": ["mcp://web_research/web_search"]})
        assert complete_param("tools", agent, "off web", "/tools off web") == [
            "off mcp://web_research/web_search"
        ]

    def test_the_span_is_never_wiped_for_an_mcp_name(self):
        from agent13.commands import complete_param

        agent = _mcp_agent({"windows": ["mcp://windows/read_file"]})
        for option in complete_param("tools", agent, "off m", "/tools off m"):
            assert option.startswith("off mcp://"), option

    def test_configure_takes_no_argument(self):
        from agent13.commands import complete_param

        assert (
            complete_param("tools", _agent(), "configure ", "/tools configure ") == []
        )


# ── The apply path ───────────────────────────────────────────────────────────


class TestApplyCycle:
    """The pin is written immediately; the TOOL LIST changes at a turn boundary."""

    def _real_agent(self, monkeypatch):
        from agent13.core import Agent

        cfg = Config()
        monkeypatch.setattr("agent13.config.get_config", lambda: cfg)
        return Agent(MagicMock(), model="test-model")

    def test_marking_is_inert(self, isolated, monkeypatch):
        agent = self._real_agent(monkeypatch)
        agent.disconnect_mcp = MagicMock()
        agent.mark_tool_config_dirty()
        assert agent._tool_config_dirty is True
        assert not agent.disconnect_mcp.called, "a pin write must not reconnect"

    def test_the_pending_state_is_readable(self, isolated, monkeypatch):
        """The front-ends must be able to SAY that a change is still pending."""
        agent = self._real_agent(monkeypatch)
        assert agent.tool_config_dirty is False
        agent.mark_tool_config_dirty()
        assert agent.tool_config_dirty is True

    def test_rebuild_tools_applies_a_pin(self, isolated, monkeypatch):
        """The tool-specific half of the apply: _rebuild_tools reads the pins."""
        agent = self._real_agent(monkeypatch)
        names = lambda: {  # noqa: E731
            t["function"]["name"] for t in agent.tools
        }
        agent._rebuild_tools()
        assert "run_command" in names()

        pins.set_tool_pin("run_command", "off", isolated)
        agent._rebuild_tools()
        assert "run_command" not in names(), "the rebuilt list must honour the pin"

        pins.remove_tool_pin("run_command", isolated)
        agent._rebuild_tools()
        assert "run_command" in names(), "clearing the pin restores the tool"

    @pytest.mark.asyncio
    async def test_the_request_tool_list_honours_a_pin(self, isolated, monkeypatch):
        """The list the model is SENT, not just the agent's attribute.

        The request is built from ``get_all_tools()`` (built-ins + MCP schemas),
        so this is the end of the chain the pin has to reach.
        """
        agent = self._real_agent(monkeypatch)

        async def names():
            return {t["function"]["name"] for t in await agent.get_all_tools()}

        agent._rebuild_tools()
        assert "run_command" in await names()

        pins.set_tool_pin("run_command", "off", isolated)
        agent._rebuild_tools()  # what the turn boundary does
        assert "run_command" not in await names(), "the model must not be offered it"

    def test_every_front_end_passes_the_pins(self):
        """The call sites are copy-pasted, so a new front-end can silently
        ignore project pins. This pins the SHAPE (it is a source check, not a
        behaviour test): the four constructions that build a session's tool
        list must pass ``tool_pins``.
        """
        for rel in (
            "agent13/cli.py",
            "agent13/repl.py",
            "agent13/pipemode.py",
            "ui/tui.py",
        ):
            # encoding= is load-bearing: read_text() uses the LOCALE codec, and
            # on Windows (cp1252) these sources' non-ASCII dashes raise
            # UnicodeDecodeError - the same trap as subprocess text=True.
            source = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert "tool_pins=get_tool_pins()" in source, rel
